"""Prepare the supplied synthetic CSV using the original seven-intent product scope."""
import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import StratifiedGroupKFold

from common import INTENTS, SEED, file_sha, normalize, write_json, write_jsonl


def prepare(input_file, output):
    if output.exists():
        raise ValueError("Output exists. Use another version to preserve the locked split.")
    with input_file.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"id", "text", "intent", "sub_label", "paraphrase_group_id", "review_status", "source"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Missing columns: {required - set(reader.fieldnames or [])}")
        rows = list(reader)
    original_count = len(rows)
    seen_ids = set()
    corrections = []
    for row in rows:
        if not all(row.get(key, "").strip() for key in required):
            raise ValueError(f"Missing value: {row.get('id')}")
        if row["id"] in seen_ids or row["intent"] not in INTENTS or not normalize(row["text"]):
            raise ValueError(f"Duplicate ID, invalid label or empty text: {row['id']}")
        seen_ids.add(row["id"])
        row["source_type"] = "ai_assisted_authored"
        row["source_model"] = row["source"]
        row["original_intent"] = row["intent"]
        row["scope_reason"] = None
        if row["intent"] == "focus_session_control" and row["sub_label"] in {"pause", "resume"}:
            corrections.append({"id": row["id"], "text": row["text"], "original_intent": row["intent"],
                "intent": "out_of_scope", "reason": "pause/resume unsupported by current product scope"})
            row["intent"] = "out_of_scope"
            row["label_mapping_reviewer"] = "codex_ai"
        if row["intent"] == "out_of_scope":
            row["scope_reason"] = ("unsupported_action" if row["sub_label"] in {
                "focus_extension", "pause", "resume"} else "unsupported_request")
        row["original_paraphrase_group_id"] = row["paraphrase_group_id"]

    parents = {row["paraphrase_group_id"]: row["paraphrase_group_id"] for row in rows}
    def find(key):
        while parents[key] != key:
            parents[key] = parents[parents[key]]
            key = parents[key]
        return key
    def union(first, second):
        first, second = find(first), find(second)
        if first != second:
            parents[max(first, second)] = min(first, second)

    by_text = defaultdict(list)
    for row in rows:
        by_text[normalize(row["text"])].append(row)
    duplicates = []
    clean = []
    for matches in by_text.values():
        if len({row["intent"] for row in matches}) > 1:
            raise ValueError(f"Conflicting labels on identical text: {[r['id'] for r in matches]}")
        for row in matches[1:]:
            union(matches[0]["paraphrase_group_id"], row["paraphrase_group_id"])
            duplicates.append({"kept_id": matches[0]["id"], "removed_id": row["id"]})
        clean.append(matches[0])
    rows = clean
    # Merge extremely similar surface forms before splitting. Never use validation scores here.
    vectorizer = TfidfVectorizer(preprocessor=normalize, lowercase=False, analyzer="char_wb", ngram_range=(3, 5))
    vectors = vectorizer.fit_transform([row["text"] for row in rows])
    similarities = cosine_similarity(vectors, dense_output=True)
    near_pairs = []
    for i, j in zip(*np.where(np.triu(similarities, 1) >= 0.94)):
        first, second = rows[i], rows[j]
        if first["paraphrase_group_id"] != second["paraphrase_group_id"]:
            near_pairs.append({"first": first["id"], "second": second["id"],
                "similarity": float(similarities[i, j]), "same_intent": first["intent"] == second["intent"]})
            union(first["paraphrase_group_id"], second["paraphrase_group_id"])
    for row in rows:
        row["paraphrase_group_id"] = find(row["paraphrase_group_id"])
    labels = [row["intent"] for row in rows]
    groups = [row["paraphrase_group_id"] for row in rows]
    splitter = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=SEED)
    folds = [indices for _, indices in splitter.split(np.zeros(len(rows)), labels, groups)]
    split_indices = {"test": folds[0], "validation": folds[1], "train": np.concatenate(folds[2:])}
    splits = {}
    for name, indices in split_indices.items():
        selected = [dict(rows[i], split=name) for i in sorted(indices)]
        if set(row["intent"] for row in selected) != set(INTENTS):
            raise ValueError(f"{name} missing intents")
        splits[name] = selected
    from itertools import combinations
    for first, second in combinations(splits, 2):
        for key in ("id", "paraphrase_group_id"):
            assert {r[key] for r in splits[first]}.isdisjoint(r[key] for r in splits[second])
        assert {normalize(r["text"]) for r in splits[first]}.isdisjoint(normalize(r["text"]) for r in splits[second])
    for name, selected in splits.items():
        write_jsonl(output / f"{name}.jsonl", selected)
    write_json(output / "split_report.json", {
        "source_sha256": file_sha(input_file), "source_file": str(input_file),
        "original_rows": original_count, "clean_rows": len(rows),
        "original_groups": len(parents), "merged_groups": len(set(groups)),
        "label_corrections": len(corrections), "seed": SEED,
        "method": "StratifiedGroupKFold 5/7 train, 1/7 validation, 1/7 test",
        "surface_similarity_grouping": "char_wb(3,5), cosine >=0.94; fitted only to define split groups",
        "sizes": {name: len(selected) for name, selected in splits.items()},
        "per_intent": {name: dict(Counter(r["intent"] for r in selected)) for name, selected in splits.items()},
        "scope_reason_counts": {name: dict(Counter(r["scope_reason"] for r in selected if r["intent"] == "out_of_scope")) for name, selected in splits.items()},
        "metadata_review_status": dict(Counter(row["review_status"] for row in rows)),
        "exact_or_group_leakage": False,
        "limitations": ["Synthetic data, human review unconfirmed",
            "Surface similarity grouping does not guarantee semantic independence",
            "Only 60 check_focus_session examples",
            "Input has no list-reminder examples or OOS unclear_request subtype"],
    })
    for name, values in (("label_corrections", corrections), ("duplicates_removed", duplicates), ("near_pairs_merged", near_pairs)):
        write_json(output / f"{name}.json", values)
    return {name: len(selected) for name, selected in splits.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, default=Path("data"))
    args = parser.parse_args()
    print(prepare(args.input, args.outdir))
