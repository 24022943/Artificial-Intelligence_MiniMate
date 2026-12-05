"""Chạy baseline + lưới cấu hình nhỏ TF-IDF × {LR, SVM}; đánh giá trên VALIDATION."""
import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import sklearn
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support, accuracy_score

import baseline_rules
from common import INTENTS, make_pipeline, read_jsonl, file_sha

FUNCTIONAL = [i for i in INTENTS if i != "out_of_scope"]


def cross_function_errors(y_true, y_pred):
    """Câu thuộc chức năng A bị nhận thành chức năng B (dễ gây thực hiện sai tác vụ)."""
    return sum(t in FUNCTIONAL and p in FUNCTIONAL and t != p for t, p in zip(y_true, y_pred))


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()[:12]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--reports", default="reports")
    ap.add_argument("--artifacts", default="artifacts")
    ap.add_argument("--extended-grid", action="store_true",
                    help="Also try combined word/char TF-IDF, larger C values and OOS class weights")
    a = ap.parse_args()
    Path(a.reports).mkdir(parents=True, exist_ok=True)
    Path(a.artifacts).mkdir(parents=True, exist_ok=True)

    tr, va = read_jsonl(f"{a.data}/train.jsonl"), read_jsonl(f"{a.data}/validation.jsonl")
    for name, data in [("train", tr), ("validation", va)]:
        if set(r["intent"] for r in data) != set(INTENTS):
            raise SystemExit(f"{name} phải đủ 7 intent")
    for key in ["id", "paraphrase_group_id"]:
        if {r[key] for r in tr} & {r[key] for r in va}:
            raise SystemExit(f"Rò rỉ train/validation theo {key}")
    from common import normalize
    if {normalize(r["text"]) for r in tr} & {normalize(r["text"]) for r in va}:
        raise SystemExit("Trùng văn bản train/validation")
    Xtr, ytr = [r["text"] for r in tr], [r["intent"] for r in tr]
    Xva, yva = [r["text"] for r in va], [r["intent"] for r in va]

    rows, per_class, best = [], [], {}

    def record(run_id, y_pred, extra):
        p, r, f, s = precision_recall_fscore_support(yva, y_pred, labels=INTENTS, zero_division=0)
        rows.append({"run_id": run_id, **extra,
                     "macro_f1": f1_score(yva, y_pred, average="macro", labels=INTENTS, zero_division=0),
                     "accuracy": accuracy_score(yva, y_pred),
                     "oos_recall": r[INTENTS.index("out_of_scope")],
                     "cross_function_errors": cross_function_errors(yva, y_pred)})
        for i, lab in enumerate(INTENTS):
            per_class.append({"run_id": run_id, "intent": lab, "precision": p[i], "recall": r[i], "f1": f[i], "support": s[i]})

    record("baseline_rules", baseline_rules.predict(Xva), {"model": "rules", "feat": "-", "C": "-"})

    counts = Counter(ytr)
    balanced_weights = {label: len(ytr) / (len(counts) * count) for label, count in counts.items()}
    features = ["word", "char", "word_char"] if a.extended_grid else ["word", "char"]
    values = [0.5, 1, 2, 5, 10, 20] if a.extended_grid else [0.5, 1, 2]
    for feat in features:
        for model in ["lr", "svm"]:
            for C in values:
                for oos_weight in ([1, 2, 4] if a.extended_grid else [1]):
                    run_id = f"{model}_{feat}_C{C}"
                    pipe = make_pipeline(model, feat, C)
                    if oos_weight != 1:
                        run_id += f"_oos{oos_weight}"
                        weights = dict(balanced_weights)
                        weights["out_of_scope"] *= oos_weight
                        pipe.set_params(clf__class_weight=weights)
                    pipe.fit(Xtr, ytr)
                    pred = pipe.predict(Xva)
                    record(run_id, pred, {"model": model, "feat": feat, "C": C,
                                          "oos_weight": oos_weight})
                    mf1 = rows[-1]["macro_f1"]
                    if model not in best or mf1 > best[model]["mf1"]:
                        best[model] = {"mf1": mf1, "run_id": run_id, "pipe": pipe, "pred": pred}

    df = pd.DataFrame(rows).sort_values("macro_f1", ascending=False)
    df.to_csv(f"{a.reports}/validation_metrics.csv", index=False)
    pd.DataFrame(per_class).to_csv(f"{a.reports}/per_class_metrics.csv", index=False)
    print(df.round(3).to_string(index=False))

    joblib.dump(best["lr"]["pipe"], f"{a.artifacts}/intent_pipeline.joblib")   # dùng chọn ngưỡng + triển khai
    joblib.dump(best["svm"]["pipe"], f"{a.artifacts}/svm_pipeline.joblib")     # đối chứng
    overall = max(best.values(), key=lambda b: b["mf1"])
    cm = confusion_matrix(yva, best["lr"]["pred"], labels=INTENTS)
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(INTENTS))); ax.set_xticklabels(INTENTS, rotation=45, ha="right")
    ax.set_yticks(range(len(INTENTS))); ax.set_yticklabels(INTENTS)
    for i in range(len(INTENTS)):
        for j in range(len(INTENTS)):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8)
    ax.set_xlabel("Du doan"); ax.set_ylabel("Nhan dung"); ax.set_title(f"Validation - {best['lr']['run_id']}")
    fig.tight_layout(); fig.savefig(f"{a.reports}/confusion_matrix.png", dpi=150)

    meta = {"best_lr": best["lr"]["run_id"], "best_svm": best["svm"]["run_id"],
            "best_ml": overall["run_id"], "best_including_baseline": str(df.iloc[0]["run_id"]), "sklearn": sklearn.__version__,
            "python": sys.version.split()[0], "train_sha": sha(f"{a.data}/train.jsonl"),
            "val_sha": sha(f"{a.data}/validation.jsonl"),
            "train_sha256": file_sha(f"{a.data}/train.jsonl"),
            "validation_sha256": file_sha(f"{a.data}/validation.jsonl"),
            "model_sha256": file_sha(f"{a.artifacts}/intent_pipeline.joblib"),
            "deployment_choice": "best LR; SVM classification comparator",
            "source_types": sorted({r["source_type"] for r in tr + va})}
    json.dump(meta, open(f"{a.artifacts}/run_meta.json", "w"), indent=2)
    print("\n", meta)


if __name__ == "__main__":
    main()
