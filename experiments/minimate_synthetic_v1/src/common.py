"""Hàm dùng chung: nhãn, chuẩn hóa văn bản, đọc/ghi jsonl, tạo pipeline."""
import json
import re
import unicodedata
import hashlib
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

INTENTS = [
    "greeting", "focus_session_control", "check_focus_session",
    "schedule_reminder", "repeat_response", "open_question", "out_of_scope",
]
FALLBACK = "out_of_scope"
SEED = 42


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def route_decision(intent, confidence, threshold, scope_override=None):
    # Same policy in threshold selection, evaluation and backend inference.
    if scope_override is not None:
        return scope_override
    if confidence < threshold:
        return "clarify"
    return "out_of_scope" if intent == FALLBACK else "accept"


def policy_metrics(y, pred, confidence, threshold, scope_overrides=None):
    import numpy as np
    y, pred, confidence = np.asarray(y), np.asarray(pred), np.asarray(confidence)
    if scope_overrides is None:
        scope_overrides = [None] * len(y)
    decisions = np.array([route_decision(p, c, threshold, blocked)
                          for p, c, blocked in zip(pred, confidence, scope_overrides, strict=True)])
    accepted, oos = decisions == "accept", y == FALLBACK
    def ratio(mask, denominator):
        return float(mask[denominator].mean()) if denominator.any() else None
    return {
        "n_total": int(len(y)), "n_oos": int(oos.sum()), "n_in_scope": int((~oos).sum()),
        "n_accepted": int(accepted.sum()),
        "accept_rate_all": float(accepted.mean()),
        "clarify_rate_all": float((decisions == "clarify").mean()),
        "accuracy_on_accepted": ratio(pred == y, accepted),
        "false_reject_rate": ratio(~accepted, ~oos),
        "false_accept_oos_rate": ratio(accepted, oos),
        "accepted_wrong_count": int((accepted & (pred != y)).sum()),
    }


def normalize(text: str) -> str:
    """Chuẩn hóa nhẹ: NFC, chữ thường, bỏ dấu câu, gộp khoảng trắng.
    GIỮ dấu tiếng Việt, số và từ phủ định (đúng guideline mục 2.1)."""
    t = unicodedata.normalize("NFC", str(text)).lower()
    t = re.sub(r"[^\w\s]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def read_jsonl(path):
    with open(path, encoding="utf-8-sig") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def make_pipeline(model: str, feat: str, C: float) -> Pipeline:
    """model: 'lr' | 'svm'; feat: 'word' | 'char'. Vectorizer nằm TRONG pipeline
    để chỉ fit trên train (tránh rò rỉ dữ liệu)."""
    word = TfidfVectorizer(preprocessor=normalize, lowercase=False,
                           analyzer="word", ngram_range=(1, 2), sublinear_tf=True)
    char = TfidfVectorizer(preprocessor=normalize, lowercase=False,
                           analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
    if feat == "word":
        vec = word
    elif feat == "char":
        vec = char
    elif feat == "word_char":
        vec = FeatureUnion([("word", word), ("char", char)])
    else:
        raise ValueError(feat)
    if model == "lr":
        clf = LogisticRegression(C=C, max_iter=2000, class_weight="balanced", random_state=SEED)
    elif model == "svm":
        clf = LinearSVC(C=C, class_weight="balanced", random_state=SEED)
    else:
        raise ValueError(model)
    return Pipeline([("tfidf", vec), ("clf", clf)])
