"""Phân tích lỗi: xuất bảng câu sai + câu đúng nhưng confidence thấp."""
import argparse
import json
import re
from pathlib import Path
from datetime import datetime, timezone
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report
from common import FALLBACK, INTENTS, read_jsonl, policy_metrics, route_decision, write_json, file_sha

from focus_scope import focus_scope_overrides

WATCH = {
    frozenset({"schedule_reminder", "repeat_response"}): "nhắc việc <-> nhắc lại phản hồi",
    frozenset({"focus_session_control", "check_focus_session"}): "bắt đầu/hủy <-> hỏi trạng thái",
    frozenset({"schedule_reminder", "open_question"}): "hỏi lịch <-> hỏi kiến thức",
}
VN_CHARS = re.compile(r"[àáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵđ]")


def hint(text, t, p):
    h = []
    if frozenset({t, p}) in WATCH: h.append("cặp dễ nhầm: " + WATCH[frozenset({t, p})])
    if re.search(r"\b(đừng|không|chưa|thôi)\b", text.lower()): h.append("có từ phủ định")
    if not VN_CHARS.search(text.lower()) and len(text.split()) > 2: h.append("có thể không dấu")
    if t != FALLBACK and p == FALLBACK: h.append("chức năng bị đẩy sang OOS")
    if t == FALLBACK and p != FALLBACK: h.append("OOS bị nhận thành chức năng")
    return "; ".join(h)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="validation", choices=["validation", "test"])
    ap.add_argument("--final", action="store_true", help="bắt buộc khi đánh giá test (chỉ làm 1 lần cuối)")
    ap.add_argument("--data", default="data")
    ap.add_argument("--artifacts", default="artifacts")
    ap.add_argument("--reports", default="reports")
    a = ap.parse_args()
    Path(a.reports).mkdir(parents=True, exist_ok=True)
    if a.split == "test" and not a.final:
        raise SystemExit("Test chỉ mở ở đánh giá cuối: thêm --final và ghi nhận lại việc đã mở test.")

    cfg = json.loads((Path(a.artifacts) / "inference_config.json").read_text(encoding="utf-8"))
    model_path = Path(a.artifacts) / cfg["model_file"]
    if file_sha(model_path) != cfg["model_sha256"]:
        raise SystemExit("Model/config mismatch")
    if file_sha(Path(a.data) / "validation.jsonl") != cfg["validation_sha256"]:
        raise SystemExit("Validation/config mismatch; select threshold again")
    if file_sha(Path(a.data) / "train.jsonl") != cfg["train_sha256"]:
        raise SystemExit("Train/config mismatch; train and select threshold again")
    if a.split == "test" and not cfg["constraints_met"]:
        raise SystemExit("Chưa đạt tiêu chí validation; không mở test")
    if a.split == "test":
        from common import normalize
        development = read_jsonl(Path(a.data) / "train.jsonl") + read_jsonl(Path(a.data) / "validation.jsonl")
        heldout = read_jsonl(Path(a.data) / "test.jsonl")
        for key in ["id", "paraphrase_group_id"]:
            if {r[key] for r in heldout} & {r[key] for r in development}:
                raise SystemExit(f"Test leakage: {key}")
        if {normalize(r["text"]) for r in heldout} & {normalize(r["text"]) for r in development}:
            raise SystemExit("Test text leakage")
        if not cfg["constraints_met"]:
            raise SystemExit("Chưa đạt tiêu chí validation; không mở test")
        marker = Path(a.reports) / "test_access_log.jsonl"
        event = {"time_utc": datetime.now(timezone.utc).isoformat(), "model_sha256": cfg["model_sha256"],
                 "test_sha256": file_sha(Path(a.data) / "test.jsonl"), "dataset_version": cfg["dataset_version"]}
        with marker.open("a", encoding="utf-8") as f:
            f.write(json.dumps(event) + "\n")
        print("Đã ghi nhận truy cập test. Không dùng lỗi test để tiếp tục tinh chỉnh rồi báo cùng test là độc lập.")
    model = joblib.load(model_path)
    data = read_jsonl(Path(a.data) / f"{a.split}.jsonl")
    if set(r["intent"] for r in data) != set(INTENTS):
        raise SystemExit("Evaluation split phải có đủ 7 intent")
    X, y = [r["text"] for r in data], np.array([r["intent"] for r in data])
    proba = model.predict_proba(X)
    conf, pred = proba.max(axis=1), model.classes_[proba.argmax(axis=1)]

    print(classification_report(y, pred, labels=INTENTS, zero_division=0))
    report = classification_report(y, pred, labels=INTENTS, zero_division=0, output_dict=True)
    write_json(Path(a.reports) / f"{a.split}_classification_report.json", report)
    blocked = focus_scope_overrides(X, cfg.get("block_focus_extension", False))
    metrics = policy_metrics(y, pred, conf, cfg["threshold"], blocked)
    write_json(Path(a.reports) / f"{a.split}_policy_metrics.json", {"threshold": cfg["threshold"],
               "constraints_met_on_validation": cfg["constraints_met"], **metrics})
    predictions = []
    for record, truth, prediction, confidence, block in zip(data, y, pred, conf, blocked):
        predictions.append({"id": record["id"], "text": record["text"], "true_intent": truth,
            "pred_intent": prediction, "confidence": float(confidence),
            "decision": route_decision(prediction, confidence, cfg["threshold"], block),
            "focus_scope_override": block,
            "scope_reason": record.get("scope_reason", "")})
    frame = pd.DataFrame(predictions)
    frame.to_csv(Path(a.reports) / f"{a.split}_predictions.csv", index=False, encoding="utf-8-sig")
    oos = frame[frame.true_intent == FALLBACK]
    grouped = []
    for reason, subset in oos.groupby("scope_reason"):
        grouped.append({"scope_reason": reason, "n": len(subset),
            "false_accept_count": int((subset.decision == "accept").sum()),
            "false_accept_rate": float((subset.decision == "accept").mean())})
    pd.DataFrame(grouped).to_csv(Path(a.reports) / f"{a.split}_oos_by_reason.csv", index=False)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    rows = []
    for r, t, p, c, block in zip(data, y, pred, conf, blocked):
        wrong, low = t != p, c < cfg["threshold"]
        if wrong or low:
            rows.append({"id": r["id"], "text": r["text"], "true_intent": t, "pred_intent": p,
                         "confidence": round(float(c), 6),
                         "decision": route_decision(p, c, cfg["threshold"], block),
                         "case": "sai" if wrong else "đúng_nhưng_confidence_thấp",
                         "auto_hint": (f"Quy tắc phạm vi: {block}. " if block else "") + hint(r["text"], t, p),
                         "error_group": "", "fix": ""})
    df = pd.DataFrame(rows, columns=["id","text","true_intent","pred_intent","confidence","decision","case","auto_hint","error_group","fix"])
    if len(df): df = df.sort_values(["case", "confidence"])
    df.to_csv(Path(a.reports) / ("error_analysis.csv" if a.split == "validation" else "error_analysis_test.csv"),
              index=False, encoding="utf-8-sig")
    print(f"{len(df)} câu cần đọc (sai: {(df.case=='sai').sum() if len(df) else 0}).")


if __name__ == "__main__":
    main()
