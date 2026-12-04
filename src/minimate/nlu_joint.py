"""Offline local 3-Head Joint NLU ONNX INT8 inference (`hf_joint_v3` via onnxruntime + tokenizers)."""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from .intent_baseline import IntentResult

LABELS = {
    "greeting",
    "focus_session_control",
    "check_focus_session",
    "schedule_reminder",
    "repeat_response",
    "open_question",
    "out_of_scope",
}
DEFAULT_JOINT_MODEL_DIR = Path(__file__).resolve().parents[2] / "models" / "hf_joint_v3"
WORD_RE = re.compile(r"\d{1,2}[:/hH]\d{1,2}(?:/\d{2,4})?|\d+[hHpP]\b|\w+|[^\w\s]", re.UNICODE)


class ClassifierError(RuntimeError):
    pass


def _softmax_1d(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exps = np.exp(shifted)
    return exps / np.sum(exps)


def bio_tags_to_spans(tags: list[str]) -> list[tuple[str, int, int]]:
    """Decode BIO word tags into ordered (entity_label, start_word_idx, end_word_idx) spans."""
    spans: list[tuple[str, int, int]] = []
    cur_label: str | None = None
    cur_start: int | None = None
    for idx, tag in enumerate(tags):
        if tag.startswith("B-"):
            if cur_label is not None and cur_start is not None:
                spans.append((cur_label, cur_start, idx))
            cur_label, cur_start = tag[2:], idx
        elif tag.startswith("I-"):
            label = tag[2:]
            if cur_label != label:
                if cur_label is not None and cur_start is not None:
                    spans.append((cur_label, cur_start, idx))
                cur_label, cur_start = label, idx
        else:
            if cur_label is not None and cur_start is not None:
                spans.append((cur_label, cur_start, idx))
            cur_label, cur_start = None, None
    if cur_label is not None and cur_start is not None:
        spans.append((cur_label, cur_start, len(tags)))
    return spans


class HFJointIntentSlotClassifier:
    """Offline 3-Head Joint NLU ONNX INT8 classifier (no PyTorch/Transformers dependency)."""

    def __init__(self, model_dir: str | Path = DEFAULT_JOINT_MODEL_DIR, *, num_threads: int = 4):
        path = Path(model_dir)
        required = ("joint_config.json", "joint_model_int8.onnx", "tokenizer.json")
        missing = [name for name in required if not (path / name).is_file()]
        if missing:
            raise ClassifierError(
                f"Model Joint ONNX INT8 thiếu file tại {path}: {', '.join(missing)}."
            )
        try:
            jcfg = json.loads((path / "joint_config.json").read_text(encoding="utf-8"))
            self.intent_labels: list[str] = list(jcfg["intent_labels"])
            self.sub_action_labels: list[str] = list(jcfg.get("sub_action_labels", []))
            self.slot_labels: list[str] = list(jcfg["slot_labels"])
            self.max_length: int = int(jcfg.get("max_length", 64))
            if set(self.intent_labels) != LABELS or len(self.intent_labels) != 7:
                raise ValueError("intent_labels trong joint_config.json không khớp 7 intent MINIMATE")
        except (ValueError, KeyError, OSError) as error:
            raise ClassifierError(f"joint_config.json không hợp lệ: {error}") from error

        self.has_sub_action = bool(self.sub_action_labels)
        self.backend = "onnx"

        try:
            import onnxruntime as ort
            from tokenizers import Tokenizer
        except ImportError as error:
            raise ClassifierError(
                "Thiếu thư viện ONNX Joint (onnxruntime, tokenizers). " + str(error)
            ) from error

        try:
            self.tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
            self.tokenizer.enable_truncation(max_length=self.max_length)
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = max(1, int(num_threads))
            opts.inter_op_num_threads = 1
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            onnx_file = path / "joint_model_int8.onnx"
            self.session = ort.InferenceSession(
                str(onnx_file), sess_options=opts, providers=["CPUExecutionProvider"]
            )
            kind = "3-Head ONNX INT8" if self.has_sub_action else "Joint ONNX INT8"
            self.engine_name = f"{path.name} ({kind})"
        except Exception as error:
            raise ClassifierError(f"Không nạp được model Joint ONNX INT8 tại {path}: {error}") from error

    def predict_joint(self, text: str) -> dict:
        if not text or not text.strip():
            return {
                "intent": "out_of_scope",
                "confidence": 0.0,
                "sub_action": "oos_clarification" if self.has_sub_action else "",
                "sub_confidence": 0.0,
                "slots": [],
                "tokens": [],
                "word_tags": [],
            }
        tokens = WORD_RE.findall(text.strip())
        if not tokens:
            return {
                "intent": "out_of_scope",
                "confidence": 0.0,
                "sub_action": "oos_clarification" if self.has_sub_action else "",
                "sub_confidence": 0.0,
                "slots": [],
                "tokens": [],
                "word_tags": [],
            }
        try:
            enc = self.tokenizer.encode(tokens, is_pretokenized=True)
            word_ids = enc.word_ids
            feeds = {
                "input_ids": np.asarray([enc.ids], dtype=np.int64),
                "attention_mask": np.asarray([enc.attention_mask], dtype=np.int64),
            }
            outputs = self.session.run(None, feeds)
            if self.has_sub_action:
                intent_logits, sub_logits, slot_logits = outputs[0][0], outputs[1][0], outputs[2][0]
            else:
                intent_logits, sub_logits, slot_logits = outputs[0][0], None, outputs[1][0]
            probs = _softmax_1d(intent_logits)
            idx = int(np.argmax(probs))
            conf = float(probs[idx])
            if sub_logits is not None:
                sub_probs = _softmax_1d(sub_logits)
                sub_idx = int(np.argmax(sub_probs))
                sub_action = self.sub_action_labels[sub_idx]
                sub_conf = float(sub_probs[sub_idx])
            else:
                sub_action, sub_conf = "", 0.0
            slot_ids = np.argmax(slot_logits, axis=-1).tolist()

            word_tags = ["O"] * len(tokens)
            seen: set[int] = set()
            for pos, wid in enumerate(word_ids):
                if wid is not None and wid not in seen:
                    word_tags[wid] = self.slot_labels[slot_ids[pos]]
                    seen.add(wid)
            slots = [
                {"label": label, "text": " ".join(tokens[start:end])}
                for label, start, end in bio_tags_to_spans(word_tags)
            ]
            return {
                "intent": self.intent_labels[idx],
                "confidence": conf,
                "sub_action": sub_action,
                "sub_confidence": sub_conf,
                "slots": slots,
                "tokens": tokens,
                "word_tags": word_tags,
            }
        except Exception as error:
            raise ClassifierError(f"Lỗi dự đoán model Joint ONNX INT8: {error}") from error

    def classify(self, text: str) -> IntentResult:
        pred = self.predict_joint(text)
        slot_pairs = tuple((s["label"], s["text"]) for s in pred["slots"])
        return IntentResult(
            pred["intent"],
            pred["confidence"],
            (),
            slots=slot_pairs,
            sub_action=pred["sub_action"],
            sub_confidence=pred["sub_confidence"],
        )
