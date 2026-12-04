"""Standalone test suite for MINIMATE Joint v3 (Zipformer + hf_joint_v3 + Piper)."""
from __future__ import annotations

from datetime import datetime, timezone, timedelta
from pathlib import Path
import sys
import tempfile
import unittest

from fastapi.testclient import TestClient

from minimate.asr import ZipformerASR, normalize_asr_text
from minimate.audio import import_wav
from minimate.monitor_server import create_app
from minimate.nlu_joint import HFJointIntentSlotClassifier
from minimate.pipeline import VoicePipeline
from minimate.slot_normalizer import normalize_joint_reminder_slots
from minimate.storage import SQLiteStore
from minimate.task_manager import DeviceState, SessionState, TaskManager
from minimate.tts import NullTTS, PiperTTS, TTSError, create_tts, prepare_piper_text

ROOT = Path(__file__).resolve().parents[1]
VN_TZ = timezone(timedelta(hours=7))


class StandaloneCleanlinessTests(unittest.TestCase):
    def test_no_legacy_modules_or_references_in_src(self):
        src_dir = ROOT / "src" / "minimate"
        self.assertFalse((src_dir / "intent_hf.py").exists())
        self.assertFalse((src_dir / "reminder_parser.py").exists())
        self.assertFalse((ROOT / "models" / "hf_joint_v3" / "joint_model.safetensors").exists())
        self.assertTrue((ROOT / "models" / "hf_joint_v3" / "joint_model_int8.onnx").is_file())
        forbidden = (
            "VieNeuTTS", "PhoWhisperASR", "from .intent_hf", "from .reminder_parser",
            "faster_whisper", "vieneu", "import torch", "from transformers", "safetensors",
        )
        for py_file in src_dir.glob("*.py"):
            content = py_file.read_text(encoding="utf-8")
            for token in forbidden:
                self.assertNotIn(token, content, f"Found legacy token '{token}' in {py_file.name}")

    def test_create_tts_only_supports_piper_and_null(self):
        self.assertIsInstance(create_tts("piper", ROOT / "models"), PiperTTS)
        self.assertIsInstance(create_tts(None, ROOT / "models"), PiperTTS)
        self.assertIsInstance(create_tts("null", ROOT / "models"), NullTTS)
        with self.assertRaises(TTSError):
            create_tts("vieneu", ROOT / "models")

    def test_prepare_piper_text_and_asr_norm(self):
        self.assertEqual(prepare_piper_text("Chào MINIMATE lúc 08:30 ngày 12/05"), "Chào mi ni mết lúc 8 giờ 30 phút ngày 12 tháng 5")
        self.assertEqual(normalize_asr_text("CHÀO MI NI MẾT"), "chào minimate")
        self.assertEqual(normalize_asr_text("loa mini rất tốt"), "loa mini rất tốt")


class JointV3NLUAndTaskManagerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.clf = HFJointIntentSlotClassifier(ROOT / "models" / "hf_joint_v3", num_threads=4)

    def _make_tm(self):
        return TaskManager(classifier=self.clf, store=SQLiteStore(":memory:"))

    def test_3head_metadata(self):
        self.assertEqual(self.clf.backend, "onnx")
        self.assertIn("ONNX INT8", self.clf.engine_name)
        self.assertNotIn("torch", sys.modules)
        self.assertNotIn("transformers", sys.modules)
        self.assertTrue(self.clf.has_sub_action)
        self.assertEqual(len(self.clf.intent_labels), 7)
        self.assertEqual(len(self.clf.sub_action_labels), 16)
        self.assertEqual(len(self.clf.slot_labels), 15)

    def test_focus_session_lifecycle(self):
        tm = self._make_tm()
        now = datetime(2026, 5, 10, 9, 0, tzinfo=VN_TZ)

        r1 = tm.handle("bắt đầu học 25 phút", now=now)
        self.assertEqual(r1.intent, "focus_session_control")
        self.assertEqual(r1.sub_action, "focus_start")
        self.assertEqual(r1.action, "start_session")
        self.assertEqual(tm.session.state, SessionState.ACTIVE)

        r2 = tm.handle("còn bao nhiêu phút nữa", now=now + timedelta(minutes=10))
        self.assertEqual(r2.intent, "check_focus_session")
        self.assertEqual(r2.action, "report_remaining_time")
        self.assertIn("15 phút", r2.text)

        r3 = tm.handle("tạm dừng phiên học", now=now + timedelta(minutes=10))
        self.assertEqual(r3.action, "pause_session")
        self.assertEqual(tm.session.state, SessionState.PAUSED)

        r4 = tm.handle("tiếp tục phiên học", now=now + timedelta(minutes=12))
        self.assertEqual(r4.action, "resume_session")
        self.assertEqual(tm.session.state, SessionState.ACTIVE)

        r5 = tm.handle("hủy phiên học", now=now + timedelta(minutes=13))
        self.assertEqual(r5.action, "cancel_session")
        self.assertEqual(tm.session.state, SessionState.CANCELLED)

    def test_reminder_create_lookup_delete_and_midnight_rule(self):
        tm = self._make_tm()
        now = datetime(2026, 5, 10, 21, 0, tzinfo=VN_TZ)

        r_create = tm.handle("nhắc mình nộp báo cáo lúc 8 giờ sáng mai", now=now)
        self.assertEqual(r_create.intent, "schedule_reminder")
        self.assertEqual(r_create.sub_action, "reminder_create")
        self.assertEqual(r_create.action, "create_reminder")
        self.assertIn("nộp báo cáo", r_create.text.lower())
        self.assertIn("8 giờ ngày mai", r_create.text)

        r_lookup = tm.handle("ngày mai có lịch gì", now=now)
        self.assertEqual(r_lookup.intent, "schedule_reminder")
        self.assertEqual(r_lookup.sub_action, "reminder_lookup")
        self.assertEqual(r_lookup.action, "list_reminders")
        self.assertIn("nộp báo cáo", r_lookup.text.lower())

        # Midnight rule: 1 giờ đêm nay = 01:00 today (already passed at 21:00)
        r_past = tm.handle("nhắc tôi uống nước lúc 1 giờ đêm nay", now=now)
        self.assertEqual(r_past.action, "request_reminder_details")
        self.assertIn("đã qua", r_past.text)
        tm.handle("không", now=now)  # clear pending reminder before testing implicit confirmation guard

        # Confirmation guard for implicit reminder
        r_imp = tm.handle("tối mai 9 giờ nhớ làm bài tập", now=now)
        self.assertEqual(r_imp.action, "confirm_reminder")
        self.assertEqual(r_imp.device_state, DeviceState.CLARIFICATION)
        r_no = tm.handle("không", now=now)
        self.assertEqual(r_no.action, "cancel_pending_reminder")

        # Negation safety guard
        r_neg = tm.handle("đừng nhắc tôi nộp báo cáo sáng mai", now=now)
        self.assertEqual(r_neg.action, "reminder_action_not_supported")

        # Delete flow
        r_del = tm.handle("xóa lời nhắc nộp báo cáo", now=now)
        self.assertEqual(r_del.sub_action, "reminder_delete")
        self.assertEqual(r_del.action, "confirm_delete")
        r_yes = tm.handle("đồng ý", now=now)
        self.assertEqual(r_yes.action, "delete_reminder")

    def test_oos_faq_greeting_repeat(self):
        tm = self._make_tm()
        now = datetime(2026, 5, 10, 9, 0, tzinfo=VN_TZ)

        r_hi = tm.handle("chào minimate", now=now)
        self.assertEqual(r_hi.intent, "greeting")
        self.assertEqual(r_hi.action, "greet")

        r_faq = tm.handle("pomodoro là gì", now=now)
        self.assertEqual(r_faq.intent, "open_question")
        self.assertEqual(r_faq.action, "answer_faq")

        r_rep = tm.handle("nhắc lại giúp mình", now=now)
        self.assertEqual(r_rep.intent, "repeat_response")
        self.assertEqual(r_rep.text, r_faq.text)

        r_oos = tm.handle("bật điều hòa giúp mình", now=now)
        self.assertEqual(r_oos.intent, "out_of_scope")
        self.assertEqual(r_oos.action, "unsupported_capability")

        r_edit = tm.handle("sửa lời nhắc lúc 8 giờ sáng mai", now=now)
        self.assertIn(r_edit.action, ("reminder_action_not_supported", "request_clarification", "unsupported_capability"))

    def test_slot_normalizer_empty_sub_action_fallback(self):
        now = datetime(2026, 5, 10, 9, 0, tzinfo=VN_TZ)
        s = normalize_joint_reminder_slots("xem lịch ngày mai", now, "", ())
        self.assertEqual(s.action, "lookup")
        self.assertTrue(s.explicit)


class OfflineVoiceAndServerSmokeTests(unittest.TestCase):
    def test_end_to_end_piper_zipformer_joint_v3_piper(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            tts = PiperTTS(ROOT / "models", cache_dir=tmp_path / "tts_cache")
            asr = ZipformerASR(ROOT / "models" / "sherpa-onnx-zipformer-vi-30M-int8-2026-02-09")
            clf = HFJointIntentSlotClassifier(ROOT / "models" / "hf_joint_v3", num_threads=4)
            tm = TaskManager(classifier=clf, store=SQLiteStore(":memory:"))

            # 1. Synthesize spoken command with PiperTTS
            raw_cmd = tmp_path / "cmd_raw.wav"
            syn_in = tts.synthesize("bắt đầu học ba mươi phút", raw_cmd)
            self.assertTrue(raw_cmd.is_file())
            self.assertGreater(raw_cmd.stat().st_size, 4000)

            # 2. Resample to 16 kHz mono PCM16 and transcribe with ZipformerASR
            norm_cmd = tmp_path / "cmd_16k.wav"
            clip = import_wav(raw_cmd, norm_cmd)
            asr_out = asr.transcribe(clip.path)
            self.assertTrue(asr_out.text)

            # 3. Classify & execute with hf_joint_v3 + TaskManager
            resp = tm.handle(asr_out.text)
            self.assertEqual(resp.intent, "focus_session_control")
            self.assertEqual(resp.action, "start_session")
            self.assertIn("30 phút", resp.text)

            # 4. Synthesize assistant response with PiperTTS (and verify cache hit on 2nd call)
            resp_wav = tmp_path / "resp.wav"
            syn_out = tts.synthesize(resp.text, resp_wav)
            self.assertTrue(resp_wav.is_file())
            self.assertFalse(syn_out.cache_hit)
            resp_wav2 = tmp_path / "resp2.wav"
            syn_out2 = tts.synthesize(resp.text, resp_wav2)
            self.assertTrue(syn_out2.cache_hit)

    def test_build_pipeline_defaults_to_zipformer_joint_v3_piper(self):
        from minimate.pipeline import build_pipeline
        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp)
            # Symlink/junction isn't needed; test build_pipeline directly against ROOT with temp data via close()
            pipe = build_pipeline(ROOT)
            try:
                self.assertIn("hf_joint_v3", pipe.manager.classifier.engine_name)
                self.assertIn("Zipformer", pipe.asr.engine_name)
                self.assertIsInstance(pipe.tts, PiperTTS)
            finally:
                pipe.close()
            # Clean up any empty DB created in ROOT/data during smoke test
            for f in (ROOT / "data").glob("minimate.db*"):
                f.unlink(missing_ok=True)

    def test_monitor_server_snapshot_and_text_turn(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            clf = HFJointIntentSlotClassifier(ROOT / "models" / "hf_joint_v3")

            class _FakeASR:
                engine_name = ZipformerASR.engine_name
                model = None
                def transcribe(self, path):
                    raise AssertionError("not used in text test")

            def _factory(root, on_state=None):
                (tmp_path / "data").mkdir(parents=True, exist_ok=True)
                store = SQLiteStore(tmp_path / "data" / "minimate.db")
                return VoicePipeline(
                    TaskManager(classifier=clf, store=store),
                    _FakeASR(),
                    NullTTS(),
                    work_dir=tmp_path / "voice",
                    on_state=on_state,
                )

            app = create_app(tmp_path, pipeline_factory=_factory)
            with TestClient(app) as client:
                import time
                deadline = time.monotonic() + 10
                snap = None
                while time.monotonic() < deadline:
                    snap = client.get("/api/snapshot").json()
                    if snap["ready"]:
                        break
                    time.sleep(0.05)
                self.assertTrue(snap["ready"])
                self.assertIn("hf_joint_v3", snap["engines"]["classifier"]["name"])
                self.assertIn("Zipformer", snap["engines"]["asr"]["name"])

                r = client.post("/api/text", json={"text": "nhắc mình ôn toán 8 giờ tối mai"})
                self.assertEqual(r.status_code, 202)
                deadline = time.monotonic() + 10
                while time.monotonic() < deadline:
                    snap = client.get("/api/snapshot").json()
                    if not snap["busy"] and snap["last_result"]:
                        break
                    time.sleep(0.05)
                last = snap["last_result"]
                self.assertEqual(last["response"]["intent"], "schedule_reminder")
                self.assertEqual(last["response"]["sub_action"], "reminder_create")
                self.assertEqual(last["response"]["action"], "create_reminder")


if __name__ == "__main__":
    unittest.main()
