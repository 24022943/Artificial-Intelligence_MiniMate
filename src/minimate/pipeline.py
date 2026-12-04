"""One request -> Zipformer ASR (optional) -> hf_joint_v3 + TaskManager -> Piper TTS (optional).

Create and use on one worker thread because TaskManager owns a SQLite connection.
Audio failures never call TaskManager. TTS failures never replay a completed action.
"""
from dataclasses import asdict, dataclass, field
from datetime import datetime
import json
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from .audio import AudioError, MicrophoneRecorder, import_wav
from .task_manager import DeviceState
from .tts import NullTTS
from .telemetry import Telemetry, make_record


@dataclass
class PipelineResult:
    request_id: str
    source: str
    text: str = ''
    response: dict | None = None
    latency_ms: dict = field(default_factory=dict)
    states: list = field(default_factory=list)
    error: dict | None = None
    audio_path: str | None = None
    tts_cache_hit: bool = False
    input_audio: str | None = None
    telemetry: dict | None = None
    telemetry_errors: list = field(default_factory=list)
    audio_info: dict | None = None
    created_at: str = field(default_factory=lambda: datetime.now().astimezone().isoformat())

    def to_dict(self):
        return asdict(self)


class VoicePipeline:
    def __init__(self, manager, asr, tts=None, *, work_dir, on_state=None, recorder=None, telemetry=None):
        self.manager, self.asr, self.tts = manager, asr, tts or NullTTS()
        self.null_tts = NullTTS()
        self.work_dir = Path(work_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.on_state = on_state
        self.recorder = recorder or MicrophoneRecorder()
        self._recording = None
        self.telemetry = telemetry or Telemetry(manager.store, self.work_dir / 'logs' / 'technical_logs.jsonl')
        self._trace = {}

    def _state(self, result, state):
        if result.states and result.states[-1] == state.value:
            return
        result.states.append(state.value)
        if self.on_state:
            self.on_state(result.request_id, state.value)

    def _new(self, source):
        self._trace = {}
        result = PipelineResult(uuid4().hex, source)
        self._state(result, DeviceState.IDLE)
        return result

    def _finish(self, result, started):
        result.latency_ms['total'] = round((perf_counter() - started) * 1000, 3)
        timings = {key + '_ms': value for key, value in result.latency_ms.items()}
        timings.update(self._trace.get('timings', {}))
        timings['total_ms'] = result.latency_ms['total']
        if result.source == 'text':
            timings['asr_ms'] = 0.0
        result.telemetry = make_record(
            request_id=result.request_id, created_at=result.created_at,
            source=result.source, text=result.text, response=result.response, timings=timings,
            error=result.error, trace=self._trace, input_audio=result.input_audio,
            session_state=self.manager.session.state.value,
        )
        result.telemetry_errors = self.telemetry.record(result.telemetry)
        self._state(result, DeviceState.IDLE)
        try:
            with (self.work_dir / 'requests.jsonl').open('a', encoding='utf-8') as log:
                log.write(json.dumps(result.to_dict(), ensure_ascii=False) + '\n')
        except OSError as error:
            result.error = result.error or {'stage': 'logging', 'code': 'log_write', 'message': str(error)}
        return result

    def _error(self, result, stage, error):
        result.error = {'stage': stage, 'code': getattr(error, 'code', type(error).__name__), 'message': str(error)}
        self._state(result, DeviceState.ERROR)

    def start_recording(self):
        if self._recording is not None:
            raise AudioError('already_recording', 'Micro đang ghi âm.')
        result = self._new('voice')
        result.input_audio = str(self.work_dir / (result.request_id + '_input.wav'))
        started = perf_counter()
        try:
            self.recorder.start(self.work_dir / (result.request_id + '_input.wav'))
            self._recording = (result, started)
            self._state(result, DeviceState.LISTENING)
            return None
        except Exception as error:
            self._error(result, 'microphone', error)
            return self._finish(result, started)

    def stop_recording(self, *, muted=False):
        if self._recording is None:
            raise AudioError('not_recording', 'Chưa ghi âm.')
        result, started = self._recording
        self._recording = None
        try:
            clip = self.recorder.stop()
            result.latency_ms['recording'] = (perf_counter() - started) * 1000
            return self._run(result, perf_counter(), wav=clip.path, muted=muted)
        except Exception as error:
            self._error(result, 'microphone', error)
            return self._finish(result, started)

    def process_text(self, text, *, muted=False):
        if self._recording:
            raise AudioError('busy', 'Hãy dừng ghi âm trước.')
        result = self._new('text')
        result.text = text.strip()
        return self._run(result, perf_counter(), muted=muted)

    def process_wav(self, path, *, muted=False):
        if self._recording:
            raise AudioError('busy', 'Hãy dừng ghi âm trước.')
        result, started = self._new('wav'), perf_counter()
        result.input_audio = str(path)
        self._state(result, DeviceState.PROCESSING)
        try:
            clip = import_wav(path, self.work_dir / (result.request_id + '_input.wav'))
            result.latency_ms['audio_import'] = (perf_counter() - started) * 1000
        except Exception as error:
            self._error(result, 'audio', error)
            return self._finish(result, started)
        return self._run(result, started, wav=clip.path, muted=muted)

    def _run(self, result, started, wav=None, muted=False):
        self._state(result, DeviceState.PROCESSING)
        stage = 'asr' if wav else 'input'
        stage_started = perf_counter()
        try:
            if wav:
                asr_started = perf_counter()
                output = self.asr.transcribe(wav)
                result.text = output.text.strip()
                result.audio_info = output.audio_info
                result.latency_ms['asr_decode'] = output.asr_ms
                result.latency_ms['asr'] = (perf_counter() - asr_started) * 1000
                result.latency_ms['asr_with_load'] = result.latency_ms['asr']
            if getattr(self, 'on_input', None):
                self.on_input(result.request_id, result.source, result.text)
            if not result.text:
                result.error = {
                    'stage': stage, 'code': 'no_speech' if wav else 'empty_text',
                    'message': 'Chưa nhận được lời nói rõ ràng. Hãy nói hoặc nhập lại.',
                }
                self._state(result, DeviceState.CLARIFICATION)
                return self._finish(result, started)
            stage = 'task_manager'
            stage_started = perf_counter()
            result.response = self.manager.handle(result.text, log_technical=False, trace=self._trace).to_dict()
            result.latency_ms.update({k: v for k, v in (result.response.get('latency_ms') or {}).items() if k != 'total'})
            response_state = DeviceState(result.response['device_state'])
            self._state(result, response_state)
            stage = 'tts'
            stage_started = perf_counter()
            tts = self.null_tts if muted else self.tts
            spoken = tts.speak(result.response['text'], self.work_dir / (result.request_id + '_response.wav'))
            result.audio_path = spoken.audio_path
            result.tts_cache_hit = spoken.cache_hit
            result.latency_ms.update(tts=spoken.tts_ms, playback=spoken.playback_ms)
        except Exception as error:
            elapsed = (perf_counter() - stage_started) * 1000
            result.latency_ms[stage + '_failed'] = elapsed
            if stage == 'asr':
                result.latency_ms['asr'] = elapsed
            elif stage == 'tts':
                result.latency_ms['tts'] = getattr(error, 'tts_ms', elapsed)
                result.latency_ms['playback'] = getattr(error, 'playback_ms', 0.0)
            self._error(result, self._trace.get('error_stage', stage), error)
        return self._finish(result, started)

    def close(self):
        try:
            self.recorder.close()
            self.tts.stop()
        finally:
            if self.manager.store:
                self.manager.store.close()


def build_pipeline(root, on_state=None, tts_engine=None):
    import os
    from .tts import configure_offline, create_tts
    root = Path(root)
    configure_offline(root / 'models')
    from .asr import ZipformerASR, MODEL_NAME
    from .nlu_joint import HFJointIntentSlotClassifier
    from .storage import SQLiteStore
    from .task_manager import TaskManager

    # ASR is loaded lazily on first voice/WAV request so text-only testing starts fast.
    class LazyASR:
        model = None
        engine_name = ZipformerASR.engine_name

        def transcribe(self, path):
            if self.model is None:
                self.model = ZipformerASR(root / 'models' / MODEL_NAME)
            return self.model.transcribe(path)

    (root / 'data').mkdir(exist_ok=True)
    classifier = HFJointIntentSlotClassifier(root / 'models' / 'hf_joint_v3', num_threads=4)
    store = SQLiteStore(root / 'data' / 'minimate.db')
    chosen_tts = tts_engine or os.environ.get('MINIMATE_TTS', 'piper')
    return VoicePipeline(
        TaskManager(classifier=classifier, store=store),
        LazyASR(),
        create_tts(chosen_tts, root / 'models'),
        work_dir=root / 'data' / 'voice',
        on_state=on_state,
        telemetry=Telemetry(store, root / 'logs' / 'technical_logs.jsonl'),
    )
