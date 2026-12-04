"""Offline CPU Vietnamese Piper VITS ONNX TTS with bounded WAV cache and NullTTS fallback."""
from dataclasses import dataclass
import os
from pathlib import Path
import re
from time import perf_counter
from typing import Protocol
from .tts_cache import WaveCache

DEFAULT_MODELS = Path(__file__).resolve().parents[2] / 'models'
PIPER_MODEL_NAME = 'vits-piper-vi_VN-vais1000-medium'


def prepare_piper_text(text: str) -> str:
    """Normalize times, dates, and common English terms so Piper Vietnamese reads naturally."""
    spoken = text.strip()
    if not spoken:
        return spoken
    spoken = re.sub(r'\bMINIMATE\b', 'mi ni mết', spoken, flags=re.I)
    spoken = re.sub(r'\bPomodoro\b', 'pô mô đô rô', spoken, flags=re.I)

    def _clock(m):
        hour, minute = int(m.group(1)), int(m.group(2))
        return f'{hour} giờ' if minute == 0 else f'{hour} giờ {minute} phút'

    spoken = re.sub(r'\b(\d{1,2}):(\d{2})\b', _clock, spoken)

    def _date(m):
        day, month, year = int(m.group(1)), int(m.group(2)), m.group(3)
        return f'{day} tháng {month} năm {year}' if year else f'{day} tháng {month}'

    spoken = re.sub(r'\b(\d{1,2})/(\d{1,2})(?:/(\d{4}))?\b', _date, spoken)
    return ' '.join(spoken.split())


def configure_offline(models_dir=DEFAULT_MODELS):
    """Force offline-only Hugging Face runtime before importing transformers."""
    models_dir = Path(models_dir).resolve()
    os.environ['HF_HOME'] = str(models_dir / 'hf_cache')
    os.environ['HF_HUB_CACHE'] = str(models_dir / 'hf_cache' / 'hub')
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    os.environ['USE_TF'] = '0'
    os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'


class TTSError(RuntimeError):
    pass


@dataclass(frozen=True)
class TTSResult:
    audio_path: str | None = None
    tts_ms: float = 0.0
    playback_ms: float = 0.0
    cache_hit: bool = False


class TTSProvider(Protocol):
    def speak(self, text: str, destination: Path) -> TTSResult: ...
    def stop(self) -> None: ...
    def chime(self) -> None: ...


class NullTTS:
    """No synthesis, no model load, no sound device access."""
    engine_name = 'NullTTS (tắt loa)'

    def speak(self, text, destination):
        return TTSResult()

    def stop(self):
        pass

    def chime(self):
        pass


class PiperTTS:
    """Lightweight offline Vietnamese Piper VITS ONNX TTS (~63 MB via piper-tts + onnxruntime)."""
    engine_name = 'Piper vi_VN-vais1000-medium ONNX · piper-tts'
    cache_engine_id = 'piper-vits-vi-vais1000-medium-v2'
    head_pad_sec = 0.05
    tail_pad_sec = 0.35

    def __init__(self, models_dir=DEFAULT_MODELS, threads=2, speed=1.0,
                 cache_dir=None, cache_enabled=True, cache_max_mb=32):
        self.models_dir = Path(models_dir)
        self.threads = int(threads)
        self.speed = max(0.25, float(speed))
        self._model = None
        self.cache = WaveCache(
            cache_dir if cache_dir is not None else self.models_dir.parent / 'data' / 'tts_cache',
            max_bytes=cache_max_mb * 1024 * 1024,
        ) if cache_enabled else None

    def _model_root(self):
        return self.models_dir / PIPER_MODEL_NAME

    def _load(self):
        if self._model is None:
            root = self._model_root()
            model_file = root / 'vi_VN-vais1000-medium.onnx'
            config_file = root / 'vi_VN-vais1000-medium.onnx.json'
            if not (model_file.is_file() and config_file.is_file()):
                raise TTSError(f'Thiếu model Piper tại {root}.')
            try:
                from piper import PiperVoice
                self._model = PiperVoice.load(str(model_file), config_path=str(config_file))
            except Exception as error:
                raise TTSError(f'Không nạp được Piper TTS offline: {error}') from error
        return self._model

    def synthesize(self, text, destination):
        """Generate WAV without opening the speaker; uses bounded WAV cache when enabled."""
        started = perf_counter()
        try:
            key = None
            if self.cache is not None:
                try:
                    key = self.cache.key(
                        text,
                        self._model_root(),
                        f'vais1000-speed-{self.speed:.2f}',
                        engine=self.cache_engine_id,
                        package='piper-tts',
                    )
                except OSError:
                    pass
                if key is not None and self.cache.restore(key, destination):
                    return TTSResult(str(destination), (perf_counter() - started) * 1000, cache_hit=True)
            import numpy as np
            import soundfile as sf
            from piper import SynthesisConfig
            model = self._load()
            spoken_text = prepare_piper_text(text)
            chunks = list(model.synthesize(spoken_text, SynthesisConfig(length_scale=1.0 / self.speed)))
            if not chunks:
                raise ValueError('Piper TTS trả âm thanh rỗng')
            audio = np.concatenate([np.asarray(c.audio_float_array, dtype=np.float32).reshape(-1) for c in chunks])
            rate = int(chunks[0].sample_rate)
            if not audio.size or rate <= 0 or not np.isfinite(audio).all():
                raise ValueError('Piper TTS trả âm thanh rỗng hoặc không hợp lệ')
            # Smooth fade-out and pad head/tail silence so Windows audio buffers never clip the final syllable.
            fade = min(int(rate * 0.015), audio.size)
            if fade > 1:
                audio = audio.copy()
                audio[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
            head = np.zeros(int(rate * self.head_pad_sec), dtype=np.float32)
            tail = np.zeros(int(rate * self.tail_pad_sec), dtype=np.float32)
            audio = np.concatenate([head, audio, tail])
            destination = Path(destination)
            destination.parent.mkdir(parents=True, exist_ok=True)
            sf.write(str(destination), np.clip(audio, -1, 1), rate, subtype='PCM_16')
            if key is not None:
                self.cache.store(key, destination)
            return TTSResult(str(destination), (perf_counter() - started) * 1000)
        except TTSError:
            raise
        except Exception as error:
            raise TTSError(f'Không tổng hợp được giọng nói Piper: {error}') from error

    def speak(self, text, destination):
        result = self.synthesize(text, destination)
        started = perf_counter()
        try:
            import sounddevice as sd
            import soundfile as sf
            audio, rate = sf.read(result.audio_path, dtype='float32')
            sd.play(audio, rate)
            sd.wait()
        except Exception as error:
            failure = TTSError('Đã tạo âm thanh nhưng không phát được loa. Kiểm tra thiết bị đầu ra.')
            failure.tts_ms = result.tts_ms
            failure.playback_ms = (perf_counter() - started) * 1000
            raise failure from error
        return TTSResult(result.audio_path, result.tts_ms, (perf_counter() - started) * 1000, result.cache_hit)

    def stop(self):
        import sounddevice as sd
        sd.stop()

    def chime(self):
        try:
            import sounddevice as sd
            from .audio import soft_chime_samples
            sd.play(soft_chime_samples(), 24000)
            sd.wait()
        except Exception as error:
            raise TTSError('Không phát được chuông kết thúc phiên. Kiểm tra loa.') from error


def create_tts(engine='piper', models_dir=DEFAULT_MODELS, **kwargs):
    choice = (engine or 'piper').strip().lower()
    if choice == 'piper':
        return PiperTTS(models_dir, **kwargs)
    if choice == 'null':
        return NullTTS()
    raise TTSError(f'TTS engine không hỗ trợ: {engine}. Chọn piper hoặc null.')
