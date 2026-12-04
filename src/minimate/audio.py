"""16 kHz mono PCM WAV capture/import. Hardware and third-party imports are lazy."""
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
import wave

SAMPLE_RATE = 16000
MAX_SECONDS = 60

def soft_chime_samples(sample_rate=24000):
    """Short low-volume two-note tone with smooth edges (peak < 0.1)."""
    import numpy as np
    count=int(sample_rate*.42)
    t=np.arange(count,dtype=np.float32)/sample_rate
    envelope=np.minimum(t/.025,1)*np.exp(-7*t)
    tail=np.clip((.42-t)/.04,0,1)
    return (.065*(np.sin(2*np.pi*660*t)+.45*np.sin(2*np.pi*880*t))*envelope*tail).astype(np.float32)

def normalize_volume(samples, sample_rate=SAMPLE_RATE):
    """Bounded, per-recording gain; not noise reduction or OS microphone gain.

    Measure active 20-ms frames so a long pause does not cause excess boost.
    Never amplify near-silence; cap gain at 12 dB and output peak at .95.
    """
    import numpy as np
    samples = np.asarray(samples,dtype=np.float32).reshape(-1)
    if not samples.size or not np.isfinite(samples).all():
        raise AudioError('audio_empty','Đoạn ghi rỗng hoặc chứa mẫu không hợp lệ.')
    original_peak = float(np.max(np.abs(samples)))
    centered = samples-float(np.mean(samples,dtype=np.float64))
    peak = float(np.max(np.abs(centered)))
    frame_size = max(1,int(sample_rate*.02))
    energy = np.add.reduceat(centered.astype(np.float64)**2,np.arange(0,len(centered),frame_size))
    counts = np.minimum(frame_size,len(centered)-np.arange(0,len(centered),frame_size))
    levels = np.sqrt(energy/counts)
    strongest = float(np.max(levels))
    if peak<1e-4 or strongest<10**(-55/20):
        raise AudioError('audio_too_quiet','Âm thanh quá nhỏ. Hãy nói gần micro hơn rồi thử lại.')
    active = levels[levels>=max(strongest*.15,10**(-55/20))]
    rms = float(np.sqrt(np.mean(active**2)))
    target = 10**(-22/20)
    gain = min(target/max(rms,1e-12),10**(12/20),.95/max(peak,1e-12))
    normalized = (centered*gain).astype(np.float32)
    info = {'gain_db':round(float(20*np.log10(gain)),3),
            'active_rms_dbfs_before':round(float(20*np.log10(rms)),3),
            'active_rms_dbfs_after':round(float(20*np.log10(rms*gain)),3),
            'peak_before':round(original_peak,6),'peak_after':round(float(np.max(np.abs(normalized))),6),
            'clipped_input_fraction':float(np.mean(np.abs(samples)>=.999))}
    return normalized,info

class AudioError(RuntimeError):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code

@dataclass(frozen=True)
class AudioClip:
    path: Path
    sample_rate: int
    frames: int

    @property
    def duration_seconds(self):
        return self.frames / self.sample_rate


def highpass_filter(samples, sample_rate=SAMPLE_RATE, cutoff_hz=80.0):
    """Attenuate low-frequency laptop fan rumble (<80 Hz) while preserving speech."""
    import numpy as np
    arr = np.asarray(samples, dtype=np.float32).reshape(-1)
    if arr.size < 2:
        return arr
    alpha = float(np.exp(-2.0 * np.pi * float(cutoff_hz) / float(sample_rate)))
    try:
        from scipy.signal import lfilter
        return lfilter([alpha, -alpha], [1.0, -alpha], arr).astype(np.float32)
    except Exception:
        return arr


def validate_wav(path):
    import numpy as np
    path = Path(path)
    try:
        with wave.open(str(path), 'rb') as wav:
            if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth(), wav.getcomptype()) != (SAMPLE_RATE, 1, 2, 'NONE'):
                raise AudioError('audio_format', 'Cần WAV PCM 16-bit, mono, 16 kHz. Hãy nạp file qua chức năng Nạp WAV.')
            frames = wav.getnframes()
            if not SAMPLE_RATE * .15 <= frames <= SAMPLE_RATE * MAX_SECONDS:
                raise AudioError('audio_length', f'Đoạn ghi phải dài từ 0,15 đến {MAX_SECONDS} giây.')
            raw = wav.readframes(frames)
            if len(raw) != frames * 2:
                raise AudioError('audio_corrupt', 'File WAV không đầy đủ.')
    except (OSError, EOFError, wave.Error) as error:
        raise AudioError('audio_file', 'Không đọc được file WAV.') from error
    samples = np.frombuffer(raw, dtype='<i2').astype(np.float32) / 32768
    if not samples.size or float(np.max(np.abs(samples))) < 1e-4:
        raise AudioError('audio_empty', 'Đoạn ghi không có âm thanh. Hãy kiểm tra micro và nói lại.')
    return AudioClip(path, SAMPLE_RATE, frames)


def import_wav(source, destination):
    """Convert a user-selected WAV to the format required by ASR; never overwrite it."""
    import numpy as np
    import soundfile as sf
    import soxr
    source, destination = Path(source), Path(destination)
    if source.resolve() == destination.resolve():
        raise AudioError('audio_destination', 'File đầu ra phải khác file WAV gốc.')
    try:
        info = sf.info(str(source))
        if info.format not in ('WAV', 'WAVEX', 'RF64'):
            raise AudioError('audio_format', 'Hãy chọn file WAV.')
        if not .15 <= info.duration <= MAX_SECONDS:
            raise AudioError('audio_length', f'Chọn WAV từ 0,15 đến {MAX_SECONDS} giây.')
        samples, rate = sf.read(str(source), dtype='float32', always_2d=True)
        samples = samples.mean(axis=1)
        if not np.isfinite(samples).all():
            raise AudioError('audio_corrupt', 'WAV chứa mẫu âm thanh không hợp lệ.')
        if rate != SAMPLE_RATE:
            samples = soxr.resample(samples, rate, SAMPLE_RATE)
        destination.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(destination), np.clip(samples, -1, 1), SAMPLE_RATE, subtype='PCM_16')
    except AudioError:
        raise
    except Exception as error:
        raise AudioError('audio_file', 'Không nạp được WAV. Kiểm tra định dạng và quyền đọc file.') from error
    return validate_wav(destination)


class MicrophoneRecorder:
    def __init__(self, device=None):
        self.device = device
        self._stream = None
        self._lock = Lock()
        self._chunks = []
        self._frames = 0
        self._overflow = False
        self._destination = None
        self._capture_rate = SAMPLE_RATE

    @property
    def recording(self):
        return self._stream is not None

    def _resolve_capture_rate(self, sd):
        try:
            info = sd.query_devices(self.device, 'input') if self.device is not None else sd.query_devices(kind='input')
            if isinstance(info, dict):
                native = int(round(float(info.get('default_samplerate', 0))))
                if native > SAMPLE_RATE:
                    sd.check_input_settings(device=self.device, channels=1, samplerate=native, dtype='float32')
                    return native
        except Exception:
            pass
        sd.check_input_settings(device=self.device, channels=1, samplerate=SAMPLE_RATE, dtype='float32')
        return SAMPLE_RATE

    def start(self, destination):
        if self.recording:
            raise AudioError('already_recording', 'Micro đang ghi âm.')
        import sounddevice as sd
        with self._lock:
            self._chunks, self._frames, self._overflow = [], 0, False
        self._destination = Path(destination)
        try:
            capture_rate = self._resolve_capture_rate(sd)
            self._capture_rate = capture_rate
            max_frames = capture_rate * MAX_SECONDS
            def callback(indata, frames, time_info, status):
                with self._lock:
                    self._overflow = self._overflow or bool(status)
                    remaining = max_frames - self._frames
                    if remaining > 0:
                        self._chunks.append(indata[:remaining].copy())
                        self._frames += min(frames, remaining)
                if self._frames >= max_frames:
                    raise sd.CallbackStop()
            stream = sd.InputStream(device=self.device, samplerate=capture_rate, channels=1, dtype='float32', callback=callback)
            self._stream = stream
            stream.start()
        except Exception as error:
            self.close()
            raise AudioError('microphone_unavailable', 'Không mở được micro 16 kHz. Kiểm tra thiết bị và quyền microphone của Windows.') from error

    def stop(self):
        import numpy as np
        import soundfile as sf
        if not self.recording:
            raise AudioError('not_recording', 'Chưa bắt đầu ghi âm.')
        stream, self._stream = self._stream, None
        capture_rate = self._capture_rate
        try:
            stream.stop()
            with self._lock:
                if self._overflow:
                    raise AudioError('recording_overflow', 'Ghi âm bị gián đoạn. Hãy thử lại.')
                if not self._chunks:
                    raise AudioError('audio_empty', 'Chưa thu được âm thanh.')
                audio = np.concatenate(self._chunks).reshape(-1)
                self._chunks = []
            if capture_rate != SAMPLE_RATE:
                import soxr
                audio = soxr.resample(audio, capture_rate, SAMPLE_RATE)
            audio = np.clip(highpass_filter(audio, SAMPLE_RATE), -1.0, 1.0)
            self._destination.parent.mkdir(parents=True, exist_ok=True)
            sf.write(str(self._destination), audio, SAMPLE_RATE, subtype='PCM_16')
        except AudioError:
            raise
        except Exception as error:
            raise AudioError('recording_failed', 'Không hoàn tất được bản ghi âm.') from error
        finally:
            try:
                stream.close()
            except Exception:
                pass
        return validate_wav(self._destination)

    def close(self):
        stream, self._stream = self._stream, None
        if stream is not None:
            try:
                stream.abort()
            except Exception:
                pass
            finally:
                try:
                    stream.close()
                except Exception:
                    pass
        self._chunks = []
