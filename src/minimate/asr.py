"""Offline Vietnamese Zipformer-30M RNNT INT8 ASR with optional BPE hotwords boosting."""
from dataclasses import dataclass
from pathlib import Path
import re
from time import perf_counter
from typing import Protocol
from .audio import validate_wav, normalize_volume, highpass_filter, SAMPLE_RATE

MODEL_NAME = 'sherpa-onnx-zipformer-vi-30M-int8-2026-02-09'
DEFAULT_ASR_DIR = Path(__file__).resolve().parents[2] / 'models' / MODEL_NAME
DEFAULT_HOTWORDS_FILE = Path(__file__).resolve().parent / 'hotwords_vi.txt'


def _tokens_are_uppercase(tokens_path: Path) -> bool:
    try:
        letters = [ch for ch in tokens_path.read_text(encoding='utf-8') if ch.isalpha()]
    except OSError:
        return True
    if not letters:
        return True
    return sum(ch.isupper() for ch in letters) >= len(letters) * 0.6


def prepare_hotwords_file(source: Path, tokens_path: Path, destination: Path) -> Path:
    """Strip comments/blank lines and align phrase casing with tokens.txt for sherpa-onnx."""
    upper = _tokens_are_uppercase(tokens_path)
    cleaned: list[str] = []
    for raw_line in Path(source).read_text(encoding='utf-8-sig').splitlines():
        line = raw_line.strip()
        if not line or line.startswith('#'):
            continue
        match = re.match(r'^(.*?)(\s*:[+-]?\d+(?:\.\d+)?)$', line)
        if match:
            phrase, score = match.group(1).strip(), match.group(2).strip()
            if not phrase:
                continue
            phrase = phrase.upper() if upper else phrase.lower()
            cleaned.append(f'{phrase} {score}')
        else:
            phrase = line.upper() if upper else line.lower()
            cleaned.append(phrase)
    if not cleaned:
        raise ASRError(f'File hotwords không có từ khóa hợp lệ: {source}')
    destination.write_text('\n'.join(cleaned) + '\n', encoding='utf-8')
    return destination


class ASRError(RuntimeError):
    pass


# Phonetic variants of "minimate" produced by Vietnamese-only ASR.
_MINIMATE_UNAMBIGUOUS_RE = re.compile(
    r'\b(?:'
    r'(?:m[iì]\s*n[iì]|mini|m[iì]\s*l[iì]|mili|m[iì]\s*đ[iì])\s*(?:m[ếệê]t|m[ếệê]ch?|m[áà]t|m[áà]c|mic|m[íì]t|mate|m)'
    r'|(?:m[iì]\s*n[iì]|mini)\s*m[ée]t'
    r'|m[iì]\s+n[iì]'
    r'|mibi'
    r'|minh\s*mate'
    r'|millet'
    r'|m[iì]\s*(?:mic|m[ếệê]t|m[íì]t)'
    r')\b',
    re.IGNORECASE,
)

# Standalone "mini" is normalized unless preceded by a noun ("loa mini", "quạt mini"...).
_MINI_ONLY_RE = re.compile(r'\bmini\b', re.IGNORECASE)
_MINI_NOUN_BEFORE_RE = re.compile(
    r'(?:loa|quạt|tủ|xe|máy|bài|bản|phiên\s+bản|cỡ|kích\s+thước|đèn|bàn|phòng|sân|cây|túi|hộp|bánh|kẹo)\s*$',
    re.IGNORECASE,
)

# "mi li mét / milimét" is normalized everywhere EXCEPT real length-measurement contexts.
_MILLIMETER_RE = re.compile(
    r'\b(?:m[iì]\s*l[iì]\s*m[ée]t|mili\s*m[ée]t|milim[ée]t|millimet)\b',
    re.IGNORECASE,
)
_UNIT_BEFORE_RE = re.compile(
    r'(?:\d+|một|hai|ba|bốn|tư|năm|lăm|sáu|bảy|bẩy|tám|chín|mười|mươi|trăm|ngàn|nghìn|mấy|bao\s+nhiêu|đơn\s+vị|dài|rộng|cao|dày|sâu|cỡ|khoảng|tầm|đổi|sang|thành|bằng)\s*$',
    re.IGNORECASE,
)
_UNIT_AFTER_RE = re.compile(
    r'^\s*(?:là\s+gì|là\s+đơn\s+vị|bằng|sang|ra|vuông|khối)\b',
    re.IGNORECASE,
)


def normalize_asr_text(text: str) -> str:
    """Normalize Vietnamese ASR phonetic misrecognitions of 'minimate' anywhere in the utterance."""
    cleaned = ' '.join(text.strip().lower().split())
    if not cleaned:
        return cleaned
    cleaned = _MINIMATE_UNAMBIGUOUS_RE.sub('minimate', cleaned)

    def _replace_mini(match: re.Match[str]) -> str:
        before = cleaned[:match.start()]
        if _MINI_NOUN_BEFORE_RE.search(before):
            return match.group(0)
        return 'minimate'

    cleaned = _MINI_ONLY_RE.sub(_replace_mini, cleaned)

    def _replace_millimeter(match: re.Match[str]) -> str:
        before = cleaned[:match.start()]
        after = cleaned[match.end():]
        if _UNIT_BEFORE_RE.search(before) or _UNIT_AFTER_RE.search(after):
            return match.group(0)
        return 'minimate'

    cleaned = _MILLIMETER_RE.sub(_replace_millimeter, cleaned)
    return ' '.join(cleaned.split())


@dataclass(frozen=True)
class ASRResult:
    text: str
    asr_ms: float
    audio_seconds: float
    audio_info: dict | None = None


class ZipformerASR:
    """Offline Vietnamese RNNT with optional BPE hotwords boosting. No remote lookup."""
    engine_name = 'Zipformer-30M-RNNT-6000h INT8 + Hotwords · sherpa-onnx'

    def __init__(self, model_dir=DEFAULT_ASR_DIR, threads=2, *, hotwords_file=None, hotwords_score=1.5, max_active_paths=4, use_hotwords=True):
        path = Path(model_dir)
        files = dict(encoder='encoder.int8.onnx', decoder='decoder.onnx', joiner='joiner.int8.onnx', tokens='tokens.txt')
        for name in files.values():
            if not (path / name).is_file():
                raise ASRError(f'Thiếu model Zipformer: {path / name}.')
        bpe_vocab = path / 'bpe.vocab'
        hw_source = None
        if hotwords_file is not None:
            hw_source = Path(hotwords_file)
            if not hw_source.is_file():
                raise ASRError(f'Không tìm thấy file hotwords: {hw_source}')
            if use_hotwords and not bpe_vocab.is_file():
                raise ASRError(f'Thiếu bpe.vocab để dùng hotwords: {bpe_vocab}')
        elif use_hotwords and bpe_vocab.is_file():
            local_hw = path / 'hotwords.txt'
            if local_hw.is_file():
                hw_source = local_hw
            elif DEFAULT_HOTWORDS_FILE.is_file():
                hw_source = DEFAULT_HOTWORDS_FILE
        self.hotwords_enabled = bool(use_hotwords and bpe_vocab.is_file() and hw_source is not None)
        self.decoding_method = 'modified_beam_search' if self.hotwords_enabled else 'greedy_search'
        kwargs = {key: str(path / name) for key, name in files.items()}
        kwargs.update(
            num_threads=threads, sample_rate=SAMPLE_RATE, feature_dim=80,
            decoding_method=self.decoding_method, provider='cpu', debug=False,
        )
        if self.hotwords_enabled:
            prepared_hw = prepare_hotwords_file(hw_source, path / 'tokens.txt', path / 'hotwords.runtime.txt')
            kwargs.update(
                max_active_paths=max_active_paths, modeling_unit='bpe',
                bpe_vocab=str(bpe_vocab), hotwords_file=str(prepared_hw),
                hotwords_score=float(hotwords_score),
            )
        try:
            import sherpa_onnx
            self.model = sherpa_onnx.OfflineRecognizer.from_transducer(**kwargs)
        except Exception as error:
            raise ASRError(f'Không nạp được Zipformer offline: {error}') from error

    def transcribe(self, wav_path):
        clip = validate_wav(wav_path)
        started = perf_counter()
        try:
            import soundfile as sf
            samples, rate = sf.read(str(clip.path), dtype='float32')
            samples = highpass_filter(samples, rate)
            samples, info = normalize_volume(samples, rate)
            stream = self.model.create_stream()
            stream.accept_waveform(SAMPLE_RATE, samples)
            self.model.decode_stream(stream)
            raw = stream.result.text.strip()
            text = normalize_asr_text(raw)
            info['raw_asr_text'] = raw
            info['decoding_method'] = self.decoding_method
            info['hotwords_enabled'] = self.hotwords_enabled
        except Exception as error:
            from .audio import AudioError
            if isinstance(error, AudioError):
                raise
            raise ASRError('Zipformer không nhận dạng được bản ghi. Hãy nói lại hoặc nạp WAV khác.') from error
        return ASRResult(text, (perf_counter() - started) * 1000, clip.duration_seconds, info)


class ASRProvider(Protocol):
    def transcribe(self, wav_path: str | Path) -> ASRResult: ...
