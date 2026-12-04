"""Bounded, persistent WAV cache; a failed cache never prevents synthesis."""
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
import logging
import os
from pathlib import Path
import shutil
import tempfile
import unicodedata

logger = logging.getLogger(__name__)


class WaveCache:
    def __init__(self, directory, max_bytes=32 * 1024 * 1024):
        self.directory = Path(directory)
        self.max_bytes = max(0, int(max_bytes))

    def key(self, text, model_root, voice, *, engine='piper-vits-vi-vais1000-medium-v2', package='piper-tts'):
        root = Path(model_root).resolve()
        # File metadata detects replacement of model/voice assets without hashing large files.
        assets = [(p.relative_to(root).as_posix(), p.stat().st_size, p.stat().st_mtime_ns)
                  for p in sorted(root.rglob('*')) if p.is_file()]
        try:
            engine_version = version(package)
        except PackageNotFoundError:
            engine_version = 'uninstalled'
        payload = {'schema': 1, 'engine': engine,
                   'engine_version': engine_version,
                   'root': str(root), 'assets': assets, 'voice': voice,
                   'text': unicodedata.normalize('NFC', text.strip())}
        return hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True,
                                         default=str).encode('utf-8')).hexdigest()

    def restore(self, key, destination):
        cached = self.directory / (key + '.wav')
        if self.max_bytes == 0 or not cached.is_file():
            return False
        try:
            import numpy as np
            import soundfile as sf
            audio, rate = sf.read(str(cached), dtype='float32')
            if not audio.size or rate <= 0 or not np.isfinite(audio).all():
                raise ValueError('Invalid cached WAV')
            destination = Path(destination)
            destination.parent.mkdir(parents=True, exist_ok=True)
            if destination.resolve() != cached.resolve():
                shutil.copyfile(cached, destination)
            os.utime(cached, None)
            return True
        except Exception:
            logger.warning('TTS cache unreadable; regenerating WAV', exc_info=True)
            return False

    def store(self, key, source):
        temporary = None
        try:
            source = Path(source)
            if self.max_bytes == 0 or source.stat().st_size > self.max_bytes:
                return
            self.directory.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=self.directory, suffix='.tmp', delete=False) as handle:
                temporary = Path(handle.name)
            shutil.copyfile(source, temporary)
            os.replace(temporary, self.directory / (key + '.wav'))
            temporary = None
            files = sorted(self.directory.glob('*.wav'), key=lambda p: p.stat().st_mtime_ns)
            sizes = {p: p.stat().st_size for p in files}
            total = sum(sizes.values())
            for path in files:
                if total <= self.max_bytes:
                    break
                path.unlink()
                total -= sizes[path]
        except OSError:
            logger.warning('Cannot write TTS cache; generated audio remains available', exc_info=True)
        finally:
            if temporary is not None:
                try:
                    temporary.unlink(missing_ok=True)
                except OSError:
                    pass
