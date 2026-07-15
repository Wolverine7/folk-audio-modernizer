import gc

import numpy as np
import soundfile as sf
import librosa
from pathlib import Path
from loguru import logger


def load_audio(path: str | Path, target_sr: int = 44100) -> tuple[np.ndarray, int]:
    """Load audio, convert to mono float32, resample to target_sr."""
    audio, sr = librosa.load(str(path), sr=target_sr, mono=True, dtype=np.float32)
    logger.debug(f"Loaded {path} | sr={sr} | duration={len(audio)/sr:.2f}s")
    return audio, sr


def save_audio(audio: np.ndarray, path: str | Path, sr: int = 44100) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), audio, sr, subtype="PCM_24")
    logger.debug(f"Saved {path}")


def resample(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if orig_sr == target_sr:
        return audio
    return librosa.resample(audio, orig_sr=orig_sr, target_sr=target_sr)


def normalize_peak(audio: np.ndarray, target_db: float = -1.0) -> np.ndarray:
    """Peak-normalize to target dBFS."""
    peak = np.max(np.abs(audio))
    if peak == 0:
        return audio
    target_linear = 10 ** (target_db / 20)
    return audio * (target_linear / peak)


def clear_vram() -> None:
    """Free GPU memory between pipeline stages."""
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except ImportError:
        pass
