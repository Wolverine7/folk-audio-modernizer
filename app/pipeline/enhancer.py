import os
from pathlib import Path

import numpy as np
import torch
from loguru import logger

from app.config import settings
from app.utils import load_audio, resample, save_audio


def _spectral_gate(audio: np.ndarray, sr: int) -> np.ndarray:
    """Pass 1: Spectral gating via noisereduce — removes broadband noise, tape hiss."""
    import noisereduce as nr

    logger.debug("[ENHANCER] Running spectral gating (noisereduce)")

    return nr.reduce_noise(
        y=audio,
        sr=sr,
        stationary=True,       # good for constant hiss/hum
        prop_decrease=0.8,     # how aggressively to reduce noise (0-1)
        n_fft=2048,
        freq_mask_smooth_hz=200,
        time_mask_smooth_ms=50,
    )


def _adaptive_denoise(audio: np.ndarray, sr: int) -> np.ndarray:
    """Pass 2: Adaptive non-stationary noise reduction for variable noise."""
    import noisereduce as nr

    logger.debug("[ENHANCER] Running adaptive denoise (noisereduce)")

    return nr.reduce_noise(
        y=audio,
        sr=sr,
        stationary=False,      # adapts to changing noise profile
        prop_decrease=0.6,     # lighter touch to preserve vocal detail
        n_fft=2048,
        freq_mask_smooth_hz=300,
        time_mask_smooth_ms=100,
    )


def _deepfilter_denoise(vocals_path: Path, job_dir: Path) -> np.ndarray | None:
    """Pass 3 (optional): DeepFilterNet deep learning denoiser."""
    try:
        from df.enhance import enhance, init_df, load_audio as df_load, save_audio as df_save

        logger.debug("[ENHANCER] Running DeepFilterNet")

        model, df_state, _ = init_df()
        audio, _ = df_load(str(vocals_path), sr=df_state.sr())
        enhanced = enhance(model, df_state, audio)

        # Save with df's own writer, then reload at target SR
        df_output = job_dir / "vocals_df_temp.wav"
        df_save(str(df_output), enhanced, sr=df_state.sr())

        audio_np, _ = load_audio(df_output, settings.target_sample_rate)
        df_output.unlink(missing_ok=True)

        return audio_np
    except Exception as exc:
        logger.warning(f"[ENHANCER] DeepFilterNet failed ({exc}), skipping")
        return None


def _highpass_filter(audio: np.ndarray, sr: int, cutoff_hz: int = 80) -> np.ndarray:
    """Remove sub-bass rumble below cutoff frequency."""
    from scipy.signal import butter, sosfilt

    sos = butter(4, cutoff_hz, btype='highpass', fs=sr, output='sos')
    return sosfilt(sos, audio).astype(np.float32)


def enhance_vocals(vocals_path: Path, job_dir: Path) -> Path:
    """
    Multi-pass vocal enhancement pipeline:
    1. High-pass filter (remove rumble)
    2. Spectral gating (remove constant hiss/hum)
    3. Adaptive denoise (remove variable noise)
    4. DeepFilterNet (deep learning polish, optional)
    """
    logger.info(f"[ENHANCER] Starting multi-pass enhancement: {vocals_path}")

    audio, sr = load_audio(vocals_path, settings.target_sample_rate)

    # Pass 1: Remove sub-bass rumble
    audio = _highpass_filter(audio, sr, cutoff_hz=80)
    logger.debug("[ENHANCER] Pass 1 (highpass) done")

    # Pass 2: Spectral gating for constant noise
    audio = _spectral_gate(audio, sr)
    logger.debug("[ENHANCER] Pass 2 (spectral gate) done")

    # Pass 3: Adaptive denoise for variable noise
    audio = _adaptive_denoise(audio, sr)
    logger.debug("[ENHANCER] Pass 3 (adaptive) done")

    # Save intermediate result for DeepFilterNet
    intermediate_path = job_dir / "vocals_pre_df.wav"
    save_audio(audio, intermediate_path, sr)

    # Pass 4: DeepFilterNet (optional, best-effort)
    df_result = _deepfilter_denoise(intermediate_path, job_dir)
    if df_result is not None:
        audio = df_result
        logger.debug("[ENHANCER] Pass 4 (DeepFilterNet) done")

    intermediate_path.unlink(missing_ok=True)

    output_path = job_dir / "vocals_enhanced.wav"
    save_audio(audio, output_path, settings.target_sample_rate)

    logger.info(f"[ENHANCER] Done | output={output_path}")
    return output_path


def enhance_vocals_with_oom_guard(vocals_path: Path, job_dir: Path) -> Path:
    """Wrapper that falls back gracefully on any failure."""
    try:
        return enhance_vocals(vocals_path, job_dir)
    except torch.cuda.OutOfMemoryError:
        logger.warning("[ENHANCER] OOM on GPU — retrying on CPU")
        torch.cuda.empty_cache()
        original_device = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        try:
            return enhance_vocals(vocals_path, job_dir)
        finally:
            os.environ["CUDA_VISIBLE_DEVICES"] = original_device
    except Exception as exc:
        logger.warning(f"[ENHANCER] Enhancement failed ({exc}), using raw vocals")
        return vocals_path
