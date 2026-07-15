from pathlib import Path

import numpy as np
from loguru import logger

from app.config import settings
from app.utils import load_audio, save_audio, normalize_peak


def _db_to_linear(db: float) -> float:
    return 10 ** (db / 20)


def mix_stems(
    converted_vocals: Path,
    instrumental: Path,
    job_dir: Path,
    vocal_gain_db: float = 0.0,
    instrumental_gain_db: float = -1.5,
) -> Path:
    """Recombine converted vocals with original instrumental."""
    logger.info("[MIXER] Mixing stems...")

    vocals, _ = load_audio(converted_vocals, settings.target_sample_rate)
    instru, _ = load_audio(instrumental, settings.target_sample_rate)

    # Align lengths (pad shorter with silence)
    max_len = max(len(vocals), len(instru))
    vocals = np.pad(vocals, (0, max_len - len(vocals)))
    instru = np.pad(instru, (0, max_len - len(instru)))

    mix = (vocals * _db_to_linear(vocal_gain_db)) + (instru * _db_to_linear(instrumental_gain_db))
    mix = normalize_peak(mix, target_db=-1.0)

    output_path = job_dir / "final_modernized.wav"
    save_audio(mix, output_path, settings.target_sample_rate)

    logger.info(f"[MIXER] Final mix saved: {output_path}")
    return output_path
