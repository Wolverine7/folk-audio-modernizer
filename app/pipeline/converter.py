from pathlib import Path

import numpy as np
import torch
from loguru import logger

from app.config import settings
from app.utils import load_audio, save_audio, resample


class RVCConverter:
    """Lazy-loaded RVC inference engine. Keeps model in VRAM across calls."""

    def __init__(self):
        self._rvc = None

    def _load(self):
        if self._rvc is not None:
            return

        from rvc_python.infer import RVCInference

        logger.info("[RVC] Loading voice model...")
        device = f"cuda:{settings.gpu_id}" if torch.cuda.is_available() else "cpu"

        self._rvc = RVCInference(device=device)
        self._rvc.load_model(
            model_path_or_name=settings.rvc_model_path,
            version=settings.rvc_version,
            index_path=settings.rvc_index_path,
        )
        self._rvc.set_params(
            f0method=settings.rvc_pitch_method,
            f0up_key=settings.rvc_pitch_shift,
            index_rate=settings.rvc_index_influence,
            filter_radius=settings.rvc_filter_radius,
            rms_mix_rate=0.85,
            protect=0.33,
            resample_sr=settings.target_sample_rate,
        )
        logger.info(f"[RVC] Model loaded on {device}")

    def convert(self, vocals_path: Path, job_dir: Path, pitch_shift: int = 0) -> Path:
        self._load()
        logger.info(f"[RVC] Starting voice conversion: {vocals_path} (pitch_shift={pitch_shift})")

        output_path = job_dir / "vocals_converted.wav"
        model_info = self._rvc.models[self._rvc.current_model]
        file_index = model_info.get("index", "")

        try:
            wav_opt = self._rvc.vc.vc_single(
                sid=0,
                input_audio_path=str(vocals_path),
                f0_up_key=pitch_shift,
                f0_method=self._rvc.f0method,
                file_index=file_index,
                index_rate=self._rvc.index_rate,
                filter_radius=self._rvc.filter_radius,
                resample_sr=self._rvc.resample_sr,
                rms_mix_rate=self._rvc.rms_mix_rate,
                protect=self._rvc.protect,
                f0_file="",
                file_index2="",
            )
        except torch.cuda.OutOfMemoryError:
            logger.warning("[RVC] OOM during inference — clearing cache")
            torch.cuda.empty_cache()
            self._rvc = None
            raise

        # vc_single returns tuple (error_msg, None) on failure, or numpy array on success
        if isinstance(wav_opt, tuple):
            raise RuntimeError(f"[RVC] Voice conversion failed: {wav_opt[0]}")

        from scipy.io import wavfile
        wavfile.write(str(output_path), self._rvc.vc.tgt_sr, wav_opt)

        # Resample to target SR
        audio, _ = load_audio(output_path, settings.target_sample_rate)
        save_audio(audio, output_path, settings.target_sample_rate)

        logger.info(f"[RVC] Done | output={output_path}")
        return output_path


# Module-level singleton — stays loaded in the Celery worker process
_converter = RVCConverter()


def convert_voice(vocals_path: Path, job_dir: Path, pitch_shift: int = 0) -> Path:
    return _converter.convert(vocals_path, job_dir, pitch_shift=pitch_shift)
