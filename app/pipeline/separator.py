from pathlib import Path

from audio_separator.separator import Separator
from loguru import logger

from app.config import settings


def separate_stems(input_path: str, job_dir: Path) -> tuple[Path, Path]:
    """
    Separate input audio into vocals and instrumental stems.
    Returns (vocals_path, instrumental_path).
    """
    logger.info(f"[SEPARATOR] Starting stem separation: {input_path}")

    separator = Separator(
        audio_file_path=input_path,
        model_name=settings.separator_model,
        model_file_dir=str(settings.models_dir / "separator"),
        output_dir=str(job_dir),
        output_format="WAV",
        normalization_enabled=True,
        output_single_stem=None,
    )

    output_files = separator.separate()

    vocals_path = next(job_dir / p if not Path(p).is_absolute() else Path(p)
                       for p in output_files if "Vocals" in Path(p).name)
    instrumental_path = next(job_dir / p if not Path(p).is_absolute() else Path(p)
                             for p in output_files if "Instrumental" in Path(p).name)

    logger.info(f"[SEPARATOR] Done | vocals={vocals_path} | instrumental={instrumental_path}")
    return vocals_path, instrumental_path
