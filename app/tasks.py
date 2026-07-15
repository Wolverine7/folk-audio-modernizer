import os
import sys
import uuid
from pathlib import Path

from celery import Celery
from celery.signals import worker_ready
from loguru import logger

from app.config import settings
from app.pipeline.separator import separate_stems
from app.pipeline.enhancer import enhance_vocals_with_oom_guard
from app.pipeline.converter import convert_voice
from app.pipeline.mixer import mix_stems
from app.utils import clear_vram

celery_app = Celery(
    "folk_modernizer",
    broker=settings.redis_url,
    backend=settings.redis_url,
)

celery_app.conf.update(
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    task_track_started=True,
    worker_prefetch_multiplier=1,
    task_acks_late=True,
    worker_redirect_stdouts=False,
)


@worker_ready.connect
def warmup_models(sender, **kwargs):
    if settings.enable_rvc:
        logger.info("Warming up RVC model...")
        from app.pipeline.converter import _converter
        _converter._load()
        logger.info("Warmup complete.")
    else:
        logger.info("RVC disabled — skipping model warmup.")


@celery_app.task(bind=True, name="modernize_track")
def modernize_track(
    self,
    input_path: str,
    pitch_shift: int = 0,
    vocal_gain_db: float = 0.0,
    instrumental_gain_db: float = -1.5,
) -> dict:
    job_id = self.request.id or str(uuid.uuid4())
    job_dir = Path(settings.temp_dir) / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"[TASK {job_id}] Starting pipeline for: {input_path}")

    try:
        # Stage 1: Stem separation
        self.update_state(state="PROGRESS", meta={"stage": "separation", "pct": 10})
        vocals_raw, instrumental = separate_stems(input_path, job_dir)
        clear_vram()

        # Stage 2: Enhancement
        self.update_state(state="PROGRESS", meta={"stage": "enhancement", "pct": 40})
        vocals_clean = enhance_vocals_with_oom_guard(vocals_raw, job_dir)
        clear_vram()

        # Stage 3: Voice conversion (optional)
        if settings.enable_rvc:
            self.update_state(state="PROGRESS", meta={"stage": "conversion", "pct": 70})
            vocals_converted = convert_voice(vocals_clean, job_dir, pitch_shift=pitch_shift)
            clear_vram()
        else:
            logger.info(f"[TASK {job_id}] RVC disabled — skipping voice conversion")
            vocals_converted = vocals_clean

        # Final mix
        self.update_state(state="PROGRESS", meta={"stage": "mixing", "pct": 90})
        output_dir = Path(settings.output_dir) / job_id
        output_dir.mkdir(parents=True, exist_ok=True)
        final_path = mix_stems(
            vocals_converted, instrumental, output_dir,
            vocal_gain_db, instrumental_gain_db,
        )

        logger.info(f"[TASK {job_id}] Complete: {final_path}")
        return {"status": "success", "output": str(final_path), "job_id": job_id}

    except Exception as exc:
        logger.exception(f"[TASK {job_id}] Pipeline failed: {exc}")
        raise self.retry(exc=exc, countdown=5, max_retries=1)
