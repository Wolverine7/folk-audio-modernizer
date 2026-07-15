import shutil
import uuid
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, UploadFile, HTTPException
from fastapi.responses import FileResponse
from celery.result import AsyncResult
from loguru import logger

from app.config import settings
from app.tasks import celery_app, modernize_track
from app.pipeline.analyzer import analyze_audio

app = FastAPI(title="Folk Audio Modernizer", version="1.0.0")

settings.temp_dir.mkdir(parents=True, exist_ok=True)
settings.output_dir.mkdir(parents=True, exist_ok=True)

_ALLOWED_EXTENSIONS = (".wav", ".mp3", ".flac", ".aiff", ".ogg")


@app.post("/modernize", status_code=202)
async def submit_track(
    file: UploadFile = File(...),
    pitch_shift: int = Form(0, description="Pitch shift in semitones (-12 to +12). Positive = higher, negative = lower."),
    vocal_gain_db: float = Form(0.0, description="Vocal gain in dB"),
    instrumental_gain_db: float = Form(-1.5, description="Instrumental gain in dB"),
):
    """Upload an audio file and start the modernization pipeline."""
    if not file.filename or not file.filename.lower().endswith(_ALLOWED_EXTENSIONS):
        raise HTTPException(400, "Unsupported audio format")

    upload_id = str(uuid.uuid4())
    upload_path = settings.temp_dir / f"{upload_id}_{file.filename}"

    with open(upload_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    task = modernize_track.delay(
        str(upload_path),
        pitch_shift=pitch_shift,
        vocal_gain_db=vocal_gain_db,
        instrumental_gain_db=instrumental_gain_db,
    )
    logger.info(f"Enqueued task {task.id} for {file.filename} (pitch_shift={pitch_shift})")

    return {"task_id": task.id, "status": "queued"}


@app.get("/status/{task_id}")
async def get_status(task_id: str):
    """Poll task progress."""
    result = AsyncResult(task_id, app=celery_app)
    response = {"task_id": task_id, "status": result.status}

    if result.status == "PROGRESS":
        response["meta"] = result.info
    elif result.status == "SUCCESS":
        response["result"] = result.get()
    elif result.status == "FAILURE":
        response["error"] = str(result.info)

    return response


@app.get("/download/{job_id}")
async def download_result(job_id: str):
    """Download the final processed file."""
    output_path = settings.output_dir / job_id / "final_modernized.wav"
    if not output_path.exists():
        raise HTTPException(404, "Output not found — task may still be processing")
    return FileResponse(str(output_path), media_type="audio/wav", filename="modernized.wav")


@app.get("/analyze/{job_id}")
async def analyze(job_id: str):
    """Analyze a processed audio file and return quality metrics."""
    output_path = settings.output_dir / job_id / "final_modernized.wav"

    if not output_path.exists():
        raise HTTPException(404, "Audio file not found — task may still be processing")

    result = analyze_audio(output_path)
    return {"job_id": job_id, **result}
