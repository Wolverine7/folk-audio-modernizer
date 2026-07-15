# Folk Audio Modernization Pipeline — Technical Blueprint

## Overview

A Python-based backend service that modernizes old, low-quality traditional folk audio recordings through a three-stage AI pipeline: stem separation, audio enhancement/denoising, and voice conversion (RVC). Built on an async task worker architecture (FastAPI + Celery + Redis) to handle GPU-intensive workloads without blocking the web server.

---

## Architecture Overview

```
Client Request
     │
     ▼
┌─────────────┐
│   FastAPI   │  ← HTTP API (non-blocking)
│  Web Server │
└──────┬──────┘
       │ enqueue task
       ▼
┌─────────────┐
│    Redis    │  ← Message broker / result backend
└──────┬──────┘
       │ consume task
       ▼
┌─────────────────────────────────────────────────┐
│               Celery Worker (GPU)               │
│                                                 │
│  Stage 1: Stem Separation (audio-separator)     │
│    └─ MDX-Net / RoFormer model                  │
│    └─ Output: vocals.wav + instrumental.wav     │
│                                                 │
│  Stage 2: Audio Enhancement (DeepFilterNet)     │
│    └─ Remove noise, tape hiss, mic artifacts    │
│    └─ Output: vocals_clean.wav                  │
│                                                 │
│  Stage 3: Voice Conversion (rvc-python)         │
│    └─ Load .pth model + .index file             │
│    └─ RMVPE pitch extraction                    │
│    └─ Output: vocals_converted.wav              │
│                                                 │
│  Final Mix: Recombine stems                     │
│    └─ Output: final_modernized.wav              │
└─────────────────────────────────────────────────┘
       │
       ▼
┌─────────────┐
│  File Store │  ← Local filesystem / S3 / GCS
└─────────────┘
```

### Sample Rate Strategy

All intermediate files are normalized to **44100 Hz** at pipeline entry and maintained throughout:

- `audio-separator`: outputs at source sample rate — resample to 44.1kHz post-split
- `DeepFilterNet`: operates at 48kHz internally — resample in → process → resample out
- `rvc-python`: expects 16kHz input for inference, handles this internally; output resampled to 44.1kHz
- Final mix: all stems at 44.1kHz before `soundfile` write

This prevents phase drift and alignment issues when recombining stems.

---

## Project Structure

```
folk-audio-modernizer/
├── BLUEPRINT.md
├── requirements.txt
├── .env.example
├── app/
│   ├── __init__.py
│   ├── main.py              # FastAPI entrypoint
│   ├── tasks.py             # Celery task definitions
│   ├── pipeline/
│   │   ├── __init__.py
│   │   ├── separator.py     # Stage 1: Stem separation
│   │   ├── enhancer.py      # Stage 2: Audio denoising
│   │   ├── converter.py     # Stage 3: RVC voice conversion
│   │   └── mixer.py         # Final stem recombination
│   ├── config.py            # Settings / env vars
│   └── utils.py             # Audio I/O helpers
├── models/
│   ├── rvc/
│   │   ├── target_voice.pth
│   │   └── target_voice.index
│   └── separator/           # MDX-Net / RoFormer weights (auto-downloaded)
├── temp/                    # Ephemeral working files
└── output/                  # Final processed files
```

---

## Dependencies

```txt
# requirements.txt
fastapi>=0.111.0
uvicorn[standard]>=0.29.0
celery[redis]>=5.3.6
redis>=5.0.4

# Audio processing
audio-separator[gpu]>=0.17.0
rvc-python>=0.1.5
deepfilternet>=0.5.6
soundfile>=0.12.1
librosa>=0.10.2
numpy>=1.26.0
torch>=2.2.0
torchaudio>=2.2.0

# Utilities
python-multipart>=0.0.9
pydantic-settings>=2.2.1
loguru>=0.7.2
```

---

## Configuration

```python
# app/config.py
from pydantic_settings import BaseSettings
from pathlib import Path

class Settings(BaseSettings):
    # Redis
    redis_url: str = "redis://localhost:6379/0"

    # Paths
    temp_dir: Path = Path("temp")
    output_dir: Path = Path("output")
    models_dir: Path = Path("models")

    # RVC model
    rvc_model_path: str = "models/rvc/target_voice.pth"
    rvc_index_path: str = "models/rvc/target_voice.index"

    # Pipeline params
    target_sample_rate: int = 44100
    rvc_pitch_shift: int = 0           # semitones: positive = up, negative = down
    rvc_index_influence: float = 0.75  # 0.0–1.0, how much .index influences timbre
    rvc_pitch_method: str = "rmvpe"    # "rmvpe" | "pm" | "crepe"
    rvc_filter_radius: int = 3         # median filter on F0 curve

    # Separator model
    separator_model: str = "model_bs_roformer_ep_317_sdr_12.9755.ckpt"

    # VRAM
    gpu_id: int = 0
    oom_retry_on_cpu: bool = True

    class Config:
        env_file = ".env"

settings = Settings()
```

---

## Audio Utilities

```python
# app/utils.py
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
```

---

## Stage 1 — Stem Separation

```python
# app/pipeline/separator.py
from pathlib import Path
from audio_separator.separator import Separator
from loguru import logger
from app.config import settings
from app.utils import resample, save_audio
import soundfile as sf


def separate_stems(input_path: str, job_dir: Path) -> tuple[Path, Path]:
    """
    Separate input audio into vocals and instrumental stems.
    Returns (vocals_path, instrumental_path).
    """
    logger.info(f"[SEPARATOR] Starting stem separation: {input_path}")

    separator = Separator(
        model_file_dir=str(settings.models_dir / "separator"),
        output_dir=str(job_dir),
        output_format="WAV",
        normalization_threshold=0.9,
        output_single_stem=None,        # output both stems
        vr_params={"batch_size": 2},
        mdx_params={"batch_size": 1},
        # Force 44.1kHz output
        sample_rate=settings.target_sample_rate,
    )

    separator.load_model(model_filename=settings.separator_model)
    output_files = separator.separate(input_path)

    # audio-separator names files: {stem}_(Vocals)_{model}.wav etc.
    vocals_path = next(p for p in output_files if "Vocals" in Path(p).name)
    instrumental_path = next(p for p in output_files if "Instrumental" in Path(p).name)

    logger.info(f"[SEPARATOR] Done | vocals={vocals_path} | instrumental={instrumental_path}")
    return Path(vocals_path), Path(instrumental_path)
```

---

## Stage 2 — Audio Enhancement / Denoising

```python
# app/pipeline/enhancer.py
from pathlib import Path
import numpy as np
import torch
import soundfile as sf
from df.enhance import enhance, init_df, load_audio as df_load, save_audio as df_save
from loguru import logger
from app.config import settings
from app.utils import resample, save_audio, load_audio


# DeepFilterNet operates at 48kHz
_DF_SR = 48000


def enhance_vocals(vocals_path: Path, job_dir: Path) -> Path:
    """
    Denoise and enhance vocal stem using DeepFilterNet.
    Handles internal 48kHz ↔ 44.1kHz resampling.
    """
    logger.info(f"[ENHANCER] Denoising: {vocals_path}")

    model, df_state, _ = init_df()

    # Load at 48kHz for DeepFilterNet
    audio, sr = df_load(str(vocals_path), sr=df_state.sr())

    enhanced = enhance(model, df_state, audio)

    # Resample back to target SR
    if df_state.sr() != settings.target_sample_rate:
        enhanced_np = enhanced.squeeze().numpy()
        enhanced_np = resample(enhanced_np, df_state.sr(), settings.target_sample_rate)
    else:
        enhanced_np = enhanced.squeeze().numpy()

    output_path = job_dir / "vocals_enhanced.wav"
    save_audio(enhanced_np, output_path, settings.target_sample_rate)

    logger.info(f"[ENHANCER] Done | output={output_path}")
    return output_path


def enhance_vocals_with_oom_guard(vocals_path: Path, job_dir: Path) -> Path:
    """Wrapper that falls back to CPU on VRAM OOM."""
    try:
        return enhance_vocals(vocals_path, job_dir)
    except torch.cuda.OutOfMemoryError:
        logger.warning("[ENHANCER] OOM on GPU — retrying on CPU")
        torch.cuda.empty_cache()
        # DeepFilterNet init picks up CPU automatically when CUDA unavailable
        import os
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        result = enhance_vocals(vocals_path, job_dir)
        os.environ["CUDA_VISIBLE_DEVICES"] = str(settings.gpu_id)
        return result
```

---

## Stage 3 — RVC Voice Conversion

```python
# app/pipeline/converter.py
from pathlib import Path
import torch
import numpy as np
from loguru import logger
from rvc import Config, load_hubert, get_vc, rvc_infer
from app.config import settings
from app.utils import load_audio, save_audio, resample


# RVC processes audio at 16kHz internally
_RVC_SR = 16000


class RVCConverter:
    """Lazy-loaded RVC inference engine. Keeps model in VRAM across calls."""

    def __init__(self):
        self._vc = None
        self._cpt = None
        self._net_g = None
        self._hubert = None

    def _load(self):
        if self._vc is not None:
            return

        logger.info("[RVC] Loading HuBERT and voice model...")
        device = f"cuda:{settings.gpu_id}" if torch.cuda.is_available() else "cpu"

        config = Config()
        self._hubert = load_hubert(device)

        self._cpt, self._net_g, self._vc = get_vc(
            device=device,
            is_half=torch.cuda.is_available(),  # fp16 on GPU, fp32 on CPU
            model_path=settings.rvc_model_path,
            config=config,
        )
        logger.info(f"[RVC] Model loaded on {device}")

    def convert(self, vocals_path: Path, job_dir: Path) -> Path:
        self._load()

        logger.info(f"[RVC] Starting voice conversion: {vocals_path}")

        # Load and ensure correct sample rate for RVC input
        audio, sr = load_audio(vocals_path, target_sr=_RVC_SR)

        try:
            converted_audio, converted_sr = rvc_infer(
                index_file=settings.rvc_index_path,
                index_rate=settings.rvc_index_influence,    # timbre blend (0–1)
                input_audio_path=str(vocals_path),
                f0up_key=settings.rvc_pitch_shift,          # pitch shift semitones
                f0method=settings.rvc_pitch_method,         # "rmvpe" recommended
                filter_radius=settings.rvc_filter_radius,
                rms_mix_rate=0.85,                          # envelope blending
                protect=0.33,                               # consonant protection
                resample_sr=settings.target_sample_rate,
                vc=self._vc,
                net_g=self._net_g,
                hubert_model=self._hubert,
                cpt=self._cpt,
            )
        except torch.cuda.OutOfMemoryError:
            logger.warning("[RVC] OOM during inference — clearing cache and retrying")
            torch.cuda.empty_cache()
            self._vc = None  # force reload on next call
            raise

        # Ensure output is at target SR
        if converted_sr != settings.target_sample_rate:
            converted_audio = resample(
                np.array(converted_audio), converted_sr, settings.target_sample_rate
            )

        output_path = job_dir / "vocals_converted.wav"
        save_audio(np.array(converted_audio), output_path, settings.target_sample_rate)

        logger.info(f"[RVC] Done | output={output_path}")
        return output_path


# Module-level singleton — stays loaded in the Celery worker process
_converter = RVCConverter()


def convert_voice(vocals_path: Path, job_dir: Path) -> Path:
    return _converter.convert(vocals_path, job_dir)
```

---

## Final Mixer

```python
# app/pipeline/mixer.py
from pathlib import Path
import numpy as np
from loguru import logger
from app.config import settings
from app.utils import load_audio, save_audio, normalize_peak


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

    # Apply gains
    def db_to_linear(db):
        return 10 ** (db / 20)

    mix = (vocals * db_to_linear(vocal_gain_db)) + (instru * db_to_linear(instrumental_gain_db))
    mix = normalize_peak(mix, target_db=-1.0)

    output_path = job_dir / "final_modernized.wav"
    save_audio(mix, output_path, settings.target_sample_rate)

    logger.info(f"[MIXER] Final mix saved: {output_path}")
    return output_path
```

---

## Celery Tasks

```python
# app/tasks.py
import uuid
from pathlib import Path
from celery import Celery
from loguru import logger
from app.config import settings
from app.pipeline.separator import separate_stems
from app.pipeline.enhancer import enhance_vocals_with_oom_guard
from app.pipeline.converter import convert_voice
from app.pipeline.mixer import mix_stems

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
    worker_prefetch_multiplier=1,  # one GPU task at a time
    task_acks_late=True,           # ack only after completion (safe retry on crash)
)


@celery_app.task(bind=True, name="modernize_track")
def modernize_track(
    self,
    input_path: str,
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

        # Stage 2: Enhancement
        self.update_state(state="PROGRESS", meta={"stage": "enhancement", "pct": 40})
        vocals_clean = enhance_vocals_with_oom_guard(vocals_raw, job_dir)

        # Stage 3: Voice conversion
        self.update_state(state="PROGRESS", meta={"stage": "conversion", "pct": 70})
        vocals_converted = convert_voice(vocals_clean, job_dir)

        # Final mix
        self.update_state(state="PROGRESS", meta={"stage": "mixing", "pct": 90})
        output_dir = Path(settings.output_dir) / job_id
        output_dir.mkdir(parents=True, exist_ok=True)
        final_path = mix_stems(
            vocals_converted, instrumental, output_dir,
            vocal_gain_db, instrumental_gain_db
        )

        logger.info(f"[TASK {job_id}] Complete: {final_path}")
        return {"status": "success", "output": str(final_path), "job_id": job_id}

    except Exception as exc:
        logger.exception(f"[TASK {job_id}] Pipeline failed: {exc}")
        raise self.retry(exc=exc, countdown=5, max_retries=1)
```

---

## FastAPI Web Server

```python
# app/main.py
import shutil
import uuid
from pathlib import Path

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import FileResponse
from celery.result import AsyncResult
from loguru import logger

from app.config import settings
from app.tasks import celery_app, modernize_track

app = FastAPI(title="Folk Audio Modernizer", version="1.0.0")

settings.temp_dir.mkdir(parents=True, exist_ok=True)
settings.output_dir.mkdir(parents=True, exist_ok=True)


@app.post("/modernize", status_code=202)
async def submit_track(file: UploadFile = File(...)):
    """Upload an audio file and start the modernization pipeline."""
    if not file.filename.lower().endswith((".wav", ".mp3", ".flac", ".aiff", ".ogg")):
        raise HTTPException(400, "Unsupported audio format")

    upload_id = str(uuid.uuid4())
    upload_path = settings.temp_dir / f"{upload_id}_{file.filename}"

    with open(upload_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    task = modernize_track.delay(str(upload_path))
    logger.info(f"Enqueued task {task.id} for {file.filename}")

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
```

---

## Production Considerations

### VRAM Optimization

**Load models once per worker process, not per task.**
The `RVCConverter` singleton pattern above keeps HuBERT and the voice model resident in VRAM across all tasks handled by that worker. Pair this with `worker_prefetch_multiplier=1` in Celery so each GPU worker processes one task at a time.

```python
# Launch Celery worker pinned to one GPU
CUDA_VISIBLE_DEVICES=0 celery -A app.tasks worker --loglevel=info --concurrency=1 -Q gpu_queue
```

For multi-GPU setups, launch one worker per GPU:
```bash
CUDA_VISIBLE_DEVICES=0 celery -A app.tasks worker -Q gpu_queue --concurrency=1 -n worker0@%h &
CUDA_VISIBLE_DEVICES=1 celery -A app.tasks worker -Q gpu_queue --concurrency=1 -n worker1@%h &
```

### OOM Error Handling

Three-layer strategy:

1. **Prevent**: Use `fp16` inference on GPU (already set in `RVCConverter._load()` via `is_half=True`). For the separator, reduce `batch_size` in `vr_params`/`mdx_params`.
2. **Recover**: Catch `torch.cuda.OutOfMemoryError`, call `torch.cuda.empty_cache()`, retry on CPU (`oom_retry_on_cpu` config flag).
3. **Isolate**: Run each pipeline stage sequentially and explicitly `del` large tensors + call `torch.cuda.empty_cache()` between stages.

```python
# Between stages in the task:
import gc, torch

def clear_vram():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
```

### ONNX Runtime on GPU

`audio-separator` uses ONNX Runtime for MDX-Net models. Ensure GPU execution is enabled:

```python
separator = Separator(
    use_cuda=True,         # enables CUDAExecutionProvider
    use_coreml=False,      # macOS only
    mdx_params={
        "batch_size": 1,
        "segment_size": 256,   # reduce if OOM
        "overlap": 0.25,
    },
)
```

Verify ONNX is using CUDA, not CPU:
```python
import onnxruntime as ort
print(ort.get_available_providers())
# Expected: ['CUDAExecutionProvider', 'CPUExecutionProvider']
```

If `CUDAExecutionProvider` is missing, install:
```bash
pip install onnxruntime-gpu --extra-index-url https://aiinfra.pkgs.visualstudio.com/PublicPackages/nuget/index.json
```

### Model Warmup

Pre-warm models on worker startup to avoid first-request latency spikes:

```python
# app/tasks.py — add at module level
from celery.signals import worker_ready

@worker_ready.connect
def warmup_models(sender, **kwargs):
    logger.info("Warming up RVC model...")
    from app.pipeline.converter import _converter
    _converter._load()
    logger.info("Warmup complete.")
```

---

## Running the Stack

```bash
# 1. Start Redis
docker run -d -p 6379:6379 redis:7-alpine

# 2. Start FastAPI
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload

# 3. Start Celery GPU worker
CUDA_VISIBLE_DEVICES=0 celery -A app.tasks worker \
    --loglevel=info \
    --concurrency=1 \
    -Q default \
    -n gpu_worker@%h

# 4. (Optional) Flower dashboard for monitoring
celery -A app.tasks flower --port=5555
```

### Example API Usage

```bash
# Submit a track
curl -X POST http://localhost:8000/modernize \
  -F "file=@old_folk_track.wav"
# → {"task_id": "abc-123", "status": "queued"}

# Poll status
curl http://localhost:8000/status/abc-123
# → {"task_id": "abc-123", "status": "PROGRESS", "meta": {"stage": "conversion", "pct": 70}}

# Download result
curl -O http://localhost:8000/download/abc-123
```

---

## Audio Flow Summary

```
input.wav (any SR, any channels)
    │
    ▼ [Separator — 44.1kHz stereo]
    ├─ vocals_raw.wav          (44.1kHz mono)
    └─ instrumental.wav        (44.1kHz stereo)
          │
          ▼ [DeepFilterNet — internal 48kHz, output 44.1kHz]
    vocals_enhanced.wav        (44.1kHz mono, denoised)
          │
          ▼ [RVC — internal 16kHz, output 44.1kHz]
    vocals_converted.wav       (44.1kHz mono, voice-converted)
          │
          └─ + instrumental.wav
          ▼ [Mixer]
    final_modernized.wav       (44.1kHz stereo, peak-normalized to -1dBFS)
```

---

## Quick Start Guide

### 1. Setup

```bash
cd /Users/bobodzhonisamov/code/folk-audio-modernizer

# Copy env template
cp .env.example .env

# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Add RVC Model Files

Place your RVC model files in `models/rvc/`:
```bash
# You need:
# - models/rvc/target_voice.pth     (voice model checkpoint)
# - models/rvc/target_voice.index   (timbre index file)
```

### 3. Start Services

**Terminal 1 — Redis**
```bash
docker run -d -p 6379:6379 redis:7-alpine
```

**Terminal 2 — FastAPI Server**
```bash
cd /Users/bobodzhonisamov/code/folk-audio-modernizer
source venv/bin/activate
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

**Terminal 3 — Celery Worker (GPU)**
```bash
cd /Users/bobodzhonisamov/code/folk-audio-modernizer
source venv/bin/activate
CUDA_VISIBLE_DEVICES=0 celery -A app.tasks worker --loglevel=info --concurrency=1 -n gpu_worker@%h
```

### 4. Use the API

**Submit a track**
```bash
curl -X POST http://localhost:8000/modernize \
  -F "file=@path/to/old_folk_track.wav"
```
Response:
```json
{"task_id": "abc-123xyz", "status": "queued"}
```

**Check progress**
```bash
curl http://localhost:8000/status/abc-123xyz
```
Response while processing:
```json
{"task_id": "abc-123xyz", "status": "PROGRESS", "meta": {"stage": "conversion", "pct": 70}}
```

**Download result** (once complete)
```bash
curl -O http://localhost:8000/download/abc-123xyz
```

### 5. Configuration

Edit `.env` to adjust:
- `RVC_PITCH_SHIFT` — semitones (positive = raise pitch, negative = lower)
- `RVC_INDEX_INFLUENCE` — 0.0–1.0, how much the `.index` file influences timbre
- `RVC_PITCH_METHOD` — `"rmvpe"` (recommended), `"pm"`, or `"crepe"`
- `GPU_ID` — which GPU to use (0, 1, etc.)

### 6. Pipeline Flow

```
Upload WAV/MP3/FLAC
    ↓
[Separator] Isolate vocals from instrumental
    ↓
[Enhancer] Remove noise, tape hiss, artifacts (DeepFilterNet)
    ↓
[Converter] Apply voice conversion (RVC)
    ↓
[Mixer] Recombine stems, normalize
    ↓
Download modernized.wav (44.1kHz)
```

All audio is normalized to **44.1kHz** throughout. Processing time depends on track length and GPU (typically 5–15 min for a 3-min song on RTX 3080+).
