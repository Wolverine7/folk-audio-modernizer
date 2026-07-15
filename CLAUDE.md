# Folk Audio Modernizer — Project Instructions

## Project Purpose
Python backend service that modernizes traditional folk audio recordings via a three-stage AI pipeline: stem separation → audio enhancement → RVC voice conversion. See BLUEPRINT.md for full architecture.

## Stack
- **API**: FastAPI + Uvicorn
- **Task queue**: Celery + Redis
- **Audio AI**: audio-separator (MDX-Net/RoFormer), DeepFilterNet, rvc-python
- **Tensor ops**: PyTorch (GPU/CUDA), ONNX Runtime GPU
- **Audio I/O**: soundfile, librosa

## Project Structure
```
app/
  main.py          # FastAPI entrypoint
  tasks.py         # Celery task definitions
  config.py        # Settings via pydantic-settings
  utils.py         # Audio I/O helpers
  pipeline/
    separator.py   # Stage 1: stem separation
    enhancer.py    # Stage 2: DeepFilterNet denoising
    converter.py   # Stage 3: RVC voice conversion
    mixer.py       # Final stem recombination
models/
  rvc/             # .pth and .index files (not committed)
  separator/       # MDX-Net / RoFormer weights (auto-downloaded)
temp/              # Ephemeral working files (not committed)
output/            # Final processed files (not committed)
```

## Key Conventions

### Sample Rates
- Canonical pipeline SR: **44100 Hz**
- DeepFilterNet operates at 48kHz internally — resample in, process, resample out
- RVC operates at 16kHz internally — handled by rvc-python; always resample output back to 44.1kHz
- Never write intermediate files at a different SR without explicit resampling

### GPU / VRAM
- RVC model is a module-level singleton (`_converter` in `converter.py`) — loaded once per worker, not per task
- Celery workers run with `--concurrency=1` and `worker_prefetch_multiplier=1` (one GPU task at a time)
- Always catch `torch.cuda.OutOfMemoryError`, call `torch.cuda.empty_cache()`, and retry or fall back to CPU
- Call `gc.collect()` + `torch.cuda.empty_cache()` between pipeline stages

### Error Handling
- OOM errors: catch, clear cache, retry once on CPU if `settings.oom_retry_on_cpu` is True
- Celery tasks use `task_acks_late=True` for safe retry on worker crash
- Tasks retry once on failure (`max_retries=1`, `countdown=5`)

### Audio I/O
- Always use `app/utils.py` helpers (`load_audio`, `save_audio`, `resample`, `normalize_peak`)
- `load_audio` always returns mono float32 resampled to target SR
- Final output is always peak-normalized to -1 dBFS before writing

## Environment
- Copy `.env.example` to `.env` and set paths before running
- RVC model files go in `models/rvc/` — never commit `.pth` or `.index` files
- Redis must be running before starting Celery workers

## Running Locally
```bash
# Redis
docker run -d -p 6379:6379 redis:7-alpine

# API
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload

# Celery worker (GPU)
CUDA_VISIBLE_DEVICES=0 celery -A app.tasks worker --loglevel=info --concurrency=1 -n gpu_worker@%h
```

## Do Not
- Do not load models inside task functions — use module-level singletons
- Do not write audio files at mismatched sample rates without resampling
- Do not commit model weights, temp files, or output files
- Do not increase Celery concurrency above 1 per GPU
