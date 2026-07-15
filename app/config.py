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
    rvc_version: str = "v1"  # "v1" or "v2" depending on the model

    # Pipeline params
    target_sample_rate: int = 44100
    rvc_pitch_shift: int = 0
    rvc_index_influence: float = 0.75
    rvc_pitch_method: str = "rmvpe"
    rvc_filter_radius: int = 3

    # Separator model
    separator_model: str = "UVR_MDXNET_KARA_2"

    # Pipeline toggles
    enable_rvc: bool = False  # Set True when .pth model is available

    # VRAM
    gpu_id: int = 0
    oom_retry_on_cpu: bool = True

    model_config = {"env_file": ".env"}


settings = Settings()
