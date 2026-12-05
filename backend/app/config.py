from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Application settings loaded from environment variables or backend/.env."""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / "backend" / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "Mockup AI Studio API"
    app_host: str = "0.0.0.0"
    app_port: int = 8000
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"

    # SDXL & VAE model settings
    base_model_id: str = "stabilityai/stable-diffusion-xl-base-1.0"
    vae_model_id: str = "madebyollin/sdxl-vae-fp16-fix"
    device: str = "auto"
    cpu_dtype: str = "bfloat16"
    num_inference_steps: int = 30
    guidance_scale: float = 6.0
    image_width: int = 1024
    image_height: int = 1024

    # Trained SDXL Product LoRA settings
    lora_checkpoint_path: str = "models/sdxl_product_lora/pytorch_lora_weights.safetensors"
    lora_scale: float = 0.85
    verify_lora_sha256: bool = True

    # Outputs & Kaggle showcase artifacts
    output_dir: str = "backend/outputs"
    kaggle_artifacts_dir: str = "models/sdxl_product_lora"

    # Logging configuration
    log_file: str = "backend/logs/generation.log"
    log_max_bytes: int = 5 * 1024 * 1024
    log_backup_count: int = 5

    # OpenCLIP evaluation settings
    enable_clip_eval: bool = True
    clip_model_name: str = "ViT-B-32"
    clip_pretrained: str = "laion2b_s34b_b79k"

    # Local Qwen prompt enhancement settings
    enable_qwen_prompt_enhancer: bool = True
    qwen_model_id: str = "Qwen/Qwen2.5-0.5B-Instruct"
    qwen_max_new_tokens: int = 120

    # Optional OpenAI-compatible LLM API fallback/override
    llm_api_url: str = ""
    llm_api_key: str = ""
    llm_model: str = "gpt-4o-mini"

    def get_cors_origin_list(self) -> list[str]:
        return [
            origin.strip()
            for origin in self.cors_origins.split(",")
            if origin.strip()
        ]

    def resolve_path(self, raw_path: str) -> Path:
        path = Path(raw_path)
        if path.is_absolute():
            return path
        return (PROJECT_ROOT / path).resolve()

    def get_output_dir(self) -> Path:
        return self.resolve_path(self.output_dir)

    def get_kaggle_artifacts_dir(self) -> Path:
        return self.resolve_path(self.kaggle_artifacts_dir)

    def get_log_file_path(self) -> Path:
        return self.resolve_path(self.log_file)

    def get_lora_path(self) -> Path | None:
        cleaned = self.lora_checkpoint_path.strip()
        if not cleaned:
            return None
        return self.resolve_path(cleaned)


settings = Settings()
