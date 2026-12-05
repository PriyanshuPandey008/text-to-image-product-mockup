from typing import Any, Literal
from pydantic import BaseModel, Field, field_validator

PRODUCT_CATEGORIES = (
    "Electronics",
    "Fashion accessories",
    "Furniture",
    "Kitchen and tableware",
    "Sports and outdoor",
    "Vehicles",
    "Home decor",
    "Appliances",
)

ProductCategory = Literal[
    "Electronics",
    "Fashion accessories",
    "Furniture",
    "Kitchen and tableware",
    "Sports and outdoor",
    "Vehicles",
    "Home decor",
    "Appliances",
]

_LEGACY_CATEGORY_MAP: dict[str, str] = {
    "Electronics and gadgets": "Electronics",
    "Fashion and accessories": "Fashion accessories",
    "Beauty and personal care": "Home decor",
    "Furniture and home products": "Furniture",
    "Kitchen and lifestyle products": "Kitchen and tableware",
    "Sports and outdoor products": "Sports and outdoor",
    "Packaging and other consumer products": "Home decor",
}

ASPECT_RATIO_DIMENSIONS: dict[str, tuple[int, int]] = {
    "1:1": (1024, 1024),
    "4:3": (1152, 896),
    "3:4": (896, 1152),
    "16:9": (1344, 768),
    "9:16": (768, 1344),
}

FAST_ASPECT_RATIO_DIMENSIONS: dict[str, tuple[int, int]] = {
    "1:1": (640, 640),
    "4:3": (768, 576),
    "3:4": (576, 768),
    "16:9": (896, 512),
    "9:16": (512, 896),
}

AspectRatio = Literal["1:1", "4:3", "3:4", "16:9", "9:16"]


class EnhancePromptRequest(BaseModel):
    """Input payload for previewing prompt enhancement without running image generation."""

    prompt: str = Field(..., min_length=3, max_length=600)
    category: ProductCategory = Field(default="Electronics")
    color: str = Field(default="", max_length=80)
    material: str = Field(default="", max_length=80)
    style: str = Field(default="Commercial Studio Photography", min_length=2, max_length=80)
    background: str = Field(default="Clean White Studio", min_length=2, max_length=100)
    lighting: str = Field(default="Soft Studio Key Light", min_length=2, max_length=100)
    camera_angle: str = Field(default="Three-Quarter Front View", min_length=2, max_length=100)

    @field_validator("category", mode="before")
    @classmethod
    def map_legacy_category(cls, value: Any) -> Any:
        if isinstance(value, str):
            cleaned = value.strip()
            return _LEGACY_CATEGORY_MAP.get(cleaned, cleaned)
        return value

    @field_validator("prompt", "style", "background", "lighting", "camera_angle")
    @classmethod
    def strip_required(cls, value: str) -> str:
        cleaned = " ".join(value.strip().split())
        if not cleaned:
            raise ValueError("Field cannot be blank.")
        return cleaned

    @field_validator("color", "material")
    @classmethod
    def strip_optional(cls, value: str) -> str:
        return " ".join(value.strip().split())


class EnhancePromptResponse(BaseModel):
    """Returned original and enhanced commercial photography prompt."""

    original_prompt: str
    enhanced_prompt: str
    enhancement_method: str
    negative_prompt: str


class GenerateRequest(BaseModel):
    """Input payload for generating SDXL + Product LoRA product mockup images."""

    prompt: str = Field(
        ...,
        min_length=3,
        max_length=600,
        description="Natural-language description of the product.",
    )
    category: ProductCategory = Field(
        default="Electronics",
        description="Product category.",
    )
    color: str = Field(default="", max_length=80, description="Primary product color or finish.")
    material: str = Field(default="", max_length=80, description="Primary product material.")
    style: str = Field(
        default="Commercial Studio Photography",
        min_length=2,
        max_length=80,
        description="Visual style for the mockup.",
    )
    background: str = Field(
        default="Clean White Studio",
        min_length=2,
        max_length=100,
        description="Studio background or surface setting.",
    )
    lighting: str = Field(
        default="Soft Studio Key Light",
        min_length=2,
        max_length=100,
        description="Studio lighting preference.",
    )
    camera_angle: str = Field(
        default="Three-Quarter Front View",
        min_length=2,
        max_length=100,
        description="Camera framing and angle.",
    )
    aspect_ratio: AspectRatio = Field(
        default="1:1",
        description="Output aspect ratio.",
    )
    resolution_mode: Literal["standard", "fast"] = Field(
        default="standard",
        description="'standard' uses 1024px-class SDXL resolution; 'fast' uses 640px training resolution.",
    )
    num_images: int = Field(
        default=1,
        ge=1,
        le=4,
        description="Number of mockup images to generate (1-4).",
    )
    lora_scale: float | None = Field(
        default=None,
        ge=0.0,
        le=1.5,
        description="Optional LoRA adapter strength (0.0 disables LoRA influence).",
    )
    steps: int | None = Field(
        default=None,
        ge=1,
        le=75,
        description="Optional number of denoising steps.",
    )
    guidance_scale: float | None = Field(
        default=None,
        ge=1.0,
        le=20.0,
        description="Optional classifier-free guidance scale.",
    )
    seed: int | None = Field(
        default=None,
        ge=0,
        le=2_147_483_647,
        description="Optional random seed for reproducibility.",
    )
    negative_prompt: str = Field(
        default="",
        max_length=400,
        description="Optional custom negative prompt appended to safety defaults.",
    )
    enhance_prompt_enabled: bool = Field(
        default=True,
        description="Whether to run Qwen prompt enhancement before generation.",
    )
    enhanced_prompt_override: str | None = Field(
        default=None,
        max_length=700,
        description="Optional user-reviewed enhanced prompt from preview.",
    )
    request_id: str | None = Field(
        default=None,
        max_length=64,
        description="Optional client-supplied request ID for real-time progress polling.",
    )

    @field_validator("category", mode="before")
    @classmethod
    def map_legacy_category(cls, value: Any) -> Any:
        if isinstance(value, str):
            cleaned = value.strip()
            return _LEGACY_CATEGORY_MAP.get(cleaned, cleaned)
        return value

    @field_validator("prompt", "style", "background", "lighting", "camera_angle")
    @classmethod
    def strip_non_empty(cls, value: str) -> str:
        cleaned = " ".join(value.strip().split())
        if not cleaned:
            raise ValueError("Field cannot be blank.")
        return cleaned

    @field_validator("color", "material", "negative_prompt")
    @classmethod
    def strip_optional_text(cls, value: str) -> str:
        return " ".join(value.strip().split())


class GeneratedImageItem(BaseModel):
    """Single generated image entry inside a generation batch."""

    image_url: str
    filename: str
    seed: int
    clip_similarity: float | None = None
    width: int
    height: int
    created_at: str


class GenerateResponse(BaseModel):
    """Response returned after generating and saving product mockup(s)."""

    image_url: str
    filename: str
    original_prompt: str
    enhanced_prompt: str
    enhancement_method: str
    category: str
    color: str = ""
    material: str = ""
    style: str
    background: str
    lighting: str = "Soft Studio Key Light"
    camera_angle: str = "Three-Quarter Front View"
    aspect_ratio: str = "1:1"
    width: int = 1024
    height: int = 1024
    steps: int = 30
    guidance_scale: float = 6.0
    lora_scale: float = 0.85
    negative_prompt: str = ""
    num_images: int = 1
    clip_similarity: float | None = None
    clip_note: str = (
        "OpenCLIP cosine similarity measures image-text alignment as an evaluation "
        "metric, not a guarantee of visual quality."
    )
    generation_time_seconds: float
    device: str
    lora_applied: bool
    lora_status: str
    seed: int
    created_at: str = ""
    request_id: str = ""
    timings: dict[str, float] = Field(default_factory=dict)
    images: list[GeneratedImageItem] = Field(default_factory=list)


class GenerationProgressResponse(BaseModel):
    """Real-time progress snapshot for an active or recent generation request."""

    request_id: str
    status: str
    stage: str
    message: str
    current_image: int = 0
    total_images: int = 1
    current_step: int = 0
    total_steps: int = 0
    elapsed_seconds: float = 0.0
    estimated_remaining_seconds: float | None = None
    last_step_seconds: float | None = None
    device: str = ""
    timings: dict[str, float] = Field(default_factory=dict)
    error: str | None = None
    updated_at: str = ""


class GalleryEntry(BaseModel):
    """Persisted generated mockup entry for the Gallery page."""

    image_url: str
    filename: str
    created_at: str
    original_prompt: str
    enhanced_prompt: str
    enhancement_method: str
    category: str
    color: str = ""
    material: str = ""
    style: str = "Commercial Studio Photography"
    background: str = "Clean White Studio"
    lighting: str = "Soft Studio Key Light"
    camera_angle: str = "Three-Quarter Front View"
    aspect_ratio: str = "1:1"
    width: int = 1024
    height: int = 1024
    steps: int = 30
    guidance_scale: float = 6.0
    lora_scale: float = 0.85
    negative_prompt: str = ""
    seed: int = 42
    generation_time_seconds: float | None = None
    clip_similarity: float | None = None
    device: str = "cpu"
    lora_applied: bool = False


class GalleryResponse(BaseModel):
    """List of previously generated studio mockups."""

    items: list[GalleryEntry]
    total: int


class KaggleBenchmarkItem(BaseModel):
    """Single Base SDXL vs LoRA benchmark entry from Kaggle artifacts."""

    product: str
    seed: int
    prompt: str
    base_clip_cosine: float
    lora_clip_cosine: float
    difference: float
    base_image_url: str | None = None
    lora_image_url: str | None = None
    lora_scale: float = 0.85
    resolution: int = 1024
    inference_steps: int = 30


class KaggleShowcaseResponse(BaseModel):
    """Kaggle training summary, benchmarks, and showcase assets."""

    available: bool
    manifest: dict[str, Any] | None = None
    training_config: dict[str, Any] | None = None
    sha256_verified: bool | None = None
    sha256_checksum: str | None = None
    readme_text: str | None = None
    example_hourglass_url: str | None = None
    base_vs_lora_gallery_url: str | None = None
    clip_comparison_chart_url: str | None = None
    benchmarks: list[KaggleBenchmarkItem] = Field(default_factory=list)


class HealthResponse(BaseModel):
    """Service health check response."""

    status: str
    app: str
    output_dir_ready: bool
    model_loaded: bool = False
    lora_configured: bool = False


class ModelInfoResponse(BaseModel):
    """Information about the SDXL diffusion, LoRA, Qwen, and CLIP models."""

    base_model_id: str
    base_model_short: str
    vae_model_id: str = ""
    pipeline_type: str = "StableDiffusionXLPipeline"
    model_loaded: bool
    model_status: str = "ready_lazy"
    load_error: str | None = None
    device: str
    device_details: dict[str, Any] = Field(default_factory=dict)
    lora_configured: bool
    lora_loaded: bool
    lora_status: str
    lora_path: str = ""
    lora_rank: int | None = None
    lora_scale_default: float = 0.85
    lora_sha256_verified: bool | None = None
    lora_sha256: str | None = None
    lora_file_size_mb: float | None = None
    manifest: dict[str, Any] | None = None
    training_config: dict[str, Any] | None = None
    clip_enabled: bool
    clip_model: str
    clip_loaded: bool = False
    prompt_enhancer_model: str = ""
    prompt_enhancer_enabled: bool = True
    prompt_enhancer_loaded: bool = False
    default_resolution: str
    default_steps: int
    default_guidance_scale: float
    supported_categories: list[str] = Field(default_factory=lambda: list(PRODUCT_CATEGORIES))
    supported_aspect_ratios: list[dict[str, Any]] = Field(default_factory=list)
