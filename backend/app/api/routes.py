import csv
import json
import logging
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from fastapi import APIRouter, HTTPException, Request

from app.config import settings
from app.schemas.mockup import (
    ASPECT_RATIO_DIMENSIONS,
    EnhancePromptRequest,
    EnhancePromptResponse,
    FAST_ASPECT_RATIO_DIMENSIONS,
    GalleryEntry,
    GalleryResponse,
    GeneratedImageItem,
    GenerateRequest,
    GenerateResponse,
    GenerationProgressResponse,
    HealthResponse,
    KaggleBenchmarkItem,
    KaggleShowcaseResponse,
    ModelInfoResponse,
    PRODUCT_CATEGORIES,
)
from app.services.clip_service import clip_service
from app.services.diffusion_service import (
    DEFAULT_NEGATIVE_PROMPT,
    GenerationStageError,
    diffusion_service,
)
from app.services.progress_service import progress_service
from app.services.prompt_service import enhance_prompt, qwen_prompt_enhancer
from app.utils.hardware import log_hardware_info
from app.utils.logging_config import log_stage
from app.utils.lora_inspector import load_supporting_lora_metadata

logger = logging.getLogger(__name__)
router = APIRouter()


def _save_generation_metadata(output_dir: Path, entry: GalleryEntry) -> None:
    """Persist per-image generation metadata alongside the PNG in backend/outputs/."""
    meta_path = output_dir / f"{Path(entry.filename).stem}.json"
    try:
        meta_path.write_text(entry.model_dump_json(indent=2), encoding="utf-8")
    except Exception as exc:
        log_stage(
            logger,
            stage="METADATA_SAVING",
            message=f"Could not write gallery metadata {meta_path}: {exc}",
            level=logging.WARNING,
            exc_info=True,
        )


@router.get("/health", response_model=HealthResponse, tags=["Health"])
def health_check() -> HealthResponse:
    output_dir = settings.get_output_dir()
    output_dir.mkdir(parents=True, exist_ok=True)
    return HealthResponse(
        status="ok",
        app=settings.app_name,
        output_dir_ready=output_dir.is_dir(),
        model_loaded=diffusion_service.is_loaded,
        lora_configured=settings.get_lora_path() is not None,
    )


@router.get("/api/model-info", response_model=ModelInfoResponse, tags=["Model"])
def get_model_info() -> ModelInfoResponse:
    short_name = settings.base_model_id.split("/")[-1]
    lora_path = settings.get_lora_path()
    inspection = diffusion_service.inspect_configured_lora()

    if diffusion_service.load_error:
        model_status = "error"
    elif diffusion_service.is_loaded:
        model_status = "loaded"
    else:
        model_status = "ready_lazy"

    aspect_options = [
        {
            "id": ratio,
            "width": dims[0],
            "height": dims[1],
            "fast_width": FAST_ASPECT_RATIO_DIMENSIONS[ratio][0],
            "fast_height": FAST_ASPECT_RATIO_DIMENSIONS[ratio][1],
        }
        for ratio, dims in ASPECT_RATIO_DIMENSIONS.items()
    ]

    return ModelInfoResponse(
        base_model_id=settings.base_model_id,
        base_model_short=short_name,
        vae_model_id=settings.vae_model_id,
        pipeline_type="StableDiffusionXLPipeline",
        model_loaded=diffusion_service.is_loaded,
        model_status=model_status,
        load_error=diffusion_service.load_error,
        device=diffusion_service.device,
        device_details=diffusion_service.get_device_details(),
        lora_configured=lora_path is not None,
        lora_loaded=diffusion_service.lora_loaded,
        lora_status=diffusion_service.lora_status,
        lora_path=str(lora_path) if lora_path else "",
        lora_rank=inspection.detected_rank if inspection else None,
        lora_scale_default=settings.lora_scale,
        lora_sha256_verified=inspection.sha256_verified if inspection else None,
        lora_sha256=inspection.sha256_actual if inspection else None,
        lora_file_size_mb=inspection.file_size_mb if inspection else None,
        manifest=inspection.manifest if inspection else None,
        training_config=inspection.training_config if inspection else None,
        clip_enabled=settings.enable_clip_eval,
        clip_model=f"{settings.clip_model_name} ({settings.clip_pretrained})",
        clip_loaded=clip_service.is_loaded,
        prompt_enhancer_model=settings.qwen_model_id,
        prompt_enhancer_enabled=settings.enable_qwen_prompt_enhancer,
        prompt_enhancer_loaded=qwen_prompt_enhancer.is_loaded,
        default_resolution=f"{settings.image_width}x{settings.image_height}",
        default_steps=settings.num_inference_steps,
        default_guidance_scale=settings.guidance_scale,
        supported_categories=list(PRODUCT_CATEGORIES),
        supported_aspect_ratios=aspect_options,
    )


@router.post("/api/model-load", response_model=ModelInfoResponse, tags=["Model"])
def warmup_model() -> ModelInfoResponse:
    """Explicitly pre-load SDXL + Product LoRA into memory on demand."""
    log_hardware_info(
        logger,
        selected_device=diffusion_service.resolve_device(),
        stage="MODEL_WARMUP",
    )
    try:
        diffusion_service.ensure_loaded()
    except Exception as exc:
        log_stage(
            logger,
            stage="MODEL_WARMUP",
            message=f"Failed to preload SDXL pipeline: {exc}",
            level=logging.ERROR,
            exc_info=True,
        )
        raise HTTPException(status_code=500, detail=f"[MODEL_WARMUP] Failed to load SDXL pipeline: {exc}") from exc
    return get_model_info()


@router.get(
    "/api/generate-progress/{request_id}",
    response_model=GenerationProgressResponse,
    tags=["Generation"],
)
async def get_generation_progress(request_id: str) -> GenerationProgressResponse:
    """Return real-time backend progress for an in-flight or recent generation request."""
    snapshot = progress_service.get_progress(request_id)
    if snapshot is None:
        return GenerationProgressResponse(
            request_id=request_id,
            status="starting",
            stage="API",
            message="Waiting for backend to start generation pipeline...",
        )
    return GenerationProgressResponse(**snapshot)


@router.post("/api/enhance-prompt", response_model=EnhancePromptResponse, tags=["Generation"])
def preview_enhanced_prompt(request: EnhancePromptRequest) -> EnhancePromptResponse:
    """Enhance a product description for preview and before/after comparison."""
    preview_start = time.perf_counter()
    log_stage(
        logger,
        stage="PROMPT",
        message="Prompt preview requested",
        category=request.category,
        prompt=request.prompt,
    )
    enhanced_prompt, method = enhance_prompt(
        prompt=request.prompt,
        category=request.category,
        style=request.style,
        background=request.background,
        color=request.color,
        material=request.material,
        lighting=request.lighting,
        camera_angle=request.camera_angle,
    )
    log_stage(
        logger,
        stage="PROMPT",
        message="Prompt preview completed",
        method=method,
        duration_s=round(time.perf_counter() - preview_start, 3),
    )
    return EnhancePromptResponse(
        original_prompt=request.prompt,
        enhanced_prompt=enhanced_prompt,
        enhancement_method=method,
        negative_prompt=DEFAULT_NEGATIVE_PROMPT,
    )


@router.post("/api/generate", response_model=GenerateResponse, tags=["Generation"])
def generate_mockup(request: GenerateRequest, raw_request: Request) -> GenerateResponse:
    req_id = (
        (request.request_id or "").strip()
        or getattr(raw_request.state, "request_id", None)
        or uuid.uuid4().hex[:12]
    )
    total_start = getattr(raw_request.state, "request_start", None) or time.perf_counter()

    dim_table = (
        FAST_ASPECT_RATIO_DIMENSIONS
        if request.resolution_mode == "fast"
        else ASPECT_RATIO_DIMENSIONS
    )
    width, height = dim_table.get(request.aspect_ratio, (settings.image_width, settings.image_height))
    effective_steps = request.steps if request.steps is not None else settings.num_inference_steps
    effective_cfg = request.guidance_scale if request.guidance_scale is not None else settings.guidance_scale
    effective_lora = settings.lora_scale if request.lora_scale is None else request.lora_scale
    selected_device = diffusion_service.resolve_device()

    timings: dict[str, float] = {
        "prompt_enhancement_seconds": 0.0,
        "model_load_seconds": 0.0,
        "lora_load_seconds": 0.0,
        "diffusion_seconds": 0.0,
        "image_save_seconds": 0.0,
        "clip_eval_seconds": 0.0,
        "total_request_seconds": 0.0,
    }
    current_stage = "VALIDATION"

    progress_service.start_job(
        request_id=req_id,
        total_images=request.num_images,
        total_steps=effective_steps,
        device=selected_device,
        started_at=total_start,
    )

    try:
        log_stage(
            logger,
            stage="VALIDATION",
            message="Request validation completed",
            request_id=req_id,
            category=request.category,
            aspect_ratio=request.aspect_ratio,
            resolution_mode=request.resolution_mode,
            resolution=f"{width}x{height}",
            steps=effective_steps,
            guidance_scale=effective_cfg,
            lora_scale=effective_lora,
            num_images=request.num_images,
            seed=request.seed,
        )

        log_hardware_info(
            logger,
            selected_device=selected_device,
            stage="HARDWARE",
            request_id=req_id,
        )

        log_stage(
            logger,
            stage="PROMPT",
            message="Original product prompt received",
            request_id=req_id,
            prompt=request.prompt,
            category=request.category,
            color=request.color,
            material=request.material,
            style=request.style,
            background=request.background,
            lighting=request.lighting,
            camera_angle=request.camera_angle,
        )

        current_stage = "PROMPT_ENHANCEMENT"
        prompt_start = time.perf_counter()
        override = (request.enhanced_prompt_override or "").strip()

        if override:
            enhanced_prompt = " ".join(override.split())
            enhancement_method = "user_reviewed"
            timings["prompt_enhancement_seconds"] = 0.0
            log_stage(
                logger,
                stage="PROMPT",
                message="Using user-reviewed enhanced prompt",
                request_id=req_id,
                duration_s=0.0,
            )
        elif request.enhance_prompt_enabled:
            using_qwen = settings.enable_qwen_prompt_enhancer and not settings.llm_api_key.strip()
            if using_qwen:
                progress_service.update_stage(
                    req_id,
                    "PROMPT_ENHANCEMENT",
                    "Enhancing prompt with Qwen...",
                )
                log_stage(
                    logger,
                    stage="PROMPT",
                    message="Qwen prompt enhancement started",
                    request_id=req_id,
                    model=settings.qwen_model_id,
                )
            else:
                progress_service.update_stage(
                    req_id,
                    "PROMPT_ENHANCEMENT",
                    "Enhancing product prompt...",
                )
                log_stage(
                    logger,
                    stage="PROMPT",
                    message="Prompt enhancement started",
                    request_id=req_id,
                )

            enhanced_prompt, enhancement_method = enhance_prompt(
                prompt=request.prompt,
                category=request.category,
                style=request.style,
                background=request.background,
                color=request.color,
                material=request.material,
                lighting=request.lighting,
                camera_angle=request.camera_angle,
                request_id=req_id,
            )
            prompt_elapsed = round(time.perf_counter() - prompt_start, 3)
            timings["prompt_enhancement_seconds"] = prompt_elapsed
            log_stage(
                logger,
                stage="PROMPT",
                message=(
                    "Qwen prompt enhancement completed"
                    if using_qwen and enhancement_method == "qwen2.5-0.5b-instruct"
                    else "Prompt enhancement completed"
                ),
                request_id=req_id,
                method=enhancement_method,
                duration_s=prompt_elapsed,
            )
        else:
            enhanced_prompt = request.prompt
            enhancement_method = "original_prompt"
            timings["prompt_enhancement_seconds"] = 0.0
            log_stage(
                logger,
                stage="PROMPT",
                message="Prompt enhancement disabled; using original prompt",
                request_id=req_id,
                duration_s=0.0,
            )

        log_stage(
            logger,
            stage="PROMPT",
            message="Enhanced prompt generated",
            request_id=req_id,
            method=enhancement_method,
            enhanced_prompt=enhanced_prompt,
        )

        current_stage = "SDXL_GENERATION"

        def _on_progress(stage_name: str, message: str, payload: dict) -> None:
            if stage_name == "DIFFUSION_STEP":
                progress_service.update_diffusion_step(req_id, **payload)
            else:
                progress_service.update_stage(req_id, stage_name, message, **payload)

        output = diffusion_service.generate(
            prompt=enhanced_prompt,
            seed=request.seed,
            steps=request.steps,
            guidance_scale=request.guidance_scale,
            lora_scale=request.lora_scale,
            width=width,
            height=height,
            num_images=request.num_images,
            negative_prompt=request.negative_prompt,
            request_id=req_id,
            progress_callback=_on_progress,
        )

        timings["model_load_seconds"] = round(float(getattr(output, "model_load_seconds", 0.0)), 3)
        timings["lora_load_seconds"] = round(float(getattr(output, "lora_load_seconds", 0.0)), 3)
        timings["diffusion_seconds"] = round(
            float(getattr(output, "diffusion_seconds", getattr(output, "generation_time_seconds", 0.0))),
            3,
        )
        timings["image_save_seconds"] = round(float(getattr(output, "image_save_seconds", 0.0)), 3)

        records = getattr(output, "items", None) or []
        output_dir = settings.get_output_dir()
        image_items: list[GeneratedImageItem] = []

        current_stage = "OPENCLIP"
        clip_start = time.perf_counter()
        if settings.enable_clip_eval:
            progress_service.update_stage(
                req_id,
                "OPENCLIP",
                "Evaluating image with OpenCLIP...",
            )
            log_stage(
                logger,
                stage="OPENCLIP",
                message="OpenCLIP evaluation started",
                request_id=req_id,
                model=settings.clip_model_name,
                pretrained=settings.clip_pretrained,
                images=len(records) or 1,
            )

        if records:
            for rec in records:
                sim = clip_service.compute_similarity(rec.image, request.prompt)
                item = GeneratedImageItem(
                    image_url=f"/outputs/{rec.filename}",
                    filename=rec.filename,
                    seed=rec.seed,
                    clip_similarity=sim,
                    width=rec.width,
                    height=rec.height,
                    created_at=rec.created_at,
                )
                image_items.append(item)
                _save_generation_metadata(
                    output_dir,
                    GalleryEntry(
                        image_url=item.image_url,
                        filename=item.filename,
                        created_at=item.created_at,
                        original_prompt=request.prompt,
                        enhanced_prompt=enhanced_prompt,
                        enhancement_method=enhancement_method,
                        category=request.category,
                        color=request.color,
                        material=request.material,
                        style=request.style,
                        background=request.background,
                        lighting=request.lighting,
                        camera_angle=request.camera_angle,
                        aspect_ratio=request.aspect_ratio,
                        width=rec.width,
                        height=rec.height,
                        steps=output.steps,
                        guidance_scale=output.guidance_scale,
                        lora_scale=output.lora_scale,
                        negative_prompt=request.negative_prompt,
                        seed=rec.seed,
                        generation_time_seconds=output.generation_time_seconds,
                        clip_similarity=sim,
                        device=output.device,
                        lora_applied=output.lora_applied,
                    ),
                )
            first_sim = image_items[0].clip_similarity
            created_at = image_items[0].created_at
        else:
            # Backwards-compatible path for mocked unit test outputs without `.items`
            if getattr(output, "image", None) is None:
                raise RuntimeError("No image returned by diffusion pipeline.")
            first_sim = clip_service.compute_similarity(output.image, request.prompt)
            created_at = getattr(output, "created_at", "") or datetime.now(timezone.utc).isoformat()
            image_items.append(
                GeneratedImageItem(
                    image_url=f"/outputs/{output.filename}",
                    filename=output.filename,
                    seed=output.seed,
                    clip_similarity=first_sim,
                    width=getattr(output, "width", width),
                    height=getattr(output, "height", height),
                    created_at=created_at,
                )
            )

        clip_elapsed = round(time.perf_counter() - clip_start, 3)
        timings["clip_eval_seconds"] = clip_elapsed
        if settings.enable_clip_eval:
            if first_sim is not None:
                log_stage(
                    logger,
                    stage="OPENCLIP",
                    message="OpenCLIP evaluation completed",
                    request_id=req_id,
                    score=first_sim,
                    duration_s=clip_elapsed,
                )
            else:
                log_stage(
                    logger,
                    stage="OPENCLIP",
                    message="OpenCLIP evaluation unavailable (no score returned)",
                    level=logging.WARNING,
                    request_id=req_id,
                    duration_s=clip_elapsed,
                )

        current_stage = "RESPONSE"
        total_duration = round(time.perf_counter() - total_start, 3)
        timings["total_request_seconds"] = total_duration

        progress_service.complete_job(req_id, timings=timings)

        log_stage(
            logger,
            stage="API",
            message="API response returned successfully",
            request_id=req_id,
            filename=output.filename,
            num_images=len(image_items),
            device=output.device.upper(),
            lora_applied=output.lora_applied,
            clip_similarity=first_sim,
            prompt_enhance_s=timings["prompt_enhancement_seconds"],
            model_load_s=timings["model_load_seconds"],
            lora_load_s=timings["lora_load_seconds"],
            diffusion_s=timings["diffusion_seconds"],
            image_save_s=timings["image_save_seconds"],
            clip_eval_s=timings["clip_eval_seconds"],
            total_duration_s=total_duration,
        )

        return GenerateResponse(
            image_url=f"/outputs/{output.filename}",
            filename=output.filename,
            original_prompt=request.prompt,
            enhanced_prompt=enhanced_prompt,
            enhancement_method=enhancement_method,
            category=request.category,
            color=request.color,
            material=request.material,
            style=request.style,
            background=request.background,
            lighting=request.lighting,
            camera_angle=request.camera_angle,
            aspect_ratio=request.aspect_ratio,
            width=getattr(output, "width", width),
            height=getattr(output, "height", height),
            steps=getattr(output, "steps", request.steps or settings.num_inference_steps),
            guidance_scale=getattr(
                output, "guidance_scale", request.guidance_scale or settings.guidance_scale
            ),
            lora_scale=getattr(
                output,
                "lora_scale",
                request.lora_scale if request.lora_scale is not None else settings.lora_scale,
            ),
            negative_prompt=request.negative_prompt,
            num_images=len(image_items),
            clip_similarity=first_sim,
            generation_time_seconds=output.generation_time_seconds,
            device=output.device,
            lora_applied=output.lora_applied,
            lora_status=output.lora_status,
            seed=output.seed,
            created_at=created_at,
            request_id=req_id,
            timings=timings,
            images=image_items,
        )
    except HTTPException:
        raise
    except GenerationStageError as exc:
        elapsed_fail = round(time.perf_counter() - total_start, 3)
        timings["total_request_seconds"] = elapsed_fail
        log_stage(
            logger,
            stage=exc.stage,
            message=f"Image generation failed at stage {exc.stage}: {exc}",
            level=logging.ERROR,
            exc_info=True,
            request_id=req_id,
            elapsed_s=elapsed_fail,
        )
        progress_service.fail_job(req_id, stage=exc.stage, error=str(exc), timings=timings)
        raise HTTPException(
            status_code=500,
            detail=f"[{exc.stage}] Image generation failed: {exc}",
        ) from exc
    except Exception as exc:
        elapsed_fail = round(time.perf_counter() - total_start, 3)
        timings["total_request_seconds"] = elapsed_fail
        log_stage(
            logger,
            stage=current_stage,
            message=f"Image generation failed at stage {current_stage}: {exc}",
            level=logging.ERROR,
            exc_info=True,
            request_id=req_id,
            elapsed_s=elapsed_fail,
        )
        progress_service.fail_job(req_id, stage=current_stage, error=str(exc), timings=timings)
        raise HTTPException(
            status_code=500,
            detail=f"[{current_stage}] Image generation failed: {exc}",
        ) from exc


@router.get("/api/gallery", response_model=GalleryResponse, tags=["Gallery"])
def list_generated_gallery() -> GalleryResponse:
    """List previously generated mockups stored in backend/outputs/."""
    output_dir = settings.get_output_dir()
    if not output_dir.is_dir():
        return GalleryResponse(items=[], total=0)

    entries: list[GalleryEntry] = []
    png_files = sorted(
        output_dir.glob("*.png"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    for png_path in png_files:
        meta_path = png_path.with_suffix(".json")
        if meta_path.is_file():
            try:
                raw = json.loads(meta_path.read_text(encoding="utf-8"))
                entries.append(GalleryEntry(**raw))
                continue
            except Exception as exc:
                logger.warning("Skipping invalid metadata in %s: %s", meta_path, exc)

        mtime_iso = datetime.fromtimestamp(png_path.stat().st_mtime, tz=timezone.utc).isoformat()
        entries.append(
            GalleryEntry(
                image_url=f"/outputs/{png_path.name}",
                filename=png_path.name,
                created_at=mtime_iso,
                original_prompt=png_path.stem.replace("_", " "),
                enhanced_prompt="",
                enhancement_method="unknown",
                category="Electronics",
            )
        )

    return GalleryResponse(items=entries, total=len(entries))


@router.get("/api/kaggle-showcase", response_model=KaggleShowcaseResponse, tags=["Kaggle"])
def get_kaggle_showcase() -> KaggleShowcaseResponse:
    """Return Kaggle training configuration, LoRA artifacts, and Base vs LoRA benchmarks."""
    artifacts_dir = settings.get_kaggle_artifacts_dir()
    if not artifacts_dir.is_dir():
        return KaggleShowcaseResponse(available=False)

    lora_file = artifacts_dir / "pytorch_lora_weights.safetensors"
    target = lora_file if lora_file.is_file() else artifacts_dir
    meta = load_supporting_lora_metadata(target, verify_sha256=settings.verify_lora_sha256)

    readme_path = artifacts_dir / "README.txt"
    readme_text = readme_path.read_text(encoding="utf-8", errors="replace") if readme_path.is_file() else None

    lora_meta_map: dict[str, dict[str, str]] = {}
    lora_meta_csv = artifacts_dir / "sdxl_lora_gallery" / "generation_metadata.csv"
    if lora_meta_csv.is_file():
        with lora_meta_csv.open("r", encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                lora_meta_map[row["product"]] = row

    benchmarks: list[KaggleBenchmarkItem] = []
    scores_csv = artifacts_dir / "sdxl_base_vs_lora_clip_scores.csv"
    if scores_csv.is_file():
        with scores_csv.open("r", encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                product = row["product"].strip()
                base_img = artifacts_dir / "sdxl_base_gallery" / f"{product}.png"
                lora_img = artifacts_dir / "sdxl_lora_gallery" / f"{product}.png"
                extra = lora_meta_map.get(product, {})
                benchmarks.append(
                    KaggleBenchmarkItem(
                        product=product,
                        seed=int(row["seed"]),
                        prompt=row["prompt"],
                        base_clip_cosine=round(float(row["base_sdxl_clip_cosine"]), 4),
                        lora_clip_cosine=round(float(row["sdxl_lora_clip_cosine"]), 4),
                        difference=round(float(row["difference"]), 4),
                        base_image_url=f"/kaggle-artifacts/sdxl_base_gallery/{product}.png"
                        if base_img.is_file()
                        else None,
                        lora_image_url=f"/kaggle-artifacts/sdxl_lora_gallery/{product}.png"
                        if lora_img.is_file()
                        else None,
                        lora_scale=float(extra.get("lora_scale", 0.85)),
                        resolution=int(extra.get("resolution", 1024)),
                        inference_steps=int(extra.get("inference_steps", 30)),
                    )
                )

    def asset_url(filename: str) -> str | None:
        return f"/kaggle-artifacts/{filename}" if (artifacts_dir / filename).is_file() else None

    return KaggleShowcaseResponse(
        available=True,
        manifest=meta["manifest"],
        training_config=meta["training_config"],
        sha256_verified=meta["sha256_verified"],
        sha256_checksum=meta["sha256_actual"] or meta["sha256_expected"],
        readme_text=readme_text,
        example_hourglass_url=asset_url("example_luxury_glass_hourglass.png"),
        base_vs_lora_gallery_url=asset_url("sdxl_base_vs_lora_gallery.png"),
        clip_comparison_chart_url=asset_url("sdxl_clip_comparison.png"),
        benchmarks=benchmarks,
    )
