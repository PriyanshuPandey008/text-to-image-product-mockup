from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
import gc
import logging
import secrets
import threading
import time
from typing import Any
import uuid

from PIL import Image

from app.config import settings
from app.utils.hardware import collect_hardware_info
from app.utils.logging_config import log_stage
from app.utils.lora_inspector import LoraInspectionResult, inspect_lora_checkpoint

logger = logging.getLogger(__name__)

DEFAULT_NEGATIVE_PROMPT = (
    "blurry, low quality, lowres, distorted, deformed, watermark, signature, "
    "text, logo, brand name, cluttered background, cropped, cut off, extra parts, "
    "bad anatomy, oversaturated, artifacts"
)


class GenerationStageError(RuntimeError):
    """Exception tagged with the exact pipeline stage where failure occurred."""

    def __init__(self, stage: str, cause: Exception) -> None:
        self.stage = stage
        self.cause = cause
        super().__init__(str(cause))


@dataclass
class GeneratedImageRecord:
    image: Image.Image
    filename: str
    seed: int
    width: int
    height: int
    created_at: str
    output_path: str = ""
    save_time_seconds: float = 0.0
    file_size_kb: float = 0.0


@dataclass
class GenerationOutput:
    image: Image.Image
    filename: str
    seed: int
    generation_time_seconds: float
    device: str
    lora_applied: bool
    lora_status: str
    lora_scale: float = 0.85
    width: int = 1024
    height: int = 1024
    steps: int = 30
    guidance_scale: float = 6.0
    negative_prompt: str = DEFAULT_NEGATIVE_PROMPT
    created_at: str = ""
    model_load_seconds: float = 0.0
    lora_load_seconds: float = 0.0
    diffusion_seconds: float = 0.0
    image_save_seconds: float = 0.0
    items: list[GeneratedImageRecord] = field(default_factory=list)


ProgressCallback = Callable[[str, str, dict[str, Any]], None]


class DiffusionService:
    """Singleton manager for SDXL Base 1.0 and trained Product LoRA adapter."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._pipe = None
        self._device: str = "cpu"
        self._dtype_name: str = "bfloat16"
        self._lora_loaded: bool = False
        self._lora_adapter_name: str = "product_lora"
        self._lora_status: str = "SDXL pipeline not yet loaded (lazy load on first request)."
        self._load_error: str | None = None
        self._last_inspection: LoraInspectionResult | None = None

    def resolve_device(self) -> str:
        try:
            import torch

            if settings.device == "cuda":
                if torch.cuda.is_available():
                    return "cuda"
                logger.warning("DEVICE=cuda requested, but CUDA is unavailable. Falling back to CPU.")
                return "cpu"
            if settings.device == "cpu":
                return "cpu"
            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"

    def get_device_details(self) -> dict[str, Any]:
        hw = collect_hardware_info(selected_device=self.device)
        details: dict[str, Any] = {
            "selected_device": self.device,
            "dtype": self._dtype_name,
            "cuda_available": hw["cuda_available"],
            "gpu_name": hw["gpu_name"],
            "vram_gb": hw["vram_gb"],
            "torch_version": hw["torch_version"],
            "cpu_threads": hw["torch_cpu_threads"],
            "cpu_processor": hw["cpu_processor"],
            "cpu_physical_cores": hw["cpu_physical_cores"],
            "cpu_logical_threads": hw["cpu_logical_threads"],
            "ram_total_gb": hw["ram_total_gb"],
            "ram_available_gb": hw["ram_available_gb"],
        }
        try:
            import diffusers

            details["diffusers_version"] = diffusers.__version__
        except Exception:
            pass
        return details

    def inspect_configured_lora(self) -> LoraInspectionResult | None:
        lora_path = settings.get_lora_path()
        if lora_path is None:
            return None
        if self._last_inspection is not None and self._pipe is not None:
            return self._last_inspection
        self._last_inspection = inspect_lora_checkpoint(
            lora_path,
            verify_sha256=settings.verify_lora_sha256,
        )
        return self._last_inspection

    @property
    def is_loaded(self) -> bool:
        return self._pipe is not None

    @property
    def load_error(self) -> str | None:
        return self._load_error

    @property
    def device(self) -> str:
        return self._device if self._pipe is not None else self.resolve_device()

    @property
    def lora_loaded(self) -> bool:
        return self._lora_loaded

    @property
    def lora_status(self) -> str:
        if self._pipe is not None:
            return self._lora_status
        lora_path = settings.get_lora_path()
        if lora_path is not None:
            inspection = self.inspect_configured_lora()
            if inspection is not None:
                return inspection.message
        return "No LoRA checkpoint configured; SDXL base pipeline ready for lazy loading."

    def _validate_sdxl_base_model(self) -> None:
        model_id_lower = settings.base_model_id.lower()
        if "stable-diffusion-v1-5" in model_id_lower or "sd-v1-5" in model_id_lower:
            raise ValueError(
                "Invalid base model configuration: SDXL Product LoRA cannot be loaded with "
                "Stable Diffusion 1.5. Use stabilityai/stable-diffusion-xl-base-1.0."
            )

    def _try_attach_lora(
        self,
        pipe,
        request_id: str | None = None,
        progress_callback: ProgressCallback | None = None,
    ) -> tuple[bool, str, float]:
        lora_start = time.perf_counter()
        lora_path = settings.get_lora_path()
        if lora_path is None:
            log_stage(
                logger,
                stage="LORA",
                message="No Product LoRA configured; using SDXL Base 1.0",
                request_id=request_id,
                duration_s=0.0,
            )
            return False, "No LoRA checkpoint configured; using SDXL Base 1.0.", 0.0

        log_stage(
            logger,
            stage="LORA",
            message="Product LoRA loading started",
            request_id=request_id,
            path=str(lora_path),
            scale=settings.lora_scale,
        )
        if progress_callback:
            progress_callback("LORA_LOADING", "Applying Product LoRA...", {})

        inspection = inspect_lora_checkpoint(
            lora_path,
            verify_sha256=settings.verify_lora_sha256,
        )
        self._last_inspection = inspection
        log_stage(
            logger,
            stage="LORA",
            message="Product LoRA inspection completed",
            request_id=request_id,
            exists=inspection.exists,
            compatible=inspection.compatible,
            format=inspection.format_type,
            rank=inspection.detected_rank,
            sha256_verified=inspection.sha256_verified,
        )

        if not inspection.exists or not inspection.compatible:
            elapsed = round(time.perf_counter() - lora_start, 3)
            log_stage(
                logger,
                stage="LORA",
                message=f"Product LoRA skipped ({inspection.message}); using SDXL Base 1.0",
                level=logging.WARNING,
                request_id=request_id,
                duration_s=elapsed,
            )
            return False, f"LoRA skipped ({inspection.message}). Running SDXL Base 1.0.", elapsed

        if inspection.architecture_hint == "sd15":
            elapsed = round(time.perf_counter() - lora_start, 3)
            log_stage(
                logger,
                stage="LORA",
                message="Product LoRA incompatible (targets SD 1.5 instead of SDXL); using SDXL Base 1.0",
                level=logging.WARNING,
                request_id=request_id,
                duration_s=elapsed,
            )
            return False, "LoRA appears to target SD 1.5 rather than SDXL. Running SDXL Base 1.0.", elapsed

        if inspection.manifest:
            manifest_base = str(inspection.manifest.get("base_model_id", "")).strip()
            if manifest_base and manifest_base != settings.base_model_id:
                logger.warning(
                    "Manifest base_model_id (%s) differs from configured BASE_MODEL_ID (%s).",
                    manifest_base,
                    settings.base_model_id,
                )

        try:
            if lora_path.is_dir():
                pipe.load_lora_weights(str(lora_path), adapter_name=self._lora_adapter_name)
            else:
                pipe.load_lora_weights(
                    str(lora_path.parent),
                    weight_name=lora_path.name,
                    adapter_name=self._lora_adapter_name,
                )
            pipe.set_adapters([self._lora_adapter_name], adapter_weights=[settings.lora_scale])
            elapsed = round(time.perf_counter() - lora_start, 3)
            rank_info = f", rank {inspection.detected_rank}" if inspection.detected_rank else ""
            sha_info = ", SHA-256 verified" if inspection.sha256_verified else ""
            log_stage(
                logger,
                stage="LORA",
                message="Product LoRA loaded and verified",
                request_id=request_id,
                format=inspection.format_type,
                rank=inspection.detected_rank,
                scale=settings.lora_scale,
                sha256_verified=inspection.sha256_verified,
                duration_s=elapsed,
            )
            return True, f"Loaded SDXL Product LoRA ({inspection.format_type}{rank_info}{sha_info}).", elapsed
        except Exception as exc:
            elapsed = round(time.perf_counter() - lora_start, 3)
            log_stage(
                logger,
                stage="LORA",
                message="Product LoRA load failed; falling back to SDXL Base 1.0",
                level=logging.ERROR,
                exc_info=True,
                request_id=request_id,
                duration_s=elapsed,
            )
            return False, f"LoRA load failed ({exc}). Falling back to SDXL Base 1.0.", elapsed

    def _load_sdxl_pipeline(
        self,
        device: str,
        request_id: str | None = None,
        progress_callback: ProgressCallback | None = None,
    ) -> tuple[Any, float]:
        import torch
        from diffusers import AutoencoderKL, StableDiffusionXLPipeline

        try:
            self._validate_sdxl_base_model()
        except Exception as exc:
            log_stage(
                logger,
                stage="SDXL_VALIDATION",
                message="SDXL base model configuration validation failed",
                level=logging.ERROR,
                exc_info=True,
                request_id=request_id,
            )
            raise GenerationStageError("SDXL_VALIDATION", exc) from exc

        if device == "cuda":
            dtype = torch.float16
            variant = "fp16"
        else:
            dtype = torch.float32 if settings.cpu_dtype.lower() == "float32" else torch.bfloat16
            variant = "fp16"

        self._dtype_name = str(dtype).replace("torch.", "")

        log_stage(
            logger,
            stage="SDXL",
            message="SDXL pipeline initialization started",
            request_id=request_id,
            base_model=settings.base_model_id,
            vae_model=settings.vae_model_id,
            device=device.upper(),
            dtype=self._dtype_name,
            variant=variant,
        )
        if progress_callback:
            progress_callback("MODEL_LOADING", "Loading SDXL pipeline...", {})

        total_load_start = time.perf_counter()

        vae = None
        vae_id = settings.vae_model_id.strip()
        vae_load_s = 0.0
        if vae_id:
            vae_start = time.perf_counter()
            try:
                log_stage(
                    logger,
                    stage="SDXL",
                    message="Loading SDXL VAE",
                    request_id=request_id,
                    vae_model=vae_id,
                    dtype=self._dtype_name,
                )
                vae = AutoencoderKL.from_pretrained(
                    vae_id,
                    torch_dtype=dtype,
                    low_cpu_mem_usage=True,
                )
                vae_load_s = round(time.perf_counter() - vae_start, 3)
                log_stage(
                    logger,
                    stage="SDXL",
                    message="SDXL VAE loaded",
                    request_id=request_id,
                    vae_model=vae_id,
                    duration_s=vae_load_s,
                )
            except Exception:
                vae_load_s = round(time.perf_counter() - vae_start, 3)
                log_stage(
                    logger,
                    stage="SDXL",
                    message="Custom SDXL VAE failed to load; using default SDXL VAE",
                    level=logging.WARNING,
                    exc_info=True,
                    request_id=request_id,
                    vae_model=vae_id,
                    duration_s=vae_load_s,
                )
                vae = None

        base_start = time.perf_counter()
        try:
            load_kwargs: dict[str, Any] = {
                "torch_dtype": dtype,
                "use_safetensors": True,
                "low_cpu_mem_usage": True,
            }
            if vae is not None:
                load_kwargs["vae"] = vae

            try:
                pipe = StableDiffusionXLPipeline.from_pretrained(
                    settings.base_model_id,
                    variant=variant,
                    **load_kwargs,
                )
            except Exception as exc:
                logger.warning("FP16 variant load failed (%s); retrying default variant.", exc)
                pipe = StableDiffusionXLPipeline.from_pretrained(
                    settings.base_model_id,
                    **load_kwargs,
                )

            if device == "cuda":
                try:
                    props = torch.cuda.get_device_properties(0)
                    if props.total_memory < 10 * (1024**3):
                        pipe.enable_model_cpu_offload()
                    else:
                        pipe = pipe.to("cuda")
                except Exception:
                    pipe = pipe.to("cuda")
            else:
                pipe = pipe.to("cpu")

            if hasattr(pipe, "enable_attention_slicing"):
                pipe.enable_attention_slicing(1)
            if hasattr(pipe, "enable_vae_slicing"):
                pipe.enable_vae_slicing()
            if hasattr(pipe, "enable_vae_tiling"):
                pipe.enable_vae_tiling()
            gc.collect()
        except Exception as exc:
            base_elapsed = round(time.perf_counter() - base_start, 3)
            log_stage(
                logger,
                stage="SDXL_BASE_LOAD",
                message="SDXL Base model loading failed",
                level=logging.ERROR,
                exc_info=True,
                request_id=request_id,
                base_model=settings.base_model_id,
                duration_s=base_elapsed,
            )
            raise GenerationStageError("SDXL_BASE_LOAD", exc) from exc

        base_load_s = round(time.perf_counter() - base_start, 3)
        total_model_s = round(time.perf_counter() - total_load_start, 3)
        log_stage(
            logger,
            stage="SDXL",
            message="SDXL Base model loaded",
            request_id=request_id,
            base_model=settings.base_model_id,
            device=device.upper(),
            dtype=self._dtype_name,
            vae_load_s=vae_load_s,
            base_load_s=base_load_s,
            duration_s=total_model_s,
        )

        return pipe, total_model_s

    def ensure_loaded(
        self,
        request_id: str | None = None,
        progress_callback: ProgressCallback | None = None,
    ) -> dict[str, float]:
        if self._pipe is not None:
            log_stage(
                logger,
                stage="SDXL",
                message="SDXL pipeline already loaded (cached in memory)",
                request_id=request_id,
                device=self._device.upper(),
                lora_loaded=self._lora_loaded,
                duration_s=0.0,
            )
            return {"model_load_seconds": 0.0, "lora_load_seconds": 0.0}

        with self._lock:
            if self._pipe is not None:
                log_stage(
                    logger,
                    stage="SDXL",
                    message="SDXL pipeline already loaded (cached in memory)",
                    request_id=request_id,
                    device=self._device.upper(),
                    lora_loaded=self._lora_loaded,
                    duration_s=0.0,
                )
                return {"model_load_seconds": 0.0, "lora_load_seconds": 0.0}

            try:
                device = self.resolve_device()
                pipe, model_load_s = self._load_sdxl_pipeline(
                    device,
                    request_id=request_id,
                    progress_callback=progress_callback,
                )
                lora_loaded, lora_status, lora_load_s = self._try_attach_lora(
                    pipe,
                    request_id=request_id,
                    progress_callback=progress_callback,
                )

                self._pipe = pipe
                self._device = device
                self._lora_loaded = lora_loaded
                self._lora_status = lora_status
                self._load_error = None
                log_stage(
                    logger,
                    stage="SDXL",
                    message="SDXL pipeline ready",
                    request_id=request_id,
                    device=self._device.upper(),
                    dtype=self._dtype_name,
                    lora_loaded=self._lora_loaded,
                    model_load_s=model_load_s,
                    lora_load_s=lora_load_s,
                )
                return {
                    "model_load_seconds": model_load_s,
                    "lora_load_seconds": lora_load_s,
                }
            except GenerationStageError as exc:
                self._load_error = str(exc)
                raise
            except Exception as exc:
                self._load_error = str(exc)
                log_stage(
                    logger,
                    stage="MODEL_LOADING",
                    message="Failed to initialize SDXL pipeline",
                    level=logging.ERROR,
                    exc_info=True,
                    request_id=request_id,
                )
                raise GenerationStageError("MODEL_LOADING", exc) from exc

    def _compose_negative_prompt(self, user_negative_prompt: str) -> str:
        cleaned = user_negative_prompt.strip()
        if not cleaned:
            return DEFAULT_NEGATIVE_PROMPT
        return f"{cleaned}, {DEFAULT_NEGATIVE_PROMPT}"

    def generate(
        self,
        prompt: str,
        seed: int | None = None,
        steps: int | None = None,
        guidance_scale: float | None = None,
        lora_scale: float | None = None,
        width: int | None = None,
        height: int | None = None,
        num_images: int = 1,
        negative_prompt: str = "",
        request_id: str | None = None,
        progress_callback: ProgressCallback | None = None,
    ) -> GenerationOutput:
        load_timings = self.ensure_loaded(
            request_id=request_id,
            progress_callback=progress_callback,
        )

        import torch

        base_seed = seed if seed is not None else secrets.randbelow(2_147_483_647)
        num_steps = steps if steps is not None else settings.num_inference_steps
        cfg = guidance_scale if guidance_scale is not None else settings.guidance_scale
        effective_lora_scale = settings.lora_scale if lora_scale is None else lora_scale
        target_w = width if width is not None else settings.image_width
        target_h = height if height is not None else settings.image_height
        composed_negative = self._compose_negative_prompt(negative_prompt)

        output_dir = settings.get_output_dir()
        output_dir.mkdir(parents=True, exist_ok=True)

        records: list[GeneratedImageRecord] = []
        lora_applied_in_run = False
        total_diffusion_s = 0.0
        total_save_s = 0.0

        log_stage(
            logger,
            stage="SDXL",
            message="Image generation started",
            request_id=request_id,
            device=self._device.upper(),
            resolution=f"{target_w}x{target_h}",
            steps=num_steps,
            guidance_scale=cfg,
            lora_scale=effective_lora_scale,
            num_images=num_images,
            seed=base_seed,
        )

        total_start = time.perf_counter()
        with self._lock:
            if self._lora_loaded:
                if effective_lora_scale <= 0.0:
                    if hasattr(self._pipe, "disable_lora"):
                        self._pipe.disable_lora()
                    else:
                        self._pipe.set_adapters([self._lora_adapter_name], adapter_weights=[0.0])
                    lora_applied_in_run = False
                    log_stage(
                        logger,
                        stage="LORA",
                        message="Product LoRA bypassed for this request (lora_scale=0.0)",
                        request_id=request_id,
                    )
                else:
                    if hasattr(self._pipe, "enable_lora"):
                        self._pipe.enable_lora()
                    self._pipe.set_adapters(
                        [self._lora_adapter_name],
                        adapter_weights=[float(effective_lora_scale)],
                    )
                    lora_applied_in_run = True
                    log_stage(
                        logger,
                        stage="LORA",
                        message="Product LoRA scale configured for inference",
                        request_id=request_id,
                        lora_scale=float(effective_lora_scale),
                    )

            for idx in range(num_images):
                img_seed = (base_seed + idx) % 2_147_483_647
                gen_device = "cuda" if self._device == "cuda" and torch.cuda.is_available() else "cpu"
                generator = torch.Generator(device=gen_device).manual_seed(img_seed)

                image_idx = idx + 1
                if progress_callback:
                    init_msg = (
                        f"Generating image {image_idx}/{num_images}: step 0/{num_steps}..."
                        if num_images > 1
                        else f"Generating image: step 0/{num_steps}..."
                    )
                    progress_callback(
                        "DIFFUSION",
                        init_msg,
                        {
                            "current_image": image_idx,
                            "total_images": num_images,
                            "current_step": 0,
                            "total_steps": num_steps,
                        },
                    )

                img_diffusion_start = time.perf_counter()
                last_step_ts = img_diffusion_start

                def _on_step_end(_pipe, step_index, _timestep, callback_kwargs):
                    nonlocal last_step_ts
                    now = time.perf_counter()
                    completed_step = int(step_index) + 1
                    step_duration = round(now - last_step_ts, 3)
                    last_step_ts = now
                    img_elapsed = round(now - img_diffusion_start, 2)
                    avg_step = img_elapsed / max(1, completed_step)
                    est_remaining = round(avg_step * max(0, num_steps - completed_step), 1)
                    total_diffusion_elapsed = total_diffusion_s + img_elapsed

                    log_stage(
                        logger,
                        stage="SDXL",
                        message="Diffusion progress",
                        request_id=request_id,
                        image=f"{image_idx}/{num_images}",
                        step=f"{completed_step}/{num_steps}",
                        step_time_s=step_duration,
                        elapsed_s=img_elapsed,
                        est_remaining_s=est_remaining,
                    )
                    if progress_callback:
                        progress_callback(
                            "DIFFUSION_STEP",
                            "",
                            {
                                "image_index": image_idx,
                                "total_images": num_images,
                                "step": completed_step,
                                "total_steps": num_steps,
                                "step_duration_seconds": step_duration,
                                "diffusion_elapsed_seconds": total_diffusion_elapsed,
                            },
                        )
                    return callback_kwargs

                kwargs: dict[str, Any] = {
                    "prompt": prompt,
                    "negative_prompt": composed_negative,
                    "num_inference_steps": num_steps,
                    "guidance_scale": cfg,
                    "width": target_w,
                    "height": target_h,
                    "generator": generator,
                    "original_size": (target_w, target_h),
                    "target_size": (target_w, target_h),
                    "callback_on_step_end": _on_step_end,
                    "callback_on_step_end_tensor_inputs": [],
                }

                try:
                    with torch.inference_mode():
                        result = self._pipe(**kwargs)
                    image = result.images[0]
                    gc.collect()
                except Exception as exc:
                    elapsed_fail = round(time.perf_counter() - img_diffusion_start, 3)
                    log_stage(
                        logger,
                        stage="SDXL_INFERENCE",
                        message="SDXL diffusion inference failed",
                        level=logging.ERROR,
                        exc_info=True,
                        request_id=request_id,
                        image=f"{image_idx}/{num_images}",
                        duration_s=elapsed_fail,
                    )
                    raise GenerationStageError("SDXL_INFERENCE", exc) from exc

                img_diffusion_elapsed = round(time.perf_counter() - img_diffusion_start, 3)
                total_diffusion_s = round(total_diffusion_s + img_diffusion_elapsed, 3)

                if progress_callback:
                    progress_callback("IMAGE_SAVING", "Saving generated image...", {})

                save_start = time.perf_counter()
                timestamp_tag = int(time.time())
                filename = f"mockup_{timestamp_tag}_{uuid.uuid4().hex[:8]}.png"
                output_path = output_dir / filename
                try:
                    image.save(output_path, format="PNG")
                    if not output_path.is_file() or output_path.stat().st_size == 0:
                        raise RuntimeError(f"Saved output image is missing or empty: {output_path}")
                except Exception as exc:
                    save_elapsed = round(time.perf_counter() - save_start, 3)
                    log_stage(
                        logger,
                        stage="IMAGE_SAVING",
                        message="Failed to save generated image",
                        level=logging.ERROR,
                        exc_info=True,
                        request_id=request_id,
                        path=str(output_path),
                        duration_s=save_elapsed,
                    )
                    raise GenerationStageError("IMAGE_SAVING", exc) from exc

                save_elapsed = round(time.perf_counter() - save_start, 3)
                total_save_s = round(total_save_s + save_elapsed, 3)
                size_kb = round(output_path.stat().st_size / 1024.0, 2)
                created_at = datetime.now(timezone.utc).isoformat()

                log_stage(
                    logger,
                    stage="STORAGE",
                    message="Generated image saved",
                    request_id=request_id,
                    path=str(output_path),
                    filename=filename,
                    size_kb=size_kb,
                    duration_s=save_elapsed,
                )

                records.append(
                    GeneratedImageRecord(
                        image=image,
                        filename=filename,
                        seed=img_seed,
                        width=target_w,
                        height=target_h,
                        created_at=created_at,
                        output_path=str(output_path),
                        save_time_seconds=save_elapsed,
                        file_size_kb=size_kb,
                    )
                )

        log_stage(
            logger,
            stage="SDXL",
            message="Image generation completed",
            request_id=request_id,
            device=self._device.upper(),
            images=num_images,
            resolution=f"{target_w}x{target_h}",
            diffusion_s=total_diffusion_s,
            image_save_s=total_save_s,
        )

        elapsed = round(time.perf_counter() - total_start, 2)
        first = records[0]

        return GenerationOutput(
            image=first.image,
            filename=first.filename,
            seed=first.seed,
            generation_time_seconds=elapsed,
            device=self._device,
            lora_applied=lora_applied_in_run,
            lora_status=self._lora_status,
            lora_scale=float(effective_lora_scale) if lora_applied_in_run else 0.0,
            width=target_w,
            height=target_h,
            steps=num_steps,
            guidance_scale=cfg,
            negative_prompt=composed_negative,
            created_at=first.created_at,
            model_load_seconds=load_timings.get("model_load_seconds", 0.0),
            lora_load_seconds=load_timings.get("lora_load_seconds", 0.0),
            diffusion_seconds=total_diffusion_s,
            image_save_seconds=total_save_s,
            items=records,
        )


diffusion_service = DiffusionService()
