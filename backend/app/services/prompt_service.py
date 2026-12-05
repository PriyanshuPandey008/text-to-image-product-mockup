import logging
import re
import threading
import time
from urllib.parse import urlparse
import httpx

from app.config import settings
from app.utils.logging_config import log_stage

logger = logging.getLogger(__name__)

CATEGORY_HINTS: dict[str, str] = {
    "Electronics": "sleek industrial design, crisp material finishes, clean hardware tolerances",
    "Fashion accessories": "refined craftsmanship, tailored silhouette, tactile luxury material detail",
    "Furniture": "balanced proportions, clean joinery and upholstery texture, realistic grounding",
    "Kitchen and tableware": "ergonomic everyday geometry, smooth ceramic or metal surface finish",
    "Sports and outdoor": "durable performance construction, crisp contours, clean athletic presentation",
    "Vehicles": "aerodynamic bodywork proportions, clean automotive paint reflections, studio floor contact",
    "Home decor": "harmonious interior object styling, tactile surface detail, calm balanced framing",
    "Appliances": "modern industrial appliance design, crisp seams, clean matte and brushed finishes",
    "Electronics and gadgets": "sleek industrial design, crisp material finishes, subtle anodized reflections",
    "Fashion and accessories": "refined fabric and leather textures, tailored silhouette, editorial lookbook framing",
    "Beauty and personal care": "clean cosmetic packaging, soft specular highlights, minimalist luxury aesthetic",
    "Furniture and home products": "balanced interior proportions, tactile wood and textile detail, natural shadows",
    "Kitchen and lifestyle products": "ergonomic everyday object design, clean ceramic or brushed metal finish",
    "Sports and outdoor products": "durable performance materials, crisp contours, dynamic commercial presentation",
    "Packaging and other consumer products": "sharp front-facing packaging geometry, clean label area, retail-ready presentation",
}

STYLE_HINTS: dict[str, str] = {
    "Commercial Studio Photography": "commercial product photography, photorealistic, crisp product details, ultra-clean surfaces",
    "Studio Product Photography": "commercial studio product photograph, softbox key lighting, 85mm lens, sharp focus",
    "Minimalist Editorial": "minimalist editorial product shot, soft diffused daylight, subtle shadows, balanced negative space",
    "Luxury Commercial": "high-end luxury advertising photography, dramatic rim lighting, rich contrast, ultra-clean surfaces",
    "Clean E-commerce": "clean e-commerce catalog photograph, even studio lighting, crisp edges, balanced framing",
    "Modern Isometric 3D": "clean isometric 3D studio product render, smooth global illumination, matte and satin shaders",
}

BACKGROUND_HINTS: dict[str, str] = {
    "Clean White Studio": "seamless warm-white studio backdrop and pristine tabletop surface",
    "White Stone Plinth": "white stone plinth with a clean off-white seamless studio background",
    "Warm Marble Surface": "polished warm cream marble surface with subtle veining and neutral studio backdrop",
    "Minimalist Wood Pedestal": "light oak geometric pedestal against a warm off-white studio backdrop",
    "Soft Pastel Gradient": "smooth soft neutral-lavender studio gradient backdrop",
    "Dark Moody Studio": "matte charcoal studio surface with subtle rim highlights and dark seamless backdrop",
}

LIGHTING_HINTS: dict[str, str] = {
    "Soft Studio Key Light": "soft warm studio key light with controlled highlights and a natural soft cast shadow",
    "Diffused Daylight": "soft diffused natural daylight with gentle shadows and even tonal roll-off",
    "Dramatic Rim Lighting": "sculpted studio rim lighting accentuating product edges and surface texture",
    "Crisp E-commerce Even Light": "even multi-point commercial softbox lighting with clear surface readability",
}

CAMERA_ANGLE_HINTS: dict[str, str] = {
    "Three-Quarter Front View": "three-quarter product view at eye level, centered hero framing",
    "Straight-On Front View": "straight-on front elevation view, centered symmetrical framing",
    "Elevated 45-Degree View": "elevated 45-degree tabletop perspective showing top and front planes",
    "Low Hero Angle": "subtle low-angle hero perspective giving balanced studio presence",
    "Top-Down Flat Lay": "clean overhead flat-lay studio composition",
}

_REFUSAL_PHRASES = (
    "i cannot",
    "i can't",
    "as an ai",
    "sorry,",
    "unable to",
)


def _clean_qwen_output(raw_text: str) -> str:
    """Normalize LLM prompt output by stripping wrappers, prefixes, and newlines."""
    text = raw_text.strip()
    text = re.sub(r"^(enhanced\s*prompt|prompt|output)\s*:\s*", "", text, flags=re.IGNORECASE)
    text = text.strip(" \t\r\n\"'`")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _preserves_user_attributes(
    enhanced: str,
    prompt: str,
    color: str,
    material: str,
) -> bool:
    """Ensure the rewritten prompt keeps critical user-specified product identity/attributes."""
    lowered = enhanced.lower()
    if len(enhanced) < 18 or len(enhanced) > 480:
        return False
    if any(phrase in lowered for phrase in _REFUSAL_PHRASES):
        return False

    if color:
        color_tokens = [tok for tok in re.findall(r"[a-z0-9]+", color.lower()) if len(tok) > 2]
        if color_tokens and not any(tok in lowered for tok in color_tokens):
            return False

    if material:
        mat_tokens = [tok for tok in re.findall(r"[a-z0-9]+", material.lower()) if len(tok) > 2]
        if mat_tokens and not any(tok in lowered for tok in mat_tokens):
            return False

    stop = {
        "with", "and", "the", "for", "from", "into", "onto", "that", "this",
        "clean", "modern", "minimal", "minimalist", "premium", "product", "studio",
    }
    prompt_words = [w for w in re.findall(r"[a-z0-9]+", prompt.lower()) if len(w) > 3 and w not in stop]
    if prompt_words:
        matches = sum(1 for w in prompt_words if w in lowered)
        if matches == 0:
            return False
    return True


def enhance_prompt_locally(
    prompt: str,
    category: str,
    style: str = "Commercial Studio Photography",
    background: str = "Clean White Studio",
    color: str = "",
    material: str = "",
    lighting: str = "Soft Studio Key Light",
    camera_angle: str = "Three-Quarter Front View",
) -> str:
    """
    Deterministic safe prompt enhancer preserving exact product identity,
    color, material, and user preferences with commercial photography cues.
    """
    subject_parts = [prompt.strip()]
    if color.strip() and color.strip().lower() not in prompt.lower():
        subject_parts.append(f"{color.strip()} color finish")
    if material.strip() and material.strip().lower() not in prompt.lower():
        subject_parts.append(f"crafted in {material.strip()}")

    subject = ", ".join(subject_parts)
    category_cue = CATEGORY_HINTS.get(category, "clean commercial product design")
    style_cue = STYLE_HINTS.get(style, f"{style.lower()}, professional studio lighting, sharp focus")
    bg_cue = BACKGROUND_HINTS.get(background, f"{background.lower()} studio background")
    light_cue = LIGHTING_HINTS.get(lighting, f"{lighting.lower()} studio lighting")
    angle_cue = CAMERA_ANGLE_HINTS.get(camera_angle, camera_angle.lower())

    return (
        f"{subject}, {angle_cue}, placed on {bg_cue}, {light_cue}, "
        f"{category_cue}, {style_cue}, no text, no logo, no watermark"
    )


class QwenPromptEnhancer:
    """Lazy-loading singleton for Qwen/Qwen2.5-0.5B-Instruct commercial prompt enhancement."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._tokenizer = None
        self._model = None
        self._device = "cpu"
        self._load_error: str | None = None

    @property
    def is_loaded(self) -> bool:
        return self._model is not None and self._tokenizer is not None

    @property
    def load_error(self) -> str | None:
        return self._load_error

    def _ensure_loaded(self, request_id: str | None = None) -> bool:
        if not settings.enable_qwen_prompt_enhancer:
            return False
        if self.is_loaded:
            return True
        if self._load_error is not None:
            return False

        with self._lock:
            if self.is_loaded:
                return True
            if self._load_error is not None:
                return False

            load_start = time.perf_counter()
            try:
                import torch
                from transformers import AutoModelForCausalLM, AutoTokenizer

                if settings.device == "cuda" and torch.cuda.is_available():
                    device = "cuda"
                elif settings.device == "auto" and torch.cuda.is_available():
                    device = "cuda"
                else:
                    device = "cpu"

                dtype = torch.float16 if device == "cuda" else torch.bfloat16
                log_stage(
                    logger,
                    stage="QWEN",
                    message="Loading Qwen prompt enhancer model",
                    request_id=request_id,
                    model=settings.qwen_model_id,
                    device=device.upper(),
                    dtype=str(dtype).replace("torch.", ""),
                )
                tokenizer = AutoTokenizer.from_pretrained(settings.qwen_model_id)
                try:
                    model = AutoModelForCausalLM.from_pretrained(
                        settings.qwen_model_id,
                        dtype=dtype,
                        low_cpu_mem_usage=True,
                    )
                except TypeError:
                    model = AutoModelForCausalLM.from_pretrained(
                        settings.qwen_model_id,
                        torch_dtype=dtype,
                        low_cpu_mem_usage=True,
                    )
                model = model.to(device)
                model.eval()

                self._tokenizer = tokenizer
                self._model = model
                self._device = device
                load_elapsed = round(time.perf_counter() - load_start, 3)
                log_stage(
                    logger,
                    stage="QWEN",
                    message="Qwen prompt enhancer model loaded",
                    request_id=request_id,
                    model=settings.qwen_model_id,
                    device=device.upper(),
                    duration_s=load_elapsed,
                )
                return True
            except Exception as exc:
                self._load_error = str(exc)
                load_elapsed = round(time.perf_counter() - load_start, 3)
                log_stage(
                    logger,
                    stage="QWEN",
                    message="Qwen prompt enhancer model load failed; falling back to local enhancer",
                    level=logging.ERROR,
                    exc_info=True,
                    request_id=request_id,
                    model=settings.qwen_model_id,
                    duration_s=load_elapsed,
                )
                return False

    def enhance(
        self,
        prompt: str,
        category: str,
        style: str = "Commercial Studio Photography",
        background: str = "Clean White Studio",
        color: str = "",
        material: str = "",
        lighting: str = "Soft Studio Key Light",
        camera_angle: str = "Three-Quarter Front View",
        request_id: str | None = None,
    ) -> str | None:
        if not self._ensure_loaded(request_id=request_id):
            return None

        infer_start = time.perf_counter()
        try:
            import torch

            system_msg = (
                "You are a commercial product photography prompt writer for SDXL. "
                "Rewrite the user's product description into one clean, photorealistic prompt under 60 words. "
                "STRICT RULES: "
                "1) Preserve the exact product identity, color, material, shape, and user-specified features verbatim. "
                "2) Improve only studio photography quality, lighting, camera framing, and clean studio background. "
                "3) Do NOT invent extra accessories, extra objects, logos, text, or brand names. "
                "4) End with: commercial product photography, photorealistic, no text, no logo, no watermark. "
                "5) Output ONLY the final prompt text with no quotes or preamble."
            )
            details = [
                f"Product description: {prompt.strip()}",
                f"Category: {category}",
                f"Color: {color.strip() or 'as described'}",
                f"Material: {material.strip() or 'as described'}",
                f"Style: {style}",
                f"Background: {background}",
                f"Lighting: {lighting}",
                f"Camera angle: {camera_angle}",
            ]
            messages = [
                {"role": "system", "content": system_msg},
                {"role": "user", "content": "\n".join(details)},
            ]

            if hasattr(self._tokenizer, "apply_chat_template"):
                formatted = self._tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            else:
                formatted = f"{system_msg}\n\n" + "\n".join(details) + "\n\nPrompt:"

            inputs = self._tokenizer([formatted], return_tensors="pt").to(self._device)
            with self._lock, torch.no_grad():
                generated_ids = self._model.generate(
                    **inputs,
                    max_new_tokens=settings.qwen_max_new_tokens,
                    do_sample=False,
                    pad_token_id=self._tokenizer.eos_token_id,
                )
            prompt_len = inputs["input_ids"].shape[1]
            new_tokens = generated_ids[0][prompt_len:]
            decoded = self._tokenizer.decode(new_tokens, skip_special_tokens=True)
            cleaned = _clean_qwen_output(decoded)
            infer_elapsed = round(time.perf_counter() - infer_start, 3)

            if _preserves_user_attributes(cleaned, prompt, color, material):
                log_stage(
                    logger,
                    stage="QWEN",
                    message="Qwen inference succeeded",
                    request_id=request_id,
                    device=self._device.upper(),
                    duration_s=infer_elapsed,
                )
                return cleaned

            log_stage(
                logger,
                stage="QWEN",
                message="Qwen output dropped key attributes or failed validation; using safe local enhancer",
                level=logging.WARNING,
                request_id=request_id,
                duration_s=infer_elapsed,
            )
            return None
        except Exception:
            infer_elapsed = round(time.perf_counter() - infer_start, 3)
            log_stage(
                logger,
                stage="QWEN",
                message="Qwen prompt enhancement failed at inference; falling back to local enhancer",
                level=logging.ERROR,
                exc_info=True,
                request_id=request_id,
                duration_s=infer_elapsed,
            )
            return None


qwen_prompt_enhancer = QwenPromptEnhancer()


def enhance_prompt(
    prompt: str,
    category: str,
    style: str = "Commercial Studio Photography",
    background: str = "Clean White Studio",
    color: str = "",
    material: str = "",
    lighting: str = "Soft Studio Key Light",
    camera_angle: str = "Three-Quarter Front View",
    request_id: str | None = None,
) -> tuple[str, str]:
    """
    Enhance a user product prompt using:
    1) Optional configured LLM API (if LLM_API_KEY is set),
    2) Local Qwen/Qwen2.5-0.5B-Instruct service,
    3) Safe deterministic local fallback preserving exact product details.

    Returns:
        (enhanced_prompt, enhancement_method)
    """
    api_key = settings.llm_api_key.strip()
    api_url = settings.llm_api_url.strip()

    if api_key:
        endpoint = api_url or "https://api.openai.com/v1/chat/completions"
        endpoint_host = urlparse(endpoint).netloc or "configured-endpoint"
        system_msg = (
            "You are a commercial product photography prompt engineer for SDXL. "
            "Rewrite the user's product idea into a single concise prompt under 60 words. "
            "Preserve exact product identity, color, material, and features without inventing accessories or brands. "
            "Improve lighting, camera angle, background, and composition. "
            "Return only the final prompt text with no quotes or explanations."
        )
        user_msg = (
            f"Product: {prompt}\n"
            f"Category: {category}\n"
            f"Color: {color or 'as described'}\n"
            f"Material: {material or 'as described'}\n"
            f"Style: {style}\n"
            f"Background: {background}\n"
            f"Lighting: {lighting}\n"
            f"Camera angle: {camera_angle}"
        )
        llm_start = time.perf_counter()
        log_stage(
            logger,
            stage="PROMPT",
            message="External LLM prompt enhancement started",
            request_id=request_id,
            endpoint=endpoint_host,
            model=settings.llm_model,
        )
        try:
            with httpx.Client(timeout=15.0) as client:
                response = client.post(
                    endpoint,
                    headers={
                        "Authorization": f"Bearer {api_key}",
                        "Content-Type": "application/json",
                    },
                    json={
                        "model": settings.llm_model,
                        "messages": [
                            {"role": "system", "content": system_msg},
                            {"role": "user", "content": user_msg},
                        ],
                        "temperature": 0.4,
                        "max_tokens": 140,
                    },
                )
                response.raise_for_status()
                data = response.json()
                text = _clean_qwen_output(data["choices"][0]["message"]["content"])
                if _preserves_user_attributes(text, prompt, color, material):
                    log_stage(
                        logger,
                        stage="PROMPT",
                        message="External LLM prompt enhancement completed",
                        request_id=request_id,
                        model=settings.llm_model,
                        duration_s=round(time.perf_counter() - llm_start, 3),
                    )
                    return text, "llm_api"
        except Exception:
            log_stage(
                logger,
                stage="PROMPT",
                message="External LLM prompt enhancement failed; trying Qwen/local fallback",
                level=logging.ERROR,
                exc_info=True,
                request_id=request_id,
                endpoint=endpoint_host,
                duration_s=round(time.perf_counter() - llm_start, 3),
            )

    if settings.enable_qwen_prompt_enhancer:
        qwen_text = qwen_prompt_enhancer.enhance(
            prompt=prompt,
            category=category,
            style=style,
            background=background,
            color=color,
            material=material,
            lighting=lighting,
            camera_angle=camera_angle,
            request_id=request_id,
        )
        if qwen_text:
            return qwen_text, "qwen2.5-0.5b-instruct"

    local_start = time.perf_counter()
    enhanced_local = enhance_prompt_locally(
        prompt=prompt,
        category=category,
        style=style,
        background=background,
        color=color,
        material=material,
        lighting=lighting,
        camera_angle=camera_angle,
    )
    log_stage(
        logger,
        stage="PROMPT",
        message="Local deterministic prompt fallback applied",
        request_id=request_id,
        method="local_fallback",
        duration_s=round(time.perf_counter() - local_start, 4),
    )
    return enhanced_local, "local_fallback"
