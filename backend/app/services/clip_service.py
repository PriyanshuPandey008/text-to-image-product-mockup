import logging
import threading
import time
from PIL import Image

from app.config import settings
from app.utils.logging_config import log_stage

logger = logging.getLogger(__name__)


class ClipEvaluationService:
    """Computes OpenCLIP cosine similarity between a generated image and text prompt."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._model = None
        self._preprocess = None
        self._tokenizer = None
        self._device = "cpu"
        self._load_error: str | None = None

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def load_error(self) -> str | None:
        return self._load_error

    def _ensure_loaded(self) -> bool:
        if not settings.enable_clip_eval:
            return False
        if self._model is not None:
            return True
        if self._load_error is not None:
            return False

        with self._lock:
            if self._model is not None:
                return True
            if self._load_error is not None:
                return False

            load_start = time.perf_counter()
            try:
                import open_clip
                import torch

                if settings.device == "cuda" and torch.cuda.is_available():
                    device = "cuda"
                elif settings.device == "auto" and torch.cuda.is_available():
                    device = "cuda"
                else:
                    device = "cpu"

                log_stage(
                    logger,
                    stage="OPENCLIP",
                    message="Loading OpenCLIP model",
                    model=settings.clip_model_name,
                    pretrained=settings.clip_pretrained,
                    device=device.upper(),
                )
                model, _, preprocess = open_clip.create_model_and_transforms(
                    settings.clip_model_name,
                    pretrained=settings.clip_pretrained,
                    device=device,
                )
                model.eval()
                tokenizer = open_clip.get_tokenizer(settings.clip_model_name)

                self._model = model
                self._preprocess = preprocess
                self._tokenizer = tokenizer
                self._device = device
                log_stage(
                    logger,
                    stage="OPENCLIP",
                    message="OpenCLIP model loaded",
                    model=settings.clip_model_name,
                    device=device.upper(),
                    duration_s=round(time.perf_counter() - load_start, 3),
                )
                return True
            except Exception as exc:
                self._load_error = str(exc)
                log_stage(
                    logger,
                    stage="OPENCLIP",
                    message="OpenCLIP model load failed; similarity unavailable",
                    level=logging.ERROR,
                    exc_info=True,
                    model=settings.clip_model_name,
                    duration_s=round(time.perf_counter() - load_start, 3),
                )
                return False

    def compute_similarity(self, image: Image.Image, text: str) -> float | None:
        """Return cosine similarity in [-1, 1], or None if CLIP is unavailable."""
        if not settings.enable_clip_eval:
            return None
        if not self._ensure_loaded():
            return None

        score_start = time.perf_counter()
        try:
            import torch

            image_tensor = self._preprocess(image.convert("RGB")).unsqueeze(0).to(self._device)
            text_tokens = self._tokenizer([text]).to(self._device)

            with self._lock, torch.no_grad():
                image_features = self._model.encode_image(image_tensor)
                text_features = self._model.encode_text(text_tokens)

                image_features = image_features / image_features.norm(dim=-1, keepdim=True)
                text_features = text_features / text_features.norm(dim=-1, keepdim=True)

                similarity = (image_features @ text_features.T).item()

            score = round(float(similarity), 4)
            log_stage(
                logger,
                stage="OPENCLIP",
                message="OpenCLIP image-text similarity scored",
                score=score,
                device=self._device.upper(),
                duration_s=round(time.perf_counter() - score_start, 3),
            )
            return score
        except Exception:
            log_stage(
                logger,
                stage="OPENCLIP",
                message="Failed to compute OpenCLIP similarity",
                level=logging.ERROR,
                exc_info=True,
                duration_s=round(time.perf_counter() - score_start, 3),
            )
            return None


clip_service = ClipEvaluationService()
