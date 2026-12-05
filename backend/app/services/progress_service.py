from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import threading
import time
from typing import Any


@dataclass
class GenerationProgressState:
    """Real-time progress snapshot for an active or recently finished generation job."""

    request_id: str
    status: str = "starting"
    stage: str = "API"
    message: str = "Initializing request..."
    current_image: int = 0
    total_images: int = 1
    current_step: int = 0
    total_steps: int = 0
    elapsed_seconds: float = 0.0
    estimated_remaining_seconds: float | None = None
    last_step_seconds: float | None = None
    device: str = ""
    timings: dict[str, float] = field(default_factory=dict)
    error: str | None = None
    updated_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class GenerationProgressService:
    """Thread-safe store tracking real backend progress per generation request."""

    def __init__(self, max_entries: int = 50) -> None:
        self._lock = threading.Lock()
        self._max_entries = max_entries
        self._jobs: dict[str, GenerationProgressState] = {}
        self._started_at: dict[str, float] = {}

    @staticmethod
    def _now_iso() -> str:
        return datetime.now(timezone.utc).isoformat()

    def _prune_if_needed(self) -> None:
        if len(self._jobs) <= self._max_entries:
            return
        oldest_key = next(iter(self._jobs))
        self._jobs.pop(oldest_key, None)
        self._started_at.pop(oldest_key, None)

    def start_job(
        self,
        request_id: str,
        total_images: int,
        total_steps: int,
        device: str,
        started_at: float | None = None,
    ) -> None:
        t0 = started_at if started_at is not None else time.perf_counter()
        with self._lock:
            self._started_at[request_id] = t0
            self._jobs[request_id] = GenerationProgressState(
                request_id=request_id,
                status="running",
                stage="VALIDATION",
                message="Request validated. Preparing generation pipeline...",
                current_image=0,
                total_images=total_images,
                current_step=0,
                total_steps=total_steps,
                elapsed_seconds=0.0,
                device=device.upper(),
                updated_at=self._now_iso(),
            )
            self._prune_if_needed()

    def update_stage(
        self,
        request_id: str | None,
        stage: str,
        message: str,
        **extra: Any,
    ) -> None:
        if not request_id:
            return
        with self._lock:
            job = self._jobs.get(request_id)
            if job is None:
                return
            t0 = self._started_at.get(request_id, time.perf_counter())
            job.stage = stage
            job.message = message
            job.elapsed_seconds = round(time.perf_counter() - t0, 2)
            job.updated_at = self._now_iso()
            for key, value in extra.items():
                if hasattr(job, key):
                    setattr(job, key, value)

    def update_diffusion_step(
        self,
        request_id: str | None,
        image_index: int,
        total_images: int,
        step: int,
        total_steps: int,
        step_duration_seconds: float,
        diffusion_elapsed_seconds: float,
    ) -> None:
        if not request_id:
            return
        with self._lock:
            job = self._jobs.get(request_id)
            if job is None:
                return
            t0 = self._started_at.get(request_id, time.perf_counter())
            completed_total = ((image_index - 1) * total_steps) + step
            overall_steps = max(1, total_images * total_steps)
            remaining_steps = max(0, overall_steps - completed_total)
            avg_step = diffusion_elapsed_seconds / max(1, completed_total)

            if total_images > 1:
                msg = f"Generating image {image_index}/{total_images}: step {step}/{total_steps}..."
            else:
                msg = f"Generating image: step {step}/{total_steps}..."

            job.stage = "DIFFUSION"
            job.message = msg
            job.current_image = image_index
            job.total_images = total_images
            job.current_step = step
            job.total_steps = total_steps
            job.last_step_seconds = round(step_duration_seconds, 2)
            job.estimated_remaining_seconds = round(avg_step * remaining_steps, 1)
            job.elapsed_seconds = round(time.perf_counter() - t0, 2)
            job.updated_at = self._now_iso()

    def complete_job(
        self,
        request_id: str | None,
        timings: dict[str, float] | None = None,
    ) -> None:
        if not request_id:
            return
        with self._lock:
            job = self._jobs.get(request_id)
            if job is None:
                return
            t0 = self._started_at.get(request_id, time.perf_counter())
            job.status = "completed"
            job.stage = "COMPLETED"
            job.message = "Generation completed."
            job.estimated_remaining_seconds = 0.0
            job.elapsed_seconds = round(time.perf_counter() - t0, 2)
            if timings is not None:
                job.timings = dict(timings)
            job.updated_at = self._now_iso()

    def fail_job(
        self,
        request_id: str | None,
        stage: str,
        error: str,
        timings: dict[str, float] | None = None,
    ) -> None:
        if not request_id:
            return
        with self._lock:
            job = self._jobs.get(request_id)
            if job is None:
                return
            t0 = self._started_at.get(request_id, time.perf_counter())
            job.status = "failed"
            job.stage = stage
            job.message = f"Generation failed during {stage}."
            job.estimated_remaining_seconds = None
            job.error = error
            job.elapsed_seconds = round(time.perf_counter() - t0, 2)
            if timings is not None:
                job.timings = dict(timings)
            job.updated_at = self._now_iso()

    def get_progress(self, request_id: str) -> dict[str, Any] | None:
        with self._lock:
            job = self._jobs.get(request_id)
            if job is None:
                return None
            t0 = self._started_at.get(request_id)
            data = job.to_dict()
            if t0 is not None and job.status == "running":
                data["elapsed_seconds"] = round(time.perf_counter() - t0, 2)
            return data


progress_service = GenerationProgressService()
