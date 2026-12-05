from contextlib import asynccontextmanager
import logging
import time
import uuid

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from app.api.routes import router
from app.config import settings
from app.services.diffusion_service import diffusion_service
from app.utils.hardware import log_hardware_info
from app.utils.logging_config import log_stage, setup_logging

log_file_path = setup_logging(
    log_file=settings.get_log_file_path(),
    max_bytes=settings.log_max_bytes,
    backup_count=settings.log_backup_count,
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    output_dir = settings.get_output_dir()
    output_dir.mkdir(parents=True, exist_ok=True)
    log_file_path.parent.mkdir(parents=True, exist_ok=True)

    lora_path = settings.get_lora_path()
    log_stage(
        logger,
        stage="STARTUP",
        message=f"{settings.app_name} starting up",
        outputs_dir=str(output_dir),
        log_file=str(log_file_path),
        base_model=settings.base_model_id,
        vae_model=settings.vae_model_id,
        lora_configured=lora_path is not None,
        lora_path=str(lora_path) if lora_path else "",
        qwen_enabled=settings.enable_qwen_prompt_enhancer,
        clip_enabled=settings.enable_clip_eval,
    )
    log_hardware_info(
        logger,
        selected_device=diffusion_service.resolve_device(),
        stage="STARTUP",
    )
    yield
    log_stage(
        logger,
        stage="SHUTDOWN",
        message=f"{settings.app_name} shutting down",
    )


def create_app() -> FastAPI:
    output_dir = settings.get_output_dir()
    output_dir.mkdir(parents=True, exist_ok=True)

    app = FastAPI(
        title=settings.app_name,
        version="2.0.0",
        description=(
            "Backend API for generating AI product mockups with SDXL Base 1.0, "
            "a trained Product LoRA adapter, Qwen prompt enhancement, and OpenCLIP evaluation."
        ),
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.get_cors_origin_list(),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def log_generation_arrival(request: Request, call_next):
        if request.method == "POST" and request.url.path == "/api/generate":
            req_id = request.headers.get("X-Request-ID", "").strip() or uuid.uuid4().hex[:12]
            request.state.request_id = req_id
            request.state.request_start = time.perf_counter()
            client_host = request.client.host if request.client else "unknown"
            log_stage(
                logger,
                stage="API",
                message="API generation request received",
                request_id=req_id,
                method=request.method,
                path=request.url.path,
                client=client_host,
            )
        return await call_next(request)

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(request: Request, exc: RequestValidationError):
        req_id = getattr(request.state, "request_id", None)
        error_summary = "; ".join(
            f"{'.'.join(str(loc) for loc in err.get('loc', []))}: {err.get('msg', 'invalid')}"
            for err in exc.errors()
        )
        log_stage(
            logger,
            stage="VALIDATION",
            message="Request validation failed",
            level=logging.ERROR,
            request_id=req_id,
            path=request.url.path,
            details=error_summary,
        )
        return JSONResponse(status_code=422, content={"detail": exc.errors()})

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception):
        req_id = getattr(request.state, "request_id", None)
        log_stage(
            logger,
            stage="API_ERROR",
            message=f"Unhandled server error: {exc}",
            level=logging.ERROR,
            exc_info=True,
            request_id=req_id,
            path=request.url.path,
        )
        return JSONResponse(
            status_code=500,
            content={"detail": f"[API_ERROR] {exc}"},
        )

    app.mount("/outputs", StaticFiles(directory=str(output_dir)), name="outputs")

    kaggle_dir = settings.get_kaggle_artifacts_dir()
    if kaggle_dir.is_dir():
        app.mount(
            "/kaggle-artifacts",
            StaticFiles(directory=str(kaggle_dir)),
            name="kaggle-artifacts",
        )

    app.include_router(router)
    return app


app = create_app()
