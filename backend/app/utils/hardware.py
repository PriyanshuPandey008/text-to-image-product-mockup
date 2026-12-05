import logging
import platform
from typing import Any

from app.utils.logging_config import log_stage


def collect_hardware_info(selected_device: str = "cpu") -> dict[str, Any]:
    """Collect CPU, RAM, PyTorch, and optional CUDA GPU diagnostics accurately."""
    info: dict[str, Any] = {
        "device_selected": selected_device.upper(),
        "acceleration": "CPU only",
        "torch_version": "unavailable",
        "cuda_available": False,
        "cuda_version": None,
        "cpu_processor": platform.processor() or platform.machine() or "unknown",
        "cpu_physical_cores": None,
        "cpu_logical_threads": None,
        "torch_cpu_threads": None,
        "ram_total_gb": None,
        "ram_available_gb": None,
        "ram_used_percent": None,
        "gpu_name": None,
        "vram_gb": None,
    }

    try:
        import psutil

        vm = psutil.virtual_memory()
        info["cpu_physical_cores"] = psutil.cpu_count(logical=False)
        info["cpu_logical_threads"] = psutil.cpu_count(logical=True)
        info["ram_total_gb"] = round(vm.total / (1024**3), 2)
        info["ram_available_gb"] = round(vm.available / (1024**3), 2)
        info["ram_used_percent"] = round(vm.percent, 1)
    except Exception:
        pass

    try:
        import torch

        cuda_available = bool(torch.cuda.is_available())
        info["torch_version"] = torch.__version__
        info["cuda_available"] = cuda_available
        info["cuda_version"] = getattr(torch.version, "cuda", None)
        info["torch_cpu_threads"] = torch.get_num_threads()

        if cuda_available:
            props = torch.cuda.get_device_properties(0)
            info["gpu_name"] = props.name
            info["vram_gb"] = round(props.total_memory / (1024**3), 2)

        if selected_device.lower() == "cuda" and cuda_available:
            info["acceleration"] = "CUDA GPU"
        elif cuda_available:
            info["acceleration"] = "CPU only (CUDA available but CPU selected)"
        else:
            info["acceleration"] = "CPU only (CUDA unavailable)"
    except Exception:
        pass

    return info


def log_hardware_info(
    logger: logging.Logger,
    selected_device: str,
    stage: str = "HARDWARE",
    request_id: str | None = None,
) -> dict[str, Any]:
    """Log accurate hardware capabilities without claiming GPU acceleration on CPU."""
    hw = collect_hardware_info(selected_device=selected_device)
    log_stage(
        logger,
        stage=stage,
        message="Hardware status",
        request_id=request_id,
        device=hw["device_selected"],
        acceleration=hw["acceleration"],
        torch_version=hw["torch_version"],
        cuda_available=hw["cuda_available"],
        cpu=hw["cpu_processor"],
        cpu_cores=hw["cpu_physical_cores"],
        cpu_threads=hw["cpu_logical_threads"],
        torch_threads=hw["torch_cpu_threads"],
        ram_available_gb=hw["ram_available_gb"],
        ram_total_gb=hw["ram_total_gb"],
        ram_used_pct=hw["ram_used_percent"],
        gpu_name=hw["gpu_name"],
        vram_gb=hw["vram_gb"],
    )
    return hw
