import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LOG_FILE = PROJECT_ROOT / "backend" / "logs" / "generation.log"

_SENSITIVE_KEY_PARTS = ("key", "token", "secret", "password", "auth", "credential")
_HANDLER_MARKER = "_mockup_ai_studio_handler"


class StageFormatter(logging.Formatter):
    """Formats every record as: YYYY-MM-DD HH:MM:SS | LEVEL | STAGE | message."""

    def format(self, record: logging.LogRecord) -> str:
        if not hasattr(record, "stage") or not record.stage:
            record.stage = record.name.rsplit(".", 1)[-1].upper()
        return super().format(record)


def _sanitize_value(key: str, value: Any) -> Any:
    lowered = key.lower()
    if any(part in lowered for part in _SENSITIVE_KEY_PARTS):
        return "[REDACTED]" if value else ""
    if isinstance(value, str):
        return " ".join(value.replace("|", "/").split())
    return value


def format_stage_message(message: str, **fields: Any) -> str:
    """Format a stage message with structured key=value context while redacting secrets."""
    parts = [message]
    for key, value in fields.items():
        if value is None:
            continue
        sanitized = _sanitize_value(key, value)
        if sanitized == "":
            continue
        parts.append(f"{key}={sanitized}")
    return " | ".join(parts)


def log_stage(
    logger: logging.Logger,
    stage: str,
    message: str,
    level: int = logging.INFO,
    exc_info: bool = False,
    **fields: Any,
) -> None:
    """Emit a timestamped, stage-tagged log line to console and rotating log file."""
    formatted = format_stage_message(message, **fields)
    logger.log(level, formatted, extra={"stage": stage}, exc_info=exc_info)


def setup_logging(
    level: int = logging.INFO,
    log_file: Path | str | None = None,
    max_bytes: int = 5 * 1024 * 1024,
    backup_count: int = 5,
) -> Path:
    """Configure real-time terminal and rotating file logging for the FastAPI backend."""
    resolved_log_file = Path(log_file) if log_file else DEFAULT_LOG_FILE
    resolved_log_file.parent.mkdir(parents=True, exist_ok=True)

    formatter = StageFormatter(
        fmt="%(asctime)s | %(levelname)s | %(stage)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    root_logger = logging.getLogger()
    if root_logger.level == logging.NOTSET or root_logger.level > level:
        root_logger.setLevel(level)

    has_console = any(
        getattr(h, _HANDLER_MARKER, None) == "console"
        for h in root_logger.handlers
    )
    if not has_console:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(level)
        console_handler.setFormatter(formatter)
        setattr(console_handler, _HANDLER_MARKER, "console")
        root_logger.addHandler(console_handler)

    target_resolved = str(resolved_log_file.resolve())
    has_file = any(
        getattr(h, _HANDLER_MARKER, None) == "file"
        and getattr(h, "baseFilename", "") == target_resolved
        for h in root_logger.handlers
    )
    if not has_file:
        file_handler = RotatingFileHandler(
            filename=target_resolved,
            maxBytes=max_bytes,
            backupCount=backup_count,
            encoding="utf-8",
        )
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        setattr(file_handler, _HANDLER_MARKER, "file")
        root_logger.addHandler(file_handler)

    return resolved_log_file
