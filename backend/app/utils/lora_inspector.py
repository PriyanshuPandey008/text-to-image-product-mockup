from dataclasses import dataclass, field
import hashlib
import json
import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class LoraInspectionResult:
    """Summary of a LoRA checkpoint inspection before loading into Diffusers."""

    exists: bool
    compatible: bool
    format_type: str
    key_count: int = 0
    sample_keys: list[str] = field(default_factory=list)
    message: str = ""
    architecture_hint: str = "unknown"
    detected_rank: int | None = None
    file_size_mb: float | None = None
    sha256_verified: bool | None = None
    sha256_actual: str | None = None
    sha256_expected: str | None = None
    manifest: dict[str, Any] | None = None
    training_config: dict[str, Any] | None = None


def _extract_state_dict(payload: Any) -> dict[str, Any]:
    """Extract tensor mapping from a raw checkpoint object."""
    if isinstance(payload, dict):
        for wrapper_key in ("state_dict", "model_state_dict", "lora_state_dict", "unet"):
            nested = payload.get(wrapper_key)
            if isinstance(nested, dict) and nested:
                return nested
        return payload
    return {}


def _classify_keys(keys: list[str]) -> tuple[bool, str, str]:
    """Inspect state_dict key names to verify LoRA compatibility."""
    if not keys:
        return False, "empty", "Checkpoint contains no tensor keys."

    has_lora_ab = any(
        ("lora_A" in k or "lora_B" in k or "lora.down" in k or "lora.up" in k)
        for k in keys
    )
    has_diffusers_lora = any(
        ("to_q_lora" in k or "to_k_lora" in k or "to_v_lora" in k or "to_out_lora" in k or "lora_linear_layer" in k)
        for k in keys
    )
    has_kohya = any(k.startswith(("lora_unet_", "lora_te_")) for k in keys)

    if has_lora_ab or has_diffusers_lora or has_kohya:
        if has_kohya:
            fmt = "kohya_lora"
        elif has_diffusers_lora:
            fmt = "diffusers_lora"
        else:
            fmt = "peft_or_lora_ab"
        return True, fmt, f"Detected compatible LoRA weights ({fmt}, {len(keys)} keys)."

    if any(k.startswith(("down_blocks.", "up_blocks.", "mid_block.", "model.diffusion_model.")) for k in keys):
        return (
            False,
            "full_model_weights",
            "Checkpoint looks like full UNet/model weights rather than a LoRA adapter.",
        )

    return (
        False,
        "unknown",
        "State dict keys do not match recognized Diffusers, PEFT, or Kohya LoRA formats.",
    )


def _infer_architecture_from_keys(keys: list[str]) -> str:
    """Infer whether LoRA keys target SDXL or SD 1.5 based on transformer block structure."""
    if any(
        "transformer_blocks.1." in k
        or "down_blocks.2.attentions." in k
        or "up_blocks.0.attentions." in k
        or "add_embedding" in k
        or "conditioner.embedders.1" in k
        for k in keys
    ):
        return "sdxl"
    if any("down_blocks.0.attentions." in k for k in keys):
        return "sd15"
    return "unknown"


def compute_file_sha256(file_path: Path) -> str:
    """Compute SHA-256 hex digest of a file without loading it completely into RAM."""
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().lower()


def read_sha256_sums(sums_path: Path) -> dict[str, str]:
    """Parse standard sha256sum formatted text file into {filename: expected_hex}."""
    entries: dict[str, str] = {}
    if not sums_path.is_file():
        return entries

    for raw_line in sums_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) >= 2:
            hex_hash = parts[0].strip().lower()
            filename = parts[-1].lstrip("*").strip()
            entries[Path(filename).name] = hex_hash
    return entries


def load_supporting_lora_metadata(
    checkpoint_path: Path,
    verify_sha256: bool = True,
) -> dict[str, Any]:
    """Read model_manifest.json, training_config.json, and verify SHA256SUMS.txt."""
    base_dir = checkpoint_path if checkpoint_path.is_dir() else checkpoint_path.parent
    manifest: dict[str, Any] | None = None
    training_config: dict[str, Any] | None = None

    manifest_path = base_dir / "model_manifest.json"
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning("Failed to parse %s: %s", manifest_path, exc)

    training_cfg_path = base_dir / "training_config.json"
    if training_cfg_path.is_file():
        try:
            training_config = json.loads(training_cfg_path.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning("Failed to parse %s: %s", training_cfg_path, exc)

    sha256_verified: bool | None = None
    sha256_actual: str | None = None
    sha256_expected: str | None = None

    sums_path = base_dir / "SHA256SUMS.txt"
    if verify_sha256 and checkpoint_path.is_file() and sums_path.is_file():
        sums = read_sha256_sums(sums_path)
        sha256_expected = sums.get(checkpoint_path.name)
        if sha256_expected:
            sha256_actual = compute_file_sha256(checkpoint_path)
            sha256_verified = sha256_actual == sha256_expected

    return {
        "manifest": manifest,
        "training_config": training_config,
        "sha256_verified": sha256_verified,
        "sha256_actual": sha256_actual,
        "sha256_expected": sha256_expected,
    }


def inspect_lora_checkpoint(
    checkpoint_path: Path,
    verify_sha256: bool = True,
) -> LoraInspectionResult:
    """
    Read-only inspection of a LoRA file or PEFT adapter directory.
    Reads manifest/training_config and verifies SHA256SUMS.txt when present.
    Never modifies or overwrites the checkpoint on disk.
    """
    if not checkpoint_path.exists():
        return LoraInspectionResult(
            exists=False,
            compatible=False,
            format_type="missing",
            message=f"LoRA checkpoint not found at {checkpoint_path}",
        )

    try:
        meta = load_supporting_lora_metadata(checkpoint_path, verify_sha256=verify_sha256)
        manifest = meta["manifest"]
        training_config = meta["training_config"]
        sha256_verified = meta["sha256_verified"]
        sha256_actual = meta["sha256_actual"]
        sha256_expected = meta["sha256_expected"]

        if sha256_verified is False:
            return LoraInspectionResult(
                exists=True,
                compatible=False,
                format_type="checksum_mismatch",
                file_size_mb=round(checkpoint_path.stat().st_size / (1024 * 1024), 2)
                if checkpoint_path.is_file()
                else None,
                sha256_verified=False,
                sha256_actual=sha256_actual,
                sha256_expected=sha256_expected,
                manifest=manifest,
                training_config=training_config,
                message=(
                    f"SHA-256 verification failed for {checkpoint_path.name}: "
                    f"expected {sha256_expected}, got {sha256_actual}."
                ),
            )

        # Case 1: PEFT directory containing adapter_config.json + adapter weights
        if checkpoint_path.is_dir():
            config_file = checkpoint_path / "adapter_config.json"
            if not config_file.exists():
                return LoraInspectionResult(
                    exists=True,
                    compatible=False,
                    format_type="directory_without_adapter_config",
                    manifest=manifest,
                    training_config=training_config,
                    message="Directory does not contain adapter_config.json.",
                )

            with config_file.open("r", encoding="utf-8") as f:
                adapter_cfg = json.load(f)

            peft_type = adapter_cfg.get("peft_type", "unknown")
            weight_candidates = [
                checkpoint_path / "adapter_model.safetensors",
                checkpoint_path / "adapter_model.bin",
                checkpoint_path / "pytorch_lora_weights.safetensors",
                checkpoint_path / "pytorch_lora_weights.bin",
            ]
            weight_file = next((p for p in weight_candidates if p.exists()), None)
            if weight_file is None:
                return LoraInspectionResult(
                    exists=True,
                    compatible=False,
                    format_type=f"peft_{peft_type}",
                    manifest=manifest,
                    training_config=training_config,
                    message="Found adapter_config.json, but no adapter weight file inside directory.",
                )

            inner = inspect_lora_checkpoint(weight_file, verify_sha256=verify_sha256)
            return LoraInspectionResult(
                exists=True,
                compatible=inner.compatible and str(peft_type).upper() == "LORA",
                format_type=f"peft_directory_{peft_type}",
                key_count=inner.key_count,
                sample_keys=inner.sample_keys,
                architecture_hint=inner.architecture_hint,
                detected_rank=inner.detected_rank,
                file_size_mb=inner.file_size_mb,
                sha256_verified=inner.sha256_verified,
                sha256_actual=inner.sha256_actual,
                sha256_expected=inner.sha256_expected,
                manifest=manifest or inner.manifest,
                training_config=training_config or inner.training_config,
                message=f"PEFT {peft_type} adapter directory: {inner.message}",
            )

        suffix = checkpoint_path.suffix.lower()
        file_size_mb = round(checkpoint_path.stat().st_size / (1024 * 1024), 2)

        # Case 2: Safetensors file
        if suffix == ".safetensors":
            from safetensors import safe_open

            detected_rank: int | None = None
            with safe_open(str(checkpoint_path), framework="pt", device="cpu") as f:
                keys = list(f.keys())
                for k in keys:
                    if k.endswith(".lora.down.weight") or k.endswith(".lora_A.weight"):
                        detected_rank = int(f.get_slice(k).get_shape()[0])
                        break

            compatible, fmt, msg = _classify_keys(keys)
            arch_hint = _infer_architecture_from_keys(keys)
            if manifest and "xl" in str(manifest.get("base_model_id", "")).lower():
                arch_hint = "sdxl"

            if detected_rank is None and manifest and isinstance(manifest.get("lora_rank"), int):
                detected_rank = manifest["lora_rank"]

            if sha256_verified:
                msg = f"{msg} SHA-256 verified."

            return LoraInspectionResult(
                exists=True,
                compatible=compatible,
                format_type=fmt,
                key_count=len(keys),
                sample_keys=keys[:6],
                message=msg,
                architecture_hint=arch_hint,
                detected_rank=detected_rank,
                file_size_mb=file_size_mb,
                sha256_verified=sha256_verified,
                sha256_actual=sha256_actual,
                sha256_expected=sha256_expected,
                manifest=manifest,
                training_config=training_config,
            )

        # Case 3: PyTorch .pt / .pth / .bin file
        if suffix in {".pt", ".pth", ".bin"}:
            import torch

            try:
                payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
            except Exception:
                payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

            state_dict = _extract_state_dict(payload)
            keys = [str(k) for k in state_dict.keys()]
            compatible, fmt, msg = _classify_keys(keys)
            arch_hint = _infer_architecture_from_keys(keys)
            return LoraInspectionResult(
                exists=True,
                compatible=compatible,
                format_type=fmt,
                key_count=len(keys),
                sample_keys=keys[:6],
                message=msg,
                architecture_hint=arch_hint,
                file_size_mb=file_size_mb,
                sha256_verified=sha256_verified,
                sha256_actual=sha256_actual,
                sha256_expected=sha256_expected,
                manifest=manifest,
                training_config=training_config,
            )

        return LoraInspectionResult(
            exists=True,
            compatible=False,
            format_type="unsupported_extension",
            file_size_mb=file_size_mb,
            manifest=manifest,
            training_config=training_config,
            message=f"Unsupported checkpoint extension '{suffix}'. Expected .safetensors, .pt, .pth, .bin, or PEFT folder.",
        )
    except Exception as exc:
        logger.exception("Failed to inspect LoRA checkpoint at %s", checkpoint_path)
        return LoraInspectionResult(
            exists=True,
            compatible=False,
            format_type="inspection_error",
            message=f"Could not inspect checkpoint: {exc}",
        )
