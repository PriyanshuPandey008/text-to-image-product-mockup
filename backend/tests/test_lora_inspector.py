from pathlib import Path
from unittest.mock import patch

import pytest

from app.config import PROJECT_ROOT
from app.services.diffusion_service import DiffusionService
from app.services.prompt_service import (
    _preserves_user_attributes,
    enhance_prompt,
    enhance_prompt_locally,
)
from app.utils.lora_inspector import _classify_keys, inspect_lora_checkpoint


def test_local_prompt_enhancer_includes_product_and_studio_details():
    enhanced = enhance_prompt_locally(
        prompt="Matte black wireless earbuds",
        category="Electronics",
        style="Commercial Studio Photography",
        background="Warm Marble Surface",
        color="Matte Black",
        material="Anodized Aluminum",
        lighting="Soft Studio Key Light",
        camera_angle="Three-Quarter Front View",
    )
    assert "Matte black wireless earbuds" in enhanced
    assert "Anodized Aluminum" in enhanced
    assert "marble" in enhanced.lower()
    assert "key light" in enhanced.lower()


def test_enhance_prompt_falls_back_without_api_key_or_qwen():
    with (
        patch("app.services.prompt_service.settings.llm_api_key", ""),
        patch("app.services.prompt_service.settings.enable_qwen_prompt_enhancer", False),
    ):
        enhanced, method = enhance_prompt(
            prompt="Ceramic coffee mug",
            category="Kitchen and tableware",
            style="Clean E-commerce",
            background="Clean White Studio",
        )
    assert method == "local_fallback"
    assert "Ceramic coffee mug" in enhanced


def test_attribute_preservation_guard_rejects_dropped_color():
    assert _preserves_user_attributes(
        "A cobalt blue ceramic vase on a white marble table, studio lighting",
        prompt="Ceramic vase",
        color="Cobalt Blue",
        material="Ceramic",
    )
    assert not _preserves_user_attributes(
        "A wooden chair in a living room",
        prompt="Ceramic vase",
        color="Cobalt Blue",
        material="Ceramic",
    )


def test_inspect_missing_lora_checkpoint(tmp_path: Path):
    result = inspect_lora_checkpoint(tmp_path / "does_not_exist.safetensors")
    assert result.exists is False
    assert result.compatible is False
    assert result.format_type == "missing"


def test_classify_keys_recognizes_lora_and_rejects_full_unet():
    ok, fmt, _ = _classify_keys(["unet.down_blocks.0.attentions.0.to_q.lora_A.weight"])
    assert ok is True
    assert fmt == "peft_or_lora_ab"

    bad, bad_fmt, _ = _classify_keys(["down_blocks.0.resnets.0.conv1.weight"])
    assert bad is False
    assert bad_fmt == "full_model_weights"


def test_real_sdxl_lora_artifact_passes_manifest_and_sha256():
    lora_path = PROJECT_ROOT / "models" / "sdxl_product_lora" / "pytorch_lora_weights.safetensors"
    assert lora_path.is_file()
    result = inspect_lora_checkpoint(lora_path, verify_sha256=True)
    assert result.exists is True
    assert result.compatible is True
    assert result.sha256_verified is True
    assert result.architecture_hint == "sdxl"
    assert result.detected_rank == 16
    assert result.key_count == 1120
    assert result.manifest is not None
    assert result.manifest["base_model_id"] == "stabilityai/stable-diffusion-xl-base-1.0"
    assert result.training_config is not None
    assert result.training_config["lora_rank"] == 16


def test_diffusion_service_rejects_sd15_base_model():
    service = DiffusionService()
    with patch("app.services.diffusion_service.settings.base_model_id", "stable-diffusion-v1-5/stable-diffusion-v1-5"):
        with pytest.raises(ValueError, match="Stable Diffusion 1.5"):
            service._validate_sdxl_base_model()
