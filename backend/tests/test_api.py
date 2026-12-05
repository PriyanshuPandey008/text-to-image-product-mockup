from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi.testclient import TestClient
from PIL import Image

from app.main import app


client = TestClient(app)


def test_health_check():
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["output_dir_ready"] is True
    assert data["lora_configured"] is True


def test_model_info():
    response = client.get("/api/model-info")
    assert response.status_code == 200
    data = response.json()
    assert data["base_model_id"] == "stabilityai/stable-diffusion-xl-base-1.0"
    assert data["vae_model_id"] == "madebyollin/sdxl-vae-fp16-fix"
    assert data["pipeline_type"] == "StableDiffusionXLPipeline"
    assert data["default_resolution"] == "1024x1024"
    assert data["default_steps"] == 30
    assert data["default_guidance_scale"] == 6.0
    assert data["lora_configured"] is True
    assert data["lora_rank"] == 16
    assert data["lora_sha256_verified"] is True
    assert len(data["supported_categories"]) == 8
    assert "Appliances" in data["supported_categories"]


def test_kaggle_showcase_endpoint():
    response = client.get("/api/kaggle-showcase")
    assert response.status_code == 200
    data = response.json()
    assert data["available"] is True
    assert data["sha256_verified"] is True
    assert len(data["benchmarks"]) == 5
    assert data["example_hourglass_url"] == "/kaggle-artifacts/example_luxury_glass_hourglass.png"


def test_enhance_prompt_endpoint_fallback():
    with (
        patch("app.services.prompt_service.settings.llm_api_key", ""),
        patch("app.services.prompt_service.settings.enable_qwen_prompt_enhancer", False),
    ):
        response = client.post(
            "/api/enhance-prompt",
            json={
                "prompt": "Wireless matte black headphones",
                "category": "Electronics",
                "color": "Matte Black",
                "material": "Anodized Aluminum",
                "background": "Clean White Studio",
                "lighting": "Soft Studio Key Light",
                "camera_angle": "Three-Quarter Front View",
            },
        )
    assert response.status_code == 200
    data = response.json()
    assert data["original_prompt"] == "Wireless matte black headphones"
    assert data["enhancement_method"] == "local_fallback"
    assert "Anodized Aluminum" in data["enhanced_prompt"]


def test_generate_validation_rejects_short_prompt():
    response = client.post(
        "/api/generate",
        json={
            "prompt": "hi",
            "category": "Electronics",
            "style": "Commercial Studio Photography",
            "background": "Clean White Studio",
        },
    )
    assert response.status_code == 422


def test_generate_validation_rejects_invalid_category():
    response = client.post(
        "/api/generate",
        json={
            "prompt": "Wireless matte black headphones",
            "category": "Invalid Category",
            "style": "Commercial Studio Photography",
            "background": "Clean White Studio",
        },
    )
    assert response.status_code == 422


def test_generate_mockup_success(tmp_path: Path):
    sample_img = Image.new("RGB", (64, 64), color=(120, 80, 200))
    fake_output = SimpleNamespace(
        image=sample_img,
        filename="mockup_test.png",
        seed=42,
        generation_time_seconds=1.25,
        device="cpu",
        lora_applied=True,
        lora_status="Loaded SDXL Product LoRA (peft_or_lora_ab, rank 16, SHA-256 verified).",
        lora_scale=0.85,
        width=1024,
        height=1024,
        steps=30,
        guidance_scale=6.0,
        created_at="2026-11-27T09:00:00+00:00",
        items=[],
    )

    with (
        patch("app.api.routes.settings.enable_qwen_prompt_enhancer", False),
        patch("app.api.routes.settings.output_dir", str(tmp_path)),
        patch("app.api.routes.diffusion_service.generate", return_value=fake_output),
        patch("app.api.routes.clip_service.compute_similarity", return_value=0.3125),
    ):
        response = client.post(
            "/api/generate",
            json={
                "prompt": "Minimalist amber glass pendant lamp",
                "category": "Home decor",
                "color": "Amber",
                "material": "Blown Glass",
                "style": "Minimalist Editorial",
                "background": "Clean White Studio",
                "lighting": "Soft Studio Key Light",
                "camera_angle": "Three-Quarter Front View",
                "aspect_ratio": "1:1",
                "lora_scale": 0.85,
                "steps": 30,
                "guidance_scale": 6.0,
                "seed": 42,
            },
        )

    assert response.status_code == 200
    data = response.json()
    assert data["image_url"] == "/outputs/mockup_test.png"
    assert data["filename"] == "mockup_test.png"
    assert data["clip_similarity"] == 0.3125
    assert data["enhancement_method"] == "local_fallback"
    assert "Minimalist amber glass pendant lamp" in data["enhanced_prompt"]
    assert data["lora_applied"] is True
    assert data["lora_scale"] == 0.85
    assert data["width"] == 1024
    assert data["height"] == 1024


def test_gallery_endpoint_reads_outputs(tmp_path: Path):
    sample_img = Image.new("RGB", (32, 32), color=(40, 40, 40))
    img_path = tmp_path / "mockup_sample.png"
    sample_img.save(img_path)

    with patch("app.api.routes.settings.output_dir", str(tmp_path)):
        response = client.get("/api/gallery")

    assert response.status_code == 200
    data = response.json()
    assert data["total"] == 1
    assert data["items"][0]["filename"] == "mockup_sample.png"
