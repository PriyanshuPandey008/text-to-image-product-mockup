# 🎨 Text-to-Image Product Mockup Generator (Mockup AI Studio)

### Turning natural-language ideas into visual product concepts with Generative AI

A multimodal AI project and full-stack web application exploring how text-to-image diffusion models transform product descriptions into studio-style visual mockups. Starting from a pretrained **Stable Diffusion v1.5** baseline, the project evolved into **Mockup AI Studio** powered by **Stable Diffusion XL (SDXL Base 1.0)**, a **Rank-16 Product LoRA** trained on Kaggle, **Qwen 2.5** prompt enhancement, and **OpenCLIP** image-text similarity evaluation.

> **Project status:** 🚀 Active — full-stack web application (**Mockup AI Studio** with React + FastAPI), **SDXL Base 1.0** + `sdxl-vae-fp16-fix` inference, **Rank-16 SDXL Product LoRA** (`pytorch_lora_weights.safetensors` verified via SHA-256), **Qwen/Qwen2.5-0.5B-Instruct** prompt enhancement, and **OpenCLIP (`ViT-B-32`)** similarity evaluation are implemented and benchmarked.

---

## ✨ Project Vision

Imagine describing a product in a sentence and getting a studio-style visual concept with consistent lighting, framing, and surface presentation.

For example:

- 🎧 *"Minimal black wireless headphones on a clean studio background."*
- 🧴 *"A premium amber perfume bottle with elegant minimalist packaging."*
- 🥤 *"A reusable stainless-steel water bottle with a modern, matte finish."*

The goal is to explore a complete end-to-end workflow that turns natural-language descriptions into visual starting points for product ideation, concept exploration, and mockup creation.

**Note:** Generated images are AI-created concepts, not guaranteed production-ready product designs.

---

## 🎯 Project Objectives

- Prepare, validate, and curate product-focused subsets from the COCO Captions dataset.
- Establish a baseline text-to-image generation pipeline and evaluation rubric.
- Adapt **SDXL Base 1.0** for studio product mockup generation using **LoRA** fine-tuning on GPU.
- Enhance user prompts cleanly using **Qwen 2.5** (or external LLM / safe deterministic fallback) while preserving exact product attributes.
- Evaluate generated images using **OpenCLIP** image-text cosine similarity and human feedback.
- Build a full-stack web studio (**React + Vite** frontend and **FastAPI** backend) with live progress tracking, gallery persistence, and model diagnostics.

---

## 🤖 Models & Pipeline

### 1. Current Studio Model — SDXL Base 1.0 + Trained Product LoRA

- **Base Model:** [`stabilityai/stable-diffusion-xl-base-1.0`](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0) (`StableDiffusionXLPipeline`)
- **VAE Model:** [`madebyollin/sdxl-vae-fp16-fix`](https://huggingface.co/madebyollin/sdxl-vae-fp16-fix)
- **Product LoRA Adapter:** Diffusers SDXL LoRA (`models/sdxl_product_lora/pytorch_lora_weights.safetensors`, Rank `16`, `1,120` tensor keys, SHA-256 verified)
- **Prompt Enhancer:** [`Qwen/Qwen2.5-0.5B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) (with optional OpenAI-compatible LLM API override and deterministic local fallback)
- **Similarity Evaluator:** OpenCLIP `ViT-B-32` (`laion2b_s34b_b79k`)

| Parameter | Configuration |
|---|---|
| Base diffusion model | `stabilityai/stable-diffusion-xl-base-1.0` |
| VAE | `madebyollin/sdxl-vae-fp16-fix` |
| LoRA architecture & rank | Diffusers SDXL LoRA, Rank `16` |
| LoRA training dataset | `COCO_Product_Curated` (`90,602` training records on Kaggle) |
| LoRA training setup | `640 × 640` resolution, `1,500` steps, `lr=0.0001`, seed `42`, Tesla T4 (`0.832` hrs) |
| Inference resolution | `1024 × 1024` standard (`640 × 640` fast mode) across 5 aspect ratios |
| Recommended inference settings | `30` steps, guidance scale `6.0`, LoRA scale `0.85` |
| Precision | `float16` on CUDA GPU; `bfloat16` (or `float32`) on CPU |
| Evaluation | OpenCLIP `ViT-B-32` (`laion2b_s34b_b79k`) cosine similarity + human ratings |

> **Important:** The LoRA adapter (`pytorch_lora_weights.safetensors`) is not a standalone image-generation model—it must be loaded with `stabilityai/stable-diffusion-xl-base-1.0` (the backend enforces this check automatically).

**Research paper:** [SDXL: Improving Latent Diffusion Models for High-Resolution Image Synthesis](https://arxiv.org/abs/2307.01952)

**Model license:** Review the [SDXL Base 1.0 license](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0) and [Qwen 2.5 license](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) before redistributing models or generated outputs.

### 2. Initial Baseline Model — Stable Diffusion v1.5 (Phase 1)

Before upgrading to SDXL, an initial baseline was built using [`stable-diffusion-v1-5/stable-diffusion-v1-5`](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5) on a Google Colab Tesla T4 GPU (`512 × 512` resolution, `25` inference steps, guidance scale `7.5`, seeds `42` and `100–104`), providing the reference benchmark for prompt adherence and product quality.

---

## 🧠 How It Works

```text
Natural-Language Product Description + Studio Controls
(Category, Color, Material, Style, Background, Lighting, Camera Angle)
          │
          ▼
Prompt Enhancement & Attribute Guard
(Optional LLM API -> Qwen/Qwen2.5-0.5B-Instruct -> Deterministic Local Fallback)
          │
          ▼
SDXL Base 1.0 + sdxl-vae-fp16-fix + Product LoRA (Rank 16, Scale 0.85)
          │
          ▼
Generated PNG Product Mockup(s) + Metadata JSON
          │
          ▼
OpenCLIP (ViT-B-32) Image-Text Similarity Evaluation & Studio Gallery
```

---

## 🛠️ Technology Stack

| Area | Technologies |
|---|---|
| Generative AI | Stable Diffusion XL (`SDXL Base 1.0`), `sdxl-vae-fp16-fix`, Diffusers Product LoRA (Rank 16), Stable Diffusion v1.5 (initial baseline) |
| Prompt Engineering | `Qwen/Qwen2.5-0.5B-Instruct`, optional OpenAI-compatible LLM API, rule-based fallback with attribute preservation |
| Deep Learning | PyTorch, Hugging Face Diffusers, Transformers, Accelerate, PEFT, Safetensors |
| Evaluation | OpenCLIP (`ViT-B-32`, `laion2b_s34b_b79k`), CLIP image-text cosine similarity, human evaluation |
| Data Processing | Python, Pillow, NumPy, COCO Captions (`COCO_Product_Curated`) |
| Training Environment | Kaggle GPU (`Tesla T4`), Google Colab (`Tesla T4`) |
| Backend | FastAPI, Uvicorn, Pydantic / `pydantic-settings`, HTTPX, `psutil`, Python-Multipart |
| Frontend | React.js (`18`), Vite (`7`), CSS3, Axios, React Router (`7`), Lucide React |
| Testing & Tooling | Pytest, ESLint, Git, GitHub |

---

## 📊 Current Progress & Benchmarks

### 1. Dataset Preparation (COCO Captions)

- Audited the COCO 2017 Captions dataset (`118,287` train images / `591,753` captions; `5,000` validation images / `25,014` captions; `0` missing files).
- Created a reproducible subset (`1,000` training images / `5,006` captions and `100` validation images / `502` captions, seed `42`).
- Built dataset verification, quality analysis, keyword-based product candidate discovery, labeling, and visual review gallery scripts.
- Curated `90,602` product-focused training records (`COCO_Product_Curated`) on Kaggle for SDXL LoRA fine-tuning.

**Dataset limitation:** COCO Captions contains general everyday scenes rather than clean studio product photography, and early keyword matching produced false positives on cluttered backgrounds.

### 2. Phase 1 Baseline (Stable Diffusion v1.5)

- Five generated images (`512 × 512`, `25` steps, CFG `7.5`) were evaluated on a 1–5 human rubric and with OpenCLIP:

| Evaluation dimension | Average rating |
|---|---:|
| Object recognizability | 4.6/5 |
| Prompt adherence | 2.8/5 |
| Composition | 3.6/5 |
| Visual quality | 3.8/5 |

- Preliminary OpenCLIP mean image-text cosine similarity across the 5 prompts: **0.3023**.

### 3. SDXL Base 1.0 vs. Product LoRA Benchmark (Kaggle)

Trained a Rank-16 SDXL Product LoRA (`1,500` steps at `640 × 640`, `lr=0.0001`, Tesla T4 GPU) and benchmarked **Base SDXL 1.0** vs. **SDXL + Product LoRA** (`lora_scale=0.85`, `1024 × 1024`, `30` inference steps) across five standardized studio product prompts:

| Product | Seed | Base SDXL CLIP Cosine | SDXL + LoRA CLIP Cosine | Difference |
|---|---:|---:|---:|---:|
| `headphones` | 100 | 0.2890 | 0.2925 | +0.0034 |
| `perfume` | 101 | 0.3332 | 0.3393 | +0.0061 |
| `wristwatch` | 102 | 0.3204 | 0.3385 | +0.0182 |
| `sports_shoe` | 103 | 0.3220 | 0.3392 | +0.0172 |
| `water_bottle` | 104 | 0.3681 | 0.3423 | -0.0258 |

These are small-sample exploratory benchmarks; CLIP cosine similarity measures text-image alignment rather than overall commercial aesthetics.

---

## 🖼️ Galleries & Visual Artifacts

- **COCO subset review gallery:** [`data/processed/coco_subset/review_gallery.jpg`](data/processed/coco_subset/review_gallery.jpg) *(excluded from Git; generated locally)*
- **Product candidate review gallery:** [`data/processed/product_candidates/candidate_review_gallery.jpg`](data/processed/product_candidates/candidate_review_gallery.jpg)
- **SDXL Base vs. Product LoRA comparison gallery:** [`models/sdxl_product_lora/sdxl_base_vs_lora_gallery.png`](models/sdxl_product_lora/sdxl_base_vs_lora_gallery.png)
- **SDXL CLIP comparison chart:** [`models/sdxl_product_lora/sdxl_clip_comparison.png`](models/sdxl_product_lora/sdxl_clip_comparison.png)
- **Example SDXL + LoRA generation:** [`models/sdxl_product_lora/example_luxury_glass_hourglass.png`](models/sdxl_product_lora/example_luxury_glass_hourglass.png)

---

## 🔬 Project Checklist

- [x] Inspect the COCO Captions dataset and prepare reproducible train/val subsets.
- [x] Build product-candidate discovery, labeling, and visual gallery scripts.
- [x] Establish a pretrained Stable Diffusion v1.5 baseline and preliminary human/CLIP evaluations.
- [x] Train an **SDXL Base 1.0 Product LoRA** (Rank 16) on Kaggle GPU and benchmark Base vs. LoRA outputs.
- [x] Develop the FastAPI inference backend with SDXL + LoRA, Qwen 2.5 prompt enhancement, OpenCLIP evaluation, and live step-progress tracking.
- [x] Build the 4-page React web studio (`/`, `/work`, `/gallery`, `/models`).
- [x] Add backend API and read-only LoRA checkpoint inspector tests (`pytest`).
- [ ] Curate cleaner studio-only product training data and train longer at native `1024 × 1024` resolution.
- [ ] Deploy inference on a dedicated GPU backend or switch local fallback to a lightweight/distilled model for fast CPU previews.

---

## 🏗️ Web Application Architecture

```text
React Frontend (Vite, Port 5173)
  ├── /          -> Home page (Hero, architecture overview & Kaggle benchmark presets)
  ├── /work      -> Studio Workspace (8 categories, color, material, style, background,
  │                 lighting, camera angle, 5 aspect ratios, standard/fast mode,
  │                 LoRA/steps/CFG/seed controls, prompt preview & live step progress)
  ├── /gallery   -> Studio Creations (saved PNGs + metadata) & Kaggle Base vs. LoRA tab
  └── /models    -> Model & Runtime Diagnostics (SDXL, LoRA SHA-256, Qwen, CLIP, CPU/GPU/RAM & warmup)
        │
        ▼ (Axios HTTP JSON + Vite Proxy)
FastAPI Backend (Uvicorn, Port 8000)
  ├── GET  /health                        -> Service health, output dir & LoRA check
  ├── GET  /api/model-info                -> Base SDXL, VAE, LoRA, Qwen, CLIP & hardware diagnostics
  ├── POST /api/model-load                -> Preload SDXL + Product LoRA into memory
  ├── POST /api/enhance-prompt            -> Preview prompt enhancement (LLM / Qwen 2.5 / local fallback)
  ├── POST /api/generate                  -> Prompt enhance -> SDXL + LoRA -> PNG/JSON -> OpenCLIP score
  ├── GET  /api/generate-progress/{id}    -> Real-time step-by-step diffusion progress snapshot
  ├── GET  /api/gallery                   -> Saved local studio mockups and metadata
  ├── GET  /api/kaggle-showcase           -> Kaggle LoRA config, benchmarks & comparison assets
  ├── GET  /outputs/<file>                -> Generated PNG product mockups
  └── GET  /kaggle-artifacts/<file>       -> Static Kaggle Base vs. LoRA showcase images
```

---

## 📁 Repository Structure

```text
text-to-image-product-mockup/
├── backend/
│   ├── app/
│   │   ├── api/                 # FastAPI endpoints & static artifact/output handlers
│   │   ├── schemas/             # Pydantic schemas, 8 categories & 5 aspect ratios
│   │   ├── services/            # SDXL+LoRA diffusion, Qwen prompt enhancer, OpenCLIP, progress tracker
│   │   ├── utils/               # Logging, hardware diagnostics & read-only LoRA inspector
│   │   ├── config.py            # Environment-driven configuration
│   │   └── main.py              # FastAPI app entrypoint, CORS & static mounts
│   ├── tests/                   # Pytest unit & FastAPI TestClient suites
│   ├── .env.example             # Backend environment variable template
│   ├── pytest.ini
│   └── requirements.txt
├── data/
│   └── processed/
│       ├── coco_subset/         # Subset manifest, captions JSON & quality reports
│       └── product_candidates/  # Candidate metadata & review gallery
├── docs/
│   └── data_preparation.md
├── frontend/
│   ├── src/
│   │   ├── assets/              # Sample mockup illustration
│   │   ├── components/          # Navigation bar
│   │   ├── pages/               # Home, Work, Gallery, and ModelInfo pages
│   │   ├── services/            # Axios API client
│   │   ├── App.jsx
│   │   ├── index.css
│   │   └── main.jsx
│   ├── .env.example             # Frontend environment variable template
│   ├── eslint.config.js
│   ├── package.json
│   └── vite.config.js           # Dev server & API proxy configuration
├── models/
│   └── sdxl_product_lora/       # Manifest, training_config.json, SHA256SUMS.txt,
│                                # CLIP CSV/chart & Base vs. LoRA galleries
│                                # (place pytorch_lora_weights.safetensors here locally)
├── scripts/
├── tests/
├── training/
│   ├── artifacts/
│   ├── configs/
│   ├── experiments/
│   ├── notebooks/               # Kaggle / Colab notebooks
│   └── src/
│       ├── data/                # COCO subsetting, verification & candidate scripts
│       ├── evaluation/
│       ├── models/
│       └── training/
├── .gitignore
└── README.md
```

Large model weights (`*.safetensors`, `*.pt`, `*.bin`), datasets/archives, generated outputs (`backend/outputs/`), logs (`backend/logs/`), `node_modules/`, `dist/`, `.env` files, and virtual environments are excluded from Git.

---

## 🚀 Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/PriyanshuPandey008/text-to-image-product-mockup.git
cd text-to-image-product-mockup
```

### 2. Backend Setup (FastAPI + SDXL + LoRA + Qwen 2.5 + OpenCLIP)

Create and activate a Python 3.10+ virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install backend dependencies:

```powershell
pip install -r backend\requirements.txt
```

Copy `backend/.env.example` to `backend/.env`:

```powershell
Copy-Item backend\.env.example backend\.env
```

Key environment variables in `backend/.env`:
- `BASE_MODEL_ID`: `stabilityai/stable-diffusion-xl-base-1.0`
- `VAE_MODEL_ID`: `madebyollin/sdxl-vae-fp16-fix`
- `DEVICE`: `auto`, `cuda`, or `cpu`
- `LORA_CHECKPOINT_PATH`: `models/sdxl_product_lora/pytorch_lora_weights.safetensors` (verifies architecture and `SHA256SUMS.txt` automatically; falls back to Base SDXL if missing)
- `LORA_SCALE`: `0.85`
- `ENABLE_QWEN_PROMPT_ENHANCER`: `true` (`Qwen/Qwen2.5-0.5B-Instruct`)
- `ENABLE_CLIP_EVAL`: `true` (`ViT-B-32` / `laion2b_s34b_b79k`)
- `LLM_API_KEY` / `LLM_API_URL`: Optional OpenAI-compatible endpoint for prompt enhancement

Run the backend server from the repository root (or `backend/`):

```powershell
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --app-dir backend
```

### 3. Frontend Setup (React + Vite)

Copy `frontend/.env.example` to `frontend/.env`:

```powershell
Copy-Item frontend\.env.example frontend\.env
```

Install dependencies and start the Vite dev server:

```powershell
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173` in your browser (Swagger API docs are available at `http://localhost:8000/docs`).

### 4. Running Tests & Linting

Backend tests (`pytest` + FastAPI `TestClient`):

```powershell
cd backend
pytest
```

Frontend lint & production build:

```powershell
cd frontend
npm run lint
npm run build
```

### 5. Hardware & GPU Note

Running **SDXL Base 1.0** (+ Qwen 2.5 + OpenCLIP) on a **CPU-only** system is intended only as a diagnostic fallback—SDXL requires tens of minutes per denoising step on CPU and high system RAM. For interactive generation and LoRA training, run the backend on a **CUDA GPU** (12+ GB VRAM recommended, or Kaggle/Colab Tesla T4). Place your exported `pytorch_lora_weights.safetensors` into `models/sdxl_product_lora/` and verify it against `SHA256SUMS.txt`.

---

## ⚠️ Limitations

- **CPU inference latency:** SDXL Base 1.0 is far too compute- and memory-intensive for real-time local CPU inference when a CUDA GPU is unavailable.
- **LoRA training constraints:** The current Product LoRA was trained at `640 × 640` for `1,500` steps across `90,602` records on a Tesla T4, yielding modest gains on some products (`+0.0034` to `+0.0182`) and a slight drop on `water_bottle` (`-0.0258`).
- **Dataset domain gap:** COCO Captions reflects general real-world scenes rather than studio product photography; keyword filtering can also introduce noisy matches.
- **Small-LLM prompt enhancement:** `Qwen/Qwen2.5-0.5B-Instruct` adds memory overhead and can drop product attributes, so an explicit validation guard and deterministic fallback are required.
- **CLIP alignment metric:** OpenCLIP cosine similarity evaluates text-image alignment, not commercial realism or design utility.

---

## 📚 References

1. Podell et al., [SDXL: Improving Latent Diffusion Models for High-Resolution Image Synthesis](https://arxiv.org/abs/2307.01952), 2023.
2. Rombach et al., [High-Resolution Image Synthesis with Latent Diffusion Models](https://arxiv.org/abs/2112.10752), CVPR 2022.
3. [Stable Diffusion XL Base 1.0 — Hugging Face Model Card](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0).
4. [Qwen2.5-0.5B-Instruct — Hugging Face Model Card](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct).
5. [COCO Dataset](https://cocodataset.org/).
6. [Hugging Face Diffusers Documentation](https://huggingface.co/docs/diffusers/index).
7. [OpenCLIP](https://github.com/mlfoundations/open_clip).

---

## 👨‍💻 Author

**Priyanshu Pandey**

B.Tech Computer Science & Engineering (AI/ML)

GitHub: [@PriyanshuPandey008](https://github.com/PriyanshuPandey008)

---

*Built as an exploration of generative AI, diffusion models, LoRA adaptation, and product-focused image generation.*
