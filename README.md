# 🎨 Text-to-Image Product Mockup Generator

### Turning natural-language ideas into visual product concepts with Generative AI

A multimodal AI project exploring how text-to-image diffusion models can transform product descriptions into visual mockups. The project uses a pretrained Stable Diffusion pipeline as a baseline, with plans to adapt the model for product-focused generation and evaluate results using CLIP similarity and human feedback.

> **Project status:** 🚧 Active — full-stack web application (**Mockup AI Studio** with React + FastAPI), baseline Stable Diffusion v1.5 inference, prompt enhancement, and OpenCLIP similarity evaluation are implemented; LoRA fine-tuning from Kaggle/Colab is in progress.

---

## ✨ Project Vision

Imagine describing a product in a sentence and getting a visual concept in seconds.

For example:

- 🎧 *"Minimal black wireless headphones on a clean studio background."*
- 🧴 *"A premium amber perfume bottle with elegant minimalist packaging."*
- 🥤 *"A reusable stainless-steel water bottle with a modern, matte finish."*

The goal is to explore a workflow that turns these descriptions into useful visual starting points for product ideation, concept exploration, and mockup creation.

**Note:** Generated images are AI-created concepts, not guaranteed production-ready product designs.

---

## 🎯 Project Objectives

- Build a working text-to-image generation pipeline using a pretrained diffusion model.
- Prepare and investigate a manageable subset of COCO Captions data.
- Explore product-focused data selection and model adaptation using LoRA.
- Evaluate generated images using human ratings and CLIP-based text-image similarity.
- Develop a full-stack demo with a React frontend and FastAPI backend.
- Document experiments, limitations, and reproducible setup steps.

---

## 🤖 Pretrained Model

### Stable Diffusion v1.5

**Model:** [`stable-diffusion-v1-5/stable-diffusion-v1-5`](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5)

We use the pretrained **Stable Diffusion v1.5** text-to-image model as the baseline for our product mockup generation experiments. The model uses latent diffusion to generate images conditioned on natural-language prompts. It is loaded using Hugging Face Diffusers and run on a GPU-enabled Google Colab runtime.

**Baseline configuration**

| Parameter | Configuration |
|---|---|
| Model | Stable Diffusion v1.5 |
| Framework | PyTorch and Hugging Face Diffusers |
| Runtime | Google Colab |
| GPU | NVIDIA Tesla T4 |
| Image resolution | 512 × 512 pixels |
| Inference steps | 25 |
| Guidance scale | 7.5 |
| Random seeds | 42 for the initial experiment; 100–104 for the five-image gallery |
| Evaluation | Human ratings and OpenCLIP image-text cosine similarity |

The pretrained model is used for baseline inference. Product-focused LoRA fine-tuning is planned as a subsequent experiment.

**Research paper:** [High-Resolution Image Synthesis with Latent Diffusion Models — CVPR 2022](https://arxiv.org/abs/2112.10752)

**Model license:** Review the model's [license and usage conditions](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5) before using or redistributing generated outputs.

---

## 🧠 How It Works

```text
Natural-Language Prompt
          │
          ▼
Prompt Encoding
          │
          ▼
Stable Diffusion v1.5
          │
          ▼
AI-Generated Image
          │
          ▼
Evaluation
(CLIP Similarity + Human Ratings)
          │
          ▼
Future: Product-Focused Adaptation
and Interactive Web Application
```

The initial experiments establish a baseline before product-focused fine-tuning. This provides a reference point for comparing future improvements.

---

## 🛠️ Technology Stack

| Area | Technologies |
|---|---|
| Generative AI | Stable Diffusion 1.5, Latent Diffusion Models |
| Deep Learning | PyTorch, Hugging Face Diffusers, Transformers, Accelerate, PEFT, Safetensors |
| Evaluation | OpenCLIP (`ViT-B-32`), CLIP image-text cosine similarity, human evaluation |
| Data Processing | Python, Pillow, NumPy, COCO Captions |
| Training Direction | LoRA fine-tuning (Google Colab / Kaggle GPU) |
| Backend | FastAPI, Uvicorn, Pydantic, Python-Multipart |
| Frontend | React.js, Vite, CSS3, Axios, React Router, Lucide React |
| Testing & Tooling | Pytest, HTTPX, ESLint, Git, GitHub |

---

## 📊 Current Progress

### 1. Dataset Preparation

- Inspected the COCO Captions dataset.
- Created a reproducible subset containing 1,000 training images and 100 validation images.
- Verified image availability and generated dataset quality reports.
- Developed scripts to identify potential product-related image candidates.
- Generated visual review galleries and candidate metadata.

**Dataset limitation:** COCO Captions contains general everyday scenes, not a dedicated product-mockup dataset. Automatically selected candidates may include irrelevant images and require further filtering.

### 2. Stable Diffusion Baseline

- Loaded pretrained Stable Diffusion v1.5 in Google Colab using a Tesla T4 GPU.
- Generated an initial product-style image.
- Created a five-prompt experiment gallery covering headphones, perfume, watches, sports shoes, and water bottles.
- Recorded generation settings and experiment metadata.

### 3. Preliminary Evaluation

Five generated images were rated on a 1–5 human evaluation rubric.

| Evaluation dimension | Average rating |
|---|---:|
| Object recognizability | 4.6/5 |
| Prompt adherence | 2.8/5 |
| Composition | 3.6/5 |
| Visual quality | 3.8/5 |

The initial OpenCLIP evaluation produced a mean image-text cosine similarity of **0.3023** across the same five prompts and generated images.

These are preliminary exploratory results from a small sample, not statistically conclusive evidence. The similarity score is specific to the evaluation implementation and should primarily be used for comparisons under the same setup.

---

## 🖼️ Dataset Review Galleries

Visual inspection helps us understand the quality and limitations of our data before model adaptation.

- **COCO subset review gallery:** [`data/processed/coco_subset/review_gallery.jpg`](data/processed/coco_subset/review_gallery.jpg)
- **Product candidate review gallery:** [`data/processed/product_candidates/candidate_review_gallery.jpg`](data/processed/product_candidates/candidate_review_gallery.jpg)

The galleries provide visual previews of the selected images. Product candidates are automatically identified and are not all manually verified product images.

---

## 🔬 Next Steps

- [x] Inspect the COCO Captions dataset.
- [x] Prepare a manageable training and validation subset.
- [x] Build product-candidate discovery and gallery scripts.
- [x] Establish a pretrained Stable Diffusion baseline.
- [x] Run preliminary human and CLIP-based evaluations.
- [x] Develop the FastAPI inference backend with prompt enhancement and OpenCLIP similarity.
- [x] Build the React web interface (Home and Work pages).
- [x] Add backend API and LoRA inspector tests (`pytest`).
- [ ] Refine the product-focused dataset.
- [ ] Upload Kaggle LoRA notebook & trained checkpoint and verify LoRA integration.
- [ ] Compare baseline and LoRA-adapted model results.

---

## 🏗️ Web Application Architecture

```text
React Frontend (Vite, Port 5173)
  ├── /          -> Home page ("Mockup AI Studio" hero + sample mockup)
  └── /work      -> Work page (prompt, 7 product categories, style, background, preview, download)
        │
        ▼ (Axios HTTP JSON)
FastAPI Backend (Uvicorn, Port 8000)
  ├── GET  /health           -> Service health & output folder check
  ├── GET  /api/model-info   -> Loaded base model, device, LoRA & CLIP status
  ├── POST /api/generate     -> Prompt enhancement -> SD v1.5 (+ optional LoRA) -> PNG -> OpenCLIP similarity
  └── GET  /outputs/<file>   -> Generated PNG product mockups
```

---

## 📁 Repository Structure

```text
text-to-image-product-mockup/
├── backend/
│   ├── app/
│   │   ├── api/                 # FastAPI endpoints (/health, /api/model-info, /api/generate)
│   │   ├── schemas/             # Pydantic validation schemas & product categories
│   │   ├── services/            # Stable Diffusion v1.5, prompt enhancer, OpenCLIP similarity
│   │   ├── utils/               # Logging & read-only LoRA checkpoint inspector
│   │   ├── config.py            # Environment-driven configuration
│   │   └── main.py              # FastAPI app entrypoint & static output mounting
│   ├── tests/                   # Pytest unit & API tests
│   ├── .env.example             # Backend environment variable template
│   ├── pytest.ini
│   └── requirements.txt
├── data/
│   └── processed/
│       ├── coco_subset/         # Dataset metadata and reports
│       └── product_candidates/  # Candidate metadata and galleries
├── docs/
│   └── data_preparation.md
├── frontend/
│   ├── src/
│   │   ├── assets/              # Sample mockup illustration
│   │   ├── components/          # Navigation header
│   │   ├── pages/               # Home and Work pages
│   │   ├── services/            # Axios API client
│   │   ├── App.jsx
│   │   ├── index.css
│   │   └── main.jsx
│   ├── .env.example             # Frontend environment variable template
│   ├── eslint.config.js
│   ├── package.json
│   └── vite.config.js
├── models/                      # Place trained LoRA checkpoints here when ready
├── scripts/                     # Project utility scripts
├── tests/                       # Project-level tests
├── training/
│   ├── artifacts/               # Training artifacts
│   ├── configs/                 # Experiment configurations
│   ├── experiments/             # Experiment records
│   ├── notebooks/               # Research notebooks (Kaggle / Colab)
│   └── src/
│       ├── data/                # Dataset preparation scripts
│       ├── evaluation/          # Evaluation code
│       ├── models/              # Model code
│       └── training/            # Training code
├── .gitignore
└── README.md
```

Some directories remain empty while LoRA training and notebook experiments are finalized. Large datasets, generated outputs, `node_modules/`, model checkpoints, and virtual environments are excluded from Git.

---

## 🚀 Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/PriyanshuPandey008/text-to-image-product-mockup.git
cd text-to-image-product-mockup
```

### 2. Backend Setup (FastAPI + Stable Diffusion v1.5 + OpenCLIP)

Create and activate a Python 3.10+ virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install backend dependencies:

```powershell
pip install -r backend\requirements.txt
```

Copy `backend/.env.example` to `backend/.env` and customize if needed:

```powershell
Copy-Item backend\.env.example backend\.env
```

Key environment variables in `backend/.env`:
- `BASE_MODEL_ID`: Base diffusion model (`stable-diffusion-v1-5/stable-diffusion-v1-5`).
- `DEVICE`: `auto`, `cuda`, or `cpu`.
- `LORA_CHECKPOINT_PATH`: Optional path to a `.safetensors`, `.pt`, or PEFT LoRA directory. The backend inspects `state_dict` keys safely before loading and falls back to baseline SD v1.5 if missing or incompatible.
- `ENABLE_CLIP_EVAL`: Set `true` to compute OpenCLIP cosine similarity (`Image-Text Similarity`).
- `LLM_API_KEY` / `LLM_API_URL`: Optional OpenAI-compatible endpoint for prompt enhancement (uses local product-photography prompt enhancement when unset).

Run the backend server from the `backend/` folder:

```powershell
cd backend
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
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

Open `http://localhost:5173` in your browser.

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

### 5. GPU Training & Fast Inference (Kaggle / Google Colab)

Running Stable Diffusion v1.5 on a local CPU works as a fallback (`float32`), but takes several minutes per image. For fast training and generation:
1. Train your LoRA adapter on **Kaggle** (GPU T4 x2 / P100) or **Google Colab** (Tesla T4).
2. Save the notebook into `training/notebooks/` and the exported LoRA checkpoint (`.safetensors`, `.pt`, or PEFT adapter folder) into `models/`.
3. Point `LORA_CHECKPOINT_PATH` in `backend/.env` to your saved checkpoint (for example, `models/product_lora.safetensors`) and restart the FastAPI server—the backend will inspect the checkpoint keys and verify compatibility automatically.

For the pretrained model and its configuration, refer to the [Stable Diffusion v1.5 model card](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5).

---

## 📈 Evaluation Strategy

Future experiments will compare the baseline and adapted pipeline using:

- **Human evaluation:** Recognizability, prompt adherence, composition, and visual quality.
- **CLIP similarity:** Image-text alignment using a consistent evaluation implementation.
- **Qualitative comparisons:** Side-by-side image galleries generated with documented prompts and settings.

Comparisons should use consistent prompts, settings, and evaluation procedures wherever possible.

---

## ⚠️ Limitations

- COCO Captions is a general-purpose dataset and is not specifically designed for product mockups.
- Candidate discovery is keyword-based and can produce false positives.
- Baseline evaluation currently covers only five generated images.
- CLIP similarity does not fully measure aesthetics, realism, or practical design usefulness.
- Product-focused adaptation, the web application, and deployment remain future work.

---

## 📚 References

1. Rombach et al., [High-Resolution Image Synthesis with Latent Diffusion Models](https://arxiv.org/abs/2112.10752), CVPR 2022.
2. [Stable Diffusion v1.5 — Hugging Face Model Card](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5).
3. [COCO Dataset](https://cocodataset.org/).
4. [Hugging Face Diffusers Documentation](https://huggingface.co/docs/diffusers/index).
5. [OpenCLIP](https://github.com/mlfoundations/open_clip).

---

## 👨‍💻 Author

**Priyanshu Pandey**

B.Tech Computer Science & Engineering (AI/ML)

GitHub: [@PriyanshuPandey008](https://github.com/PriyanshuPandey008)

---

*Built as an exploration of generative AI, diffusion models, and product-focused image generation.*