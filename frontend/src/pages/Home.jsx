import { useEffect, useState } from 'react'
import { Link, useNavigate } from 'react-router-dom'
import {
  Activity,
  ArrowRight,
  CheckCircle2,
  Cpu,
  Images,
  Layers,
  ShieldCheck,
  Sliders,
  Sparkles,
  Wand2,
} from 'lucide-react'
import sampleMockup from '../assets/sample-mockup.svg'
import { getKaggleShowcase, getModelInfo, resolveImageUrl } from '../services/api'

const FALLBACK_EXAMPLES = [
  {
    product: 'headphones',
    title: 'Wireless Headphones',
    category: 'Electronics',
    seed: 100,
    prompt: 'A premium matte-black over-ear wireless headphone on a pristine white stone table',
    lora_clip_cosine: 0.2925,
    base_clip_cosine: 0.289,
  },
  {
    product: 'perfume',
    title: 'Luxury Glass Perfume',
    category: 'Home decor',
    seed: 101,
    prompt: 'A premium clear-glass perfume bottle with a brushed-gold cap on a white marble plinth',
    lora_clip_cosine: 0.3393,
    base_clip_cosine: 0.3332,
  },
  {
    product: 'wristwatch',
    title: 'Stainless-Steel Watch',
    category: 'Fashion accessories',
    seed: 102,
    prompt: 'A sophisticated stainless-steel wristwatch with a deep black dial on a white stone slab',
    lora_clip_cosine: 0.3385,
    base_clip_cosine: 0.3204,
  },
  {
    product: 'sports_shoe',
    title: 'Performance Running Shoe',
    category: 'Sports and outdoor',
    seed: 103,
    prompt: 'A modern white performance running shoe with restrained black accents on a matte white table',
    lora_clip_cosine: 0.3392,
    base_clip_cosine: 0.322,
  },
]

const PRODUCT_CATEGORY_MAP = {
  headphones: 'Electronics',
  perfume: 'Home decor',
  wristwatch: 'Fashion accessories',
  sports_shoe: 'Sports and outdoor',
  water_bottle: 'Kitchen and tableware',
}

function Home() {
  const navigate = useNavigate()
  const [showcase, setShowcase] = useState(null)
  const [modelInfo, setModelInfo] = useState(null)

  useEffect(() => {
    let active = true
    getKaggleShowcase()
      .then((data) => {
        if (active && data?.available) setShowcase(data)
      })
      .catch(() => {})
    getModelInfo()
      .then((data) => {
        if (active) setModelInfo(data)
      })
      .catch(() => {})
    return () => {
      active = false
    }
  }, [])

  const examples = showcase?.benchmarks?.length
    ? showcase.benchmarks.map((item) => ({
        ...item,
        title: item.product.replace(/_/g, ' ').replace(/\b\w/g, (c) => c.toUpperCase()),
        category: PRODUCT_CATEGORY_MAP[item.product] || 'Electronics',
      }))
    : FALLBACK_EXAMPLES

  function openPresetInStudio(item) {
    navigate('/work', {
      state: {
        preset: {
          prompt: item.prompt,
          category: item.category || 'Electronics',
          seed: item.seed,
          lora_scale: item.lora_scale ?? 0.85,
          steps: item.inference_steps ?? 30,
        },
      },
    })
  }

  return (
    <div className="home-page">
      {/* Hero Section */}
      <section className="container hero-section">
        <div className="hero-grid">
          <div>
            <div className="hero-pill">
              <Sparkles size={15} />
              <span>
                SDXL 1.0 + Product LoRA (Rank {modelInfo?.lora_rank || 16}) · Qwen 2.5
              </span>
            </div>

            <h1 className="hero-title">
              Turn product concepts into <span>commercial mockups</span> with SDXL LoRA.
            </h1>

            <p className="hero-subtitle">
              Mockup AI Studio combines <strong>Stable Diffusion XL 1.0</strong>, a
              Kaggle-trained Product LoRA adapter (90,602 curated samples), and{' '}
              <strong>Qwen2.5-0.5B-Instruct</strong> prompt engineering to generate
              studio-ready product visuals across 8 categories.
            </p>

            <div className="hero-actions">
              <Link to="/work" className="btn btn-primary">
                <span>Open Mockup Studio</span>
                <ArrowRight size={18} />
              </Link>
              <Link to="/gallery" className="btn btn-secondary btn-lg">
                <Images size={17} />
                <span>Explore Kaggle Showcase</span>
              </Link>
            </div>

            <div className="hero-highlights">
              <div className="highlight-item">
                <span className="highlight-icon">
                  <Layers size={15} />
                </span>
                <div>
                  <strong>8 Product Categories</strong>
                  <span>Electronics to Appliances</span>
                </div>
              </div>
              <div className="highlight-item">
                <span className="highlight-icon">
                  <Wand2 size={15} />
                </span>
                <div>
                  <strong>Qwen 2.5 Enhancer</strong>
                  <span>Preserves exact specs</span>
                </div>
              </div>
              <div className="highlight-item">
                <span className="highlight-icon">
                  <ShieldCheck size={15} />
                </span>
                <div>
                  <strong>SHA-256 Verified</strong>
                  <span>SDXL LoRA Rank 16</span>
                </div>
              </div>
            </div>
          </div>

          <div className="hero-mosaic-panel">
            <div className="hero-mosaic">
              {/* Large featured image — wristwatch */}
              <div className="mosaic-main">
                <img
                  src="/kaggle-artifacts/sdxl_lora_gallery/wristwatch.png"
                  alt="SDXL LoRA — Stainless-steel wristwatch mockup"
                  className="mosaic-img"
                />
                <span className="mosaic-label">Wristwatch · SDXL LoRA</span>
              </div>

              {/* 2×2 side grid */}
              <div className="mosaic-grid">
                <div className="mosaic-cell">
                  <img
                    src="/kaggle-artifacts/sdxl_lora_gallery/perfume.png"
                    alt="Luxury glass perfume bottle"
                    className="mosaic-img"
                  />
                  <span className="mosaic-label">Perfume</span>
                </div>
                <div className="mosaic-cell">
                  <img
                    src="/kaggle-artifacts/sdxl_lora_gallery/headphones.png"
                    alt="Wireless headphones mockup"
                    className="mosaic-img"
                  />
                  <span className="mosaic-label">Headphones</span>
                </div>
                <div className="mosaic-cell">
                  <img
                    src="/kaggle-artifacts/sdxl_lora_gallery/sports_shoe.png"
                    alt="Performance running shoe"
                    className="mosaic-img"
                  />
                  <span className="mosaic-label">Running Shoe</span>
                </div>
                <div className="mosaic-cell">
                  <img
                    src="/kaggle-artifacts/sdxl_lora_gallery/water_bottle.png"
                    alt="Stainless steel water bottle"
                    className="mosaic-img"
                  />
                  <span className="mosaic-label">Water Bottle</span>
                </div>
              </div>
            </div>

            <div className="hero-caption">
              <span>Kaggle SDXL Product LoRA — real generated outputs</span>
              <span className="caption-badge">
                {modelInfo?.lora_configured ? 'LoRA ✓ Integrated' : 'SDXL 1.0'}
              </span>
            </div>
          </div>
        </div>
      </section>

      {/* Kaggle Product Mockup Examples */}
      <section className="container section-block">
        <div className="section-header">
          <div>
            <span className="section-eyebrow">Kaggle Training Outputs</span>
            <h2>Trained SDXL Product LoRA Showcase</h2>
            <p>
              Real product mockups rendered at 1024×1024 using the integrated Kaggle
              LoRA adapter (scale 0.85, 30 steps, CFG 6.0). Click any example to
              remix it in Studio.
            </p>
          </div>
          <Link to="/gallery" className="btn btn-secondary">
            <span>Compare Base vs LoRA</span>
            <ArrowRight size={16} />
          </Link>
        </div>

        <div className="showcase-grid">
          {examples.slice(0, 4).map((item) => {
            const imgSrc = item.lora_image_url
              ? resolveImageUrl(item.lora_image_url)
              : sampleMockup
            const delta =
              typeof item.lora_clip_cosine === 'number' &&
              typeof item.base_clip_cosine === 'number'
                ? item.lora_clip_cosine - item.base_clip_cosine
                : null

            return (
              <article key={item.product} className="showcase-card">
                <div className="showcase-thumb-wrap">
                  <img
                    src={imgSrc}
                    alt={`${item.title} generated with SDXL Product LoRA`}
                    className="showcase-thumb"
                    loading="lazy"
                  />
                  <span className="showcase-badge">{item.category}</span>
                </div>
                <div className="showcase-body">
                  <h3>{item.title}</h3>
                  <p className="showcase-prompt">{item.prompt}</p>
                  <div className="showcase-footer">
                    <span className="clip-mini">
                      CLIP: {item.lora_clip_cosine?.toFixed(4) ?? '—'}
                      {delta !== null && (
                        <strong className={delta >= 0 ? 'delta-pos' : 'delta-neg'}>
                          {' '}
                          ({delta >= 0 ? '+' : ''}
                          {delta.toFixed(4)})
                        </strong>
                      )}
                    </span>
                    <button
                      type="button"
                      className="btn-link"
                      onClick={() => openPresetInStudio(item)}
                    >
                      Try in Studio →
                    </button>
                  </div>
                </div>
              </article>
            )
          })}
        </div>
      </section>

      {/* How It Works */}
      <section className="container section-block">
        <div className="section-header centered">
          <span className="section-eyebrow">End-to-End Pipeline</span>
          <h2>How Mockup AI Studio Works</h2>
          <p>
            From a single product description to a high-resolution studio visual with
            prompt transparency and OpenCLIP evaluation.
          </p>
        </div>

        <div className="steps-grid">
          <div className="step-card">
            <div className="step-num">01</div>
            <h3>Specify Product & Scene</h3>
            <p>
              Enter your product description along with category, color, material,
              lighting, camera angle, background, and aspect ratio.
            </p>
          </div>
          <div className="step-card">
            <div className="step-num">02</div>
            <h3>Qwen 2.5 Prompt Polish</h3>
            <p>
              <code>Qwen2.5-0.5B-Instruct</code> enriches studio framing and lighting
              while strictly preserving your product identity, color, and material.
            </p>
          </div>
          <div className="step-card">
            <div className="step-num">03</div>
            <h3>SDXL + Product LoRA</h3>
            <p>
              <code>StableDiffusionXLPipeline</code> with{' '}
              <code>sdxl-vae-fp16-fix</code> and your rank-16 LoRA renders crisp
              mockups with controllable LoRA strength and seed.
            </p>
          </div>
          <div className="step-card">
            <div className="step-num">04</div>
            <h3>Evaluate & Iterate</h3>
            <p>
              Review OpenCLIP cosine alignment, download PNG outputs, and remix any
              past generation directly from the Gallery.
            </p>
          </div>
        </div>
      </section>

      {/* Feature Highlights */}
      <section className="container section-block">
        <div className="features-grid">
          <div className="feature-box">
            <Sliders size={22} className="feature-icon" />
            <h3>Fine-Grained Studio Controls</h3>
            <p>
              Adjust LoRA scale (0.0–1.5), inference steps, CFG scale, negative
              prompts, aspect ratios (1:1 to 16:9), batch count, and seed.
            </p>
          </div>
          <div className="feature-box">
            <CheckCircle2 size={22} className="feature-icon" />
            <h3>Before &amp; After Prompt Preview</h3>
            <p>
              Preview and compare the raw prompt against the Qwen-enhanced commercial
              prompt before committing to full SDXL inference.
            </p>
          </div>
          <div className="feature-box">
            <Activity size={22} className="feature-icon" />
            <h3>OpenCLIP Alignment Metric</h3>
            <p>
              Every generated mockup is scored with OpenCLIP ViT-B-32 cosine
              similarity—clearly framed as an evaluation metric, not a quality
              guarantee.
            </p>
          </div>
          <div className="feature-box">
            <Cpu size={22} className="feature-icon" />
            <h3>Hardware-Aware Execution</h3>
            <p>
              Automatically leverages CUDA FP16 when available and provides
              memory-efficient bfloat16 CPU fallback with attention and VAE slicing.
            </p>
          </div>
        </div>
      </section>

      {/* CTA Banner */}
      <section className="container section-block">
        <div className="cta-banner">
          <div>
            <h2>Ready to render your next product concept?</h2>
            <p>
              Launch the studio with full SDXL Base 1.0 + Product LoRA controls or
              inspect the verified Kaggle training metrics.
            </p>
          </div>
          <div className="cta-actions">
            <Link to="/work" className="btn btn-primary">
              <span>Launch Studio</span>
              <ArrowRight size={17} />
            </Link>
            <Link to="/models" className="btn btn-secondary">
              <span>Inspect Model Status</span>
            </Link>
          </div>
        </div>
      </section>
    </div>
  )
}

export default Home
