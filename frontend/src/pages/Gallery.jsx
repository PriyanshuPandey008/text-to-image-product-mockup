import { useEffect, useState } from 'react'
import { useNavigate } from 'react-router-dom'
import {
  Activity,
  Award,
  Clock,
  Download,
  ExternalLink,
  Images,
  Layers,
  RefreshCw,
  RotateCcw,
  Sparkles,
} from 'lucide-react'
import { getGallery, getKaggleShowcase, resolveImageUrl } from '../services/api'

function formatTimestamp(isoString) {
  if (!isoString) return 'Unknown time'
  const date = new Date(isoString)
  if (Number.isNaN(date.getTime())) return isoString
  return date.toLocaleString()
}

function Gallery() {
  const navigate = useNavigate()
  const [activeTab, setActiveTab] = useState('studio')
  const [studioItems, setStudioItems] = useState([])
  const [kaggle, setKaggle] = useState(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')

  async function loadAll() {
    setLoading(true)
    setError('')
    try {
      const [galleryRes, kaggleRes] = await Promise.all([
        getGallery(),
        getKaggleShowcase(),
      ])
      setStudioItems(galleryRes?.items || [])
      setKaggle(kaggleRes || null)
      if ((galleryRes?.items?.length || 0) === 0 && kaggleRes?.available) {
        setActiveTab('kaggle')
      }
    } catch (err) {
      setError(err.message || 'Could not load gallery from backend API.')
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    loadAll()
  }, [])

  async function handleDownload(imageUrl, filename) {
    const resolved = resolveImageUrl(imageUrl)
    try {
      const response = await fetch(resolved)
      const blob = await response.blob()
      const objectUrl = URL.createObjectURL(blob)
      const link = document.createElement('a')
      link.href = objectUrl
      link.download = filename || 'mockup.png'
      document.body.appendChild(link)
      link.click()
      link.remove()
      URL.revokeObjectURL(objectUrl)
    } catch {
      window.open(resolved, '_blank', 'noopener,noreferrer')
    }
  }

  function handleRegenerate(entry) {
    navigate('/work', {
      state: {
        preset: {
          prompt: entry.original_prompt,
          category: entry.category,
          color: entry.color || '',
          material: entry.material || '',
          style: entry.style || 'Commercial Studio Photography',
          background: entry.background || 'Clean White Studio',
          lighting: entry.lighting || 'Soft Studio Key Light',
          camera_angle: entry.camera_angle || 'Three-Quarter Front View',
          aspect_ratio: entry.aspect_ratio || '1:1',
          lora_scale: entry.lora_scale ?? 0.85,
          steps: entry.steps ?? 30,
          guidance_scale: entry.guidance_scale ?? 6.0,
          seed: entry.seed,
          negative_prompt: entry.negative_prompt || '',
        },
      },
    })
  }

  return (
    <section className="container">
      <div className="page-header">
        <div>
          <h1>Mockup Gallery &amp; Kaggle Benchmarks</h1>
          <p>
            Inspect your generated studio mockups with full parameter logs, or compare
            Kaggle Base SDXL vs Product LoRA evaluation results.
          </p>
        </div>

        <div className="gallery-controls">
          <div className="tab-pills">
            <button
              type="button"
              className={`tab-pill ${activeTab === 'studio' ? 'active' : ''}`}
              onClick={() => setActiveTab('studio')}
            >
              <Images size={15} />
              <span>Studio Creations ({studioItems.length})</span>
            </button>
            <button
              type="button"
              className={`tab-pill ${activeTab === 'kaggle' ? 'active' : ''}`}
              onClick={() => setActiveTab('kaggle')}
            >
              <Award size={15} />
              <span>Kaggle Base vs LoRA ({kaggle?.benchmarks?.length || 0})</span>
            </button>
          </div>
          <button type="button" className="btn btn-secondary" onClick={loadAll}>
            <RefreshCw size={15} />
            <span>Refresh</span>
          </button>
        </div>
      </div>

      {error && <div className="alert-error">{error}</div>}

      {loading ? (
        <div className="card empty-state-card">
          <p>Loading gallery…</p>
        </div>
      ) : activeTab === 'studio' ? (
        studioItems.length === 0 ? (
          <div className="card empty-state-card">
            <Images size={32} className="card-title-icon" />
            <h3>No local studio mockups generated yet</h3>
            <p>
              Generate your first product mockup in the Studio, or switch to the{' '}
              <strong>Kaggle Base vs LoRA</strong> tab to explore your trained model
              outputs.
            </p>
            <div className="cta-actions" style={{ justifyContent: 'center', marginTop: '1rem' }}>
              <button
                type="button"
                className="btn btn-primary"
                onClick={() => navigate('/work')}
              >
                <Sparkles size={16} />
                <span>Open Studio</span>
              </button>
              {kaggle?.available && (
                <button
                  type="button"
                  className="btn btn-secondary"
                  onClick={() => setActiveTab('kaggle')}
                >
                  <span>View Kaggle Showcase</span>
                </button>
              )}
            </div>
          </div>
        ) : (
          <div className="gallery-grid">
            {studioItems.map((item) => (
              <article key={item.filename} className="card gallery-card">
                <div className="gallery-image-wrap">
                  <img
                    src={resolveImageUrl(item.image_url)}
                    alt={item.original_prompt}
                    loading="lazy"
                  />
                  <span className="showcase-badge">{item.category}</span>
                </div>

                <div className="gallery-card-body">
                  <h3>{item.original_prompt}</h3>
                  {item.enhanced_prompt && (
                    <p className="gallery-enhanced" title={item.enhanced_prompt}>
                      <strong>Enhanced ({item.enhancement_method}):</strong>{' '}
                      {item.enhanced_prompt}
                    </p>
                  )}

                  <div className="gallery-meta-tags">
                    <span>
                      {item.width}×{item.height}
                    </span>
                    <span>Steps {item.steps}</span>
                    <span>CFG {item.guidance_scale}</span>
                    <span>LoRA {Number(item.lora_scale ?? 0).toFixed(2)}</span>
                    <span>Seed {item.seed}</span>
                    {typeof item.clip_similarity === 'number' && (
                      <span title="CLIP alignment metric (not a guarantee of quality)">
                        CLIP {item.clip_similarity.toFixed(4)}
                      </span>
                    )}
                  </div>

                  <div className="gallery-timestamp">
                    <Clock size={13} />
                    <span>{formatTimestamp(item.created_at)}</span>
                  </div>

                  <div className="gallery-card-actions">
                    <button
                      type="button"
                      className="btn btn-secondary btn-sm"
                      onClick={() => handleDownload(item.image_url, item.filename)}
                    >
                      <Download size={14} />
                      <span>Download</span>
                    </button>
                    <button
                      type="button"
                      className="btn btn-primary btn-sm"
                      onClick={() => handleRegenerate(item)}
                    >
                      <RotateCcw size={14} />
                      <span>Regenerate / Remix</span>
                    </button>
                  </div>
                </div>
              </article>
            ))}
          </div>
        )
      ) : (
        <div className="kaggle-showcase-wrap">
          {kaggle?.training_config && (
            <div className="card kaggle-summary-banner">
              <div>
                <span className="section-eyebrow">Kaggle GPU Training Run</span>
                <h2>SDXL Product LoRA Evaluation</h2>
                <p>
                  Trained for {kaggle.training_config.max_train_steps} steps at{' '}
                  {kaggle.training_config.training_resolution}×
                  {kaggle.training_config.training_resolution} on{' '}
                  {kaggle.training_config.training_records_available?.toLocaleString()}{' '}
                  curated COCO-Product samples using {kaggle.training_config.gpu} (
                  {kaggle.training_config.training_time_hours}h).
                </p>
              </div>
              <div className="kaggle-kpis">
                <div className="kpi-pill">
                  <span>LoRA Rank</span>
                  <strong>{kaggle.training_config.lora_rank}</strong>
                </div>
                <div className="kpi-pill">
                  <span>Learning Rate</span>
                  <strong>{kaggle.training_config.learning_rate}</strong>
                </div>
                <div className="kpi-pill">
                  <span>Checksum</span>
                  <strong>{kaggle.sha256_verified ? 'SHA-256 Verified' : 'Checked'}</strong>
                </div>
              </div>
            </div>
          )}

          {kaggle?.clip_comparison_chart_url && (
            <div className="card comparison-chart-card">
              <div className="card-title-row">
                <h2 className="card-title">
                  <Activity size={18} className="card-title-icon" />
                  <span>OpenCLIP Cosine Similarity Comparison (Evaluation Metric)</span>
                </h2>
                <a
                  href={resolveImageUrl(kaggle.base_vs_lora_gallery_url)}
                  target="_blank"
                  rel="noreferrer"
                  className="btn btn-secondary btn-sm"
                >
                  <ExternalLink size={14} />
                  <span>Full Grid Sheet</span>
                </a>
              </div>
              <img
                src={resolveImageUrl(kaggle.clip_comparison_chart_url)}
                alt="Base SDXL vs Product LoRA OpenCLIP cosine similarity chart"
                className="chart-image"
              />
              <p className="helper-text">
                Note: OpenCLIP cosine similarity measures image-text alignment across
                the 5 benchmark prompts and is an evaluation metric rather than a
                guarantee of overall aesthetic quality.
              </p>
            </div>
          )}

          <div className="benchmark-list">
            {(kaggle?.benchmarks || []).map((item) => (
              <article key={item.product} className="card benchmark-card">
                <div className="benchmark-header">
                  <div>
                    <h3>{item.product.replace(/_/g, ' ').toUpperCase()}</h3>
                    <p className="benchmark-prompt">{item.prompt}</p>
                  </div>
                  <div className="benchmark-badges">
                    <span className="stat-chip-inline">Seed {item.seed}</span>
                    <span className="stat-chip-inline">
                      Δ CLIP:{' '}
                      <strong className={item.difference >= 0 ? 'delta-pos' : 'delta-neg'}>
                        {item.difference >= 0 ? '+' : ''}
                        {item.difference.toFixed(4)}
                      </strong>
                    </span>
                    <button
                      type="button"
                      className="btn btn-primary btn-sm"
                      onClick={() =>
                        handleRegenerate({
                          original_prompt: item.prompt,
                          category: 'Electronics',
                          seed: item.seed,
                          lora_scale: item.lora_scale,
                          steps: item.inference_steps,
                          guidance_scale: 6.0,
                        })
                      }
                    >
                      <Layers size={14} />
                      <span>Remix in Studio</span>
                    </button>
                  </div>
                </div>

                <div className="compare-pair">
                  <div className="compare-pane">
                    <div className="compare-pane-head">
                      <span>Base SDXL 1.0</span>
                      <span>CLIP: {item.base_clip_cosine.toFixed(4)}</span>
                    </div>
                    {item.base_image_url && (
                      <img
                        src={resolveImageUrl(item.base_image_url)}
                        alt={`${item.product} Base SDXL`}
                        loading="lazy"
                      />
                    )}
                  </div>
                  <div className="compare-pane compare-pane-lora">
                    <div className="compare-pane-head">
                      <span>SDXL + Product LoRA (scale {item.lora_scale})</span>
                      <span>CLIP: {item.lora_clip_cosine.toFixed(4)}</span>
                    </div>
                    {item.lora_image_url && (
                      <img
                        src={resolveImageUrl(item.lora_image_url)}
                        alt={`${item.product} SDXL Product LoRA`}
                        loading="lazy"
                      />
                    )}
                    {item.lora_image_url && (
                      <button
                        type="button"
                        className="btn btn-secondary btn-sm compare-dl"
                        onClick={() =>
                          handleDownload(item.lora_image_url, `${item.product}_lora.png`)
                        }
                      >
                        <Download size={14} />
                        <span>Download LoRA Sample</span>
                      </button>
                    )}
                  </div>
                </div>
              </article>
            ))}
          </div>
        </div>
      )}
    </section>
  )
}

export default Gallery
