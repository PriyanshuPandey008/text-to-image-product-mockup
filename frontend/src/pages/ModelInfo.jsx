import { useEffect, useState } from 'react'
import {
  Activity,
  CheckCircle2,
  Cpu,
  Database,
  HardDrive,
  Layers,
  Loader2,
  RefreshCw,
  ShieldCheck,
  Sparkles,
  Wand2,
} from 'lucide-react'
import { getModelInfo, warmupModel } from '../services/api'

function ModelInfo() {
  const [info, setInfo] = useState(null)
  const [loading, setLoading] = useState(true)
  const [warming, setWarming] = useState(false)
  const [error, setError] = useState('')

  async function fetchInfo() {
    setLoading(true)
    setError('')
    try {
      const data = await getModelInfo()
      setInfo(data)
    } catch (err) {
      setError(err.message || 'Could not reach backend /api/model-info.')
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    fetchInfo()
  }, [])

  async function handleWarmup() {
    setWarming(true)
    setError('')
    try {
      const data = await warmupModel()
      setInfo(data)
    } catch (err) {
      const detail = err.response?.data?.detail || err.message || 'Model warmup failed.'
      setError(typeof detail === 'string' ? detail : JSON.stringify(detail))
    } finally {
      setWarming(false)
    }
  }

  return (
    <section className="container">
      <div className="page-header">
        <div>
          <h1>Model &amp; Runtime Diagnostics</h1>
          <p>
            Live status of the SDXL 1.0 base model, Product LoRA adapter, Qwen
            prompt enhancer, OpenCLIP evaluator, and compute hardware.
          </p>
        </div>

        <div className="gallery-controls">
          <button
            type="button"
            className="btn btn-secondary"
            onClick={fetchInfo}
            disabled={loading || warming}
          >
            <RefreshCw size={15} />
            <span>Refresh</span>
          </button>
          <button
            type="button"
            className="btn btn-primary"
            onClick={handleWarmup}
            disabled={loading || warming || info?.model_loaded}
          >
            {warming ? (
              <>
                <Loader2 size={16} className="spinner" />
                <span>Loading SDXL + LoRA…</span>
              </>
            ) : info?.model_loaded ? (
              <>
                <CheckCircle2 size={16} />
                <span>Pipeline Loaded</span>
              </>
            ) : (
              <>
                <Sparkles size={16} />
                <span>Preload SDXL + LoRA</span>
              </>
            )}
          </button>
        </div>
      </div>

      {error && <div className="alert-error">{error}</div>}

      {loading && !info ? (
        <div className="card empty-state-card">
          <p>Inspecting backend model configuration…</p>
        </div>
      ) : info ? (
        <div className="model-info-grid">
          {/* SDXL Base Model */}
          <div className="card">
            <div className="card-title-row">
              <h2 className="card-title">
                <Layers size={18} className="card-title-icon" />
                <span>SDXL Diffusion Pipeline</span>
              </h2>
              <span
                className={`status-badge ${
                  info.model_loaded ? 'badge-success' : 'badge-neutral'
                }`}
              >
                {info.model_loaded ? 'Loaded in Memory' : 'Lazy Load Ready'}
              </span>
            </div>

            <dl className="info-dl">
              <div>
                <dt>Base Model</dt>
                <dd>
                  <code>{info.base_model_id}</code>
                </dd>
              </div>
              <div>
                <dt>VAE Model</dt>
                <dd>
                  <code>{info.vae_model_id || 'Default SDXL VAE'}</code>
                </dd>
              </div>
              <div>
                <dt>Pipeline Class</dt>
                <dd>
                  <code>{info.pipeline_type}</code>
                </dd>
              </div>
              <div>
                <dt>Default Resolution</dt>
                <dd>{info.default_resolution}</dd>
              </div>
              <div>
                <dt>Default Steps / CFG</dt>
                <dd>
                  {info.default_steps} steps · CFG {info.default_guidance_scale}
                </dd>
              </div>
              {info.load_error && (
                <div>
                  <dt>Load Error</dt>
                  <dd className="text-danger">{info.load_error}</dd>
                </div>
              )}
            </dl>
          </div>

          {/* Product LoRA Adapter */}
          <div className="card">
            <div className="card-title-row">
              <h2 className="card-title">
                <ShieldCheck size={18} className="card-title-icon" />
                <span>Trained SDXL Product LoRA</span>
              </h2>
              <span
                className={`status-badge ${
                  info.lora_loaded
                    ? 'badge-success'
                    : info.lora_sha256_verified
                      ? 'badge-info'
                      : 'badge-neutral'
                }`}
              >
                {info.lora_loaded
                  ? 'Adapter Active'
                  : info.lora_configured
                    ? 'Verified & Staged'
                    : 'Not Configured'}
              </span>
            </div>

            <dl className="info-dl">
              <div>
                <dt>Adapter Status</dt>
                <dd>{info.lora_status}</dd>
              </div>
              <div>
                <dt>Checkpoint Path</dt>
                <dd>
                  <code className="wrap-code">{info.lora_path || 'None'}</code>
                </dd>
              </div>
              <div>
                <dt>LoRA Rank &amp; Default Scale</dt>
                <dd>
                  Rank {info.lora_rank ?? '—'} · Scale {info.lora_scale_default}
                </dd>
              </div>
              <div>
                <dt>Adapter Size</dt>
                <dd>{info.lora_file_size_mb ? `${info.lora_file_size_mb} MB` : '—'}</dd>
              </div>
              <div>
                <dt>SHA-256 Checksum</dt>
                <dd>
                  {info.lora_sha256_verified ? (
                    <span className="delta-pos">Verified against SHA256SUMS.txt</span>
                  ) : (
                    'Unverified'
                  )}
                  {info.lora_sha256 && (
                    <div className="hash-mono">{info.lora_sha256}</div>
                  )}
                </dd>
              </div>
            </dl>
          </div>

          {/* Hardware / Device */}
          <div className="card">
            <div className="card-title-row">
              <h2 className="card-title">
                <Cpu size={18} className="card-title-icon" />
                <span>Hardware &amp; Runtime</span>
              </h2>
              <span className="status-badge badge-info">
                {info.device?.toUpperCase()}
              </span>
            </div>

            <dl className="info-dl">
              <div>
                <dt>Active Device</dt>
                <dd>
                  {info.device_details?.cuda_available
                    ? `${info.device_details.gpu_name} (${info.device_details.vram_gb} GB VRAM)`
                    : `CPU (${info.device_details?.cpu_threads || 'auto'} threads · dtype: ${info.device_details?.dtype || 'bfloat16'})`}
                </dd>
              </div>
              <div>
                <dt>CUDA Available</dt>
                <dd>{info.device_details?.cuda_available ? 'Yes' : 'No (CPU fallback)'}</dd>
              </div>
              <div>
                <dt>PyTorch / Diffusers</dt>
                <dd>
                  torch {info.device_details?.torch_version || '—'} · diffusers{' '}
                  {info.device_details?.diffusers_version || '—'}
                </dd>
              </div>
            </dl>
          </div>

          {/* Prompt Enhancer & OpenCLIP */}
          <div className="card">
            <div className="card-title-row">
              <h2 className="card-title">
                <Wand2 size={18} className="card-title-icon" />
                <span>Prompt Enhancer &amp; OpenCLIP</span>
              </h2>
            </div>

            <dl className="info-dl">
              <div>
                <dt>Qwen Prompt Model</dt>
                <dd>
                  <code>{info.prompt_enhancer_model}</code> (
                  {info.prompt_enhancer_loaded
                    ? 'Loaded'
                    : info.prompt_enhancer_enabled
                      ? 'Lazy load + safe fallback'
                      : 'Disabled'}
                  )
                </dd>
              </div>
              <div>
                <dt>OpenCLIP Evaluator</dt>
                <dd>
                  <Activity size={14} className="inline-icon" /> {info.clip_model} (
                  {info.clip_loaded
                    ? 'Loaded'
                    : info.clip_enabled
                      ? 'Enabled (lazy load)'
                      : 'Disabled'}
                  )
                </dd>
              </div>
              <div>
                <dt>Supported Categories ({info.supported_categories?.length || 0})</dt>
                <dd className="tag-wrap">
                  {(info.supported_categories || []).map((cat) => (
                    <span key={cat} className="mini-tag">
                      {cat}
                    </span>
                  ))}
                </dd>
              </div>
            </dl>
          </div>

          {/* Kaggle Training Configuration */}
          {info.training_config && (
            <div className="card card-span-2">
              <div className="card-title-row">
                <h2 className="card-title">
                  <Database size={18} className="card-title-icon" />
                  <span>Kaggle LoRA Training Configuration</span>
                </h2>
                <span className="status-badge badge-neutral">
                  <HardDrive size={13} /> {info.training_config.gpu}
                </span>
              </div>

              <div className="training-stats-grid">
                <div className="kpi-pill">
                  <span>Curated Samples</span>
                  <strong>
                    {info.training_config.training_records_available?.toLocaleString()}
                  </strong>
                </div>
                <div className="kpi-pill">
                  <span>Training Steps</span>
                  <strong>{info.training_config.max_train_steps}</strong>
                </div>
                <div className="kpi-pill">
                  <span>Training Resolution</span>
                  <strong>
                    {info.training_config.training_resolution}×
                    {info.training_config.training_resolution}
                  </strong>
                </div>
                <div className="kpi-pill">
                  <span>LoRA Rank</span>
                  <strong>{info.training_config.lora_rank}</strong>
                </div>
                <div className="kpi-pill">
                  <span>Learning Rate</span>
                  <strong>{info.training_config.learning_rate}</strong>
                </div>
                <div className="kpi-pill">
                  <span>Training Time</span>
                  <strong>{info.training_config.training_time_hours} hrs</strong>
                </div>
              </div>
            </div>
          )}
        </div>
      ) : null}
    </section>
  )
}

export default ModelInfo
