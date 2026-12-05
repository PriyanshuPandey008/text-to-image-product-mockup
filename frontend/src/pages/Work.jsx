import { useEffect, useMemo, useState } from 'react'
import { useLocation } from 'react-router-dom'
import {
  Activity,
  AlertCircle,
  Camera,
  Clock,
  Cpu,
  Download,
  Eye,
  Image as ImageIcon,
  Layers,
  Loader2,
  Palette,
  RefreshCw,
  Shuffle,
  SlidersHorizontal,
  Sparkles,
  Sun,
  Wand2,
} from 'lucide-react'
import {
  enhancePromptPreview,
  generateMockup,
  getGenerationProgress,
  getModelInfo,
  resolveImageUrl,
} from '../services/api'

const PRODUCT_CATEGORIES = [
  'Electronics',
  'Fashion accessories',
  'Furniture',
  'Kitchen and tableware',
  'Sports and outdoor',
  'Vehicles',
  'Home decor',
  'Appliances',
]

const IMAGE_STYLES = [
  'Commercial Studio Photography',
  'Minimalist Editorial',
  'Luxury Commercial',
  'Clean E-commerce',
  'Modern Isometric 3D',
]

const BACKGROUNDS = [
  'Clean White Studio',
  'White Stone Plinth',
  'Warm Marble Surface',
  'Minimalist Wood Pedestal',
  'Soft Pastel Gradient',
  'Dark Moody Studio',
]

const LIGHTING_OPTIONS = [
  'Soft Studio Key Light',
  'Diffused Daylight',
  'Dramatic Rim Lighting',
  'Crisp E-commerce Even Light',
]

const CAMERA_ANGLES = [
  'Three-Quarter Front View',
  'Straight-On Front View',
  'Elevated 45-Degree View',
  'Low Hero Angle',
  'Top-Down Flat Lay',
]

const ASPECT_RATIOS = [
  { id: '1:1', label: '1:1 Square', standard: '1024×1024', fast: '640×640' },
  { id: '4:3', label: '4:3 Standard', standard: '1152×896', fast: '768×576' },
  { id: '3:4', label: '3:4 Portrait', standard: '896×1152', fast: '576×768' },
  { id: '16:9', label: '16:9 Wide', standard: '1344×768', fast: '896×512' },
  { id: '9:16', label: '9:16 Tall', standard: '768×1344', fast: '512×896' },
]

const QUICK_PRESETS = [
  {
    label: 'Wireless Headphones',
    prompt: 'Over-ear wireless noise-canceling headphones with minimal studio silhouette',
    category: 'Electronics',
    color: 'Matte Black',
    material: 'Anodized Aluminum & Soft Leather',
    background: 'White Stone Plinth',
  },
  {
    label: 'Ceramic Espresso Cup',
    prompt: 'Handcrafted minimalist espresso cup and matching saucer',
    category: 'Kitchen and tableware',
    color: 'Warm Cream',
    material: 'Matte Glazed Ceramic',
    background: 'Minimalist Wood Pedestal',
  },
  {
    label: 'Smart Air Purifier',
    prompt: 'Compact cylindrical smart home air purifier with clean perforated intake',
    category: 'Appliances',
    color: 'Off-White',
    material: 'Matte Polycarbonate & Brushed Metal',
    background: 'Clean White Studio',
  },
  {
    label: 'Leather Chronograph',
    prompt: 'Minimalist chronograph wristwatch with clean dial markers',
    category: 'Fashion accessories',
    color: 'Brushed Silver & Espresso',
    material: 'Stainless Steel & Full-Grain Leather',
    background: 'Warm Marble Surface',
  },
]

function Work() {
  const location = useLocation()
  const incomingPreset = location.state?.preset

  const [prompt, setPrompt] = useState(incomingPreset?.prompt || '')
  const [category, setCategory] = useState(
    PRODUCT_CATEGORIES.includes(incomingPreset?.category)
      ? incomingPreset.category
      : PRODUCT_CATEGORIES[0]
  )
  const [color, setColor] = useState(incomingPreset?.color || '')
  const [material, setMaterial] = useState(incomingPreset?.material || '')
  const [style, setStyle] = useState(incomingPreset?.style || IMAGE_STYLES[0])
  const [background, setBackground] = useState(incomingPreset?.background || BACKGROUNDS[0])
  const [lighting, setLighting] = useState(incomingPreset?.lighting || LIGHTING_OPTIONS[0])
  const [cameraAngle, setCameraAngle] = useState(
    incomingPreset?.camera_angle || CAMERA_ANGLES[0]
  )
  const [aspectRatio, setAspectRatio] = useState(incomingPreset?.aspect_ratio || '1:1')
  const [resolutionMode, setResolutionMode] = useState('standard')
  const [numImages, setNumImages] = useState(1)
  const [loraScale, setLoraScale] = useState(incomingPreset?.lora_scale ?? 0.85)
  const [steps, setSteps] = useState(incomingPreset?.steps ?? 30)
  const [guidanceScale, setGuidanceScale] = useState(incomingPreset?.guidance_scale ?? 6.0)
  const [seed, setSeed] = useState(
    incomingPreset?.seed !== undefined && incomingPreset?.seed !== null
      ? String(incomingPreset.seed)
      : ''
  )
  const [negativePrompt, setNegativePrompt] = useState(incomingPreset?.negative_prompt || '')
  const [enhanceEnabled, setEnhanceEnabled] = useState(true)
  const [previewPromptText, setPreviewPromptText] = useState('')
  const [previewMethod, setPreviewMethod] = useState('')
  const [isEnhancing, setIsEnhancing] = useState(false)

  const [isGenerating, setIsGenerating] = useState(false)
  const [elapsedSeconds, setElapsedSeconds] = useState(0)
  const [liveProgress, setLiveProgress] = useState(null)
  const [error, setError] = useState('')
  const [result, setResult] = useState(null)
  const [selectedIndex, setSelectedIndex] = useState(0)
  const [modelInfo, setModelInfo] = useState(null)

  useEffect(() => {
    let active = true
    getModelInfo()
      .then((data) => {
        if (active) setModelInfo(data)
      })
      .catch(() => {
        if (active) setModelInfo(null)
      })
    return () => {
      active = false
    }
  }, [])

  useEffect(() => {
    if (!isGenerating) {
      setElapsedSeconds(0)
      return undefined
    }
    const start = Date.now()
    const timer = setInterval(() => {
      setElapsedSeconds(Math.floor((Date.now() - start) / 1000))
    }, 500)
    return () => clearInterval(timer)
  }, [isGenerating])

  const selectedRatioSpec = useMemo(
    () => ASPECT_RATIOS.find((item) => item.id === aspectRatio) || ASPECT_RATIOS[0],
    [aspectRatio]
  )

  function applyQuickPreset(preset) {
    setPrompt(preset.prompt)
    setCategory(preset.category)
    setColor(preset.color || '')
    setMaterial(preset.material || '')
    setBackground(preset.background || BACKGROUNDS[0])
    setPreviewPromptText('')
    setPreviewMethod('')
  }

  function randomizeSeed() {
    setSeed(String(Math.floor(Math.random() * 1_000_000)))
  }

  async function handlePreviewPrompt() {
    const trimmed = prompt.trim()
    if (trimmed.length < 3) {
      setError('Enter a product description (at least 3 characters) to preview prompt enhancement.')
      return
    }
    setError('')
    setIsEnhancing(true)
    try {
      const data = await enhancePromptPreview({
        prompt: trimmed,
        category,
        color,
        material,
        style,
        background,
        lighting,
        camera_angle: cameraAngle,
      })
      setPreviewPromptText(data.enhanced_prompt)
      setPreviewMethod(data.enhancement_method)
    } catch (err) {
      const detail = err.response?.data?.detail || err.message || 'Prompt enhancement preview failed.'
      setError(typeof detail === 'string' ? detail : JSON.stringify(detail))
    } finally {
      setIsEnhancing(false)
    }
  }

  async function handleGenerate(event) {
    event.preventDefault()
    const trimmed = prompt.trim()
    if (trimmed.length < 3) {
      setError('Please enter a product description (at least 3 characters).')
      return
    }

    setError('')
    setIsGenerating(true)
    setSelectedIndex(0)

    const parsedSeed = seed.trim() === '' ? null : Number.parseInt(seed.trim(), 10)
    if (seed.trim() !== '' && (Number.isNaN(parsedSeed) || parsedSeed < 0)) {
      setIsGenerating(false)
      setError('Seed must be a non-negative integer.')
      return
    }

    const requestId =
      typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function'
        ? crypto.randomUUID()
        : `req_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`

    setLiveProgress({
      request_id: requestId,
      status: 'starting',
      stage: 'API',
      message: 'Sending generation request to backend…',
      current_image: 0,
      total_images: Number(numImages),
      current_step: 0,
      total_steps: Number(steps),
      estimated_remaining_seconds: null,
    })

    let pollingActive = true
    const pollProgress = async () => {
      if (!pollingActive) return
      try {
        const progressData = await getGenerationProgress(requestId)
        if (pollingActive && progressData) {
          setLiveProgress(progressData)
        }
      } catch {
        // Keep last real backend progress update if a poll tick fails transiently
      }
    }
    const pollTimer = setInterval(pollProgress, 1000)

    try {
      const data = await generateMockup({
        prompt: trimmed,
        category,
        color,
        material,
        style,
        background,
        lighting,
        camera_angle: cameraAngle,
        aspect_ratio: aspectRatio,
        resolution_mode: resolutionMode,
        num_images: Number(numImages),
        lora_scale: Number(loraScale),
        steps: Number(steps),
        guidance_scale: Number(guidanceScale),
        seed: parsedSeed,
        negative_prompt: negativePrompt,
        enhance_prompt_enabled: enhanceEnabled,
        enhanced_prompt_override: previewPromptText.trim() ? previewPromptText.trim() : null,
        request_id: requestId,
      })
      setResult(data)
      if (!previewPromptText.trim() && data?.enhanced_prompt) {
        setPreviewPromptText(data.enhanced_prompt)
        setPreviewMethod(data.enhancement_method)
      }
    } catch (err) {
      const detail =
        err.response?.data?.detail ||
        err.message ||
        'Failed to generate mockup. Check that the backend server is running.'
      setError(typeof detail === 'string' ? detail : JSON.stringify(detail))
    } finally {
      pollingActive = false
      clearInterval(pollTimer)
      setIsGenerating(false)
      setLiveProgress(null)
    }
  }

  const generatedImages = useMemo(() => {
    if (!result) return []
    if (Array.isArray(result.images) && result.images.length > 0) {
      return result.images
    }
    return [
      {
        image_url: result.image_url,
        filename: result.filename,
        seed: result.seed,
        clip_similarity: result.clip_similarity,
        width: result.width,
        height: result.height,
      },
    ]
  }, [result])

  const activeImage = generatedImages[selectedIndex] || generatedImages[0] || null
  const activeImageUrl = activeImage?.image_url ? resolveImageUrl(activeImage.image_url) : ''

  async function handleDownload(item = activeImage) {
    if (!item?.image_url) return
    const url = resolveImageUrl(item.image_url)
    try {
      const response = await fetch(url)
      const blob = await response.blob()
      const objectUrl = URL.createObjectURL(blob)
      const link = document.createElement('a')
      link.href = objectUrl
      link.download = item.filename || 'sdxl-product-mockup.png'
      document.body.appendChild(link)
      link.click()
      link.remove()
      URL.revokeObjectURL(objectUrl)
    } catch {
      window.open(url, '_blank', 'noopener,noreferrer')
    }
  }

  const progressStage = liveProgress?.message || 'Waiting for backend progress update…'
  const hasRealStepProgress =
    liveProgress?.stage === 'DIFFUSION' &&
    Number(liveProgress?.total_steps) > 0 &&
    Number(liveProgress?.current_step) > 0
  const diffusionStepPercent = hasRealStepProgress
    ? Math.min(
        100,
        Math.round(
          (((Math.max(1, Number(liveProgress.current_image)) - 1) *
            Number(liveProgress.total_steps) +
            Number(liveProgress.current_step)) /
            (Math.max(1, Number(liveProgress.total_images)) *
              Number(liveProgress.total_steps))) *
            100
        )
      )
    : null

  return (
    <section className="container">
      <div className="page-header">
        <div>
          <h1>SDXL Product Mockup Studio</h1>
          <p>
            Configure product attributes, preview Qwen2.5 prompt enhancement, and
            render commercial mockups with your trained SDXL Product LoRA.
          </p>
        </div>

        <div className="model-status-pill" title="Backend SDXL & LoRA status">
          <span className={`status-dot ${modelInfo ? '' : 'offline'}`} />
          <span>
            {modelInfo
              ? `${modelInfo.base_model_short || 'SDXL 1.0'} · ${modelInfo.device?.toUpperCase() || 'AUTO'}${modelInfo.lora_configured ? ` · LoRA r${modelInfo.lora_rank || 16}` : ''}`
              : 'Backend connecting…'}
          </span>
        </div>
      </div>

      {/* Quick Presets */}
      <div className="preset-bar">
        <span className="preset-label">Quick examples:</span>
        {QUICK_PRESETS.map((preset) => (
          <button
            key={preset.label}
            type="button"
            className="preset-chip"
            onClick={() => applyQuickPreset(preset)}
          >
            {preset.label}
          </button>
        ))}
      </div>

      <div className="work-grid">
        {/* Left Controls Panel */}
        <form className="card studio-form" onSubmit={handleGenerate}>
          <div className="card-title-row">
            <h2 className="card-title">
              <SlidersHorizontal size={18} className="card-title-icon" />
              <span>Product &amp; Studio Controls</span>
            </h2>
            <span className="dim-badge">
              {resolutionMode === 'fast' ? selectedRatioSpec.fast : selectedRatioSpec.standard}
            </span>
          </div>

          <div className="form-group">
            <div className="label-row">
              <label className="form-label" htmlFor="product-prompt">
                Product Description
              </label>
              <span className="char-count">{prompt.length} / 600</span>
            </div>
            <textarea
              id="product-prompt"
              className="form-control"
              placeholder="e.g., Minimal matte black wireless over-ear headphones with brushed silver hinges"
              value={prompt}
              onChange={(e) => setPrompt(e.target.value)}
              maxLength={600}
              required
            />
          </div>

          <div className="form-row-2">
            <div className="form-group">
              <label className="form-label" htmlFor="product-category">
                Category
              </label>
              <select
                id="product-category"
                className="form-control"
                value={category}
                onChange={(e) => setCategory(e.target.value)}
              >
                {PRODUCT_CATEGORIES.map((item) => (
                  <option key={item} value={item}>
                    {item}
                  </option>
                ))}
              </select>
            </div>

            <div className="form-group">
              <label className="form-label" htmlFor="image-style">
                Photography Style
              </label>
              <select
                id="image-style"
                className="form-control"
                value={style}
                onChange={(e) => setStyle(e.target.value)}
              >
                {IMAGE_STYLES.map((item) => (
                  <option key={item} value={item}>
                    {item}
                  </option>
                ))}
              </select>
            </div>
          </div>

          <div className="form-row-2">
            <div className="form-group">
              <label className="form-label" htmlFor="product-color">
                <Palette size={13} className="inline-icon" /> Color
              </label>
              <input
                id="product-color"
                type="text"
                className="form-control"
                placeholder="e.g., Matte Black, Sage Green"
                value={color}
                onChange={(e) => setColor(e.target.value)}
                maxLength={80}
              />
            </div>

            <div className="form-group">
              <label className="form-label" htmlFor="product-material">
                <Layers size={13} className="inline-icon" /> Material
              </label>
              <input
                id="product-material"
                type="text"
                className="form-control"
                placeholder="e.g., Brushed Aluminum, Oak"
                value={material}
                onChange={(e) => setMaterial(e.target.value)}
                maxLength={80}
              />
            </div>
          </div>

          <div className="form-row-2">
            <div className="form-group">
              <label className="form-label" htmlFor="background-style">
                Background
              </label>
              <select
                id="background-style"
                className="form-control"
                value={background}
                onChange={(e) => setBackground(e.target.value)}
              >
                {BACKGROUNDS.map((item) => (
                  <option key={item} value={item}>
                    {item}
                  </option>
                ))}
              </select>
            </div>

            <div className="form-group">
              <label className="form-label" htmlFor="lighting-style">
                <Sun size={13} className="inline-icon" /> Lighting
              </label>
              <select
                id="lighting-style"
                className="form-control"
                value={lighting}
                onChange={(e) => setLighting(e.target.value)}
              >
                {LIGHTING_OPTIONS.map((item) => (
                  <option key={item} value={item}>
                    {item}
                  </option>
                ))}
              </select>
            </div>
          </div>

          <div className="form-row-2">
            <div className="form-group">
              <label className="form-label" htmlFor="camera-angle">
                <Camera size={13} className="inline-icon" /> Camera Angle
              </label>
              <select
                id="camera-angle"
                className="form-control"
                value={cameraAngle}
                onChange={(e) => setCameraAngle(e.target.value)}
              >
                {CAMERA_ANGLES.map((item) => (
                  <option key={item} value={item}>
                    {item}
                  </option>
                ))}
              </select>
            </div>

            <div className="form-group">
              <label className="form-label" htmlFor="aspect-ratio">
                Aspect Ratio
              </label>
              <select
                id="aspect-ratio"
                className="form-control"
                value={aspectRatio}
                onChange={(e) => setAspectRatio(e.target.value)}
              >
                {ASPECT_RATIOS.map((ratio) => (
                  <option key={ratio.id} value={ratio.id}>
                    {ratio.label} ({resolutionMode === 'fast' ? ratio.fast : ratio.standard})
                  </option>
                ))}
              </select>
            </div>
          </div>

          <div className="form-row-2">
            <div className="form-group">
              <label className="form-label" htmlFor="resolution-mode">
                Resolution Profile
              </label>
              <select
                id="resolution-mode"
                className="form-control"
                value={resolutionMode}
                onChange={(e) => setResolutionMode(e.target.value)}
              >
                <option value="standard">Standard SDXL (1024px)</option>
                <option value="fast">Fast Training Res (640px)</option>
              </select>
            </div>

            <div className="form-group">
              <label className="form-label" htmlFor="num-images">
                Images per Run
              </label>
              <select
                id="num-images"
                className="form-control"
                value={numImages}
                onChange={(e) => setNumImages(Number(e.target.value))}
              >
                {[1, 2, 3, 4].map((n) => (
                  <option key={n} value={n}>
                    {n} {n === 1 ? 'image' : 'images'}
                  </option>
                ))}
              </select>
            </div>
          </div>

          {/* Diffusion & LoRA Tuners */}
          <div className="tuning-panel">
            <div className="form-group">
              <div className="label-row">
                <label className="form-label" htmlFor="lora-scale">
                  LoRA Strength
                </label>
                <span className="char-count">
                  {Number(loraScale).toFixed(2)} {Number(loraScale) === 0 ? '(Base SDXL)' : ''}
                </span>
              </div>
              <input
                id="lora-scale"
                type="range"
                min="0"
                max="1.5"
                step="0.05"
                className="range-input"
                value={loraScale}
                onChange={(e) => setLoraScale(Number(e.target.value))}
              />
            </div>

            <div className="form-row-3">
              <div className="form-group">
                <label className="form-label" htmlFor="steps-input">
                  Steps
                </label>
                <input
                  id="steps-input"
                  type="number"
                  min={1}
                  max={75}
                  className="form-control"
                  value={steps}
                  onChange={(e) => setSteps(Number(e.target.value))}
                />
              </div>

              <div className="form-group">
                <label className="form-label" htmlFor="cfg-input">
                  CFG Scale
                </label>
                <input
                  id="cfg-input"
                  type="number"
                  min={1}
                  max={20}
                  step={0.5}
                  className="form-control"
                  value={guidanceScale}
                  onChange={(e) => setGuidanceScale(Number(e.target.value))}
                />
              </div>

              <div className="form-group">
                <label className="form-label" htmlFor="seed-input">
                  Seed
                </label>
                <div className="seed-row">
                  <input
                    id="seed-input"
                    type="number"
                    min={0}
                    max={2147483647}
                    placeholder="Random"
                    className="form-control"
                    value={seed}
                    onChange={(e) => setSeed(e.target.value)}
                  />
                  <button
                    type="button"
                    className="btn-icon"
                    title="Generate random seed"
                    onClick={randomizeSeed}
                  >
                    <Shuffle size={15} />
                  </button>
                </div>
              </div>
            </div>

            <div className="form-group" style={{ marginBottom: 0 }}>
              <label className="form-label" htmlFor="negative-prompt">
                Extra Negative Prompt (Optional)
              </label>
              <input
                id="negative-prompt"
                type="text"
                className="form-control"
                placeholder="e.g., busy reflections, plastic texture, dark shadows"
                value={negativePrompt}
                onChange={(e) => setNegativePrompt(e.target.value)}
                maxLength={400}
              />
            </div>
          </div>

          {/* Prompt Enhancement Preview Box */}
          <div className="enhance-panel">
            <div className="enhance-header">
              <label className="checkbox-row">
                <input
                  type="checkbox"
                  checked={enhanceEnabled}
                  onChange={(e) => setEnhanceEnabled(e.target.checked)}
                />
                <span>Use Qwen2.5 prompt enhancement</span>
              </label>

              <button
                type="button"
                className="btn btn-secondary btn-sm"
                onClick={handlePreviewPrompt}
                disabled={isEnhancing || isGenerating}
              >
                {isEnhancing ? (
                  <>
                    <Loader2 size={14} className="spinner" />
                    <span>Enhancing…</span>
                  </>
                ) : (
                  <>
                    <Eye size={14} />
                    <span>Preview Prompt</span>
                  </>
                )}
              </button>
            </div>

            {previewPromptText && (
              <div className="preview-prompt-editor">
                <div className="label-row">
                  <span className="meta-label" style={{ marginBottom: 0 }}>
                    <Wand2 size={12} /> Enhanced Prompt ({previewMethod || 'preview'})
                  </span>
                  <button
                    type="button"
                    className="btn-link"
                    onClick={() => {
                      setPreviewPromptText('')
                      setPreviewMethod('')
                    }}
                  >
                    Clear override
                  </button>
                </div>
                <textarea
                  className="form-control form-control-sm"
                  value={previewPromptText}
                  onChange={(e) => setPreviewPromptText(e.target.value)}
                  rows={3}
                />
              </div>
            )}
          </div>

          {error && (
            <div className="alert-error" role="alert">
              <AlertCircle size={18} style={{ flexShrink: 0, marginTop: 2 }} />
              <span>{error}</span>
            </div>
          )}

          <button
            type="submit"
            className="btn btn-primary btn-full"
            disabled={isGenerating}
          >
            {isGenerating ? (
              <>
                <Loader2 size={18} className="spinner" />
                <span>Generating ({elapsedSeconds}s)…</span>
              </>
            ) : (
              <>
                <Sparkles size={18} />
                <span>Generate SDXL Mockup</span>
              </>
            )}
          </button>
        </form>

        {/* Right Preview & Telemetry Panel */}
        <div className="card preview-card">
          <div className="preview-header">
            <div>
              <h2>Generated Output</h2>
              {activeImage && (
                <span className="preview-submeta">
                  {activeImage.width}×{activeImage.height} · Seed {activeImage.seed}
                </span>
              )}
            </div>
            <div className="preview-actions">
              {activeImageUrl && (
                <button
                  type="button"
                  className="btn btn-secondary"
                  onClick={() => handleDownload(activeImage)}
                >
                  <Download size={16} />
                  <span>Download PNG</span>
                </button>
              )}
              {result && !isGenerating && (
                <button
                  type="button"
                  className="btn btn-secondary"
                  onClick={handleGenerate}
                >
                  <RefreshCw size={15} />
                  <span>Regenerate</span>
                </button>
              )}
            </div>
          </div>

          <div className="preview-stage">
            {isGenerating ? (
              <div className="preview-empty">
                <div className="preview-empty-icon">
                  <Loader2 size={26} className="spinner" />
                </div>
                <h3>Rendering with SDXL + Product LoRA</h3>
                <p className="progress-stage-text">{progressStage}</p>
                <div className="progress-track">
                  {hasRealStepProgress ? (
                    <div
                      className="progress-bar-determinate"
                      style={{ width: `${diffusionStepPercent}%` }}
                    />
                  ) : (
                    <div className="progress-bar-indeterminate" />
                  )}
                </div>
                <p className="progress-elapsed">
                  Elapsed: <strong>{elapsedSeconds}s</strong>
                  {typeof liveProgress?.estimated_remaining_seconds === 'number' &&
                    hasRealStepProgress && (
                      <>
                        {' '}
                        · Est. diffusion remaining:{' '}
                        <strong>~{Math.round(liveProgress.estimated_remaining_seconds)}s</strong>
                      </>
                    )}
                  {' · '}
                  {modelInfo?.device === 'cuda'
                    ? 'GPU acceleration active'
                    : 'Running on CPU (no GPU acceleration; live steps logged in backend/logs/generation.log)'}
                </p>
              </div>
            ) : activeImageUrl ? (
              <img
                src={activeImageUrl}
                alt={result?.enhanced_prompt || result?.original_prompt}
                className="preview-image"
              />
            ) : (
              <div className="preview-empty">
                <div className="preview-empty-icon">
                  <ImageIcon size={24} />
                </div>
                <h3>Ready for studio rendering</h3>
                <p>
                  Describe your product, preview the Qwen-enhanced prompt if desired,
                  and click <strong>Generate SDXL Mockup</strong>.
                </p>
              </div>
            )}
          </div>

          {/* Multi-image Thumbnail Strip */}
          {generatedImages.length > 1 && (
            <div className="thumb-strip">
              {generatedImages.map((img, idx) => (
                <button
                  key={img.filename}
                  type="button"
                  className={`thumb-btn ${idx === selectedIndex ? 'active' : ''}`}
                  onClick={() => setSelectedIndex(idx)}
                >
                  <img src={resolveImageUrl(img.image_url)} alt={`Variant ${idx + 1}`} />
                  <span>Seed {img.seed}</span>
                </button>
              ))}
            </div>
          )}

          {/* Before & After Prompt Comparison + Telemetry */}
          {result && (
            <div className="metadata-grid">
              <div className="prompt-compare-grid">
                <div className="meta-box">
                  <div className="meta-label">
                    <span>Original Prompt</span>
                  </div>
                  <div className="meta-value">{result.original_prompt}</div>
                </div>
                <div className="meta-box meta-box-accent">
                  <div className="meta-label">
                    <Wand2 size={13} />
                    <span>Enhanced Prompt ({result.enhancement_method})</span>
                  </div>
                  <div className="meta-value">{result.enhanced_prompt}</div>
                </div>
              </div>

              <div className="meta-stats">
                <div className="stat-chip">
                  <Activity size={15} className="stat-icon" />
                  <div>
                    <span>
                      CLIP Similarity:{' '}
                      <strong>
                        {typeof activeImage?.clip_similarity === 'number'
                          ? activeImage.clip_similarity.toFixed(4)
                          : 'Unavailable'}
                      </strong>
                    </span>
                    <small className="stat-disclaimer">
                      Alignment metric only — not a guarantee of visual quality
                    </small>
                  </div>
                </div>

                <div className="stat-chip">
                  <Clock size={15} className="stat-icon" />
                  <span>
                    Render Time: <strong>{result.generation_time_seconds}s</strong>
                  </span>
                </div>

                <div className="stat-chip">
                  <Cpu size={15} className="stat-icon" />
                  <span>
                    Device: <strong>{result.device?.toUpperCase()}</strong>
                  </span>
                </div>

                <div className="stat-chip">
                  <Layers size={15} className="stat-icon" />
                  <span>
                    Pipeline:{' '}
                    <strong>
                      {result.lora_applied
                        ? `SDXL + LoRA (${result.lora_scale?.toFixed(2)})`
                        : 'SDXL 1.0 Base'}
                    </strong>
                  </span>
                </div>
              </div>
            </div>
          )}
        </div>
      </div>
    </section>
  )
}

export default Work
