import axios from 'axios'

const API_BASE_URL =
  import.meta.env.VITE_API_BASE_URL?.replace(/\/+$/, '') || 'http://localhost:8000'

const apiClient = axios.create({
  baseURL: API_BASE_URL,
  timeout: 1800000,
})

export function resolveImageUrl(imageUrl) {
  if (!imageUrl) return ''
  if (imageUrl.startsWith('http://') || imageUrl.startsWith('https://')) {
    return imageUrl
  }
  return `${API_BASE_URL}${imageUrl.startsWith('/') ? '' : '/'}${imageUrl}`
}

export async function checkHealth() {
  const response = await apiClient.get('/health')
  return response.data
}

export async function getModelInfo() {
  const response = await apiClient.get('/api/model-info')
  return response.data
}

export async function warmupModel() {
  const response = await apiClient.post('/api/model-load')
  return response.data
}

export async function enhancePromptPreview(payload) {
  const response = await apiClient.post('/api/enhance-prompt', payload)
  return response.data
}

export async function generateMockup(payload) {
  const headers = payload?.request_id ? { 'X-Request-ID': payload.request_id } : undefined
  const response = await apiClient.post('/api/generate', payload, { headers })
  return response.data
}

export async function getGenerationProgress(requestId) {
  const response = await apiClient.get(
    `/api/generate-progress/${encodeURIComponent(requestId)}`
  )
  return response.data
}

export async function getGallery() {
  const response = await apiClient.get('/api/gallery')
  return response.data
}

export async function getKaggleShowcase() {
  const response = await apiClient.get('/api/kaggle-showcase')
  return response.data
}
