import type { PredictionResult } from '../types'

const DEFAULT_API_BASE_URL = 'http://127.0.0.1:8000'
const REQUEST_TIMEOUT_MS = 60_000

export class PredictionApiError extends Error {
  readonly status?: number
  constructor(message: string, status?: number) { super(message); this.name = 'PredictionApiError'; this.status = status }
}

export const apiBaseUrl = () => (import.meta.env.VITE_API_BASE_URL?.trim() || DEFAULT_API_BASE_URL).replace(/\/$/, '')
const isProbability = (value: unknown): value is number => typeof value === 'number' && Number.isFinite(value) && value >= 0 && value <= 1

function parsePrediction(payload: unknown): PredictionResult {
  const invalid = () => new PredictionApiError('The prediction service returned an invalid response.')
  if (!payload || typeof payload !== 'object') throw invalid()
  const data = payload as Record<string, unknown>
  const probabilities = data.probabilities as Record<string, unknown> | null
  if (!probabilities || typeof probabilities !== 'object' || typeof data.emotion !== 'string' || !isProbability(data.confidence)) throw invalid()
  const labels = Object.keys(probabilities)
  if (labels.length !== 5 && labels.length !== 8) throw invalid()
  if (!labels.every((label) => isProbability(probabilities[label]))) throw invalid()
  if (!labels.includes(data.emotion)) throw invalid()
  if (!Number.isInteger(data.class_index) || data.class_index !== labels.indexOf(data.emotion)) throw invalid()
  const total = labels.reduce((sum, label) => sum + Number(probabilities[label]), 0)
  if (Math.abs(total - 1) > 0.001) throw invalid()
  const model = data.model as Record<string, unknown> | null
  if (!model || typeof model !== 'object' || typeof model.identifier !== 'string' || !model.identifier || typeof model.version !== 'string' || !model.version) throw invalid()
  return { emotion: data.emotion, confidence: data.confidence as number, probabilities: Object.fromEntries(labels.map((label) => [label, probabilities[label] as number])), uncertain: data.uncertain === true }
}

function messageForStatus(status: number, detail: unknown): string {
  if (status === 401) return 'Your session has expired. Please sign in again.'
  if (status === 400) return 'The WAV audio could not be processed. Choose another recording and try again.'
  if (status === 413) return 'This WAV file is larger than the 4 MiB upload size limit.'
  if (status === 415) return 'Only valid WAV audio files are supported.'
  if (status === 503) return 'The prediction service is temporarily unavailable. Please try again shortly.'
  if (status === 500) return 'The prediction service encountered an unexpected error. Please try again.'
  return typeof detail === 'string' && detail.length <= 180 ? detail : 'The prediction request could not be completed.'
}

export async function predictAudio(file: File, request: typeof fetch = fetch, timeoutMs = REQUEST_TIMEOUT_MS, token?: string): Promise<PredictionResult> {
  const controller = new AbortController(); const timeout = window.setTimeout(() => controller.abort(), timeoutMs); const body = new FormData(); body.append('file', file)
  try {
    const headers = token ? { Authorization: `Bearer ${token}` } : undefined
    const response = await request(`${apiBaseUrl()}/api/v1/predict`, { method: 'POST', body, signal: controller.signal, headers })
    const payload: unknown = await response.json().catch(() => null)
    if (!response.ok) throw new PredictionApiError(messageForStatus(response.status, (payload as { detail?: unknown } | null)?.detail), response.status)
    return parsePrediction(payload)
  } catch (error) {
    if (error instanceof PredictionApiError) throw error
    if (error instanceof DOMException && error.name === 'AbortError') throw new PredictionApiError('The prediction request timed out. Check that the backend is running and try again.')
    throw new PredictionApiError('The prediction service is unavailable. Check that the backend is running and try again.')
  } finally { window.clearTimeout(timeout) }
}
