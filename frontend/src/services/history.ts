import { ALL_EMOTIONS, type Emotion } from '../types'

const HISTORY_KEY = 'ser.history.v1'
export const MAX_HISTORY_ENTRIES = 500
const EVENTS = ['login', 'logout', 'prediction'] as const
const SOURCES = ['Upload', 'Record'] as const

export type HistoryEvent = (typeof EVENTS)[number]
export type HistorySource = (typeof SOURCES)[number]
export type EmotionScores = Record<Emotion, number>
/** Canonical order for CSV columns: the eight-label names, of which the current five are a subset. */
export const KNOWN_EMOTIONS: readonly string[] = ALL_EMOTIONS

export interface HistoryEntry {
  id: string
  /** ISO 8601 time in UTC. */
  timestamp: string
  username: string
  event: HistoryEvent
  source?: HistorySource
  fileName?: string
  durationSeconds?: number | null
  emotion?: Emotion
  confidence?: number
  probabilities?: EmotionScores
  uncertain?: boolean
}

export type NewHistoryEntry = Omit<HistoryEntry, 'id' | 'timestamp'>

const isScore = (value: unknown): value is number => typeof value === 'number' && Number.isFinite(value) && value >= 0 && value <= 1

const isEntry = (value: unknown): value is HistoryEntry => {
  if (!value || typeof value !== 'object') return false
  const data = value as Record<string, unknown>
  if (typeof data.id !== 'string' || typeof data.timestamp !== 'string' || typeof data.username !== 'string') return false
  if (!(EVENTS as readonly string[]).includes(data.event as string)) return false
  if (data.uncertain !== undefined && typeof data.uncertain !== 'boolean') return false
  if (data.emotion !== undefined && (typeof data.emotion !== 'string' || !data.emotion)) return false
  if (data.probabilities !== undefined) {
    const scores = data.probabilities as Record<string, unknown>
    if (!scores || typeof scores !== 'object' || Object.keys(scores).length === 0 || !Object.values(scores).every(isScore)) return false
  }
  return true
}

const newId = () => (typeof crypto !== 'undefined' && 'randomUUID' in crypto ? crypto.randomUUID() : `${Date.now().toString(36)}-${Math.random().toString(36).slice(2)}`)

/** Returns the stored history oldest first. Unreadable storage gives an empty list. */
export function loadHistory(): HistoryEntry[] {
  try {
    const raw = window.localStorage.getItem(HISTORY_KEY)
    if (!raw) return []
    const parsed: unknown = JSON.parse(raw)
    return Array.isArray(parsed) ? parsed.filter(isEntry) : []
  } catch {
    return []
  }
}

/** Adds one entry, keeping only the newest MAX_HISTORY_ENTRIES. Returns the saved entry, or null if storage refused it. */
export function recordHistory(entry: NewHistoryEntry, now: Date = new Date()): HistoryEntry | null {
  const saved: HistoryEntry = { ...entry, id: newId(), timestamp: now.toISOString() }
  try {
    const next = [...loadHistory(), saved].slice(-MAX_HISTORY_ENTRIES)
    window.localStorage.setItem(HISTORY_KEY, JSON.stringify(next))
    return saved
  } catch {
    return null
  }
}

export function clearHistory(): void {
  try {
    window.localStorage.removeItem(HISTORY_KEY)
  } catch {
    // Nothing to clear when storage is unavailable.
  }
}

export interface HistoryFilter { emotion?: Emotion | ''; username?: string }

export function filterHistory(entries: HistoryEntry[], filter: HistoryFilter): HistoryEntry[] {
  return entries.filter((entry) => (!filter.emotion || entry.emotion === filter.emotion) && (!filter.username || entry.username === filter.username))
}

/** Newest first, as shown on the History page. */
export function newestFirst(entries: HistoryEntry[]): HistoryEntry[] {
  return [...entries].reverse()
}

/** Quotes a CSV field and neutralises spreadsheet formulas (cells starting with = + - @). */
export function csvCell(value: unknown): string {
  if (value === undefined || value === null) return ''
  let text = String(value)
  if (/^[=+\-@\t\r]/.test(text)) text = `'${text}`
  return /[",\n\r]/.test(text) ? `"${text.replace(/"/g, '""')}"` : text
}

export function historyToCsv(entries: HistoryEntry[]): string {
  const columns = KNOWN_EMOTIONS.filter((emotion) => entries.some((entry) => entry.probabilities && emotion in entry.probabilities))
  const header = ['timestamp_utc', 'user', 'event', 'source', 'file_name', 'duration_seconds', 'emotion', 'confidence', 'not_sure', ...columns.map((emotion) => `probability_${emotion}`)]
  const rows = entries.map((entry) => [
    entry.timestamp,
    entry.username,
    entry.event,
    entry.source ?? '',
    entry.fileName ?? '',
    entry.durationSeconds === undefined || entry.durationSeconds === null ? '' : entry.durationSeconds.toFixed(2),
    entry.emotion ?? '',
    entry.confidence === undefined ? '' : entry.confidence.toFixed(4),
    entry.uncertain === undefined ? '' : entry.uncertain ? 'yes' : 'no',
    ...columns.map((emotion) => (entry.probabilities && entry.probabilities[emotion] !== undefined ? entry.probabilities[emotion].toFixed(4) : '')),
  ])
  return [header, ...rows].map((row) => row.map(csvCell).join(',')).join('\r\n') + '\r\n'
}
