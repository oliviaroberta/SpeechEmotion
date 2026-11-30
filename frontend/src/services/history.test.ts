import { afterEach, describe, expect, it, vi } from 'vitest'
import { MAX_HISTORY_ENTRIES, clearHistory, csvCell, filterHistory, historyToCsv, loadHistory, newestFirst, recordHistory, type HistoryEntry } from './history'

const KEY = 'ser.history.v1'
const probabilities = { neutral: .1, calm: .1, happy: .5, sad: .05, angry: .05, fearful: .05, disgust: .05, surprised: .1 }
afterEach(() => { window.localStorage.clear(); vi.restoreAllMocks() })

describe('history storage', () => {
  it('records entries with an id and UTC timestamp, oldest first in storage', () => {
    const saved = recordHistory({ username: 'demo', event: 'prediction', emotion: 'happy', confidence: .5, probabilities }, new Date('2026-03-01T09:30:00Z'))
    expect(saved).toMatchObject({ username: 'demo', timestamp: '2026-03-01T09:30:00.000Z', emotion: 'happy' })
    expect(saved?.id).toBeTruthy()
    recordHistory({ username: 'demo', event: 'logout' })
    expect(loadHistory().map((entry) => entry.event)).toEqual(['prediction', 'logout'])
  })

  it('keeps only the newest entries when the cap is reached', () => {
    for (let index = 0; index < MAX_HISTORY_ENTRIES + 3; index += 1) recordHistory({ username: `u${index}`, event: 'login' })
    const stored = loadHistory()
    expect(stored).toHaveLength(MAX_HISTORY_ENTRIES)
    expect(stored[0].username).toBe('u3')
    expect(stored.at(-1)?.username).toBe(`u${MAX_HISTORY_ENTRIES + 2}`)
  })

  it('ignores corrupted or invalid stored items instead of crashing', () => {
    window.localStorage.setItem(KEY, JSON.stringify([
      { id: 'ok', timestamp: '2026-01-01T00:00:00Z', username: 'demo', event: 'login' },
      { id: 'bad-event', timestamp: 'x', username: 'demo', event: 'hack' },
      { id: 'bad-score', timestamp: 'x', username: 'demo', event: 'prediction', probabilities: { happy: 2 } },
      'not an object',
    ]))
    expect(loadHistory().map((entry) => entry.id)).toEqual(['ok'])
    window.localStorage.setItem(KEY, '{not json')
    expect(loadHistory()).toEqual([])
  })

  it('returns null and keeps the app running when storage refuses a write', () => {
    vi.spyOn(window.localStorage, 'setItem').mockImplementation(() => { throw new DOMException('quota', 'QuotaExceededError') })
    expect(recordHistory({ username: 'demo', event: 'login' })).toBeNull()
  })

  it('treats blocked storage as empty and does not throw on clear', () => {
    vi.spyOn(window.localStorage, 'getItem').mockImplementation(() => { throw new Error('blocked') })
    vi.spyOn(window.localStorage, 'removeItem').mockImplementation(() => { throw new Error('blocked') })
    expect(loadHistory()).toEqual([])
    expect(() => clearHistory()).not.toThrow()
  })
})

describe('filtering and ordering', () => {
  const entries: HistoryEntry[] = [
    { id: '1', timestamp: 't1', username: 'demo', event: 'prediction', emotion: 'happy', probabilities },
    { id: '2', timestamp: 't2', username: 'other', event: 'prediction', emotion: 'sad', probabilities },
    { id: '3', timestamp: 't3', username: 'demo', event: 'login' },
  ]

  it('filters by emotion and by user, and excludes events without an emotion when filtering by emotion', () => {
    expect(filterHistory(entries, { emotion: 'happy' }).map((e) => e.id)).toEqual(['1'])
    expect(filterHistory(entries, { username: 'demo' }).map((e) => e.id)).toEqual(['1', '3'])
    expect(filterHistory(entries, { emotion: 'sad', username: 'demo' })).toEqual([])
  })

  it('shows newest first without mutating the input', () => {
    expect(newestFirst(entries).map((e) => e.id)).toEqual(['3', '2', '1'])
    expect(entries[0].id).toBe('1')
  })
})

describe('CSV export', () => {
  it('quotes commas, quotes and line breaks', () => {
    expect(csvCell('a,b')).toBe('"a,b"')
    expect(csvCell('say "hi"')).toBe('"say ""hi"""')
    expect(csvCell('line\nbreak')).toBe('"line\nbreak"')
    expect(csvCell(undefined)).toBe('')
  })

  it('neutralises spreadsheet formulas in user-supplied file names', () => {
    expect(csvCell('=HYPERLINK("http://x")')).toBe('"\'=HYPERLINK(""http://x"")"')
    expect(csvCell('+1+1')).toBe("'+1+1")
    expect(csvCell('-cmd')).toBe("'-cmd")
    expect(csvCell('@sum')).toBe("'@sum")
  })

  it('writes a header with all eight probability columns and one row per entry', () => {
    const csv = historyToCsv([{ id: '1', timestamp: '2026-01-01T00:00:00.000Z', username: 'demo', event: 'prediction', source: 'Upload', fileName: 'a.wav', durationSeconds: 3.5, emotion: 'happy', confidence: .5, probabilities }])
    const [header, row] = csv.trimEnd().split('\r\n')
    expect(header.split(',')).toEqual(['timestamp_utc', 'user', 'event', 'source', 'file_name', 'duration_seconds', 'emotion', 'confidence', 'not_sure', 'probability_neutral', 'probability_calm', 'probability_happy', 'probability_sad', 'probability_angry', 'probability_fearful', 'probability_disgust', 'probability_surprised'])
    expect(row.split(',')).toHaveLength(17)
    expect(row).toContain('a.wav')
    expect(row).toContain('0.5000')
  })
})
