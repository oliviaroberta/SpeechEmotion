import { Download, Trash2 } from 'lucide-react'
import { Fragment, useMemo, useState } from 'react'
import { EMOTIONS, type Emotion } from '../types'
import { KNOWN_EMOTIONS, clearHistory, filterHistory, historyToCsv, loadHistory, newestFirst, type HistoryEntry } from '../services/history'

const percent = (value: number) => `${Math.round(value * 100)}%`
const formatTime = (iso: string) => { const date = new Date(iso); return Number.isNaN(date.getTime()) ? iso : date.toLocaleString() }
const eventLabel: Record<HistoryEntry['event'], string> = { login: 'Signed in', logout: 'Signed out', prediction: 'Emotion checked' }

export function HistoryPage() {
  const [entries, setEntries] = useState<HistoryEntry[]>(() => loadHistory())
  const [emotion, setEmotion] = useState<Emotion | ''>('')
  const [username, setUsername] = useState('')
  const [expanded, setExpanded] = useState<string | null>(null)
  const [message, setMessage] = useState<string | null>(null)

  const users = useMemo(() => [...new Set(entries.map((entry) => entry.username))].sort(), [entries])
  const visible = useMemo(() => newestFirst(filterHistory(entries, { emotion, username })), [entries, emotion, username])

  const exportCsv = () => {
    try {
      const blob = new Blob([historyToCsv(visible)], { type: 'text/csv;charset=utf-8' })
      const url = URL.createObjectURL(blob)
      const link = document.createElement('a')
      link.href = url
      link.download = `speech-emotion-history-${new Date().toISOString().slice(0, 10)}.csv`
      document.body.appendChild(link)
      link.click()
      link.remove()
      URL.revokeObjectURL(url)
      setMessage(`Exported ${visible.length} ${visible.length === 1 ? 'entry' : 'entries'}.`)
    } catch {
      setMessage('The CSV file could not be created in this browser.')
    }
  }

  const clearAll = () => {
    if (!window.confirm('Clear all history stored in this browser? This cannot be undone.')) return
    clearHistory()
    setEntries([])
    setExpanded(null)
    setMessage('History cleared.')
  }

  return <main className="history-page" aria-labelledby="history-title">
    <section className="history-card">
      <div className="history-toolbar">
        <div><p className="eyebrow">Audit</p><h1 id="history-title">History</h1></div>
        <div className="history-actions">
          <button className="secondary-button" type="button" onClick={exportCsv} disabled={visible.length === 0}><Download size={16} aria-hidden="true" /> Export CSV</button>
          <button className="danger-button" type="button" onClick={clearAll} disabled={entries.length === 0}><Trash2 size={16} aria-hidden="true" /> Clear history</button>
        </div>
      </div>
      <p className="history-note">History is stored in this browser only. Other browsers and devices do not see it, and clearing site data removes it.</p>
      <div className="history-toolbar">
        <div className="history-filters">
          <label>Emotion
            <select value={emotion} onChange={(event) => setEmotion(event.target.value as Emotion | '')}>
              <option value="">All emotions</option>
              {KNOWN_EMOTIONS.filter((option) => (EMOTIONS as readonly string[]).includes(option) || entries.some((entry) => entry.emotion === option)).map((option) => <option key={option} value={option}>{option}</option>)}
            </select>
          </label>
          <label>User
            <select value={username} onChange={(event) => setUsername(event.target.value)}>
              <option value="">All users</option>
              {users.map((user) => <option key={user} value={user}>{user}</option>)}
            </select>
          </label>
        </div>
        <p className="status-message" role="status" aria-live="polite">{message ?? `${visible.length} of ${entries.length} entries shown.`}</p>
      </div>

      {visible.length === 0 ? <p className="empty-history">{entries.length === 0 ? 'No history yet. Sign-ins and emotion checks will appear here.' : 'No entries match these filters.'}</p> : <div className="history-table-wrap">
        <table className="history-table">
          <caption className="sr-only">Sign-ins, sign-outs and emotion checks, newest first. Select a row to see all scores.</caption>
          <thead><tr><th scope="col">Date and time</th><th scope="col">User</th><th scope="col">Event</th><th scope="col">Source</th><th scope="col">Emotion</th><th scope="col" className="numeric">Confidence</th></tr></thead>
          <tbody>
            {visible.map((entry) => {
              const isOpen = expanded === entry.id
              const hasScores = Boolean(entry.probabilities)
              return <Fragment key={entry.id}>
                <tr>
                  <td>{hasScores ? <button className="row-toggle" type="button" aria-expanded={isOpen} aria-controls={`scores-${entry.id}`} onClick={() => setExpanded(isOpen ? null : entry.id)}>{formatTime(entry.timestamp)}</button> : formatTime(entry.timestamp)}</td>
                  <td>{entry.username}</td>
                  <td>{eventLabel[entry.event]}</td>
                  <td>{entry.source ? `${entry.source}${entry.fileName ? `: ${entry.fileName}` : ''}` : '-'}</td>
                  <td style={{ textTransform: 'capitalize' }}>{entry.uncertain ? <span>{entry.emotion ?? '-'} <span className="uncertain-tag">not sure</span></span> : (entry.emotion ?? '-')}</td>
                  <td className="numeric">{entry.confidence === undefined ? '-' : percent(entry.confidence)}</td>
                </tr>
                {isOpen && entry.probabilities && <tr className="scores-row" id={`scores-${entry.id}`}>
                  <td colSpan={6}>
                    <dl className="scores-grid" aria-label={`All emotion scores for ${formatTime(entry.timestamp)}`}>
                      {Object.keys(entry.probabilities).map((emotion) => <div key={emotion}><dt>{emotion}</dt><dd>{percent(entry.probabilities![emotion])}</dd></div>)}
                    </dl>
                    {entry.durationSeconds !== undefined && entry.durationSeconds !== null && <p className="history-note">Recording length: {entry.durationSeconds.toFixed(1)} seconds</p>}
                  </td>
                </tr>}
              </Fragment>
            })}
          </tbody>
        </table>
      </div>}
    </section>
  </main>
}
