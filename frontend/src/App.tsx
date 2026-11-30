import { BrainCircuit, Info, LogOut, Mic, Upload } from 'lucide-react'
import { useCallback, useEffect, useRef, useState } from 'react'
import { HistoryPage } from './components/HistoryPage'
import { LoginPage } from './components/LoginPage'
import { RecordPanel } from './components/RecordPanel'
import { ResultCard } from './components/ResultCard'
import { UploadPanel } from './components/UploadPanel'
import { AudioConversionError, convertUploadToWav, fileExtension, isWavFile, readWavDuration, validateSourceFile } from './services/audioConversion'
import { MAX_AUDIO_BYTES } from './services/audioRecording'
import { clearSession, loadSession, notifySignOut, saveSession, type Session } from './services/auth'
import { recordHistory } from './services/history'
import { PredictionApiError, predictAudio } from './services/predictionApi'
import { EMOTIONS, type PredictionResult } from './types'
import './recording.css'

type SourceTab = 'upload' | 'record'
type Phase = 'idle' | 'selected' | 'converting' | 'analysing' | 'success' | 'error'
type Route = 'analyse' | 'history'

const RECORDING_FILE_NAME = 'microphone-recording.wav'
const SIGN_IN_EXPIRED_MESSAGE = 'Your sign-in has expired. Please sign in again.'
const SESSION_EXPIRED_MESSAGE = 'Your session has expired. Please sign in again.'
const currentRoute = (): Route => (window.location.hash === '#/history' ? 'history' : 'analyse')

export default function App() {
  const [session, setSession] = useState<Session | null>(() => loadSession())
  const [notice, setNotice] = useState<string | null>(null)

  const endSession = useCallback((reason: string | null) => {
    clearSession()
    setSession(null)
    setNotice(reason)
  }, [])

  if (!session) {
    return <LoginPage notice={notice} onSignedIn={(next) => {
      saveSession(next)
      recordHistory({ username: next.username, event: 'login' })
      setNotice(null)
      setSession(next)
    }} />
  }

  const signOut = async () => {
    recordHistory({ username: session.username, event: 'logout' })
    await notifySignOut(session.token)
    endSession(null)
  }

  return <Workspace key={session.token} session={session} onSignOut={signOut} onSessionExpired={(reason) => endSession(reason)} />
}

interface WorkspaceProps { session: Session; onSignOut: () => Promise<void>; onSessionExpired: (reason: string) => void }

function Workspace({ session, onSignOut, onSessionExpired }: WorkspaceProps) {
  const [route, setRoute] = useState<Route>(currentRoute)
  const [tab, setTab] = useState<SourceTab>('upload')
  const [file, setFile] = useState<File | null>(null)
  const [duration, setDuration] = useState<number | null>(null)
  const [conversionNotice, setConversionNotice] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [result, setResult] = useState<PredictionResult | undefined>()
  const [phase, setPhase] = useState<Phase>('idle')
  const selection = useRef(0)

  useEffect(() => {
    const onHashChange = () => setRoute(currentRoute())
    window.addEventListener('hashchange', onHashChange)
    return () => window.removeEventListener('hashchange', onHashChange)
  }, [])

  useEffect(() => {
    const timer = window.setTimeout(() => onSessionExpired(SIGN_IN_EXPIRED_MESSAGE), Math.max(0, session.expiresAt - Date.now()))
    return () => window.clearTimeout(timer)
  }, [session.expiresAt, onSessionExpired])

  const reset = () => {
    selection.current += 1
    setFile(null)
    setDuration(null)
    setConversionNotice(null)
    setError(null)
    setResult(undefined)
    setPhase('idle')
  }

  const chooseFile = async (selected: File) => {
    const current = ++selection.current
    setResult(undefined)
    setError(null)
    setConversionNotice(null)
    setFile(null)
    setDuration(null)
    const problem = validateSourceFile(selected)
    if (problem) {
      setError(problem)
      setPhase('error')
      return
    }
    if (isWavFile(selected) && selected.size <= MAX_AUDIO_BYTES) {
      const seconds = readWavDuration(await selected.arrayBuffer().catch(() => new ArrayBuffer(0)))
      if (current !== selection.current) return
      setFile(selected)
      setDuration(seconds)
      setPhase('selected')
      return
    }
    setPhase('converting')
    try {
      const converted = await convertUploadToWav(selected)
      if (current !== selection.current) return
      setFile(converted.file)
      setDuration(converted.durationSeconds)
      const rateText = converted.resampled ? 'resampled to 16 kHz because the file would otherwise exceed 4 MiB' : `kept at its original ${(converted.sampleRate / 1000).toFixed(1)} kHz`
      setConversionNotice(`Converted ${fileExtension(selected.name).toUpperCase()} to WAV in your browser (${converted.durationSeconds.toFixed(1)} seconds, ${rateText}).`)
      setPhase('selected')
    } catch (caught) {
      if (current !== selection.current) return
      setError(caught instanceof AudioConversionError ? caught.message : 'The file could not be converted to WAV.')
      setPhase('error')
    }
  }

  const changeTab = (next: SourceTab) => {
    if (next !== tab) reset()
    setTab(next)
  }

  const analyse = async () => {
    if (!file || phase === 'analysing' || phase === 'converting') return
    const sourceTab = tab
    const analysed = file
    const analysedDuration = duration
    setError(null)
    setResult(undefined)
    setPhase('analysing')
    try {
      const prediction = await predictAudio(analysed, fetch, undefined, session.token)
      setResult(prediction)
      setPhase('success')
      recordHistory({
        username: session.username,
        event: 'prediction',
        source: sourceTab === 'record' ? 'Record' : 'Upload',
        fileName: sourceTab === 'record' ? RECORDING_FILE_NAME : analysed.name,
        durationSeconds: analysedDuration,
        emotion: prediction.emotion,
        confidence: prediction.confidence,
        probabilities: prediction.probabilities,
        uncertain: prediction.uncertain === true,
      })
    } catch (caught) {
      if (caught instanceof PredictionApiError && caught.status === 401) {
        onSessionExpired(SESSION_EXPIRED_MESSAGE)
        return
      }
      setError(caught instanceof PredictionApiError ? caught.message : 'The prediction request could not be completed.')
      setPhase('error')
    }
  }

  const status = phase === 'converting' ? 'Converting your file to WAV. This may take a moment.'
    : phase === 'analysing' ? 'Analysing… this can take up to about 15 seconds.'
    : phase === 'success' ? (result?.uncertain ? 'Not sure. Try speaking clearly for 3–5 seconds.' : 'Your result is ready.')
    : phase === 'error' ? 'Please choose another file or try again.'
    : file ? `${file.name} is ready to check.`
    : 'Choose an audio recording to get started.'

  return <div className="app-shell">
    <header className="site-header">
      <a className="brand" href="#/" aria-label="Vemotion home"><span className="brand-mark" aria-hidden="true"><BrainCircuit size={22} /></span><span>Vemotion</span></a>
      <div className="header-end">
        <nav className="site-nav" aria-label="Main">
          <a href="#/" aria-current={route === 'analyse' ? 'page' : undefined}>Analyse</a>
          <a href="#/history" aria-current={route === 'history' ? 'page' : undefined}>History</a>
        </nav>
        <div className="session">
          <span>Signed in as <strong>{session.username}</strong></span>
          <button className="secondary-button" type="button" onClick={() => void onSignOut()}><LogOut size={16} aria-hidden="true" /> Log out</button>
        </div>
      </div>
    </header>

    {route === 'history' ? <HistoryPage /> : <>
      <main id="analysis">
        <section className="intro" aria-labelledby="page-title">
          <p className="eyebrow">Voice emotion checker</p>
          <h1 id="page-title">Understand the emotion in a voice recording.</h1>
          <p className="lead">Upload an audio file (WAV, MP3, M4A and more) or record a short message. We will show the emotion our AI thinks is most likely.</p>
          <div className="emotion-chips" aria-label="Emotions this tool can recognise">{EMOTIONS.map((emotion) => <span key={emotion}>{emotion}</span>)}</div>
        </section>
        <section className="workspace" aria-label="Audio analysis workspace">
          <div className="source-card">
            <div className="tab-list" role="tablist" aria-label="Audio source">
              <button role="tab" id="upload-tab" type="button" aria-selected={tab === 'upload'} className={tab === 'upload' ? 'active' : ''} onClick={() => changeTab('upload')}><Upload size={16} aria-hidden="true" /> Upload</button>
              <button role="tab" id="record-tab" type="button" aria-selected={tab === 'record'} className={tab === 'record' ? 'active' : ''} onClick={() => changeTab('record')}><Mic size={16} aria-hidden="true" /> Record</button>
            </div>
            {tab === 'upload' ? <>
              <UploadPanel file={file} error={error} notice={conversionNotice} converting={phase === 'converting'} onFileSelected={(selected) => void chooseFile(selected)} onRemove={reset} />
              <div className="action-row">
                <p aria-live="polite" className="status-message" aria-busy={phase === 'analysing'}>{status}</p>
                <button className="analyse-button" type="button" disabled={!file || phase === 'analysing' || phase === 'converting'} onClick={() => void analyse()}>{phase === 'analysing' ? 'Analysing…' : phase === 'error' && file ? 'Try again' : 'Check emotion'}</button>
              </div>
            </> : <RecordPanel analysing={phase === 'analysing'} error={error} onReady={(recorded) => void chooseFile(recorded)} onDiscard={reset} onError={(message) => { setError(message); setPhase('error') }} onAnalyse={() => void analyse()} />}
          </div>
          <ResultCard result={result} />
        </section>
        <aside className="estimate-note"><Info size={18} aria-hidden="true" /><p>This result is an AI estimate. It can be affected by your voice, accent, background noise, and recording quality. For best results, speak for at least one second in a quiet place. It is not a medical, legal, or safety assessment.</p></aside>
      </main>
    </>}
    <footer><span>Speech Emotion Recognition System</span></footer>
  </div>
}
