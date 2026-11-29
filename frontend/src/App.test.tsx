import { cleanup, render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import App from './App'
import { ResultCard } from './components/ResultCard'
import { MAX_AUDIO_BYTES } from './services/audioRecording'
import type { PredictionResult } from './types'

const SESSION_KEY = 'ser.session.v1'
const HISTORY_KEY = 'ser.history.v1'
const wavFile = (name = 'voice.wav', size = 32) => new File([new Uint8Array(size)], name, { type: 'audio/wav' })
const audioFile = (name: string, size = 32) => new File([new Uint8Array(size)], name)
const apiResult = { emotion: 'happy', class_index: 2, confidence: .7, probabilities: { neutral: .02, calm: .03, happy: .7, sad: .04, angry: .05, fearful: .04, disgust: .03, surprised: .09 }, model: { identifier: 'cnn', version: '1.0.0' } }
const chooseInput = () => screen.getByLabelText(/choose audio file/i)

function seedSession(username = 'demo', expiresInMs = 60 * 60 * 1000) {
  window.sessionStorage.setItem(SESSION_KEY, JSON.stringify({ token: 'test-token', username, expiresAt: Date.now() + expiresInMs }))
}

beforeEach(() => {
  seedSession()
  window.location.hash = ''
})
afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
  vi.restoreAllMocks()
  window.sessionStorage.clear()
  window.localStorage.clear()
})

describe('speech emotion frontend foundation', () => {
  it('renders the initial interface with accessible controls', () => {
    render(<App />)
    expect(screen.getByRole('heading', { name: /understand the emotion/i })).toBeInTheDocument()
    expect(screen.getByRole('tab', { name: /upload/i })).toHaveAttribute('aria-selected', 'true')
    expect(chooseInput()).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /check emotion/i })).toBeDisabled()
    expect(screen.getByText(/supported: wav, mp3, m4a, aac, ogg, opus, webm or flac/i)).toBeInTheDocument()
    expect(screen.queryByText(/wav only/i)).not.toBeInTheDocument()
  })

  it('switches to the microphone recording interface', async () => {
    const user = userEvent.setup()
    render(<App />)
    await user.click(screen.getByRole('tab', { name: /record/i }))
    expect(screen.getByRole('button', { name: /start recording/i })).toBeInTheDocument()
  })

  it('accepts a valid WAV file and supports removal', async () => {
    const user = userEvent.setup()
    render(<App />)
    await user.upload(chooseInput(), wavFile('speech.wav'))
    expect(screen.getByText('speech.wav')).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /check emotion/i })).toBeEnabled()
    await user.click(screen.getByRole('button', { name: /remove selected file/i }))
    expect(screen.queryByText('speech.wav')).not.toBeInTheDocument()
    expect(screen.getByRole('button', { name: /check emotion/i })).toBeDisabled()
  })

  it('sends a WAV of exactly the 4 MiB limit without conversion', async () => {
    const user = userEvent.setup()
    render(<App />)
    await user.upload(chooseInput(), wavFile('boundary.wav', MAX_AUDIO_BYTES))
    expect(screen.getByText('boundary.wav')).toBeInTheDocument()
    expect(screen.queryByRole('alert')).not.toBeInTheDocument()
  })

  it('converts a WAV larger than the limit in the browser, and says so if decoding is unavailable', async () => {
    const user = userEvent.setup()
    render(<App />)
    await user.upload(chooseInput(), wavFile('large.wav', MAX_AUDIO_BYTES + 1))
    expect(await screen.findByRole('alert')).toHaveTextContent(/cannot decode audio files/i)
  })

  it('rejects unsupported file types with the list of supported formats', async () => {
    const user = userEvent.setup({ applyAccept: false })
    render(<App />)
    await user.upload(chooseInput(), audioFile('notes.txt'))
    expect(screen.getByRole('alert')).toHaveTextContent(/file type is not supported/i)
    expect(screen.getByRole('button', { name: /check emotion/i })).toBeDisabled()
  })

  it('reports a friendly message when the browser cannot decode a compressed file', async () => {
    const user = userEvent.setup()
    render(<App />)
    await user.upload(chooseInput(), audioFile('voice.ogg'))
    expect(await screen.findByRole('alert')).toHaveTextContent(/cannot decode audio files/i)
  })

  it('renders controlled result data without using it as a live prediction', () => {
    const result: PredictionResult = { emotion: 'happy', confidence: .72, probabilities: { neutral: .02, calm: .03, happy: .72, sad: .04, angry: .05, fearful: .04, disgust: .03, surprised: .07 } }
    render(<ResultCard result={result} />)
    expect(screen.getByText('happy', { selector: 'strong' })).toBeInTheDocument()
    expect(screen.getByText('72%', { selector: 'strong' })).toBeInTheDocument()
    expect(screen.getByLabelText(/emotion probability distribution/i)).toBeInTheDocument()
  })

  it('shows a genuine successful prediction in fixed probability order and sends the session token', async () => {
    const user = userEvent.setup()
    const fetchMock = vi.fn().mockResolvedValue(new Response(JSON.stringify(apiResult), { status: 200 }))
    vi.stubGlobal('fetch', fetchMock)
    render(<App />)
    await user.upload(chooseInput(), wavFile())
    await user.click(screen.getByRole('button', { name: /check emotion/i }))
    expect(await screen.findByText('Your result is ready.')).toBeInTheDocument()
    expect(screen.getByText('happy', { selector: 'strong' })).toBeInTheDocument()
    const labels = screen.getAllByLabelText(/emotion probability distribution/i)[0].textContent
    expect(labels).toMatch(/neutral.*calm.*happy.*sad.*angry.*fearful.*disgust.*surprised/)
    expect(fetchMock.mock.calls[0][1].headers).toEqual({ Authorization: 'Bearer test-token' })
  })

  it('prevents duplicate submission, exposes loading, and supports retry after failure', async () => {
    const user = userEvent.setup()
    let rejectRequest: (error: Error) => void = () => undefined
    const fetchMock = vi.fn().mockImplementation(() => new Promise((_, reject) => { rejectRequest = reject }))
    vi.stubGlobal('fetch', fetchMock)
    render(<App />)
    await user.upload(chooseInput(), wavFile())
    const button = screen.getByRole('button', { name: /check emotion/i })
    await user.click(button)
    expect(screen.getByText(/analysing… this can take up to about 15 seconds/i)).toBeInTheDocument()
    expect(button).toBeDisabled()
    await user.click(button)
    expect(fetchMock).toHaveBeenCalledTimes(1)
    rejectRequest(new TypeError('offline'))
    expect(await screen.findByRole('alert')).toHaveTextContent(/backend is running/i)
    expect(screen.getByRole('button', { name: /try again/i })).toBeEnabled()
  })

  it('clears a stale result when the file is replaced or removed', async () => {
    const user = userEvent.setup()
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(new Response(JSON.stringify(apiResult), { status: 200 })))
    render(<App />)
    await user.upload(chooseInput(), wavFile('first.wav'))
    await user.click(screen.getByRole('button', { name: /check emotion/i }))
    await screen.findByText('Your result is ready.')
    await user.upload(chooseInput(), wavFile('second.wav'))
    expect(screen.queryByText('happy', { selector: 'strong' })).not.toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: /remove selected file/i }))
    expect(screen.getByRole('button', { name: /check emotion/i })).toBeDisabled()
  })
})

describe('login, session and history', () => {
  it('shows the login page when there is no session', () => {
    window.sessionStorage.clear()
    render(<App />)
    expect(screen.getByRole('heading', { name: /^sign in$/i })).toBeInTheDocument()
    expect(screen.queryByRole('heading', { name: /understand the emotion/i })).not.toBeInTheDocument()
  })

  it('signs in, records the login, and shows the signed-in user', async () => {
    const user = userEvent.setup()
    window.sessionStorage.clear()
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(new Response(JSON.stringify({ token: 'fresh', token_type: 'bearer', expires_at: Math.floor(Date.now() / 1000) + 3600, username: 'demo' }), { status: 200 })))
    render(<App />)
    await user.type(screen.getByLabelText('Username'), 'demo')
    await user.type(screen.getByLabelText('Password'), 'demo123')
    await user.click(screen.getByRole('button', { name: /sign in/i }))
    expect(await screen.findByRole('heading', { name: /understand the emotion/i })).toBeInTheDocument()
    expect(screen.getByText('demo', { selector: 'strong' })).toBeInTheDocument()
    const log = JSON.parse(window.localStorage.getItem(HISTORY_KEY) ?? '[]')
    expect(log.map((entry: { event: string }) => entry.event)).toEqual(['login'])
  })

  it('shows a clear error for wrong credentials and keeps the user signed out', async () => {
    const user = userEvent.setup()
    window.sessionStorage.clear()
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(new Response(JSON.stringify({ detail: 'Invalid username or password.' }), { status: 401 })))
    render(<App />)
    await user.type(screen.getByLabelText('Username'), 'demo')
    await user.type(screen.getByLabelText('Password'), 'wrong')
    await user.click(screen.getByRole('button', { name: /sign in/i }))
    expect(await screen.findByRole('alert')).toHaveTextContent(/username or password is incorrect/i)
    expect(screen.getByRole('heading', { name: /^sign in$/i })).toBeInTheDocument()
  })

  it('logs out, clears the session and returns to the login page', async () => {
    const user = userEvent.setup()
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(new Response(null, { status: 204 })))
    render(<App />)
    await user.click(screen.getByRole('button', { name: /log out/i }))
    expect(await screen.findByRole('heading', { name: /^sign in$/i })).toBeInTheDocument()
    expect(window.sessionStorage.getItem(SESSION_KEY)).toBeNull()
    expect(JSON.parse(window.localStorage.getItem(HISTORY_KEY) ?? '[]').map((e: { event: string }) => e.event)).toContain('logout')
  })

  it('treats an expired stored session as signed out', () => {
    window.sessionStorage.setItem(SESSION_KEY, JSON.stringify({ token: 'old', username: 'demo', expiresAt: Date.now() - 1000 }))
    render(<App />)
    expect(screen.getByRole('heading', { name: /^sign in$/i })).toBeInTheDocument()
  })

  it('returns to the login page with a notice when the API responds 401', async () => {
    const user = userEvent.setup()
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(new Response(JSON.stringify({ detail: 'Sign in to use this feature.' }), { status: 401 })))
    render(<App />)
    await user.upload(chooseInput(), wavFile())
    await user.click(screen.getByRole('button', { name: /check emotion/i }))
    expect(await screen.findByRole('status')).toHaveTextContent(/session has expired/i)
    expect(screen.getByRole('heading', { name: /^sign in$/i })).toBeInTheDocument()
    expect(window.sessionStorage.getItem(SESSION_KEY)).toBeNull()
  })

  it('saves successful predictions to history and shows all scores when a row is opened', async () => {
    const user = userEvent.setup()
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(new Response(JSON.stringify(apiResult), { status: 200 })))
    render(<App />)
    await user.upload(chooseInput(), wavFile('speech.wav'))
    await user.click(screen.getByRole('button', { name: /check emotion/i }))
    await screen.findByText('Your result is ready.')
    const saved = JSON.parse(window.localStorage.getItem(HISTORY_KEY) ?? '[]')
    const prediction = saved.find((entry: { event: string }) => entry.event === 'prediction')
    expect(prediction).toMatchObject({ username: 'demo', source: 'Upload', fileName: 'speech.wav', emotion: 'happy' })
    expect(Object.keys(prediction.probabilities)).toHaveLength(8)

    await user.click(screen.getByRole('link', { name: /history/i }))
    expect(await screen.findByRole('heading', { name: /^history$/i })).toBeInTheDocument()
    expect(screen.getByText(/history is stored in this browser only/i)).toBeInTheDocument()
    const toggle = screen.getByRole('button', { name: new RegExp(prediction.timestamp.slice(0, 4)) })
    expect(toggle).toHaveAttribute('aria-expanded', 'false')
    await user.click(toggle)
    const scores = screen.getByLabelText(/all emotion scores/i)
    expect(within(scores).getAllByRole('definition')).toHaveLength(8)
  })

  it('filters history by emotion and user, exports CSV and clears only after confirmation', async () => {
    const user = userEvent.setup()
    window.localStorage.setItem(HISTORY_KEY, JSON.stringify([
      { id: 'a', timestamp: '2026-01-02T10:00:00.000Z', username: 'demo', event: 'prediction', source: 'Upload', fileName: 'happy.wav', emotion: 'happy', confidence: .7, probabilities: apiResult.probabilities },
      { id: 'b', timestamp: '2026-01-02T11:00:00.000Z', username: 'demo', event: 'prediction', source: 'Record', fileName: 'mic.wav', emotion: 'sad', confidence: .4, probabilities: { ...apiResult.probabilities, sad: .4 } },
      { id: 'c', timestamp: '2026-01-02T12:00:00.000Z', username: 'other', event: 'login' },
    ]))
    window.location.hash = '#/history'
    render(<App />)
    expect(await screen.findByRole('heading', { name: /^history$/i })).toBeInTheDocument()
    expect(screen.getByText('3 of 3 entries shown.')).toBeInTheDocument()

    await user.selectOptions(screen.getByLabelText('Emotion'), 'sad')
    expect(screen.getByText('1 of 3 entries shown.')).toBeInTheDocument()
    await user.selectOptions(screen.getByLabelText('Emotion'), '')
    await user.selectOptions(screen.getByLabelText('User'), 'other')
    expect(screen.getByText('1 of 3 entries shown.')).toBeInTheDocument()
    await user.selectOptions(screen.getByLabelText('User'), '')

    const createObjectURL = vi.fn().mockReturnValue('blob:test')
    const revokeObjectURL = vi.fn()
    vi.stubGlobal('URL', Object.assign(URL, { createObjectURL, revokeObjectURL }))
    await user.click(screen.getByRole('button', { name: /export csv/i }))
    expect(createObjectURL).toHaveBeenCalledTimes(1)
    const blob = createObjectURL.mock.calls[0][0] as Blob
    expect(await blob.text()).toMatch(/^timestamp_utc,user,event,source,file_name/)

    const confirm = vi.spyOn(window, 'confirm').mockReturnValueOnce(false)
    await user.click(screen.getByRole('button', { name: /clear history/i }))
    expect(confirm).toHaveBeenCalledTimes(1)
    expect(JSON.parse(window.localStorage.getItem(HISTORY_KEY) ?? '[]')).toHaveLength(3)

    vi.spyOn(window, 'confirm').mockReturnValueOnce(true)
    await user.click(screen.getByRole('button', { name: /clear history/i }))
    expect(screen.getByText(/no history yet/i)).toBeInTheDocument()
    expect(window.localStorage.getItem(HISTORY_KEY)).toBeNull()
  })

  it('keeps working when browser storage throws', async () => {
    const user = userEvent.setup()
    vi.spyOn(window.localStorage, 'getItem').mockImplementation(() => { throw new Error('blocked') })
    vi.spyOn(window.localStorage, 'setItem').mockImplementation(() => { throw new Error('blocked') })
    window.location.hash = '#/history'
    render(<App />)
    expect(await screen.findByText(/no history yet/i)).toBeInTheDocument()
    cleanup()
    window.location.hash = ''
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(new Response(JSON.stringify(apiResult), { status: 200 })))
    render(<App />)
    await user.upload(chooseInput(), wavFile())
    await user.click(screen.getByRole('button', { name: /check emotion/i }))
    expect(await screen.findByText('Your result is ready.')).toBeInTheDocument()
  })
})
