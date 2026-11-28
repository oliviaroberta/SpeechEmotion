import { BrainCircuit, LogIn } from 'lucide-react'
import { useState, type FormEvent } from 'react'
import { AuthError, signIn, type Session } from '../services/auth'

interface LoginPageProps { notice: string | null; onSignedIn: (session: Session) => void }

export function LoginPage({ notice, onSignedIn }: LoginPageProps) {
  const [username, setUsername] = useState('')
  const [password, setPassword] = useState('')
  const [error, setError] = useState<string | null>(null)
  const [submitting, setSubmitting] = useState(false)

  const submit = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault()
    if (submitting) return
    setError(null)
    setSubmitting(true)
    try {
      onSignedIn(await signIn(username.trim(), password))
    } catch (caught) {
      setError(caught instanceof AuthError ? caught.message : 'Sign-in could not be completed. Please try again.')
      setPassword('')
    } finally {
      setSubmitting(false)
    }
  }

  return <div className="app-shell">
    <header className="site-header"><a className="brand" href="#/" aria-label="Vemotion home"><span className="brand-mark" aria-hidden="true"><BrainCircuit size={22} /></span><span>Vemotion</span></a><span className="project-tag">Final-year project</span></header>
    <main className="login-page">
      <section className="login-card" aria-labelledby="login-title">
        <p className="eyebrow">Demo access</p>
        <h1 id="login-title">Sign in</h1>
        <p className="lead">Sign in with the demo account to check voice recordings. Your sign-in lasts 8 hours in this browser tab.</p>
        {notice && <p className="form-notice" role="status">{notice}</p>}
        {error && <p className="form-error" role="alert">{error}</p>}
        <form onSubmit={submit} aria-busy={submitting}>
          <div className="field">
            <label htmlFor="login-username">Username</label>
            <input id="login-username" name="username" autoComplete="username" required value={username} onChange={(event) => setUsername(event.target.value)} disabled={submitting} />
          </div>
          <div className="field">
            <label htmlFor="login-password">Password</label>
            <input id="login-password" name="password" type="password" autoComplete="current-password" required value={password} onChange={(event) => setPassword(event.target.value)} disabled={submitting} />
          </div>
          <button className="analyse-button" type="submit" disabled={submitting}><LogIn size={17} aria-hidden="true" /> {submitting ? 'Signing in...' : 'Sign in'}</button>
        </form>
      </section>
    </main>
    <footer><span>Speech Emotion Recognition System</span></footer>
  </div>
}
