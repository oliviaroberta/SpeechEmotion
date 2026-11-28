import { apiBaseUrl } from './predictionApi'

const SESSION_KEY = 'ser.session.v1'

export interface Session { token: string; username: string; /** Milliseconds since the epoch. */ expiresAt: number }
export class AuthError extends Error {}
type FetchFunction = typeof fetch

const isSession = (value: unknown): value is Session => {
  if (!value || typeof value !== 'object') return false
  const data = value as Record<string, unknown>
  return typeof data.token === 'string' && data.token.length > 0 && typeof data.username === 'string' && data.username.length > 0 && typeof data.expiresAt === 'number' && Number.isFinite(data.expiresAt)
}

/** Returns the stored session, or null when there is none, it is unreadable, or it has expired. */
export function loadSession(now = Date.now()): Session | null {
  try {
    const raw = window.sessionStorage.getItem(SESSION_KEY)
    if (!raw) return null
    const parsed: unknown = JSON.parse(raw)
    if (!isSession(parsed) || parsed.expiresAt <= now) { clearSession(); return null }
    return parsed
  } catch {
    return null
  }
}

export function saveSession(session: Session): void {
  try { window.sessionStorage.setItem(SESSION_KEY, JSON.stringify(session)) } catch { /* Storage unavailable: the user signs in again on reload. */ }
}

export function clearSession(): void {
  try { window.sessionStorage.removeItem(SESSION_KEY) } catch { /* Nothing to clear when storage is unavailable. */ }
}

export async function signIn(username: string, password: string, request: FetchFunction = fetch): Promise<Session> {
  let response: Response
  try {
    response = await request(`${apiBaseUrl()}/api/v1/login`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ username, password }),
    })
  } catch {
    throw new AuthError('The sign-in service is unavailable. Check that the backend is running and try again.')
  }
  const payload: unknown = await response.json().catch(() => null)
  if (response.status === 401) throw new AuthError('The username or password is incorrect.')
  if (!response.ok) throw new AuthError('Sign-in could not be completed. Please try again.')
  const data = payload as Record<string, unknown> | null
  if (!data || typeof data.token !== 'string' || typeof data.username !== 'string' || typeof data.expires_at !== 'number') {
    throw new AuthError('The sign-in service returned an invalid response.')
  }
  return { token: data.token, username: data.username, expiresAt: data.expires_at * 1000 }
}

/** Tells the API about the sign-out. Tokens are stateless, so this is best effort. */
export async function notifySignOut(token: string, request: FetchFunction = fetch): Promise<void> {
  try {
    await request(`${apiBaseUrl()}/api/v1/logout`, { method: 'POST', headers: { Authorization: `Bearer ${token}` } })
  } catch {
    // The local session is cleared regardless.
  }
}
