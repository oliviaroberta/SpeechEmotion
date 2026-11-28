import { afterEach, describe, expect, it, vi } from 'vitest'
import { AuthError, clearSession, loadSession, notifySignOut, saveSession, signIn } from './auth'

const KEY = 'ser.session.v1'
afterEach(() => { window.sessionStorage.clear(); vi.unstubAllEnvs(); vi.restoreAllMocks() })

describe('session storage', () => {
  it('saves, loads and clears a session in sessionStorage', () => {
    saveSession({ token: 't', username: 'demo', expiresAt: Date.now() + 60_000 })
    expect(loadSession()?.username).toBe('demo')
    clearSession()
    expect(loadSession()).toBeNull()
  })

  it('drops expired or malformed sessions', () => {
    window.sessionStorage.setItem(KEY, JSON.stringify({ token: 't', username: 'demo', expiresAt: 1000 }))
    expect(loadSession(2000)).toBeNull()
    expect(window.sessionStorage.getItem(KEY)).toBeNull()
    window.sessionStorage.setItem(KEY, '{"token": 5}')
    expect(loadSession()).toBeNull()
    window.sessionStorage.setItem(KEY, 'not json')
    expect(loadSession()).toBeNull()
  })

  it('does not throw when storage is blocked', () => {
    vi.spyOn(window.sessionStorage, 'getItem').mockImplementation(() => { throw new Error('blocked') })
    vi.spyOn(window.sessionStorage, 'setItem').mockImplementation(() => { throw new Error('blocked') })
    vi.spyOn(window.sessionStorage, 'removeItem').mockImplementation(() => { throw new Error('blocked') })
    expect(loadSession()).toBeNull()
    expect(() => saveSession({ token: 't', username: 'demo', expiresAt: Date.now() + 1000 })).not.toThrow()
    expect(() => clearSession()).not.toThrow()
  })
})

describe('signIn', () => {
  it('posts credentials and converts the expiry to milliseconds', async () => {
    vi.stubEnv('VITE_API_BASE_URL', 'http://api.test')
    const request = vi.fn().mockResolvedValue(new Response(JSON.stringify({ token: 'abc', token_type: 'bearer', expires_at: 2_000_000_000, username: 'demo' }), { status: 200 }))
    const session = await signIn('demo', 'demo123', request)
    expect(request).toHaveBeenCalledWith('http://api.test/api/v1/login', expect.objectContaining({ method: 'POST', body: JSON.stringify({ username: 'demo', password: 'demo123' }) }))
    expect(session).toEqual({ token: 'abc', username: 'demo', expiresAt: 2_000_000_000_000 })
  })

  it('reports wrong credentials clearly', async () => {
    const request = vi.fn().mockResolvedValue(new Response('{"detail":"Invalid username or password."}', { status: 401 }))
    await expect(signIn('demo', 'nope', request)).rejects.toThrow(new AuthError('The username or password is incorrect.'))
  })

  it('reports an unreachable service and malformed responses', async () => {
    await expect(signIn('a', 'b', vi.fn().mockRejectedValue(new TypeError('offline')))).rejects.toThrow(/service is unavailable/)
    await expect(signIn('a', 'b', vi.fn().mockResolvedValue(new Response('{}', { status: 200 })))).rejects.toThrow(/invalid response/)
  })
})

describe('notifySignOut', () => {
  it('sends the bearer token and never throws', async () => {
    const request = vi.fn().mockRejectedValue(new TypeError('offline'))
    await expect(notifySignOut('tok', request)).resolves.toBeUndefined()
    expect(request.mock.calls[0][1].headers).toEqual({ Authorization: 'Bearer tok' })
  })
})
