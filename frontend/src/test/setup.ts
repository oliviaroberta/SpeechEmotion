import '@testing-library/jest-dom/vitest'

/**
 * Newer Node versions expose an experimental `localStorage` global that shadows
 * jsdom's and lacks the Storage methods. Install a small in-memory Storage so the
 * app's browser-storage code can run the same way it does in a real browser.
 */
class MemoryStorage implements Storage {
  private items = new Map<string, string>()
  get length() { return this.items.size }
  clear() { this.items.clear() }
  getItem(key: string) { return this.items.has(key) ? this.items.get(key)! : null }
  key(index: number) { return Array.from(this.items.keys())[index] ?? null }
  removeItem(key: string) { this.items.delete(key) }
  setItem(key: string, value: string) { this.items.set(key, String(value)) }
}

for (const name of ['localStorage', 'sessionStorage'] as const) {
  Object.defineProperty(window, name, { configurable: true, value: new MemoryStorage() })
}
