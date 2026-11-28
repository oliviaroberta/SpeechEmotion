import { afterEach, describe, expect, it, vi } from 'vitest'
import { RecordingSession } from './audioRecording'

describe('microphone capture constraints', () => {
  afterEach(() => {
    vi.restoreAllMocks()
  })

  it('asks for raw capture with browser voice processing disabled', async () => {
    const getUserMedia = vi.fn().mockRejectedValue(new DOMException('', 'NotAllowedError'))
    Object.defineProperty(navigator, 'mediaDevices', { configurable: true, value: { getUserMedia } })
    Object.defineProperty(window, 'AudioContext', { configurable: true, value: class {} })
    Object.defineProperty(window, 'AudioWorkletNode', { configurable: true, value: class {} })

    await expect(new RecordingSession().start(() => undefined)).rejects.toThrow(/permission was denied/i)

    expect(getUserMedia).toHaveBeenCalledWith({
      audio: { channelCount: 1, echoCancellation: false, noiseSuppression: false, autoGainControl: false },
    })
  })
})
