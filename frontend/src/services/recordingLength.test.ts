import { describe, expect, it } from 'vitest'
import { MAX_AUDIO_BYTES, MAX_RECORDING_SECONDS, encodeMonoPcm16Wav } from './audioRecording'

describe('recording length', () => {
  it('allows a one-minute recording', () => {
    expect(MAX_RECORDING_SECONDS).toBe(60)
  })

  it('is over the upload limit at 48 kHz, so it is resampled to 16 kHz before upload', () => {
    const at48k = encodeMonoPcm16Wav(new Float32Array(60 * 48000), 48000)
    expect(at48k.size).toBeGreaterThan(MAX_AUDIO_BYTES)
  })

  it('fits under the upload limit at 16 kHz', () => {
    const at16k = encodeMonoPcm16Wav(new Float32Array(60 * 16000), 16000)
    expect(at16k.size).toBeLessThan(MAX_AUDIO_BYTES)
  })
})
