import { describe, expect, it, vi } from 'vitest'
import { MAX_AUDIO_BYTES } from './audioRecording'
import {
  AudioConversionError,
  MAX_SOURCE_BYTES,
  MAX_UPLOAD_SECONDS,
  convertUploadToWav,
  durationLimitMessage,
  encodeConvertedWav,
  fileExtension,
  formatDuration,
  isSupportedAudioFile,
  isWavFile,
  isWithinDurationLimit,
  readWavDuration,
  validateSourceFile,
  wavFileName,
} from './audioConversion'

const named = (name: string, size = 100) => ({ name, size })

/** Builds a minimal PCM-16 mono WAV for header tests. */
function makeWav(sampleRate: number, samples: number): ArrayBuffer {
  const data = samples * 2
  const buffer = new ArrayBuffer(44 + data)
  const view = new DataView(buffer)
  const write = (offset: number, text: string) => [...text].forEach((character, index) => view.setUint8(offset + index, character.charCodeAt(0)))
  write(0, 'RIFF'); view.setUint32(4, 36 + data, true); write(8, 'WAVE'); write(12, 'fmt ')
  view.setUint32(16, 16, true); view.setUint16(20, 1, true); view.setUint16(22, 1, true)
  view.setUint32(24, sampleRate, true); view.setUint32(28, sampleRate * 2, true); view.setUint16(32, 2, true); view.setUint16(34, 16, true)
  write(36, 'data'); view.setUint32(40, data, true)
  return buffer
}

function fakeDecoded(channels: Float32Array[], sampleRate: number): AudioBuffer {
  const length = channels[0].length
  return {
    length,
    duration: length / sampleRate,
    sampleRate,
    numberOfChannels: channels.length,
    getChannelData: (index: number) => channels[index],
  } as unknown as AudioBuffer
}

describe('supported formats', () => {
  it.each(['speech.wav', 'a.MP3', 'x.m4a', 'x.aac', 'x.ogg', 'x.opus', 'x.webm', 'x.flac'])('accepts %s', (name) => {
    expect(isSupportedAudioFile(named(name))).toBe(true)
    expect(validateSourceFile(named(name))).toBeNull()
  })

  it.each(['notes.txt', 'video.mp4', 'noextension', 'x.wma'])('rejects %s with the list of formats', (name) => {
    expect(isSupportedAudioFile(named(name))).toBe(false)
    expect(validateSourceFile(named(name))).toMatch(/not supported.*WAV, MP3, M4A/)
  })

  it('identifies WAV files and extensions', () => {
    expect(isWavFile(named('Voice.WAV'))).toBe(true)
    expect(isWavFile(named('voice.mp3'))).toBe(false)
    expect(fileExtension('archive.tar.opus')).toBe('opus')
    expect(fileExtension('plain')).toBe('')
  })
})

describe('source size checks', () => {
  it('rejects empty files', () => {
    expect(validateSourceFile(named('a.mp3', 0))).toMatch(/empty/i)
  })

  it('accepts the source limit and rejects anything larger', () => {
    expect(validateSourceFile(named('a.mp3', MAX_SOURCE_BYTES))).toBeNull()
    expect(validateSourceFile(named('a.mp3', MAX_SOURCE_BYTES + 1))).toMatch(/larger than 25 MiB/)
  })
})

describe('duration limit', () => {
  it('derives 131 seconds from the 4 MiB limit at 16 kHz mono PCM-16', () => {
    expect(MAX_UPLOAD_SECONDS).toBe(131)
    const encodedBytes = 44 + MAX_UPLOAD_SECONDS * 16000 * 2
    expect(encodedBytes).toBeLessThanOrEqual(MAX_AUDIO_BYTES)
    expect(44 + (MAX_UPLOAD_SECONDS + 1) * 16000 * 2).toBeGreaterThan(MAX_AUDIO_BYTES)
  })

  it('allows the boundary and rejects longer recordings', () => {
    expect(isWithinDurationLimit(MAX_UPLOAD_SECONDS)).toBe(true)
    expect(isWithinDurationLimit(MAX_UPLOAD_SECONDS + 0.01)).toBe(false)
  })

  it('states the allowed length in the message', () => {
    const message = durationLimitMessage(200)
    expect(message).toContain('3 min 20 s')
    expect(message).toContain('up to 131 seconds')
    expect(message).toContain('2 min 11 s')
  })

  it('formats durations for people', () => {
    expect(formatDuration(45.4)).toBe('45 s')
    expect(formatDuration(125)).toBe('2 min 5 s')
  })
})

describe('WAV encoding and reading', () => {
  it('encodes 16 kHz mono PCM-16 with a valid RIFF header', async () => {
    const blob = encodeConvertedWav(new Float32Array([0, 0.5, -0.5, 1]))
    const bytes = new DataView(await blob.arrayBuffer())
    const text = (offset: number, length: number) => String.fromCharCode(...new Uint8Array(bytes.buffer, offset, length))
    expect(text(0, 4)).toBe('RIFF')
    expect(text(8, 4)).toBe('WAVE')
    expect(bytes.getUint16(22, true)).toBe(1)
    expect(bytes.getUint32(24, true)).toBe(16000)
    expect(bytes.getUint16(34, true)).toBe(16)
    expect(bytes.getUint32(40, true)).toBe(8)
    expect(blob.size).toBe(44 + 8)
    expect(bytes.getInt16(46, true)).toBe(16384)
  })

  it('rejects empty and non-finite samples', () => {
    expect(() => encodeConvertedWav(new Float32Array())).toThrow(AudioConversionError)
    expect(() => encodeConvertedWav(new Float32Array([0, Number.NaN]))).toThrow(AudioConversionError)
  })

  it('reads the duration of WAV headers at different sample rates', () => {
    expect(readWavDuration(makeWav(16000, 16000))).toBeCloseTo(1, 6)
    expect(readWavDuration(makeWav(44100, 44100 * 3))).toBeCloseTo(3, 6)
  })

  it('returns null for data that is not a WAV file', () => {
    expect(readWavDuration(new TextEncoder().encode('not a wav file at all').buffer)).toBeNull()
    expect(readWavDuration(new ArrayBuffer(4))).toBeNull()
  })

  it('builds the converted file name', () => {
    expect(wavFileName('interview.final.mp3')).toBe('interview.final.wav')
    expect(wavFileName('.hidden')).toBe('recording.wav')
  })
})

describe('convertUploadToWav (decoder and resampler injected)', () => {
  it('keeps the original sample rate when the WAV fits, without resampling', async () => {
    const left = new Float32Array(44100).fill(0.5)
    const right = new Float32Array(44100).fill(-0.5)
    const resample = vi.fn()
    const result = await convertUploadToWav(new File(['x'], 'clip.ogg'), async () => fakeDecoded([left, right], 44100), resample)
    expect(resample).not.toHaveBeenCalled()
    expect(result.resampled).toBe(false)
    expect(result.sampleRate).toBe(44100)
    expect(result.file.name).toBe('clip.wav')
    expect(result.file.type).toBe('audio/wav')
    expect(result.durationSeconds).toBeCloseTo(1, 6)
    const bytes = await result.file.arrayBuffer()
    expect(new DataView(bytes).getUint32(24, true)).toBe(44100)
    expect(new DataView(bytes).getInt16(44, true)).toBe(0) // the stereo channels cancel to mono silence
    expect(readWavDuration(bytes)).toBeCloseTo(1, 6)
  })

  it('falls back to 16 kHz when the source-rate WAV would exceed 4 MiB', async () => {
    const seconds = 100
    const mono = new Float32Array(48000 * seconds).fill(0.1)
    const resample = vi.fn(async (input: Float32Array, rate: number) => {
      expect(rate).toBe(48000)
      expect(input.length).toBe(48000 * seconds)
      return new Float32Array(16000 * seconds).fill(0.1)
    })
    const result = await convertUploadToWav(new File(['x'], 'long.flac'), async () => fakeDecoded([mono], 48000), resample)
    expect(resample).toHaveBeenCalledTimes(1)
    expect(result.resampled).toBe(true)
    expect(result.sampleRate).toBe(16000)
    expect(result.file.size).toBeLessThanOrEqual(MAX_AUDIO_BYTES)
  })

  it('refuses audio that exceeds 4 MiB even at 16 kHz, and states the 131 second limit', async () => {
    const seconds = MAX_UPLOAD_SECONDS + 9
    const mono = new Float32Array(16000 * seconds).fill(0.1)
    const resample = vi.fn(async (input: Float32Array) => input)
    await expect(convertUploadToWav(new File(['x'], 'long.wav'), async () => fakeDecoded([mono], 16000), resample)).rejects.toThrow(/up to 131 seconds/)
    expect(resample).toHaveBeenCalledTimes(1) // the fallback still runs, then the 4 MiB check rejects the result
  })

  it('refuses unsupported files without decoding them', async () => {
    const decode = vi.fn()
    await expect(convertUploadToWav(new File(['x'], 'notes.txt'), decode)).rejects.toThrow(AudioConversionError)
    expect(decode).not.toHaveBeenCalled()
  })

  it('passes decoder errors through to the user', async () => {
    const decode = async () => { throw new AudioConversionError('This browser cannot decode "a.opus".') }
    await expect(convertUploadToWav(new File(['x'], 'a.opus'), decode)).rejects.toThrow(/cannot decode "a.opus"/)
  })

  it('rejects audio with no samples', async () => {
    await expect(convertUploadToWav(new File(['x'], 'empty.mp3'), async () => fakeDecoded([new Float32Array(0)], 44100))).rejects.toThrow(/contains no audio/)
  })
})
