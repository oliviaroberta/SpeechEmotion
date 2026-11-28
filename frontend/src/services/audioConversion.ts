import { downmix, encodeMonoPcm16Wav, MAX_AUDIO_BYTES, RecordingError } from './audioRecording'

export const TARGET_SAMPLE_RATE = 16000
export const SUPPORTED_EXTENSIONS = ['wav', 'mp3', 'm4a', 'aac', 'ogg', 'opus', 'webm', 'flac'] as const
export const SUPPORTED_FORMATS_LABEL = 'WAV, MP3, M4A, AAC, OGG, Opus, WebM or FLAC'
/** Largest file the browser will read. Decoding uses memory in proportion to this size. */
export const MAX_SOURCE_BYTES = 25 * 1024 * 1024
const WAV_HEADER_BYTES = 44
const BYTES_PER_SAMPLE = 2
/** Longest recording whose 16 kHz mono PCM-16 WAV fits under the backend's 4 MiB limit. */
export const MAX_UPLOAD_SECONDS = Math.floor((MAX_AUDIO_BYTES - WAV_HEADER_BYTES) / (TARGET_SAMPLE_RATE * BYTES_PER_SAMPLE))

export class AudioConversionError extends Error {}

type DecodeFunction = (file: File) => Promise<AudioBuffer>
type ResampleFunction = (mono: Float32Array, sourceRate: number) => Promise<Float32Array>

export interface ConvertedUpload {
  file: File
  durationSeconds: number
  /** Sample rate of the WAV that will be uploaded. */
  sampleRate: number
  /** True only when the audio had to be resampled to 16 kHz to fit the 4 MiB limit. */
  resampled: boolean
}

export function fileExtension(name: string): string {
  const dot = name.lastIndexOf('.')
  return dot < 0 ? '' : name.slice(dot + 1).toLowerCase()
}

export function isSupportedAudioFile(file: Pick<File, 'name'>): boolean {
  return (SUPPORTED_EXTENSIONS as readonly string[]).includes(fileExtension(file.name))
}

export function isWavFile(file: Pick<File, 'name'>): boolean {
  return fileExtension(file.name) === 'wav'
}

export function formatMiB(bytes: number): string {
  return `${(bytes / (1024 * 1024)).toFixed(bytes >= 1024 * 1024 ? 0 : 2)} MiB`
}

export function formatDuration(seconds: number): string {
  const total = Math.round(seconds)
  const minutes = Math.floor(total / 60)
  const rest = total % 60
  return minutes > 0 ? `${minutes} min ${rest} s` : `${rest} s`
}

/** Returns a message for files that can never be uploaded, or null when the file may be used. */
export function validateSourceFile(file: Pick<File, 'name' | 'size'>): string | null {
  if (!isSupportedAudioFile(file)) return `This file type is not supported. Choose a ${SUPPORTED_FORMATS_LABEL} file.`
  if (file.size === 0) return 'This audio file is empty. Please choose another one.'
  if (file.size > MAX_SOURCE_BYTES) return `This file is larger than ${formatMiB(MAX_SOURCE_BYTES)}. Please choose a shorter or smaller recording.`
  return null
}

export function isWithinDurationLimit(durationSeconds: number): boolean {
  return durationSeconds <= MAX_UPLOAD_SECONDS
}

export function durationLimitMessage(durationSeconds: number): string {
  return `This recording is ${formatDuration(durationSeconds)} long. Uploads can be up to ${MAX_UPLOAD_SECONDS} seconds (${formatDuration(MAX_UPLOAD_SECONDS)}). Trim the recording and try again.`
}

export function wavFileName(name: string): string {
  return `${name.replace(/\.[^.]*$/, '') || 'recording'}.wav`
}

/** Reads the duration of a PCM WAV file from its RIFF header, or null if it cannot be parsed. */
export function readWavDuration(buffer: ArrayBuffer): number | null {
  const view = new DataView(buffer)
  const text = (offset: number, length: number) => String.fromCharCode(...new Uint8Array(buffer, offset, length))
  if (buffer.byteLength < 12 || text(0, 4) !== 'RIFF' || text(8, 4) !== 'WAVE') return null
  let sampleRate = 0
  let blockAlign = 0
  let offset = 12
  while (offset + 8 <= buffer.byteLength) {
    const id = text(offset, 4)
    const size = view.getUint32(offset + 4, true)
    if (id === 'fmt ' && offset + 22 <= buffer.byteLength) {
      blockAlign = view.getUint16(offset + 20, true)
      sampleRate = view.getUint32(offset + 12, true)
    } else if (id === 'data') {
      if (!sampleRate || !blockAlign) return null
      return Math.min(size, buffer.byteLength - offset - 8) / (sampleRate * blockAlign)
    }
    offset += 8 + size + (size % 2)
  }
  return null
}

export function encodeConvertedWav(samples: Float32Array, sampleRate: number = TARGET_SAMPLE_RATE): Blob {
  try {
    return encodeMonoPcm16Wav(samples, sampleRate)
  } catch (error) {
    if (error instanceof RecordingError) throw new AudioConversionError('The audio could not be converted to WAV.')
    throw error
  }
}

/** Decodes any browser-supported audio file with the Web Audio API. */
export async function decodeAudioFile(file: File): Promise<AudioBuffer> {
  const Context = window.AudioContext ?? (window as typeof window & { webkitAudioContext?: typeof AudioContext }).webkitAudioContext
  if (!Context) throw new AudioConversionError('This browser cannot decode audio files. Try a WAV file, or use a current version of Chrome, Edge or Firefox.')
  const context = new Context()
  try {
    return await context.decodeAudioData(await file.arrayBuffer())
  } catch {
    throw new AudioConversionError(`This browser cannot decode "${file.name}". Try converting it to WAV or MP3, or try another browser.`)
  } finally {
    await context.close().catch(() => undefined)
  }
}

/** Resamples mono audio to 16 kHz with the browser's offline resampler. */
export async function resampleTo16k(mono: Float32Array, sourceRate: number): Promise<Float32Array> {
  const Offline = window.OfflineAudioContext ?? (window as typeof window & { webkitOfflineAudioContext?: typeof OfflineAudioContext }).webkitOfflineAudioContext
  if (!Offline) throw new AudioConversionError('This browser cannot resample audio. Try a WAV file instead.')
  const length = Math.max(1, Math.ceil((mono.length / sourceRate) * TARGET_SAMPLE_RATE))
  const context = new Offline(1, length, TARGET_SAMPLE_RATE)
  const buffer = context.createBuffer(1, mono.length, sourceRate)
  buffer.copyToChannel(new Float32Array(mono), 0)
  const source = context.createBufferSource()
  source.buffer = buffer
  source.connect(context.destination)
  source.start(0)
  const rendered = await context.startRendering()
  return rendered.getChannelData(0).slice()
}

/**
 * Converts any supported file to a mono PCM-16 WAV for the backend.
 *
 * The file keeps its original sample rate, so the backend resamples it exactly
 * as it does for the training recordings. Only if that WAV would exceed the
 * 4 MiB limit is the audio resampled to 16 kHz first, and then the limit is
 * checked again. Decoding and resampling can be replaced in tests.
 */
export async function convertUploadToWav(
  file: File,
  decode: DecodeFunction = decodeAudioFile,
  resample: ResampleFunction = resampleTo16k,
): Promise<ConvertedUpload> {
  const problem = validateSourceFile(file)
  if (problem) throw new AudioConversionError(problem)
  const decoded = await decode(file)
  if (decoded.length === 0 || decoded.numberOfChannels === 0) throw new AudioConversionError(`"${file.name}" contains no audio.`)
  const channels = Array.from({ length: decoded.numberOfChannels }, (_, index) => decoded.getChannelData(index))
  const mono = downmix(channels)
  const outputName = wavFileName(file.name)

  const atSourceRate = encodeConvertedWav(mono, decoded.sampleRate)
  if (atSourceRate.size <= MAX_AUDIO_BYTES) {
    return { file: new File([atSourceRate], outputName, { type: 'audio/wav' }), durationSeconds: decoded.duration, sampleRate: decoded.sampleRate, resampled: false }
  }

  const resampled = await resample(mono, decoded.sampleRate)
  const at16k = encodeConvertedWav(resampled, TARGET_SAMPLE_RATE)
  if (at16k.size > MAX_AUDIO_BYTES) throw new AudioConversionError(durationLimitMessage(decoded.duration))
  return { file: new File([at16k], outputName, { type: 'audio/wav' }), durationSeconds: decoded.duration, sampleRate: TARGET_SAMPLE_RATE, resampled: true }
}
