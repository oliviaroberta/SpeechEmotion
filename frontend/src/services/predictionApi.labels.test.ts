import { describe, expect, it, vi } from 'vitest'
import { PredictionApiError, predictAudio } from './predictionApi'

const file = new File([new Uint8Array([1])], 'voice.wav', { type: 'audio/wav' })
const five = { neutral: .1, happy: .6, sad: .1, angry: .1, surprised: .1 }
const body = (overrides: Record<string, unknown> = {}) => ({
  emotion: 'happy', class_index: 1, confidence: .6, probabilities: five,
  model: { identifier: 'wav2vec2_base_layer_average_logreg', version: '1.0.0' }, ...overrides,
})

describe('prediction response with the five-label set', () => {
  it('accepts five labels and keeps the backend order', async () => {
    const result = await predictAudio(file, vi.fn().mockResolvedValue(new Response(JSON.stringify(body()), { status: 200 })))
    expect(Object.keys(result.probabilities)).toEqual(['neutral', 'happy', 'sad', 'angry', 'surprised'])
    expect(result.emotion).toBe('happy')
  })

  it('rejects a class_index that does not match the emotion', async () => {
    await expect(predictAudio(file, vi.fn().mockResolvedValue(new Response(JSON.stringify(body({ class_index: 0 })), { status: 200 })))).rejects.toBeInstanceOf(PredictionApiError)
  })

  it('rejects a label count that is neither five nor eight', async () => {
    const six = { neutral: .1, happy: .1, sad: .1, angry: .1, surprised: .2, fearful: .4 }
    await expect(predictAudio(file, vi.fn().mockResolvedValue(new Response(JSON.stringify(body({ probabilities: six, class_index: 1 })), { status: 200 })))).rejects.toBeInstanceOf(PredictionApiError)
  })
})
