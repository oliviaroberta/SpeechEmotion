import { describe, expect, it, vi } from 'vitest'
import { PredictionApiError, predictAudio } from './predictionApi'

const file = new File([new Uint8Array([1])], 'voice.wav', { type: 'audio/wav' })
const response = { emotion: 'happy', class_index: 2, confidence: .7, probabilities: { neutral: .02, calm: .03, happy: .7, sad: .04, angry: .05, fearful: .04, disgust: .03, surprised: .09 }, model: { identifier: 'cnn', version: '1.0.0' } }

describe('prediction API client authentication', () => {
  it('sends the bearer token when one is provided', async () => {
    const request = vi.fn().mockResolvedValue(new Response(JSON.stringify(response), { status: 200 }))
    await predictAudio(file, request, undefined, 'abc.def')
    expect(request.mock.calls[0][1].headers).toEqual({ Authorization: 'Bearer abc.def' })
  })

  it('explains an expired or missing session with a 401 and carries the status', async () => {
    const request = vi.fn().mockResolvedValue(new Response('{"detail":"Sign in to use this feature."}', { status: 401 }))
    const error = await predictAudio(file, request, undefined, 'stale').catch((caught: unknown) => caught)
    expect(error).toBeInstanceOf(PredictionApiError)
    expect((error as PredictionApiError).status).toBe(401)
    expect((error as PredictionApiError).message).toBe('Your session has expired. Please sign in again.')
  })
})
