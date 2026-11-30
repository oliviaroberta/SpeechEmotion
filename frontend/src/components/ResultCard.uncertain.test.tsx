import { cleanup, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it } from 'vitest'
import { ResultCard } from './ResultCard'
import type { PredictionResult } from '../types'

const probabilities = { neutral: .3, happy: .3, sad: .2, angry: .1, surprised: .1 }

describe('uncertain result', () => {
  afterEach(() => cleanup())
  it('shows "Not sure" with the advice and keeps the scores visible', () => {
    const result: PredictionResult = { emotion: 'neutral', confidence: .3, probabilities, uncertain: true }
    render(<ResultCard result={result} />)
    expect(screen.getByText('Not sure', { selector: 'strong' })).toBeInTheDocument()
    expect(screen.getByText(/try speaking clearly for 3–5 seconds/i)).toBeInTheDocument()
    expect(screen.getByLabelText(/emotion probability distribution/i).textContent).toMatch(/neutral.*happy.*sad.*angry.*surprised/)
  })

  it('shows the emotion when the answer is not flagged', () => {
    render(<ResultCard result={{ emotion: 'happy', confidence: .8, probabilities: { ...probabilities, happy: .8 }, uncertain: false }} />)
    expect(screen.getByText('happy', { selector: 'strong' })).toBeInTheDocument()
    expect(screen.queryByText(/not sure/i)).not.toBeInTheDocument()
  })
})
