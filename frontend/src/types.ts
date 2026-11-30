/** Current product: five emotions (neutral includes calm). The backend returns the labels it predicts, in order. */
export const EMOTIONS = ['neutral', 'happy', 'sad', 'angry', 'surprised'] as const
/** The previous eight-label model, kept for the SER_LABEL_SET=8 fallback and for old history entries. */
export const ALL_EMOTIONS = ['neutral', 'calm', 'happy', 'sad', 'angry', 'fearful', 'disgust', 'surprised'] as const
export type Emotion = string
export interface PredictionResult { emotion: Emotion; confidence: number; probabilities: Record<Emotion, number>; uncertain?: boolean }
