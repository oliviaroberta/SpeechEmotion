import { FileAudio, Trash2, UploadCloud } from 'lucide-react'
import { useId, type ChangeEvent, type DragEvent } from 'react'
import { MAX_UPLOAD_SECONDS, SUPPORTED_EXTENSIONS, SUPPORTED_FORMATS_LABEL, formatDuration } from '../services/audioConversion'

interface UploadPanelProps { file: File | null; error: string | null; notice: string | null; converting: boolean; onFileSelected: (file: File) => void; onRemove: () => void }
const formatBytes = (size: number) => `${(size / (1024 * 1024)).toFixed(size >= 1024 * 1024 ? 1 : 2)} MiB`
const acceptAttribute = [...SUPPORTED_EXTENSIONS.map((extension) => `.${extension}`), 'audio/*'].join(',')

export function UploadPanel({ file, error, notice, converting, onFileSelected, onRemove }: UploadPanelProps) {
  const inputId = useId()
  const selectFile = (files: FileList | null) => { const selected = files?.item(0); if (selected) onFileSelected(selected) }
  const inputChange = (event: ChangeEvent<HTMLInputElement>) => { selectFile(event.target.files); event.target.value = '' }
  const onDrop = (event: DragEvent<HTMLDivElement>) => { event.preventDefault(); selectFile(event.dataTransfer.files) }
  return <section className="upload-panel" aria-labelledby="upload-title">
    <div className="section-heading"><div className="section-icon" aria-hidden="true"><UploadCloud size={18} /></div><div><p className="eyebrow">Step 1</p><h2 id="upload-title">Choose a voice recording</h2></div></div>
    <div className="drop-zone" onDragOver={(event) => event.preventDefault()} onDrop={onDrop}>
      <FileAudio size={28} aria-hidden="true" />
      <p>Drag your audio file here, or select it from your device.</p>
      <label className="file-picker" htmlFor={inputId}>Choose audio file</label>
      <input id={inputId} aria-label="Choose audio file" type="file" accept={acceptAttribute} onChange={inputChange} />
      <span className="supported-formats">Supported: {SUPPORTED_FORMATS_LABEL}.</span>
      <span>Files other than WAV are converted to WAV in your browser before upload, at their original sample rate. If that would exceed 4 MiB, they are resampled to 16 kHz, which allows up to {MAX_UPLOAD_SECONDS} seconds ({formatDuration(MAX_UPLOAD_SECONDS)}).</span>
    </div>
    <div className="upload-status" aria-live="polite" aria-atomic="true">
      {error && <p className="form-error" role="alert">{error}</p>}
      {!error && notice && <p className="form-notice">{notice}</p>}
      {converting && <p className="status-message">Converting your file to WAV in this browser...</p>}
      {file && <div className="selected-file"><FileAudio size={18} aria-hidden="true" /><div><strong>{file.name}</strong><span>{formatBytes(file.size)} WAV ready to check</span></div><button className="icon-button" type="button" onClick={onRemove} aria-label="Remove selected file" title="Remove selected file"><Trash2 size={17} aria-hidden="true" /></button></div>}
    </div>
  </section>
}
