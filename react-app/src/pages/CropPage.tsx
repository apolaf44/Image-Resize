import { useState, useCallback } from 'react'
import { usePipelineStore } from '../store/usePipelineStore'
import { postSmartCrop, SmartCropOptions } from '../lib/api'
import { RATIOS, TEXT_ZONE_PRESETS } from '../lib/ratios'
import Dropzone from '../components/Dropzone'
import PreviewGrid from '../components/PreviewGrid'

export default function CropPage() {
  const images = usePipelineStore(s => s.images)
  const [selectedRatios, setSelectedRatios] = useState<string[]>(['9:16', '4:5', '1:1'])
  const [keepTextZone, setKeepTextZone] = useState(true)
  const [textZoneKey, setTextZoneKey] = useState('9x16_top_ui')
  const [isProcessing, setIsProcessing] = useState(false)
  const [downloadUrl, setDownloadUrl] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)

  const handleRatioToggle = useCallback((ratio: string) => {
    setSelectedRatios(prev =>
      prev.includes(ratio)
        ? prev.filter(r => r !== ratio)
        : [...prev, ratio]
    )
  }, [])

  const handleGenerate = useCallback(async () => {
    if (images.length === 0) {
      setError('Selecciona al menos una imagen')
      return
    }
    if (selectedRatios.length === 0) {
      setError('Selecciona al menos un ratio')
      return
    }

    setIsProcessing(true)
    setError(null)
    setDownloadUrl(null)

    try {
      const options: SmartCropOptions = {
        ratios: selectedRatios,
        keepTextZone,
        textZoneKey: keepTextZone && textZoneKey ? textZoneKey : undefined
      }

      const { blob, meta } = await postSmartCrop(
        images.map(img => img.file),
        options
      )

      // Create download URL
      const url = URL.createObjectURL(blob)
      setDownloadUrl(url)

      console.log('Smart crop metadata:', meta)
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Error al procesar imágenes')
    } finally {
      setIsProcessing(false)
    }
  }, [images, selectedRatios, keepTextZone, textZoneKey])

  return (
    <div className="space-y-4">
      <div className="card">
        <h2 className="font-semibold text-lg mb-2">Smart Crop</h2>
        <p className="text-sm text-muted">
          Sube tus imágenes y selecciona los ratios deseados. El sistema detectará rostros, personas y objetos
          para hacer crops inteligentes respetando las zonas de texto.
        </p>
      </div>

      <Dropzone />

      {images.length > 0 && (
        <div className="card space-y-4">
          <h3 className="font-medium">Configuración</h3>

          {/* Ratio Selection */}
          <div>
            <label className="block text-sm font-medium mb-2">Ratios de salida</label>
            <div className="flex flex-wrap gap-2">
              {RATIOS.map(ratio => (
                <button
                  key={ratio.label}
                  onClick={() => handleRatioToggle(ratio.label)}
                  className={`px-3 py-1 rounded text-sm transition-colors ${
                    selectedRatios.includes(ratio.label)
                      ? 'bg-accent text-white'
                      : 'bg-muted hover:bg-border'
                  }`}
                >
                  {ratio.label}
                </button>
              ))}
            </div>
            <p className="text-xs text-muted mt-1">
              Seleccionados: {selectedRatios.length > 0 ? selectedRatios.join(', ') : 'Ninguno'}
            </p>
          </div>

          {/* Text Zone Settings */}
          <div>
            <label className="flex items-center gap-2 text-sm font-medium mb-2">
              <input
                type="checkbox"
                checked={keepTextZone}
                onChange={(e) => setKeepTextZone(e.target.checked)}
                className="rounded"
              />
              Zona segura de texto
            </label>

            {keepTextZone && (
              <select
                value={textZoneKey}
                onChange={(e) => setTextZoneKey(e.target.value)}
                className="w-full px-3 py-2 bg-panel border border-border rounded text-sm"
              >
                {TEXT_ZONE_PRESETS.map(preset => (
                  <option key={preset.key} value={preset.key}>
                    {preset.label} - {preset.description}
                  </option>
                ))}
              </select>
            )}
          </div>

          {/* Generate Button */}
          <button
            onClick={handleGenerate}
            disabled={isProcessing || selectedRatios.length === 0}
            className="w-full py-2 px-4 bg-accent text-white rounded disabled:opacity-50 disabled:cursor-not-allowed"
          >
            {isProcessing ? 'Procesando...' : `Generar crops (${selectedRatios.length} ratios)`}
          </button>

          {/* Error Display */}
          {error && (
            <div className="p-3 bg-red-100 border border-red-400 text-red-700 rounded text-sm">
              {error}
            </div>
          )}

          {/* Download Button */}
          {downloadUrl && (
            <div className="p-3 bg-green-100 border border-green-400 text-green-700 rounded">
              <p className="text-sm mb-2">✅ Crops generados exitosamente</p>
              <a
                href={downloadUrl}
                download="smart_crops.zip"
                className="inline-block px-4 py-2 bg-green-600 text-white rounded text-sm hover:bg-green-700"
              >
                Descargar ZIP
              </a>
            </div>
          )}
        </div>
      )}

      <PreviewGrid />
    </div>
  )
}