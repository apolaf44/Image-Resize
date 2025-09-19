import Dropzone from '../components/Dropzone'
import OutpaintControls from '../components/OutpaintControls'
import PreviewGrid from '../components/PreviewGrid'

export default function OutpaintPage(){
  return (
    <div className="space-y-4">
      <div className="card">
        <h2 className="font-semibold text-lg mb-2">Outpainting</h2>
        <p className="text-sm text-muted">Conectado a tu FastAPI en <code>/outpaint/image</code>. Sube imágenes, elige ratio, y genera expansiones minimalistas.</p>
      </div>
      <Dropzone />
      <OutpaintControls />
      <PreviewGrid />
    </div>
  )
}