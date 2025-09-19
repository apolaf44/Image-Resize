import { useEffect } from 'react'
import { usePipelineStore } from '../store/usePipelineStore'

export default function PreviewGrid(){
  const {images, update} = usePipelineStore()

  useEffect(()=>{
    images.forEach((im, idx)=>{
      if(im.w && im.h) return
      const img = new Image()
      img.onload = ()=> update(idx, {w: img.naturalWidth, h: img.naturalHeight})
      img.src = im.url
    })
  },[images, update])

  if(!images.length) return null

  return (
    <div className="grid grid-cols-2 md:grid-cols-3 lg:grid-cols-4 gap-3">
      {images.map((im,i)=>(
        <div key={i} className="card">
          <img src={im.url} className="w-full rounded-lg" alt={`Image ${i+1}`} />
          <div className="text-xs text-muted mt-1">{im.w}×{im.h}</div>
          {im.outUrl && (
            <div className="mt-2">
              <img src={im.outUrl} className="w-full rounded-lg border border-border" alt={`Output ${i+1}`} />
              <div className="text-xs text-muted mt-1">
                OUT {im.outWH?.[0]}×{im.outWH?.[1]}
              </div>
              {im.usedPrompt && <div className="text-[10px] mt-1 text-muted line-clamp-3">Prompt: {im.usedPrompt}</div>}
            </div>
          )}
        </div>
      ))}
    </div>
  )
}