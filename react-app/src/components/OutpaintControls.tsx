import { useForm } from 'react-hook-form'
import { usePipelineStore } from '../store/usePipelineStore'
import { postOutpaint } from '../lib/api'
import { RATIOS } from '../lib/ratios'
import JSZip from 'jszip'

type FormVals = {
  ratio: string
  gravity: 'left'|'right'|'top'|'bottom'|'center'
  focal: boolean
  color_fix: boolean
  auto_prompt: boolean
  use_llm: boolean
  use_gemini: boolean
  prompt: string
}

function parseRatioLabel(label:string){ const [a,b]=label.split(':').map(Number); return [a,b] as [number,number] }

export default function OutpaintControls(){
  const { register, handleSubmit, watch, setValue } = useForm<FormVals>({
    defaultValues:{
      ratio: '4:5',
      gravity: 'right',
      focal: false,
      color_fix: true,
      auto_prompt: false,
      use_llm: false,
      use_gemini: false,
      prompt: ''
    }
  })
  const { images, update } = usePipelineStore()

  const onSubmit = async (vals: FormVals)=>{
    if(!images.length) return
    const [rw, rh] = parseRatioLabel(vals.ratio)

    const zip = new JSZip()
    for(let i=0;i<images.length;i++){
      const im = images[i]
      const dims = await new Promise<{w:number,h:number}>(res=>{
        if(im.w && im.h) return res({w:im.w, h:im.h})
        const img = new Image()
        img.onload = ()=> res({w: img.naturalWidth, h: img.naturalHeight})
        img.src = im.url
      })

      // Canvas mínimo para ratio (sin achicar)
      const r = rw / rh
      const W1 = Math.max(dims.w, Math.ceil(dims.h * r))
      const H1 = Math.ceil(W1 / r)
      const H2 = Math.max(dims.h, Math.ceil(dims.w / r))
      const W2 = Math.ceil(H2 * r)
      const [W,H] = (W1*H1 <= W2*H2) ? [W1,H1] : [W2, Math.ceil(W2/r)]

      const fd = new FormData()
      fd.append('image', im.file)
      fd.append('prompt', vals.prompt ?? '')
      fd.append('target_width', String(W))
      fd.append('target_height', String(H))
      fd.append('gravity', vals.gravity)
      fd.append('focal', String(vals.focal))
      fd.append('dual_focal', String(false))
      fd.append('color_fix', String(vals.color_fix))
      fd.append('auto_prompt', String(vals.auto_prompt))
      fd.append('use_llm', String(vals.use_llm))
      fd.append('use_gemini', String(vals.use_gemini))

      try{
        const {blob, usedPrompt} = await postOutpaint(fd)
        const outUrl = URL.createObjectURL(blob)
        update(i, { outUrl, usedPrompt, outWH:[W,H] })

        // ZIP
        const base = im.file.name.replace(/\.[^.]+$/,'')
        zip.file(`${base}_${W}x${H}.png`, blob)
      }catch(err){
        console.error('Outpaint error', err)
      }
    }

    // Descargar ZIP
    zip.generateAsync({type:'blob'}).then((blob)=>{
      const url = URL.createObjectURL(blob)
      const a = document.createElement('a')
      a.href = url
      a.download = `outpaints_${Date.now()}.zip`
      document.body.appendChild(a); a.click(); a.remove()
    })
  }

  const focal = watch('focal')
  return (
    <form onSubmit={handleSubmit(onSubmit)} className="card space-y-3">
      <div className="grid md:grid-cols-3 gap-3">
        <div>
          <label className="text-sm text-muted">Ratio</label>
          <div className="grid grid-cols-3 gap-2 mt-1">
            {RATIOS.map(r=>(
              <button type="button" key={r.label}
                onClick={()=> setValue('ratio', r.label)}
                className={`chip ${watch('ratio')===r.label?'chip-active':''}`}>
                {r.label}
              </button>
            ))}
          </div>
        </div>

        <div>
          <label className="text-sm text-muted">Gravity (lado a extender)</label>
          <select className="select" {...register('gravity')}>
            <option value="left">left</option>
            <option value="right">right</option>
            <option value="top">top</option>
            <option value="bottom">bottom</option>
            <option value="center">center</option>
          </select>
        </div>

        <div className="space-y-2">
          <label className="text-sm text-muted">Comportamiento</label>
          <div className="grid grid-cols-2 gap-2 text-sm">
            <label className="flex items-center gap-2"><input type="checkbox" {...register('focal')} /> Usar Focal (auto)</label>
            <label className="flex items-center gap-2"><input type="checkbox" defaultChecked {...register('color_fix')} /> Color match</label>
            <label className="flex items-center gap-2"><input type="checkbox" {...register('auto_prompt')} /> Auto prompt</label>
            <label className="flex items-center gap-2"><input type="checkbox" {...register('use_llm')} /> OpenAI</label>
            <label className="flex items-center gap-2"><input type="checkbox" {...register('use_gemini')} /> Gemini</label>
          </div>
        </div>
      </div>

      <div>
        <label className="text-sm text-muted">Prompt</label>
        <textarea className="input h-24" placeholder="extend background only; same lighting & perspective; preserve subjects" {...register('prompt')}/>
      </div>

      {focal && <div className="pill">Con Focal ON, gravity puede ignorarse si el compositor decide centrar foco</div>}

      <div className="flex items-center justify-between">
        <button className="btn" type="submit">Generar & Descargar ZIP</button>
        <div className="text-sm text-muted">Se descargará un ZIP con todos los resultados</div>
      </div>
    </form>
  )
}