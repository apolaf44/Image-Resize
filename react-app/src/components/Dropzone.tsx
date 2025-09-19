import { useCallback } from 'react'
import { useDropzone } from 'react-dropzone'
import { usePipelineStore } from '../store/usePipelineStore'

export default function Dropzone(){
  const setImages = usePipelineStore(s=>s.setImages)

  const onDrop = useCallback((accepted: File[])=>{
    const entries = accepted.map((file)=>({
      file,
      url: URL.createObjectURL(file)
    }))
    setImages(entries)
  },[setImages])

  const {getRootProps, getInputProps, isDragActive} = useDropzone({
    onDrop, accept: {'image/*': []}, multiple: true
  })

  return (
    <div {...getRootProps()} className={`card border-dashed ${isDragActive?'border-accent':'border-border'} p-8 text-center cursor-pointer`}>
      <input {...getInputProps()} />
      <p className="text-muted">Arrastrá imágenes o hacé click para seleccionar</p>
    </div>
  )
}