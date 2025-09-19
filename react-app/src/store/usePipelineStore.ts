import { create } from 'zustand'

export interface PipelineImage {
  file: File
  url: string
  w?: number
  h?: number
  outUrl?: string
  usedPrompt?: string
  outWH?: [number,number]
}

interface PipelineState {
  images: PipelineImage[]
  setImages: (imgs: PipelineImage[]) => void
  update: (idx:number, patch: Partial<PipelineImage>) => void
  reset: ()=>void
}

export const usePipelineStore = create<PipelineState>((set)=>({
  images: [],
  setImages: (images)=> set({images}),
  update: (idx, patch)=> set(s=>{
    const copy = s.images.slice()
    copy[idx] = {...copy[idx], ...patch}
    return {images: copy}
  }),
  reset: ()=> set({images: []})
}))