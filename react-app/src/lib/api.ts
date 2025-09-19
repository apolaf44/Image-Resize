export const API_BASE = import.meta.env.VITE_API_BASE as string;

export async function postOutpaint(form: FormData): Promise<{ blob: Blob; usedPrompt: string }>{
  const res = await fetch(`${API_BASE}/outpaint/image`, { method:'POST', body: form });
  const used = res.headers.get('X-Used-Prompt') ?? '';
  if(!res.ok){
    const txt = await res.text().catch(()=> '');
    throw new Error(`HTTP ${res.status} ${txt}`);
  }
  const blob = await res.blob();
  return { blob, usedPrompt: used };
}

export type Gravity = 'left'|'right'|'top'|'bottom'|'center';

export interface SmartCropOptions {
  ratios: string[];
  keepTextZone?: boolean;
  textZoneKey?: string;
}

export interface SmartCropMeta {
  items: number;
  summary: Array<{
    ratio: string;
    window: { x: number; y: number; w: number; h: number };
    subject_box: { x: number; y: number; w: number; h: number };
    text_zone_key?: string;
    file: string;
    source: string;
  }>;
}

export async function postSmartCrop(
  images: File[],
  options: SmartCropOptions
): Promise<{ blob: Blob; meta: SmartCropMeta }> {
  const form = new FormData();

  // Add images
  images.forEach(img => form.append('images', img));

  // Add options
  form.append('ratios', JSON.stringify(options.ratios));
  form.append('keep_text_zone', options.keepTextZone ? 'true' : 'false');
  if (options.textZoneKey) {
    form.append('text_zone_key', options.textZoneKey);
  }

  const res = await fetch(`${API_BASE}/smart-crop`, { method: 'POST', body: form });

  if (!res.ok) {
    const txt = await res.text().catch(() => '');
    throw new Error(`HTTP ${res.status} ${txt}`);
  }

  const metaHeader = res.headers.get('X-Meta');
  const meta: SmartCropMeta = metaHeader ? JSON.parse(metaHeader) : { items: 0, summary: [] };
  const blob = await res.blob();

  return { blob, meta };
}

export function minimalCanvasForRatio(w:number,h:number,rw:number,rh:number):[number,number]{
  const r = rw/rh;
  const W1 = Math.max(w, Math.ceil(h*r));
  const H1 = Math.ceil(W1/r);
  const H2 = Math.max(h, Math.ceil(w/r));
  const W2 = Math.ceil(H2*r);
  return (W1*H1 <= W2*H2) ? [W1,H1] : [W2, Math.ceil(W2/r)];
}