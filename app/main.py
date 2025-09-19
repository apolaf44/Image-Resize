# app/main.py — UI + ZIP + logs y errores visibles (422 incluido)
import io
import zipfile
import json
from typing import List
from fastapi import FastAPI, File, UploadFile, Form, Request
from fastapi.responses import HTMLResponse, StreamingResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.exceptions import RequestValidationError
from starlette.middleware.base import BaseHTTPMiddleware
import cv2
import numpy as np

from .jobs import outpaint, minimal_canvas_for_ratio
from .smart_crop import Target, smart_crops_for_image, build_zip

app = FastAPI(title="Outpainting UI • PRO")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------- Middleware de logging de requests ----------
class LogRequestsMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        print(f"[HTTP] {request.method} {request.url.path}")
        try:
            response = await call_next(request)
            print(f"[HTTP] {request.method} {request.url.path} -> {response.status_code}")
            return response
        except Exception as e:
            print(f"[HTTP][ERROR] {request.method} {request.url.path}: {e}")
            raise

app.add_middleware(LogRequestsMiddleware)

# ---------- Handler para 422 (validation) ----------
@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    # Log explícito y payload claro para el frontend
    print("[422] validation error:", exc.errors())
    return JSONResponse(
        status_code=422,
        content={"detail": exc.errors(), "body": await request.body()},
    )

INDEX_HTML = """
<!doctype html>
<html>
<head>
  <meta charset="utf-8"/>
  <title>Outpainting UI</title>
  <style>
    :root{ --bg:#0d0f12; --panel:#161a20; --muted:#9aa4b2; --primary:#4e9cff; --border:#232a34; --text:#e9eef5; --accent:#60d394; --warn:#ffb020; }
    *{box-sizing:border-box}
    body{margin:0;background:var(--bg);color:var(--text);font-family:ui-sans-serif,system-ui,Segoe UI,Roboto,Arial}
    .wrap{max-width:1080px;margin:32px auto;padding:0 16px}
    .card{background:var(--panel);border:1px solid var(--border);border-radius:14px;padding:18px}
    h1{font-size:22px;margin:0 0 12px}
    h2{font-size:16px;margin:18px 0 8px;color:var(--muted)}
    label{display:block;font-weight:600;margin:10px 0 6px}
    input[type="number"], select, textarea{ width:100%;padding:10px;border-radius:10px;border:1px solid var(--border); background:#0b0e13;color:var(--text);outline:none }
    textarea{height:90px}
    .row{display:grid;grid-template-columns:1fr 1fr;gap:14px}
    .grid{display:grid;grid-template-columns:1fr 1fr;gap:16px}
    .btn{display:inline-flex;align-items:center;gap:8px;margin-top:14px;background:var(--primary); color:#fff;border:0;padding:12px 16px;border-radius:10px;cursor:pointer;font-weight:700}
    .btn2{background:var(--accent); color:#0b0e13}
    .hint{color:var(--muted);font-size:12px}
    .pill{display:inline-block;padding:3px 8px;border-radius:999px;background:#10151b;border:1px solid var(--border);font-size:12px;color:var(--muted)}
    .hr{height:1px;background:var(--border);margin:14px 0}
    .preview{margin-top:10px;display:flex;gap:14px;align-items:center;flex-wrap:wrap}
    .thumb{max-width:160px;border-radius:10px;border:1px solid var(--border)}
    .ratio-row,.preset-row{display:flex;flex-wrap:wrap;gap:8px}
    .chip{ padding:8px 10px;border-radius:10px;border:1px solid var(--border);background:#0b0e13;color:var(--text); cursor:pointer;font-weight:600 }
    .chip.active{border-color:var(--accent);outline:2px solid color-mix(in srgb, var(--accent) 40%, transparent)}
    .hidden{display:none}
    .gallery{margin-top:18px;display:grid;grid-template-columns:repeat(auto-fill,minmax(180px,1fr));gap:12px}
    .card-img{background:#10151b;border:1px solid var(--border);border-radius:10px;padding:8px}
    .card-img img{width:100%;border-radius:8px;display:block}
    .row3{display:grid;grid-template-columns:1fr 1fr 1fr;gap:14px}
    .warn{color:var(--warn)}
    .promptBox{background:#10151b;border:1px dashed var(--border);border-radius:10px;padding:10px;margin-top:10px;white-space:pre-wrap}
    .errorBox{background:#2a0f0f;color:#ffb8b8;border:1px solid #5b2020;border-radius:10px;padding:10px;margin-top:10px;white-space:pre-wrap}
  </style>
</head>
<body>
  <div class="wrap">
    <div class="card">
      <h1>Outpainting</h1>

      <form id="f" method="post" action="/outpaint/image" enctype="multipart/form-data">
        <label>Imágenes (podés subir varias o un archivo .zip)</label>
        <input type="file" name="image" id="images" accept="image/*,.zip" multiple required />
        <div class="preview" id="preview"></div>

        <h2>Presets de plataforma</h2>
        <div class="preset-row" id="presetRow">
          <button type="button" class="chip" data-ratio="1:1">IG 1:1</button>
          <button type="button" class="chip" data-ratio="4:5">IG 4:5</button>
          <button type="button" class="chip" data-ratio="9:16">Story/Reel 9:16</button>
          <button type="button" class="chip" data-ratio="16:9">YouTube 16:9</button>
          <button type="button" class="chip" data-ratio="2:3">Pinterest 2:3</button>
          <button type="button" class="chip" data-ratio="1.91:1">LinkedIn 1.91:1</button>
        </div>

        <h2>Ratios</h2>
        <div class="ratio-row" id="ratioRow">
          <button type="button" class="chip" data-ratio="1:1">1:1</button>
          <button type="button" class="chip" data-ratio="4:5">4:5</button>
          <button type="button" class="chip" data-ratio="3:2">3:2</button>
          <button type="button" class="chip" data-ratio="16:9">16:9</button>
          <button type="button" class="chip" data-ratio="9:16">9:16</button>
          <button type="button" class="chip" data-ratio="2:3">2:3</button>
          <button type="button" class="chip" data-ratio="custom">Custom</button>
        </div>

        <div id="customRatio" class="row hidden" style="margin-top:10px">
          <div><label>Custom ratio width</label><input type="number" id="crw" min="1" value="4" /></div>
          <div><label>Custom ratio height</label><input type="number" id="crh" min="1" value="5" /></div>
        </div>

        <div class="hr"></div>

        <div class="grid">
          <div>
            <h2>Target (auto por imagen)</h2>
            <div class="row">
              <div><label>Target width</label><input type="number" id="target_width" value="0" readonly /></div>
              <div><label>Target height</label><input type="number" id="target_height" value="0" readonly /></div>
            </div>
            <div class="hint" id="calcHint">Elegí un ratio para calcular el canvas mínimo (sin achicar la imagen).</div>
          </div>

          <div>
            <h2>Comportamiento</h2>
            <label>Prompt</label>
            <textarea id="prompt" placeholder="extend the background seamlessly, same lighting and perspective"></textarea>
            <div id="usedPrompt" class="promptBox hidden"></div>
            <div id="errBox" class="errorBox hidden"></div>

            <div class="row3" style="margin-top:8px">
              <div>
                <label class="hint">Focal Point</label>
                <div><input type="checkbox" id="focal" value="true"/><label for="focal">Usar Focal (auto)</label></div>
                <div style="margin-top:6px"><input type="checkbox" id="dual_focal" value="true"/><label for="dual_focal">Second focal (cara+objeto)</label></div>
              </div>
              <div id="gravityWrap">
                <label>Gravity (si NO usás focal)</label>
                <select id="gravity">
                  <option value="center">center</option><option value="top">top</option>
                  <option value="bottom">bottom</option><option value="left">left</option><option value="right">right</option>
                </select>
              </div>
              <div><label>&nbsp;</label><span class="pill">Color Match PRO + multibanda</span></div>
            </div>

            <div class="row3" style="margin-top:8px">
              <div>
                <label>Color match</label>
                <div><input type="checkbox" id="color_fix" checked/><label for="color_fix">Armonizar color (recomendado)</label></div>
              </div>
              <div>
                <label>Auto prompt</label>
                <div><input type="checkbox" id="auto_prompt"/><label for="auto_prompt">Generar prompt automáticamente</label></div>
              </div>
              <div>
                <label>LLM</label>
                <div>
                  <input type="checkbox" id="use_llm"/><label for="use_llm">OpenAI</label>
                  &nbsp;&nbsp;
                  <input type="checkbox" id="use_gemini"/><label for="use_gemini">Gemini</label>
                </div>
              </div>
            </div>
          </div>
        </div>

        <div style="display:flex; gap:10px; flex-wrap: wrap;">
          <button class="btn" id="runBtn" type="button">Procesar y descargar individual</button>
          <button class="btn btn2" id="zipBtn" type="button">Procesar Lote (ZIP)</button>
        </div>
        <div class="hint" id="status"></div>
      </form>

      <div class="hr"></div>
      <h2>Resultados</h2>
      <div class="gallery" id="gallery"></div>
    </div>
  </div>

<script>
(function(){
  const images = document.getElementById('images');
  const preview = document.getElementById('preview');
  const presetRow = document.getElementById('presetRow');
  const ratioRow = document.getElementById('ratioRow');
  const customBox = document.getElementById('customRatio');
  const crw = document.getElementById('crw');
  const crh = document.getElementById('crh');
  const tW = document.getElementById('target_width');
  const tH = document.getElementById('target_height');
  const calcHint = document.getElementById('calcHint');
  const promptEl = document.getElementById('prompt');
  const usedPromptBox = document.getElementById('usedPrompt');
  const errBox = document.getElementById('errBox');
  const focalEl = document.getElementById('focal');
  const dualFocalEl = document.getElementById('dual_focal');
  const gravityWrap = document.getElementById('gravityWrap');
  const gravityEl = document.getElementById('gravity');
  const status = document.getElementById('status');
  const runBtn = document.getElementById('runBtn');
  const zipBtn = document.getElementById('zipBtn');
  const gallery = document.getElementById('gallery');

  let activeRatio = '4:5';
  let firstMeta = {w:0,h:0};

  function setActive(container, chip){
    container.querySelectorAll('.chip').forEach(c=>c.classList.remove('active'));
    if(chip){ chip.classList.add('active'); activeRatio = chip.dataset.ratio; }
    customBox.classList.toggle('hidden', activeRatio !== 'custom');
    recomputeFirstTarget();
  }

  function loadPreviews(files){
    preview.innerHTML = '';
    firstMeta = {w:0,h:0};
    if(!files || !files.length) return;
    [...files].forEach((file, idx)=>{
      const url = URL.createObjectURL(file);
      const img = new Image();
      img.className = 'thumb';
      img.onload = ()=>{ if(idx===0){ firstMeta = {w:img.naturalWidth,h:img.naturalHeight}; recomputeFirstTarget(); } };
      img.src = url;
      preview.appendChild(img);
    });
  }

  function parseRatio(str){
    const p = (str||'').split(':'); if(p.length !== 2) return null;
    const a = parseFloat(p[0]), b = parseFloat(p[1]);
    if(!isFinite(a)||!isFinite(b)||a<=0||b<=0) return null;
    return [a,b];
  }

  function minimalCanvasForRatio(w,h,rw,rh){
    const r = rw/rh;
    let W1 = Math.max(w, Math.ceil(h*r)), H1 = Math.ceil(W1 / r);
    let H2 = Math.max(h, Math.ceil(w / r)), W2 = Math.ceil(H2 * r);
    return (W1*H1 <= W2*H2) ? [W1,H1] : [W2, Math.ceil(W2/r)];
  }

  function recomputeFirstTarget(){
    if(!firstMeta.w||!firstMeta.h||!activeRatio){ tW.value=0; tH.value=0; return; }
    let rw=1, rh=1;
    if(activeRatio==='custom'){
      const v1=parseFloat(crw.value||'0'), v2=parseFloat(crh.value||'0');
      if(!isFinite(v1)||!isFinite(v2)||v1<=0||v2<=0){ tW.value=0; tH.value=0; return; }
      rw=v1; rh=v2;
    }else{
      const pr=parseRatio(activeRatio); if(!pr){ tW.value=0; tH.value=0; return; }
      rw=pr[0]; rh=pr[1];
    }
    const [W,H] = minimalCanvasForRatio(firstMeta.w, firstMeta.h, rw, rh);
    tW.value = W; tH.value = H;
    calcHint.textContent = `Canvas mínimo (1ª imagen) -> ${W} x ${H}`;
  }

  images.addEventListener('change', e=> loadPreviews(e.target.files));
  presetRow.querySelectorAll('.chip').forEach(chip=> chip.addEventListener('click', ()=> setActive(presetRow, chip)));
  ratioRow.querySelectorAll('.chip').forEach(chip=> chip.addEventListener('click', ()=> setActive(ratioRow, chip)));
  crw.addEventListener('input', recomputeFirstTarget);
  crh.addEventListener('input', recomputeFirstTarget);
  function refreshGravity(){ document.getElementById('gravityWrap').style.display = (focalEl.checked || dualFocalEl.checked) ? 'none' : 'block'; }
  focalEl.addEventListener('change', refreshGravity);
  dualFocalEl.addEventListener('change', refreshGravity);
  refreshGravity();

  setActive(presetRow, presetRow.querySelector('[data-ratio="4:5"]'));
  setActive(ratioRow, ratioRow.querySelector('[data-ratio="4:5"]'));

  async function showHttpError(res){
    let detail = '';
    try{
      const txt = await res.text();
      try{ detail = JSON.stringify(JSON.parse(txt), null, 2); }
      catch{ detail = txt; }
    }catch(e){}
    status.innerHTML = '<span class="warn">Error: ' + res.status + '</span>';
    const box = document.getElementById('errBox');
    box.textContent = detail || '(sin body)';
    box.classList.remove('hidden');
    console.error('HTTP error', res.status, detail);
  }

  async function outpaintOne(file, rw, rh, flags){
    document.getElementById('errBox').classList.add('hidden');
    usedPromptBox.classList.add('hidden'); usedPromptBox.textContent = '';
    if(flags.autoPrompt) { promptEl.setAttribute('disabled','disabled'); promptEl.value='(generando prompt...)'; }

    const dims = await new Promise(res=>{
      const img=new Image(); img.onload=()=>res({w:img.naturalWidth,h:img.naturalHeight});
      img.src=URL.createObjectURL(file);
    });
    const [W,H] = minimalCanvasForRatio(dims.w, dims.h, rw, rh);

    const fd = new FormData();
    fd.append('image', file);
    fd.append('prompt', (promptEl.value||''));
    fd.append('target_width', String(W));
    fd.append('target_height', String(H));
    fd.append('gravity', flags.gravity);
    fd.append('focal', flags.focal ? 'true':'false');
    fd.append('dual_focal', flags.dualFocal ? 'true':'false');
    fd.append('color_fix', flags.colorFix ? 'true':'false');
    fd.append('auto_prompt', flags.autoPrompt ? 'true':'false');
    fd.append('use_llm', flags.useLlm ? 'true':'false');
    fd.append('use_gemini', flags.useGem ? 'true':'false');

    const res = await fetch('/outpaint/image', { method:'POST', body:fd });
    if(!res.ok){ await showHttpError(res); throw new Error('HTTP '+res.status); }

    const used = res.headers.get('X-Used-Prompt') || '';
    if(used && flags.autoPrompt){
      promptEl.removeAttribute('disabled');
      promptEl.value = used;
      usedPromptBox.textContent = "Prompt usado:\\n" + used;
      usedPromptBox.classList.remove('hidden');
    }else{
      promptEl.removeAttribute('disabled');
    }

    const blob = await res.blob();
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a'); const base = (file.name||'image').replace(/\\.[^.]+$/,'');
    a.href = url; a.download = base + '_out.png'; document.body.appendChild(a); a.click(); a.remove();

    const card = document.createElement('div'); card.className='card-img';
    const img = document.createElement('img'); img.src=url; card.appendChild(img);
    const cap = document.createElement('div'); cap.className='hint'; cap.textContent = base + `_out (${W}×${H})`; card.appendChild(cap);
    document.getElementById('gallery').prepend(card);
  }

  function currentRatioNums(){
    if(activeRatio==='custom'){ return [parseFloat(crw.value||'0'), parseFloat(crh.value||'0')]; }
    const pr=parseRatio(activeRatio); return pr || [1,1];
  }

  document.getElementById('runBtn').addEventListener('click', async ()=>{
    const files = images.files;
    if(!files || !files.length){ status.textContent='Subí al menos una imagen.'; return; }
    const [rw,rh] = currentRatioNums();
    if(!isFinite(rw)||!isFinite(rh)||rw<=0||rh<=0){ status.textContent='Definí un ratio válido.'; return; }

    status.textContent='Procesando...';
    runBtn.disabled = true; zipBtn.disabled = true;

    const flags = {
      focal: document.getElementById('focal').checked,
      dualFocal: document.getElementById('dual_focal').checked,
      gravity: document.getElementById('gravity').value,
      colorFix: document.getElementById('color_fix').checked,
      autoPrompt: document.getElementById('auto_prompt').checked,
      useLlm: document.getElementById('use_llm').checked,
      useGem: document.getElementById('use_gemini').checked,
    };

    try{
      for(const f of files){ await outpaintOne(f, rw, rh, flags); }
      status.textContent='Listo ✅';
    }catch(err){
      console.error(err);
      if(!status.innerHTML.includes('Error:')) status.innerHTML = '<span class="warn">Error al procesar.</span>';
    }finally{
      runBtn.disabled = false; zipBtn.disabled = false;
    }
  });

  document.getElementById('zipBtn').addEventListener('click', async ()=>{
    const files = images.files;
    if(!files || !files.length){ status.textContent='Subí al menos una imagen o ZIP.'; return; }
    const [rw,rh] = currentRatioNums();
    if(!isFinite(rw)||!isFinite(rh)||rw<=0||rh<=0){ status.textContent='Definí un ratio válido.'; return; }

    status.textContent='Procesando lote...';
    runBtn.disabled = true; zipBtn.disabled = true;
    document.getElementById('errBox').classList.add('hidden');
    usedPromptBox.classList.add('hidden');

    const [W,H] = currentRatioNums();
    const flags = {
      focal: document.getElementById('focal').checked,
      dualFocal: document.getElementById('dual_focal').checked,
      gravity: document.getElementById('gravity').value,
      colorFix: document.getElementById('color_fix').checked,
      autoPrompt: document.getElementById('auto_prompt').checked,
      useLlm: document.getElementById('use_llm').checked,
      useGem: document.getElementById('use_gemini').checked,
    };

    try{
      const fd = new FormData();
      for(const file of files){ fd.append('image', file); }
      fd.append('prompt', (promptEl.value||''));
      fd.append('target_width', String(tW.value||'0'));
      fd.append('target_height', String(tH.value||'0'));
      fd.append('gravity', flags.gravity);
      fd.append('focal', flags.focal ? 'true':'false');
      fd.append('dual_focal', flags.dualFocal ? 'true':'false');
      fd.append('color_fix', flags.colorFix ? 'true':'false');
      fd.append('auto_prompt', flags.autoPrompt ? 'true':'false');
      fd.append('use_llm', flags.useLlm ? 'true':'false');
      fd.append('use_gemini', flags.useGem ? 'true':'false');

      const res = await fetch('/outpaint/batch', { method:'POST', body:fd });
      if(!res.ok){ await showHttpError(res); throw new Error('HTTP '+res.status); }

      const blob = await res.blob();
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url; a.download = 'outpainted_images.zip';
      document.body.appendChild(a); a.click(); a.remove();

      status.textContent='Lote procesado ✅ - ZIP descargado';
    }catch(err){
      console.error(err);
      if(!status.innerHTML.includes('Error:')) status.innerHTML = '<span class="warn">Error al procesar lote.</span>';
    }finally{
      runBtn.disabled = false; zipBtn.disabled = false;
    }
  });
})();
</script>
</body>
</html>
"""

@app.get("/", response_class=HTMLResponse)
async def index():
    return HTMLResponse(INDEX_HTML)

@app.get("/health")
async def health():
    return {"ok": True}

@app.post("/outpaint/batch")
async def outpaint_batch(
    image: List[UploadFile] = File(...),
    prompt: str = Form(""),
    target_width: int = Form(0),
    target_height: int = Form(0),
    gravity: str = Form("center"),
    focal: str = Form("false"),
    dual_focal: str = Form("false"),
    color_fix: str = Form("true"),
    auto_prompt: str = Form("false"),
    use_llm: str = Form("false"),
    use_gemini: str = Form("false"),
):
    try:
        print(f"[API] /outpaint/batch -> start | {len(image)} files | target={target_width}x{target_height}")

        output_files = []
        all_files_to_process = []

        # Extract images from uploaded files (including ZIP files)
        for uploaded_file in image:
            if uploaded_file.content_type == "application/zip" or uploaded_file.filename.lower().endswith('.zip'):
                # Handle ZIP file
                file_bytes = await uploaded_file.read()
                with zipfile.ZipFile(io.BytesIO(file_bytes), 'r') as zip_ref:
                    for file_info in zip_ref.infolist():
                        if not file_info.is_dir() and file_info.filename.lower().endswith(('.png', '.jpg', '.jpeg', '.webp', '.bmp')):
                            image_data = zip_ref.read(file_info.filename)
                            all_files_to_process.append({
                                'data': image_data,
                                'filename': file_info.filename
                            })
            elif uploaded_file.content_type and uploaded_file.content_type.startswith("image/"):
                # Handle regular image file
                file_bytes = await uploaded_file.read()
                all_files_to_process.append({
                    'data': file_bytes,
                    'filename': uploaded_file.filename
                })
            else:
                print(f"[API] Skipping non-image file: {uploaded_file.filename}")

        if not all_files_to_process:
            return JSONResponse(status_code=400, content={"detail": "No valid image files found"})

        # Process each image
        for file_info in all_files_to_process:
            try:
                # Calculate target dimensions for this image if target_width/height are 0
                if target_width == 0 or target_height == 0:
                    img = Image.open(io.BytesIO(file_info['data']))
                    # Use 4:5 ratio as default if no target specified
                    from .jobs import minimal_canvas_for_ratio
                    calc_w, calc_h = minimal_canvas_for_ratio(img.width, img.height, 4, 5)
                    use_width = calc_w if target_width == 0 else target_width
                    use_height = calc_h if target_height == 0 else target_height
                else:
                    use_width = target_width
                    use_height = target_height

                png_bytes, used_prompt = outpaint(
                    file_bytes=file_info['data'],
                    prompt=prompt,
                    target_w=use_width,
                    target_h=use_height,
                    gravity=gravity,
                    focal=(focal.lower() == "true"),
                    dual_focal=(dual_focal.lower() == "true"),
                    color_fix=(color_fix.lower() == "true"),
                    auto_prompt=(auto_prompt.lower() == "true"),
                    use_llm_for_prompt=(use_llm.lower() == "true"),
                    use_gemini_for_prompt=(use_gemini.lower() == "true"),
                )

                base_name = file_info['filename'].rsplit('.', 1)[0] if '.' in file_info['filename'] else file_info['filename']
                output_files.append({
                    'filename': f"{base_name}_outpainted.png",
                    'data': png_bytes
                })

            except Exception as e:
                print(f"[API] Error processing {file_info['filename']}: {e}")
                continue

        if not output_files:
            return JSONResponse(status_code=500, content={"detail": "No images were successfully processed"})

        # Create ZIP file with results
        zip_buffer = io.BytesIO()
        with zipfile.ZipFile(zip_buffer, 'w', zipfile.ZIP_DEFLATED) as zip_file:
            for output_file in output_files:
                zip_file.writestr(output_file['filename'], output_file['data'])

        zip_buffer.seek(0)

        print(f"[API] batch complete -> {len(output_files)} processed images")
        return StreamingResponse(
            io.BytesIO(zip_buffer.getvalue()),
            media_type="application/zip",
            headers={"Content-Disposition": "attachment; filename=outpainted_images.zip"}
        )

    except Exception as e:
        import traceback
        traceback.print_exc()
        return JSONResponse(status_code=500, content={"detail": f"Batch processing error: {str(e)}"})

@app.post("/test")
async def test_endpoint():
    return {"status": "ok", "message": "test endpoint working"}

@app.post("/outpaint/image")
async def outpaint_image(
    image: UploadFile = File(...),
    prompt: str = Form(""),
    target_width: int = Form(0),
    target_height: int = Form(0),
    gravity: str = Form("center"),
    focal: str = Form("false"),
    dual_focal: str = Form("false"),
    color_fix: str = Form("true"),
    auto_prompt: str = Form("false"),
    use_llm: str = Form("false"),
    use_gemini: str = Form("false"),
):
    try:
        print(f"[API] /outpaint/image -> start | ct={image.content_type} | target={target_width}x{target_height} | focal={focal} dual={dual_focal}")

        if not image.content_type or not image.content_type.startswith("image/"):
            return JSONResponse(status_code=415, content={"detail": "Archivo no es imagen"})

        file_bytes = await image.read()
        print(f"[API] read {len(file_bytes)} bytes")

        png_bytes, used_prompt = outpaint(
            file_bytes=file_bytes,
            prompt=prompt,
            target_w=target_width,
            target_h=target_height,
            gravity=gravity,
            focal=(focal.lower() == "true"),
            dual_focal=(dual_focal.lower() == "true"),
            color_fix=(color_fix.lower() == "true"),
            auto_prompt=(auto_prompt.lower() == "true"),
            use_llm_for_prompt=(use_llm.lower() == "true"),
            use_gemini_for_prompt=(use_gemini.lower() == "true"),
        )

        print(f"[API] done -> {len(png_bytes)} bytes")
        resp = StreamingResponse(io.BytesIO(png_bytes), media_type="image/png")
        resp.headers["X-Used-Prompt"] = used_prompt
        return resp

    except Exception as e:
        import traceback
        error_trace = traceback.format_exc()
        print(f"[ERROR] Full traceback:\n{error_trace}")
        return JSONResponse(status_code=500, content={"detail": f"Outpaint error: {str(e)}", "traceback": error_trace})


@app.post("/smart-crop")
async def smart_crop(
    images: List[UploadFile] = File(..., description="1..N imágenes"),
    ratios: str = Form(..., description='JSON list, e.g. ["9:16","4:5","1:1"]'),
    keep_text_zone: bool = Form(False),
    text_zone_key: str = Form(None),
):
    try:
        print(f"[API] /smart-crop -> start | {len(images)} images | ratios={ratios} | text_zone={keep_text_zone}")

        ratio_list = json.loads(ratios)
        targets = [Target(ratio=r, keep_text_zone=keep_text_zone, text_zone_key=text_zone_key) for r in ratio_list]

        out_files: List[Tuple[str, bytes]] = []
        summary = []

        for idx, uf in enumerate(images, 1):
            print(f"[API] processing image {idx}: {uf.filename}")
            data = await uf.read()
            arr = np.frombuffer(data, np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if img is None:
                return JSONResponse({"detail": f"Invalid image {uf.filename}"}, status_code=400)

            crops = smart_crops_for_image(img, targets)
            base = uf.filename.rsplit(".", 1)[0] if uf.filename else f"image_{idx}"

            for (r, crop, meta) in crops:
                ok, buf = cv2.imencode(".jpg", crop, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
                if not ok:
                    continue
                name = f"{base}__{r.replace(':','x')}.jpg"
                out_files.append((name, buf.tobytes()))
                meta["file"] = name
                meta["source"] = uf.filename
                summary.append(meta)

        zip_bytes = build_zip(out_files)
        print(f"[API] /smart-crop -> done | {len(out_files)} files in ZIP ({len(zip_bytes)} bytes)")

        headers = {
            "Content-Disposition": 'attachment; filename="smart_crops.zip"',
            "X-Meta": json.dumps({"items": len(out_files), "summary": summary}, ensure_ascii=False),
        }
        return StreamingResponse(io.BytesIO(zip_bytes), media_type="application/zip", headers=headers)
    except Exception as e:
        import traceback
        error_trace = traceback.format_exc()
        print(f"[ERROR] Smart crop error: {error_trace}")
        return JSONResponse({"detail": f"smart-crop error: {e}"}, status_code=500)
