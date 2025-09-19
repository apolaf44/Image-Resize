# Cora – Image Resize (Minimal Working Version)

**Qué hace:** redimensiona imágenes por lotes a múltiples presets sin bandas negras (modo *cover*).  
**Qué NO hace (todavía):** focal inteligente, outpainting, etc. (los parámetros se aceptan pero no se usan).

## Cómo correr (Windows, PowerShell)

```powershell
cd "C:\Users\corte\Desktop\media_monks\Image Resize"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

Abrí: http://127.0.0.1:8000/docs

En **POST /image/jobs/upload_zip**:
- `presets`: `1080x1920,1080x1080`
- `files`: subí 1 ZIP con imágenes o varias sueltas
La respuesta incluye `download_zip` para bajar el ZIP de outputs.
"# Image-Resize-Minimal" 
"# Image-Resize-Minimal-2.1" 
"# Image-Resize" 
