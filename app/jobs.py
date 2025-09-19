# app/jobs.py — Outpaint + SeamFix PRO + LLM prompts (OpenAI/Gemini) + batch helpers
import io
import os
import time
import base64
from typing import Literal, Tuple, Optional, List

import requests
import urllib3
import numpy as np
from PIL import Image, ImageOps

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

from .settings import settings
from .image_ops import (
    expand_canvas_with_mask,
    expand_canvas_with_focal_point,
    expand_canvas_with_dual_focal,
    detect_focal_point,
    detect_dual_focal_points,
    pil_to_bytes,
)

Gravity = Literal["center", "top", "bottom", "left", "right"]

def _log(*a): print("[outpaint]", *a, flush=True)

# ----------------------- download (URL o data:) -----------------------
def _download(url: str) -> bytes:
    """
    Download image from URL or decode from data URL.
    """
    _log(f"[download] {url[:80]}...")

    if url.startswith("data:"):
        # Handle data URLs (base64 encoded images)
        _log("[download] Processing data URL...")
        try:
            header, data = url.split(',', 1)
            decoded_bytes = base64.b64decode(data)
            _log(f"[download] Successfully decoded {len(decoded_bytes)} bytes from data URL")
            return decoded_bytes
        except (ValueError, base64.binascii.Error) as e:
            raise RuntimeError(f"Failed to decode data URL: {e}")
    else:
        # Handle regular HTTP URLs
        _log("[download] Processing HTTP URL...")
        r = requests.get(url, timeout=settings.HTTP_TIMEOUT, verify=False)
        r.raise_for_status()
        _log(f"[download] Successfully downloaded {len(r.content)} bytes from HTTP URL")
        return r.content

# ----------------------- máscara robusta -----------------------
def _prepare_mask_for_blend(mask_png: bytes, dilate_px: int = 28, feather_px: int = 16) -> bytes:
    import cv2
    m = Image.open(io.BytesIO(mask_png)).convert("L")
    m_np = np.array(m)
    _, bin_np = cv2.threshold(m_np, 127, 255, cv2.THRESH_BINARY)
    if dilate_px > 0:
        k = np.ones((dilate_px, dilate_px), np.uint8)
        bin_np = cv2.dilate(bin_np, k, iterations=1)
    if feather_px > 0:
        blur = cv2.GaussianBlur(bin_np, (0, 0), feather_px)
        mask_final = np.clip(blur, 0, 255).astype(np.uint8)
    else:
        mask_final = bin_np
    out = Image.fromarray(mask_final, mode="L")
    return pil_to_bytes(out, "PNG")

# ----------------------- Color Match PRO -----------------------
def _lab_stats(img_bgr: np.ndarray, mask: Optional[np.ndarray]):
    import cv2
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    roi = lab[mask > 0] if mask is not None else lab.reshape(-1, 3)
    mean = roi.mean(axis=0); std = roi.std(axis=0) + 1e-6
    return mean, std

def _reinhard_match(src_bgr: np.ndarray, ref_bgr: np.ndarray, src_mask: Optional[np.ndarray], ref_mask: Optional[np.ndarray]) -> np.ndarray:
    import cv2
    src_lab = cv2.cvtColor(src_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    mean_s, std_s = _lab_stats(src_bgr, src_mask)
    mean_r, std_r = _lab_stats(ref_bgr, ref_mask)
    out = src_lab.copy()
    for c in range(3):
        out[..., c] = (out[..., c] - mean_s[c]) * (std_r[c] / std_s[c]) + mean_r[c]
    out = np.clip(out, 0, 255).astype(np.uint8)
    return cv2.cvtColor(out, cv2.COLOR_LAB2BGR)

def _gaussian_pyramid(img: np.ndarray, levels: int):
    import cv2
    gp = [img.astype(np.float32)]
    for _ in range(levels-1):
        img = cv2.pyrDown(img); gp.append(img.astype(np.float32))
    return gp

def _laplacian_pyramid(img: np.ndarray, levels: int):
    import cv2
    gp = _gaussian_pyramid(img, levels)
    lp = []
    for i in range(levels-1, 0, -1):
        up = cv2.pyrUp(gp[i], dstsize=(gp[i-1].shape[1], gp[i-1].shape[0]))
        lp.append(gp[i-1] - up)
    lp.append(gp[-1]); lp.reverse()
    return lp

def _reconstruct_from_laplacian(lp):
    import cv2
    img = lp[-1]
    for i in range(len(lp)-2, -1, -1):
        up = cv2.pyrUp(img, dstsize=(lp[i].shape[1], lp[i].shape[0]))
        img = up + lp[i]
    return np.clip(img, 0, 255).astype(np.uint8)

def _multiband_blend(base_bgr: np.ndarray, gen_bgr: np.ndarray, mask_u8: np.ndarray, levels: int = 7) -> np.ndarray:
    import cv2
    mask_f = (mask_u8.astype(np.float32) / 255.0)
    mask_f = cv2.GaussianBlur(mask_f, (0, 0), 7)
    mask_gp = _gaussian_pyramid(mask_f, levels)
    L1 = _laplacian_pyramid(base_bgr, levels)
    L2 = _laplacian_pyramid(gen_bgr, levels)
    LS = []
    for l in range(levels):
        a = L1[l] * (1.0 - mask_gp[l][..., None])
        b = L2[l] * (mask_gp[l][..., None])
        LS.append(a + b)
    return _reconstruct_from_laplacian(LS)

def _color_match_pro(expanded_png: bytes, outpaint_png: bytes, mask_png: bytes) -> bytes:
    import cv2
    exp = Image.open(io.BytesIO(expanded_png)).convert("RGB")
    gen = Image.open(io.BytesIO(outpaint_png)).convert("RGB")
    m   = Image.open(io.BytesIO(mask_png)).convert("L")

    exp_bgr = cv2.cvtColor(np.array(exp), cv2.COLOR_RGB2BGR)
    gen_bgr = cv2.cvtColor(np.array(gen), cv2.COLOR_RGB2BGR)
    mask    = np.array(m)

    k = np.ones((36, 36), np.uint8)
    new = mask
    orig = 255 - mask
    orig_dil = cv2.dilate(orig, k, iterations=1)
    ring = cv2.subtract(orig_dil, orig)
    ring = cv2.GaussianBlur(ring, (0, 0), 6)

    gen_adj = _reinhard_match(gen_bgr, exp_bgr, new, ring)
    blended = _multiband_blend(exp_bgr, gen_adj, new, levels=7)
    out_rgb = cv2.cvtColor(blended.astype(np.uint8), cv2.COLOR_BGR2RGB)
    return pil_to_bytes(Image.fromarray(out_rgb), "PNG")

# ----------------------- Providers -----------------------
def _resolve_output_url(pred: dict) -> str:
    out = pred.get("output")
    if isinstance(out, list) and out: return out[0]
    if isinstance(out, str) and out:  return out
    get_url = (pred.get("urls") or {}).get("get")
    if get_url:
        r = requests.get(get_url, headers={"Authorization": f"Bearer {settings.REPLICATE_API_TOKEN}"},
                         timeout=settings.HTTP_TIMEOUT, verify=False)
        r.raise_for_status()
        j = r.json()
        out2 = j.get("output")
        if isinstance(out2, list) and out2: return out2[0]
        if isinstance(out2, str) and out2:  return out2
    raise RuntimeError("No se pudo resolver la URL de salida de Replicate.")

def _replicate_predict(image_data_url: str, mask_data_url: str, prompt: str) -> dict:
    headers = {
        "Authorization": f"Bearer {settings.REPLICATE_API_TOKEN}",
        "Content-Type": "application/json",
        "Prefer": "wait",
    }
    if settings.REPLICATE_MODEL:
        url = f"https://api.replicate.com/v1/models/{settings.REPLICATE_MODEL}/predictions"
        payload = {"input": {"image": image_data_url, "mask": mask_data_url, "prompt": prompt or ""}}
    else:
        url = "https://api.replicate.com/v1/predictions"
        payload = {"version": settings.REPLICATE_MODEL_VERSION,
                   "input": {"image": image_data_url, "mask": mask_data_url, "prompt": prompt or ""}}

    r = requests.post(url, headers=headers, json=payload, timeout=settings.HTTP_TIMEOUT, verify=False)
    if r.status_code >= 400:
        _log("replicate error", r.status_code, r.text[:400]); r.raise_for_status()
    return r.json()

def _fal_predict(image_data_url: str, mask_data_url: str, prompt: str) -> str:
    headers = {"Authorization": f"Key {settings.FAL_API_KEY}", "Content-Type": "application/json"}
    url = f"https://fal.run/{settings.FAL_MODEL}".rstrip("/")
    payload = {
        "image_url": image_data_url,
        "mask_url": mask_data_url,
        "prompt": (prompt or "extend the background seamlessly"),
        "sync_mode": True
    }
    _log(f"[FAL] POST {url}")
    r = requests.post(url, headers=headers, json=payload, timeout=settings.HTTP_TIMEOUT, verify=False)
    if r.status_code >= 400:
        _log("[FAL] error", r.status_code, r.text[:400]); r.raise_for_status()
    try:
        result = r.json()
    except Exception as e:
        raise RuntimeError(f"[FAL] Respuesta no-JSON: {e}")

    _log("[FAL] response keys:", list(result.keys()))
    candidates = []
    if isinstance(result.get("images"), list) and result["images"]:
        u = result["images"][0].get("url");  candidates.append(u)
    if isinstance(result.get("image"), dict):
        u = result["image"].get("url");      candidates.append(u)
    out = result.get("output")
    if isinstance(out, list) and out: candidates.append(out[0])
    elif isinstance(out, str) and out: candidates.append(out)
    res = result.get("result") or {}
    if isinstance(res, dict):
        u = res.get("image_url") or res.get("url"); candidates.append(u)

    for u in candidates:
        if isinstance(u, str) and u.startswith(("http://", "https://", "data:")):
            return u
    raise RuntimeError(f"[FAL] No se pudo resolver URL de salida. Respuesta parcial: {str(result)[:500]}")

# ----------------------- Auto-prompt -----------------------
def _palette_brightness_prompt(img: Image.Image) -> str:
    import cv2
    arr = np.array(img.convert("RGB"))
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    bright = float(gray.mean())
    mood = "low-key, moody" if bright < 100 else ("balanced natural light" if bright < 160 else "bright, high-key")
    bgr = arr[:, :, ::-1].copy()
    Z = bgr.reshape(-1, 3).astype(np.float32)
    K = 4
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    _, labels, centers = cv2.kmeans(Z, K, None, criteria, 4, cv2.KMEANS_PP_CENTERS)
    centers = centers.astype(np.uint8)[:, ::-1]  # RGB
    hexes = [f"#{r:02x}{g:02x}{b:02x}" for r, g, b in centers]
    return (
        f"seamlessly extend the scene, preserve perspective and composition, "
        f"match lighting ({mood}) and color palette {', '.join(hexes)}, "
        f"keep materials and textures consistent, clean edges, no seams"
    )

def _llm_prompt_openai(img: Image.Image, base_hint: str) -> Optional[str]:
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key: return None
    try:
        url = "https://api.openai.com/v1/chat/completions"
        headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        data = {
            "model": "gpt-4o-mini",
            "messages": [
                {"role": "system", "content": "You are a creative director writing technical outpainting prompts."},
                {"role": "user", "content": f"Write one concise prompt (<=60 words) to outpaint this image. Focus on seamless continuation, perspective, palette and lighting. Base hints: {base_hint}"},
            ],
            "temperature": 0.4,
        }
        r = requests.post(url, headers=headers, json=data, timeout=45, verify=False)
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"].strip()
    except Exception as e:
        _log("LLM prompt (OpenAI) fallback:", e)
        return None

def _llm_prompt_gemini(img: Image.Image, base_hint: str) -> Optional[str]:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key: return None
    try:
        # Gemini 1.5 Flash (texto-only, usamos el hint)
        url = "https://generativelanguage.googleapis.com/v1/models/gemini-1.5-flash:generateContent"
        headers = {"Content-Type": "application/json"}
        data = {
            "contents": [{
                "parts": [{
                    "text": f"Write one concise prompt (<=60 words) to outpaint an image. Focus on seamless continuation, perspective, palette and lighting. Base hints: {base_hint}"
                }]
            }],
            "generationConfig": {"temperature": 0.4}
        }
        r = requests.post(f"{url}?key={api_key}", headers=headers, json=data, timeout=45, verify=False)
        r.raise_for_status()
        j = r.json()
        return j["candidates"][0]["content"]["parts"][0]["text"].strip()
    except Exception as e:
        _log("LLM prompt (Gemini) fallback:", e)
        return None

# ----------------------- Utils tamaño objetivo -----------------------
def _enforce_target_size(png_bytes: bytes, target_w: int, target_h: int) -> bytes:
    """
    Si el provider devuelve otro tamaño, normalizamos SIN distorsión con pad (edge-extend).
    """
    im = Image.open(io.BytesIO(png_bytes)).convert("RGB")
    if im.size == (target_w, target_h):
        return png_bytes
    # pad no-destructivo
    fitted = ImageOps.pad(im, (target_w, target_h), method=Image.BICUBIC, color=None, centering=(0.5, 0.5))
    return pil_to_bytes(fitted, "PNG")

# ----------------------- PÚBLICO -----------------------
def outpaint(
    file_bytes: bytes,
    prompt: str,
    target_w: int,
    target_h: int,
    gravity: Gravity = "center",
    focal: bool = False,
    dual_focal: bool = False,
    background=(255, 255, 255, 255),
    save_dir: str | None = None,
    color_fix: bool = True,
    auto_prompt: bool = False,
    use_llm_for_prompt: bool = False,
    use_gemini_for_prompt: bool = False,
) -> tuple[bytes, str]:
    """
    Devuelve (png_bytes, prompt_usado).
    """
    img = Image.open(io.BytesIO(file_bytes)).convert("RGB")

    # Auto-prompt
    if auto_prompt:
        base = _palette_brightness_prompt(img)
        llm = None
        if use_gemini_for_prompt:
            llm = _llm_prompt_gemini(img, base)
        elif use_llm_for_prompt:
            llm = _llm_prompt_openai(img, base)
        prompt = llm or base

    used_prompt = prompt or ""

    # 1) Expandir + máscara (single focal / dual focal / gravity)
    if dual_focal:
        (f1x, f1y), (f2x, f2y) = detect_dual_focal_points(img)
        _log(f"dual focal: ({f1x},{f1y}) & ({f2x},{f2y})")
        expanded, mask = expand_canvas_with_dual_focal(img, target_w, target_h, (f1x,f1y), (f2x,f2y), background)
    elif focal:
        cx, cy = detect_focal_point(img)
        _log(f"focal point: ({cx},{cy})")
        expanded, mask = expand_canvas_with_focal_point(img, target_w, target_h, (cx, cy), background)
    else:
        expanded, mask = expand_canvas_with_mask(img, target_w, target_h, gravity, background)

    expanded_png = pil_to_bytes(expanded, "PNG")
    mask_png = pil_to_bytes(mask.convert("L"), "PNG")
    mask_for_provider = _prepare_mask_for_blend(mask_png, dilate_px=28, feather_px=16)

    # 2) AI Provider (FAL o Replicate)
    img_data_url  = f"data:image/png;base64,{base64.b64encode(expanded_png).decode('utf-8')}"
    mask_data_url = f"data:image/png;base64,{base64.b64encode(mask_for_provider).decode('utf-8')}"

    out_bytes = None
    error_primary = None

    try:
        if settings.PROVIDER == "fal":
            if not settings.FAL_API_KEY:
                raise RuntimeError("Falta FAL_API_KEY en .env")
            _log("Using FAL API")
            url = _fal_predict(img_data_url, mask_data_url, used_prompt)
            out_bytes = _download(url)
        else:
            if not settings.REPLICATE_API_TOKEN:
                raise RuntimeError("Falta REPLICATE_API_TOKEN en .env")
            _log("Using Replicate API")
            pred = _replicate_predict(img_data_url, mask_data_url, used_prompt)
            url = _resolve_output_url(pred)
            out_bytes = _download(url)
    except Exception as e:
        error_primary = e
        _log("primary provider failed:", e)
        if settings.ALLOW_FALLBACK:
            try:
                if settings.PROVIDER == "fal":
                    # fallback -> replicate
                    if not settings.REPLICATE_API_TOKEN:
                        raise RuntimeError("Falta REPLICATE_API_TOKEN para fallback.")
                    _log("Fallback -> Replicate")
                    pred = _replicate_predict(img_data_url, mask_data_url, used_prompt)
                    url = _resolve_output_url(pred)
                    out_bytes = _download(url)
                else:
                    # fallback -> FAL
                    if not settings.FAL_API_KEY:
                        raise RuntimeError("Falta FAL_API_KEY para fallback.")
                    _log("Fallback -> FAL")
                    url = _fal_predict(img_data_url, mask_data_url, used_prompt)
                    out_bytes = _download(url)
            except Exception as e2:
                _log("fallback failed:", e2)
                raise error_primary
        else:
            raise error_primary

    # 3) Color Match + Multiband
    if color_fix and out_bytes is not None:
        try:
            out_bytes = _color_match_pro(expanded_png, out_bytes, mask_png)
        except Exception as e:
            _log("color-match failed:", e)

    # 3.5) Enforce tamaño objetivo
    out_bytes = _enforce_target_size(out_bytes, expanded.size[0], expanded.size[1])

    # 4) guardado
    if save_dir is None: save_dir = settings.RUNS_DIR
    os.makedirs(save_dir, exist_ok=True)
    ts = int(time.time())
    try:
        Image.open(io.BytesIO(expanded_png)).save(os.path.join(save_dir, f"in_{ts}.png"))
        Image.open(io.BytesIO(mask_png)).save(os.path.join(save_dir, f"mask_{ts}.png"))
        Image.open(io.BytesIO(out_bytes)).save(os.path.join(save_dir, f"out_{ts}.png"))
    except Exception:
        with open(os.path.join(save_dir, f"out_{ts}.bin"), "wb") as f: f.write(out_bytes)

    return out_bytes, used_prompt

# ----------------------- Batch helper (server-calcula target) -----------------------
def minimal_canvas_for_ratio(w: int, h: int, rw: float, rh: float) -> Tuple[int,int]:
    r = rw / rh
    W1 = max(w, int(np.ceil(h * r)))
    H1 = int(np.ceil(W1 / r))
    H2 = max(h, int(np.ceil(w / r)))
    W2 = int(np.ceil(H2 * r))
    if W1*H1 <= W2*H2: return W1, H1
    return W2, int(np.ceil(W2 / r))
