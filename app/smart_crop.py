# app/smart_crop.py
import io
import math
import zipfile
from dataclasses import dataclass
from typing import List, Tuple, Dict, Optional

import cv2
import numpy as np

# --------- Config ---------
HAAR_FACE = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
_face = cv2.CascadeClassifier(HAAR_FACE)
_hog = cv2.HOGDescriptor()
_hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

# Zonas de texto por preset (x,y,w,h) en normalizado [0..1]
TEXT_SAFE_PRESETS: Dict[str, Tuple[float, float, float, float]] = {
    # "arriba UI" típico de 9:16, deja aire arriba
    "9x16_top_ui": (0.08, 0.06, 0.84, 0.22),
    # 4:5 copy arriba (más conservador)
    "4x5_top": (0.08, 0.06, 0.84, 0.20),
    # 16:9 copy derecha
    "16x9_right": (0.68, 0.12, 0.24, 0.76),
    # 1:1 sin preferencia (no usar si no se necesita)
    "1x1_none": (0.0, 0.0, 0.0, 0.0),
}

@dataclass
class Target:
    ratio: str           # "9:16", "4:5", etc.
    keep_text_zone: bool # si True, evitamos meter sujetos en la zona de texto
    text_zone_key: Optional[str] = None  # clave en TEXT_SAFE_PRESETS

@dataclass
class Detection:
    bbox: Tuple[int, int, int, int]  # x, y, w, h
    score: float
    kind: str  # "face" | "person" | "salient"

# --------- Utils ---------
def parse_ratio(r: str) -> Tuple[int, int]:
    a, b = r.split(":")
    return int(a), int(b)

def clamp(v, lo, hi):
    return max(lo, min(hi, v))

def iou(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x1, y1 = max(ax, bx), max(ay, by)
    x2, y2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    union = aw * ah + bw * bh - inter + 1e-6
    return inter / union

def saliency_boxes(img: np.ndarray, k: int = 3) -> List[Detection]:
    # OpenCV Spectral Residual saliency (rápido). Devuelve una bbox grande sobre lo más "distinto"
    try:
        sal = cv2.saliency.StaticSaliencySpectralResidual_create()
        ok, m = sal.computeSaliency(img)
        if not ok:
            return []
        m = (m * 255).astype("uint8")
        m = cv2.GaussianBlur(m, (9, 9), 0)
        thr = cv2.threshold(m, 0, 255, cv2.THRESH_OTSU)[1]
        contours, _ = cv2.findContours(thr, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        dets = []
        H, W = img.shape[:2]
        for c in contours:
            x, y, w, h = cv2.boundingRect(c)
            # descarta ruido muy chico
            if w * h < 0.005 * W * H:
                continue
            score = float(np.mean(m[y:y+h, x:x+w])) / 255.0
            dets.append(Detection((x, y, w, h), score, "salient"))
        dets.sort(key=lambda d: d.score, reverse=True)
        return dets[:k]
    except Exception:
        # Fallback if saliency module not available
        return []

def detect_faces(img_gray: np.ndarray) -> List[Detection]:
    faces = _face.detectMultiScale(img_gray, scaleFactor=1.1, minNeighbors=5, minSize=(32, 32))
    dets = [Detection((int(x), int(y), int(w), int(h)), 1.0, "face") for (x, y, w, h) in faces]
    return dets

def detect_people(img: np.ndarray) -> List[Detection]:
    rects, weights = _hog.detectMultiScale(img, winStride=(8, 8), padding=(8, 8), scale=1.05)
    dets = []
    for (x, y, w, h), s in zip(rects, weights):
        dets.append(Detection((int(x), int(y), int(w), int(h)), float(s), "person"))
    return dets

def merge_detections(dets: List[Detection]) -> List[Detection]:
    # NMS simple por IoU para quitar solapados
    dets = sorted(dets, key=lambda d: d.score, reverse=True)
    out: List[Detection] = []
    for d in dets:
        if all(iou(d.bbox, o.bbox) < 0.45 for o in out):
            out.append(d)
    return out

def choose_subject_box(dets: List[Detection], W: int, H: int) -> Tuple[int, int, int, int]:
    # prioridad: face > person > salient
    faces = [d for d in dets if d.kind == "face"]
    if faces:
        # si hay varias, tomar la más grande (área)
        faces.sort(key=lambda d: d.bbox[2]*d.bbox[3], reverse=True)
        return faces[0].bbox
    persons = [d for d in dets if d.kind == "person"]
    if persons:
        persons.sort(key=lambda d: d.bbox[2]*d.bbox[3], reverse=True)
        return persons[0].bbox
    sal = [d for d in dets if d.kind == "salient"]
    if sal:
        sal.sort(key=lambda d: d.score, reverse=True)
        return sal[0].bbox
    # fallback: centro
    w, h = int(0.3 * W), int(0.3 * H)
    return (W//2 - w//2, H//2 - h//2, w, h)

def respects_text_zone(b: Tuple[int, int, int, int], zone: Tuple[float, float, float, float], W: int, H: int) -> bool:
    zx, zy, zw, zh = zone
    Z = (int(zx * W), int(zy * H), int(zw * W), int(zh * H))
    return iou(b, Z) < 0.05  # básicamente, que no caiga dentro

def best_crop_for_ratio(
    img: np.ndarray,
    ratio: str,
    subj_box: Tuple[int, int, int, int],
    text_zone_key: Optional[str],
    keep_text_zone: bool
) -> Tuple[np.ndarray, Dict]:
    H, W = img.shape[:2]
    rw, rh = parse_ratio(ratio)
    target_ar = rw / rh
    # ventana inicial: ajusta a AR manteniendo sujeto visible
    sx, sy, sw, sh = subj_box
    # centramos alrededor del sujeto, con margen
    pad = 0.15
    cx = sx + sw / 2
    cy = sy + sh / 2
    win_w = min(W, max(sw * (1 + 2 * pad), H * target_ar))
    win_h = win_w / target_ar
    if win_h > H:
        win_h = H
        win_w = win_h * target_ar
    x1 = clamp(int(cx - win_w / 2), 0, W - int(win_w))
    y1 = clamp(int(cy - win_h / 2), 0, H - int(win_h))
    win = (x1, y1, int(win_w), int(win_h))

    # si hay zona de texto a respetar, deslizamos la ventana lo mínimo para no pisarla
    if keep_text_zone and text_zone_key and text_zone_key in TEXT_SAFE_PRESETS:
        zx, zy, zw, zh = TEXT_SAFE_PRESETS[text_zone_key]
        Z = (int(zx * W), int(zy * H), int(zw * W), int(zh * H))
        bx, by, bw, bh = subj_box
        # Asegurarnos: sujeto fuera de Z
        if iou(subj_box, Z) > 0.05:
            # mover ventana alejándola de Z manteniendo sujeto dentro
            # estrategia simple: desplazar horizontal/vertical según el mayor solape
            shift_x = 0
            shift_y = 0
            Zx2 = Z[0] + Z[2]
            Zy2 = Z[1] + Z[3]
            Wx2 = x1 + win[2]
            Wy2 = y1 + win[3]
            # si Z está arriba, empujamos ventana hacia abajo
            if Z[1] < y1 + win[3] * 0.5:
                shift_y = int(+0.12 * H)
            else:
                shift_y = int(-0.12 * H)
            # si Z a la derecha, empujamos a la izquierda (y viceversa)
            if Z[0] > x1 + win[2] * 0.5:
                shift_x = int(-0.12 * W)
            else:
                shift_x = int(+0.12 * W)
            x1 = clamp(x1 + shift_x, 0, W - win[2])
            y1 = clamp(y1 + shift_y, 0, H - win[3])
            win = (x1, y1, win[2], win[3])

    crop = img[win[1]:win[1]+win[3], win[0]:win[0]+win[2]].copy()
    meta = {
        "ratio": ratio,
        "window": {"x": int(win[0]), "y": int(win[1]), "w": int(win[2]), "h": int(win[3])},
        "subject_box": {"x": int(sx), "y": int(sy), "w": int(sw), "h": int(sh)},
        "text_zone_key": text_zone_key,
    }
    return crop, meta

def smart_crops_for_image(
    image_bgr: np.ndarray,
    targets: List[Target],
) -> List[Tuple[str, np.ndarray, Dict]]:
    H, W = image_bgr.shape[:2]
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

    dets: List[Detection] = []
    dets += detect_faces(gray)
    dets += detect_people(image_bgr)
    dets += saliency_boxes(image_bgr, k=3)
    dets = merge_detections(dets)

    subj = choose_subject_box(dets, W, H)

    results = []
    for t in targets:
        crop, meta = best_crop_for_ratio(
            image_bgr, t.ratio, subj,
            t.text_zone_key,
            t.keep_text_zone
        )
        results.append((t.ratio, crop, meta))
    return results

def build_zip(files: List[Tuple[str, bytes]]) -> bytes:
    mem = io.BytesIO()
    with zipfile.ZipFile(mem, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, data in files:
            zf.writestr(name, data)
    mem.seek(0)
    return mem.read()