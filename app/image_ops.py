# app/image_ops.py — utilidades de imagen + expansión (gravity / focal simple / dual focal)
from __future__ import annotations
from typing import Literal, Tuple, Optional
import io
import numpy as np
from PIL import Image, ImageChops, ImageOps

# evitar DecompressionBomb con imágenes grandes
Image.MAX_IMAGE_PIXELS = None

# OpenCV (usaremos contrib -> saliency)
import cv2

Gravity = Literal["center", "top", "bottom", "left", "right"]

# ===================== Conversión / I/O =====================
def pil_to_bytes(img: Image.Image, fmt: str = "PNG") -> bytes:
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()

def pil_to_base64(img: Image.Image, fmt: str = "PNG") -> str:
    import base64
    return base64.b64encode(pil_to_bytes(img, fmt)).decode("utf-8")

# ===================== Helpers internos =====================
def _resolve_target_size(w: int, h: int, target_w: int, target_h: int) -> Tuple[int, int]:
    if target_w <= 0 and target_h <= 0:
        return w, h
    if target_w <= 0:
        scale = target_h / float(h)
        return int(round(w * scale)), target_h
    if target_h <= 0:
        scale = target_w / float(w)
        return target_w, int(round(h * scale))
    return target_w, target_h

def _place_offsets_with_gravity(src_w: int, src_h: int, dst_w: int, dst_h: int, gravity: Gravity) -> Tuple[int, int]:
    if gravity == "top":
        x = (dst_w - src_w) // 2; y = 0
    elif gravity == "bottom":
        x = (dst_w - src_w) // 2; y = dst_h - src_h
    elif gravity == "left":
        x = 0; y = (dst_h - src_h) // 2
    elif gravity == "right":
        x = dst_w - src_w; y = (dst_h - src_h) // 2
    else:
        x = (dst_w - src_w) // 2; y = (dst_h - src_h) // 2
    return x, y

def _place_offsets_with_focal(src_w: int, src_h: int, dst_w: int, dst_h: int, focal_xy: Tuple[int, int]) -> Tuple[int, int]:
    fx, fy = focal_xy
    cx, cy = dst_w // 2, dst_h // 2
    x = cx - fx; y = cy - fy
    x = max(min(x, dst_w - src_w), 0)
    y = max(min(y, dst_h - src_h), 0)
    return x, y

def _place_offsets_with_dual_focal(
    src_w: int, src_h: int, dst_w: int, dst_h: int,
    focal1_xy: Tuple[int,int], focal2_xy: Tuple[int,int]
) -> Tuple[int,int]:
    """
    Centra el punto medio de los dos focos (cara + objeto/saliencia).
    """
    fx = int((focal1_xy[0] + focal2_xy[0]) / 2)
    fy = int((focal1_xy[1] + focal2_xy[1]) / 2)
    return _place_offsets_with_focal(src_w, src_h, dst_w, dst_h, (fx, fy))

def _compose_on_canvas(img: Image.Image, dst_w: int, dst_h: int, offset_xy: Tuple[int, int], background=(255, 255, 255, 255)) -> Image.Image:
    canvas = Image.new("RGBA", (dst_w, dst_h), color=background)
    canvas.alpha_composite(img.convert("RGBA"), dest=offset_xy)
    return canvas

def _new_pixels_mask(src_w: int, src_h: int, dst_w: int, dst_h: int, offset_xy: Tuple[int, int]) -> Image.Image:
    mask = Image.new("L", (dst_w, dst_h), color=255)
    x, y = offset_xy
    rect = Image.new("L", (src_w, src_h), color=0)
    mask.paste(rect, box=(x, y))
    return mask

# ===================== Detección de FOCAL POINTS =====================
def detect_face_center(rgb: np.ndarray) -> Optional[Tuple[int,int]]:
    try:
        face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(48, 48))
        if len(faces) > 0:
            x,y,w,h = max(faces, key=lambda r: r[2]*r[3])
            return int(x + w/2), int(y + h/2)
    except Exception:
        pass
    return None

def detect_saliency_center(rgb: np.ndarray) -> Tuple[int,int]:
    # Requiere opencv-contrib; si no está, caemos a gradiente
    try:
        sal = cv2.saliency.StaticSaliencyFineGrained_create()
        success, salmap = sal.computeSaliency(rgb)
        if success:
            sal_u8 = (salmap * 255).astype(np.uint8)
            m = cv2.moments(sal_u8)
            if m["m00"] > 1e-3:
                cx = int(m["m10"] / m["m00"]); cy = int(m["m01"] / m["m00"])
                return cx, cy
    except Exception:
        pass
    # Fallback: centro de masa del gradiente
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gradx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    grady = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gradx, grady)
    mag = cv2.GaussianBlur(mag, (0, 0), 3)
    m = cv2.moments(mag)
    h, w = gray.shape[:2]
    if m["m00"] > 1e-3:
        cx = int(m["m10"] / m["m00"]); cy = int(m["m01"] / m["m00"])
    else:
        cx, cy = w // 2, h // 2
    return cx, cy

def detect_focal_point(img: Image.Image) -> Tuple[int, int]:
    rgb = np.array(img.convert("RGB"))
    face = detect_face_center(rgb)
    if face is not None:
        return face
    return detect_saliency_center(rgb)

def detect_dual_focal_points(img: Image.Image) -> Tuple[Tuple[int,int], Tuple[int,int]]:
    """
    Devuelve (foco1, foco2). Si hay cara: (cara, saliencia).
    Si no hay cara: (centro, saliencia).
    """
    rgb = np.array(img.convert("RGB"))
    h, w = rgb.shape[:2]
    p_face = detect_face_center(rgb)
    p_sal  = detect_saliency_center(rgb)
    if p_face is None:
        p_center = (w//2, h//2)
        return p_center, p_sal
    return p_face, p_sal

# ===================== Expansión de canvas =====================
def expand_canvas_with_mask(img: Image.Image, target_w: int, target_h: int, gravity: Gravity = "center", background=(255, 255, 255, 255)) -> tuple[Image.Image, Image.Image]:
    src_w, src_h = img.size
    dst_w, dst_h = _resolve_target_size(src_w, src_h, target_w, target_h)
    if dst_w < src_w or dst_h < src_h:
        dst_w = max(dst_w, src_w); dst_h = max(dst_h, src_h)
    offset = _place_offsets_with_gravity(src_w, src_h, dst_w, dst_h, gravity)
    expanded = _compose_on_canvas(img, dst_w, dst_h, offset, background)
    mask = _new_pixels_mask(src_w, src_h, dst_w, dst_h, offset)
    return expanded, mask

def expand_canvas_with_focal_point(img: Image.Image, target_w: int, target_h: int, focal_xy: Tuple[int, int], background=(255, 255, 255, 255)) -> tuple[Image.Image, Image.Image]:
    src_w, src_h = img.size
    dst_w, dst_h = _resolve_target_size(src_w, src_h, target_w, target_h)
    if dst_w < src_w or dst_h < src_h:
        dst_w = max(dst_w, src_w); dst_h = max(dst_h, src_h)
    offset = _place_offsets_with_focal(src_w, src_h, dst_w, dst_h, focal_xy)
    expanded = _compose_on_canvas(img, dst_w, dst_h, offset, background)
    mask = _new_pixels_mask(src_w, src_h, dst_w, dst_h, offset)
    return expanded, mask

def expand_canvas_with_dual_focal(
    img: Image.Image, target_w: int, target_h: int,
    focal1_xy: Tuple[int,int], focal2_xy: Tuple[int,int],
    background=(255,255,255,255)
) -> tuple[Image.Image, Image.Image]:
    src_w, src_h = img.size
    dst_w, dst_h = _resolve_target_size(src_w, src_h, target_w, target_h)
    if dst_w < src_w or dst_h < src_h:
        dst_w = max(dst_w, src_w); dst_h = max(dst_h, src_h)
    offset = _place_offsets_with_dual_focal(src_w, src_h, dst_w, dst_h, focal1_xy, focal2_xy)
    expanded = _compose_on_canvas(img, dst_w, dst_h, offset, background)
    mask = _new_pixels_mask(src_w, src_h, dst_w, dst_h, offset)
    return expanded, mask
