import os, io, csv, time, math, requests
from pathlib import Path
from typing import List, Tuple
from PIL import Image
import numpy as np
import cv2  # pip install opencv-python pillow requests

API_BASE = "http://127.0.0.1:8000"  # ⇦ ajusta si es 8000
OUT_DIR = Path("batch_results")
DATASETS = {
    "portrait": "data/portrait",
    "product": "data/product",
    "automotive": "data/automotive",
    "landscape": "data/landscape",
}

RATIOS = [(4,5), (9,16), (1,1)]
GRAVITIES = ["left", "right"]  # puedes añadir "top", "bottom"

PROMPT = "extend background only; same lighting & perspective; preserve main subjects; no new objects"
COLOR_MATCH = True
USE_FOCAL = False
AUTO_PROMPT = False
OPENAI = False
GEMINI = False

BAND = 30  # px para medir continuidad en la unión

def target_size_for_ratio(w:int, h:int, num:int, den:int) -> Tuple[int,int]:
    """Mantiene altura si expandimos lateral (landscape), o mantiene ancho si vertical.
       Heurística simple: si (w/h) >= (num/den) expandimos ancho; sino expandimos alto."""
    ar_src = w / h
    ar_tgt = num / den
    if ar_src >= ar_tgt:
        # expandimos ancho
        tgt_h = h
        tgt_w = int(round(h * ar_tgt))
    else:
        # expandimos alto
        tgt_w = w
        tgt_h = int(round(w / ar_tgt))
    return tgt_w, tgt_h

def post_outpaint(img_path: Path, tgt_w:int, tgt_h:int, gravity:str) -> Tuple[bytes, str]:
    with open(img_path, "rb") as f:
        files = {"image": (img_path.name, f, "image/jpeg")}
        data = {
            "target_width": str(tgt_w),
            "target_height": str(tgt_h),
            "gravity": gravity,
            "prompt": PROMPT,
            "focal": "true" if USE_FOCAL else "false",
            "dual_focal": "false",
            "color_fix": "true" if COLOR_MATCH else "false",
            "auto_prompt": "true" if AUTO_PROMPT else "false",
            "use_llm": "true" if OPENAI else "false",
            "use_gemini": "true" if GEMINI else "false",
        }
        r = requests.post(f"{API_BASE}/outpaint/image", files=files, data=data, timeout=300)
        r.raise_for_status()
        used_prompt = r.headers.get("X-Used-Prompt", "")
        return r.content, used_prompt

def lab_delta(a: np.ndarray, b: np.ndarray) -> float:
    """Promedio de distancia DeltaE CIE76 entre dos bandas (HxWx3, BGR)."""
    a_lab = cv2.cvtColor(a, cv2.COLOR_BGR2LAB).astype(np.float32)
    b_lab = cv2.cvtColor(b, cv2.COLOR_BGR2LAB).astype(np.float32)
    diff = a_lab - b_lab
    d = np.sqrt((diff[...,0]**2) + (diff[...,1]**2) + (diff[...,2]**2))
    return float(np.mean(d))

def seam_metrics(src: Image.Image, outp: Image.Image, gravity:str) -> Tuple[float,float]:
    """Calcula DeltaColor y continuidad de bordes en la union. Supone que expandimos
       hacia gravity; seam se coloca en borde correspondiente."""
    src_bgr = cv2.cvtColor(np.array(src), cv2.COLOR_RGB2BGR)
    out_bgr = cv2.cvtColor(np.array(outp), cv2.COLOR_RGB2BGR)
    sh, sw = src_bgr.shape[:2]
    oh, ow = out_bgr.shape[:2]

    # Determinar posición del seam (columna o fila)
    if gravity in ("left", "right"):
        # Se conserva altura, expandimos ancho
        if abs(oh - sh) > 2:
            # alturas distintas: reescalamos src a la altura de out para medir banda
            scale = oh / sh
            src_bgr = cv2.resize(src_bgr, (int(sw*scale), oh), interpolation=cv2.INTER_AREA)
            sh, sw = src_bgr.shape[:2]
        if gravity == "right":
            x_seam = sw - 1
            band_src = src_bgr[:, max(0, x_seam-BAND):x_seam, :]
            band_out = out_bgr[:, x_seam:min(ow, x_seam+BAND), :]
        else:  # left
            x_seam = 0
            band_src = src_bgr[:, 0:min(BAND, sw), :]
            band_out = out_bgr[:, 0:min(BAND, ow), :]
    else:
        # expandimos alto
        if abs(ow - sw) > 2:
            scale = ow / sw
            src_bgr = cv2.resize(src_bgr, (ow, int(sh*scale)), interpolation=cv2.INTER_AREA)
            sh, sw = src_bgr.shape[:2]
        if gravity == "bottom":
            y_seam = sh - 1
            band_src = src_bgr[max(0, y_seam-BAND):y_seam, :, :]
            band_out = out_bgr[y_seam:min(oh, y_seam+BAND), :, :]
        else:  # top
            y_seam = 0
            band_src = src_bgr[0:min(BAND, sh), :, :]
            band_out = out_bgr[0:min(BAND, oh), :, :]

    # DeltaColor
    dcolor = lab_delta(band_src, band_out)

    # Continuidad de bordes: promedio de magnitudes Sobel
    sobel_src = cv2.Sobel(cv2.cvtColor(band_src, cv2.COLOR_BGR2GRAY), cv2.CV_32F, 1, 1, ksize=3)
    sobel_out = cv2.Sobel(cv2.cvtColor(band_out, cv2.COLOR_BGR2GRAY), cv2.CV_32F, 1, 1, ksize=3)
    mag_src = float(np.mean(np.abs(sobel_src)))
    mag_out = float(np.mean(np.abs(sobel_out)))
    edge_continuity = (min(mag_src, mag_out) + 1e-6) / (max(mag_src, mag_out) + 1e-6)

    return dcolor, edge_continuity

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    report_csv = OUT_DIR / f"report_{int(time.time())}.csv"
    print(f"Starting batch outpaint test...")
    print(f"Results will be saved in: {OUT_DIR}")
    print(f"Report: {report_csv}")
    print()

    with open(report_csv, "w", newline="", encoding="utf-8") as fcsv:
        w = csv.writer(fcsv)
        w.writerow([
            "dataset","image","ratio","gravity","src_w","src_h","out_w","out_h",
            "delta_color_lab","edge_continuity","used_prompt","hallucination_flag"
        ])

        total_processed = 0
        total_errors = 0

        for ds, folder in DATASETS.items():
            print(f"Processing {ds} dataset...")
            dataset_count = 0

            for img_path in sorted(Path(folder).glob("*.*")):
                if img_path.suffix.lower() not in (".jpg",".jpeg",".png",".webp"):
                    continue

                try:
                    src = Image.open(img_path).convert("RGB")
                    sw, sh = src.size
                    print(f"  {img_path.name} ({sw}x{sh})")

                    for (num,den) in RATIOS:
                        tgt_w, tgt_h = target_size_for_ratio(sw, sh, num, den)
                        for g in GRAVITIES:
                            try:
                                content, used_prompt = post_outpaint(img_path, tgt_w, tgt_h, g)
                                out_img = Image.open(io.BytesIO(content)).convert("RGB")
                                ow, oh = out_img.size

                                dcolor, econt = seam_metrics(src, out_img, g)

                                # Guardar imagen
                                out_name = f"{img_path.stem}_{num}x{den}_{g}_{ow}x{oh}.jpg"
                                out_path = OUT_DIR / ds / out_name
                                out_path.parent.mkdir(parents=True, exist_ok=True)
                                out_img.save(out_path, quality=92)

                                w.writerow([ds, str(img_path), f"{num}:{den}", g, sw, sh, ow, oh,
                                            f"{dcolor:.2f}", f"{econt:.3f}", used_prompt, ""])

                                # Color-coded output based on quality
                                if dcolor <= 8 and econt >= 0.85:
                                    status = "EXCELLENT"
                                elif dcolor <= 12 and econt >= 0.75:
                                    status = "GOOD"
                                else:
                                    status = "NEEDS_REVIEW"

                                print(f"    {status} {num}:{den} {g} | DeltaColor={dcolor:.1f} EdgeCont={econt:.3f}")
                                total_processed += 1
                                dataset_count += 1

                            except Exception as e:
                                print(f"    ERROR {num}:{den} {g} -> {e}")
                                total_errors += 1

                except Exception as e:
                    print(f"  Failed to load {img_path.name}: {e}")
                    total_errors += 1

            print(f"  {ds} complete: {dataset_count} outputs generated")
            print()

        print(f"Batch test completed!")
        print(f"Total processed: {total_processed}")
        print(f"Total errors: {total_errors}")
        print(f"Report saved: {report_csv}")
        print(f"Results in: {OUT_DIR}")
        print()
        print("Next steps:")
        print("1. Review the CSV report")
        print("2. Check images marked as NEEDS_REVIEW")
        print("3. Manually mark hallucination_flag column for any invented objects")
        print("4. Success criteria: 80% with DeltaColor <= 10 and Edge >= 0.85, <5% hallucinations")

if __name__ == "__main__":
    main()