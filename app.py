"""
Wheel Visualizer
Upload a vehicle photo and replacement wheel photo. Replace wheels on vehicle photo with the wheels in the replacement wheel photo.

Uses local classical composite using OPENCV to run natively on Mac without using API tokens.

Run:
    export PYTORCH_ENABLE_MPS_FALLBACK=1
    uv run python app.py
    # then open the local URL Gradio prints (http://127.0.0.1:7860)

First launch downloads ~1GB of model weights (Grounding DINO + SAM), then caches them.
"""

import cv2
import gradio as gr
import numpy as np
from PIL import Image, ImageOps
from transformers import (
    AutoModelForZeroShotObjectDetection,
    AutoProcessor,
    SamModel,
    SamProcessor,
)

from wheel_segment import (
    DINO_ID,
    SAM_ID,
    detect_wheels,
    fit_ellipse,
    pick_device,
    segment_box,
)

DEVICE = pick_device()
print(f"[startup] device: {DEVICE} — loading models (first run downloads weights)...")
DINO_PROC = AutoProcessor.from_pretrained(DINO_ID)
DINO = AutoModelForZeroShotObjectDetection.from_pretrained(DINO_ID).to(DEVICE)
SAM_PROC = SamProcessor.from_pretrained(SAM_ID)
SAM = SamModel.from_pretrained(SAM_ID).to(DEVICE)
print("[startup] models ready.")


def _prep(img: Image.Image) -> Image.Image:
    """Normalize an uploaded photo: honor EXIF orientation (iPhone shots) and force RGB.
    HEIC decoding itself is enabled by register_heif_opener(), called on import of wheel_segment.
    Also used as the upload handler: returning a PIL image re-encodes it to PNG, which every
    browser can preview (browsers other than Safari can't render HEIC directly)."""
    if img is None:
        return None
    return ImageOps.exif_transpose(img).convert("RGB")


def _pil_to_bgr(img: Image.Image) -> np.ndarray:
    return cv2.cvtColor(np.array(img.convert("RGB")), cv2.COLOR_RGB2BGR)


def _bgr_to_rgb(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def _find_wheels(image: Image.Image):
    """Return a list of (mask, ellipse, score) for each detected wheel."""
    boxes, scores = detect_wheels(image, DINO, DINO_PROC, DEVICE)
    found = []
    for box, score in zip(boxes, scores):
        mask = segment_box(image, box, SAM, SAM_PROC, DEVICE)
        found.append((mask, fit_ellipse(mask), float(score)))
    return found


def composite_wheel(car_bgr: np.ndarray, wheel_bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """
    Paste the replacement wheel into the masked region.
    v1 approach: resize the reference wheel to the mask's bounding box, then
    alpha-blend it in using a feathered version of the SAM mask. The mask gives
    the exact wheel silhouette (including fender occlusion), so the result stays
    inside the real wheel shape even though this doesn't correct perspective.
    """
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return car_bgr
    x1, x2 = xs.min(), xs.max()
    y1, y2 = ys.min(), ys.max()
    bw, bh = x2 - x1 + 1, y2 - y1 + 1

    resized = cv2.resize(wheel_bgr, (bw, bh), interpolation=cv2.INTER_AREA)

    out = car_bgr.copy()
    region = out[y1 : y2 + 1, x1 : x2 + 1].astype(np.float32)
    local_mask = mask[y1 : y2 + 1, x1 : x2 + 1].astype(np.float32) * 255.0
    # Feather the mask edge a couple of pixels so the seam isn't hard.
    alpha = cv2.GaussianBlur(local_mask, (0, 0), sigmaX=2.0) / 255.0
    alpha = alpha[..., None]

    blended = resized.astype(np.float32) * alpha + region * (1.0 - alpha)
    out[y1 : y2 + 1, x1 : x2 + 1] = blended.astype(np.uint8)
    return out


def on_detect(car: Image.Image):
    if car is None:
        return None, "Upload a vehicle photo first."
    car = _prep(car)
    wheels = _find_wheels(car)
    if not wheels:
        return None, "No wheels detected. Try a photo of vehicle with better view of the wheels, or lower the thresholds in detect_wheels()."

    vis = _pil_to_bgr(car)
    overlay = vis.copy()
    for mask, ellipse, _ in wheels:
        overlay[mask] = (0, 180, 0)
        if ellipse is not None:
            cv2.ellipse(vis, ellipse, (0, 0, 255), 2)
    vis = cv2.addWeighted(overlay, 0.35, vis, 0.65, 0)
    return _bgr_to_rgb(vis), f"Detected {len(wheels)} wheel(s). Now upload a replacement wheel and hit Replace."


def on_replace(car: Image.Image, wheel: Image.Image):
    if car is None or wheel is None:
        return None, "You need both a vehicle photo and a replacement wheel photo."
    car = _prep(car)
    wheel = _prep(wheel)
    wheels = _find_wheels(car)
    if not wheels:
        return None, "No wheels detected to replace."

    car_bgr = _pil_to_bgr(car)
    wheel_bgr = _pil_to_bgr(wheel)
    for mask, _ellipse, _score in wheels:
        car_bgr = composite_wheel(car_bgr, wheel_bgr, mask)
    return _bgr_to_rgb(car_bgr), (
        f"Replaced {len(wheels)} wheel(s) with a local composite. "
        "Lighting/perspective aren't corrected yet that's the generative step."
    )


with gr.Blocks(title="Wheel Visualizer") as demo:
    gr.Markdown(
        "#Wheel Visualizer\n"
        "Upload a vehicle photo and a wheel photo, detect the wheels, then swap them in."
    )
    with gr.Row():
        car_in = gr.Image(type="pil", label="Vehicle photo")
        wheel_in = gr.Image(type="pil", label="Replacement wheel")
    with gr.Row():
        detect_btn = gr.Button("1 · Detect wheels")
        replace_btn = gr.Button("2 · Replace wheels", variant="primary")
    status = gr.Markdown()
    with gr.Row():
        detect_out = gr.Image(label="Detected wheels")
        result_out = gr.Image(label="Result")

    detect_btn.click(on_detect, inputs=car_in, outputs=[detect_out, status])
    replace_btn.click(on_replace, inputs=[car_in, wheel_in], outputs=[result_out, status])

    car_in.upload(_prep, inputs=car_in, outputs=car_in)
    wheel_in.upload(_prep, inputs=wheel_in, outputs=wheel_in)


if __name__ == "__main__":
    demo.launch()
