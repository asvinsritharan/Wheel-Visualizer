"""
Wheel Visualizer — Gradio UI
Upload a vehicle photo and a replacement-wheel photo, detect the wheels, and
composite the new wheel into place.

This version does the replacement with a LOCAL classical composite (OpenCV) so it
runs entirely on your Mac with no API token. It reuses the detection/segmentation
helpers from wheel_segment.py. The generative upgrade (Replicate/fal) slots into
generate_replacement() later — see the note at the bottom.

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
from wheel_isolate import isolate_wheel
from generate_local import generate_replacement

# ---------------------------------------------------------------------------
# Load models ONCE at startup (not per click) so the UI stays responsive.
# ---------------------------------------------------------------------------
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


def warp_wheel_to_ellipse(wheel_bgra, center, axis_a, axis_b, angle, out_shape):
    """
    Map the front-on isolated wheel (a circle in its own frame) onto the oriented
    ellipse of the car's wheel, so the replacement takes the same tilt/perspective.

    A circle -> ellipse is an affine map (anisotropic scale + rotation + translation).
    We define it from three point correspondences using OpenCV's own ellipse
    parametrization, so the result is guaranteed to line up with the rim mask (drawn
    with the same angle). Point at parametric t on an ellipse (center, half-axes A/B,
    angle phi) is:  x = cx + A cos t cos phi - B sin t sin phi
                    y = cy + A cos t sin phi + B sin t cos phi
    We sample t = 0 (A-axis tip) and t = 90 deg (B-axis tip), plus the center.
    """
    H, W = out_shape
    h, w = wheel_bgra.shape[:2]
    cx, cy = center
    A, B = axis_a / 2.0, axis_b / 2.0
    phi = np.deg2rad(angle)
    cphi, sphi = np.cos(phi), np.sin(phi)

    # Reference wheel is inscribed in its (w x h) crop: center, right-mid, bottom-mid.
    src = np.float32([[w / 2.0, h / 2.0], [w, h / 2.0], [w / 2.0, h]])
    dst = np.float32(
        [
            [cx, cy],                          # t center
            [cx + A * cphi, cy + A * sphi],    # t = 0   -> A-axis tip
            [cx - B * sphi, cy + B * cphi],    # t = 90  -> B-axis tip
        ]
    )
    M = cv2.getAffineTransform(src, dst)
    return cv2.warpAffine(
        wheel_bgra,
        M,
        (W, H),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0),
    )


def composite_rim(
    car_bgr: np.ndarray,
    wheel_bgra: np.ndarray,
    wheel_mask: np.ndarray,
    ellipse,
    rim_scale: float,
) -> np.ndarray:
    """
    Replace only the RIM, keeping the car's tire, and orient the new rim to match
    the car's wheel.

    The detected wheel mask + fitted ellipse describe the whole tire-and-rim disc.
    The rim is a smaller concentric ellipse inside it. We build an inner ellipse by
    scaling the outer one by `rim_scale`, intersect it with the detected wheel mask
    (so we never paint outside the real wheel, e.g. past the fender), warp the
    isolated replacement onto that oriented inner ellipse, and blend it in. The tire
    annulus between the inner ellipse and the outer wheel edge is left untouched.

    `wheel_bgra` is the isolated rim in BGRA (background already transparent), so its
    own alpha channel keeps us from pasting any leftover background.
    """
    if ellipse is None:
        return car_bgr

    (cx, cy), (axis_a, axis_b), angle = ellipse
    H, W = car_bgr.shape[:2]
    inner_a, inner_b = axis_a * rim_scale, axis_b * rim_scale

    # Rim region = oriented inner ellipse, clipped to the actually-detected wheel.
    rim_mask = np.zeros((H, W), np.uint8)
    cv2.ellipse(rim_mask, ((cx, cy), (inner_a, inner_b), angle), 255, -1)
    rim_mask = cv2.bitwise_and(rim_mask, wheel_mask.astype(np.uint8) * 255)
    if not rim_mask.any():
        return car_bgr

    # Orient the replacement to the ellipse (same tilt as the car's wheel).
    warped = warp_wheel_to_ellipse(
        wheel_bgra, (cx, cy), inner_a, inner_b, angle, (H, W)
    )
    ref_bgr = warped[:, :, :3].astype(np.float32)
    ref_alpha = warped[:, :, 3].astype(np.float32) / 255.0

    # Final alpha = replacement's own alpha AND the rim region, feathered slightly.
    alpha = ref_alpha * (rim_mask.astype(np.float32) / 255.0)
    alpha = cv2.GaussianBlur(alpha, (0, 0), sigmaX=1.2)[..., None]

    out = car_bgr.astype(np.float32)
    out = ref_bgr * alpha + out * (1.0 - alpha)
    return out.astype(np.uint8)


# ---------------------------------------------------------------------------
# Gradio callbacks
# ---------------------------------------------------------------------------
def on_detect(car: Image.Image):
    if car is None:
        return None, "⬆️ Upload a vehicle photo first."
    car = _prep(car)
    wheels = _find_wheels(car)
    if not wheels:
        return None, "No wheels detected. Try a clearer side-on photo, or lower the thresholds in detect_wheels()."

    vis = _pil_to_bgr(car)
    overlay = vis.copy()
    for mask, ellipse, _ in wheels:
        overlay[mask] = (0, 180, 0)
        if ellipse is not None:
            cv2.ellipse(vis, ellipse, (0, 0, 255), 2)
    vis = cv2.addWeighted(overlay, 0.35, vis, 0.65, 0)
    return _bgr_to_rgb(vis), f"Detected {len(wheels)} wheel(s). Now upload a replacement wheel and hit Replace."


def on_replace(car: Image.Image, wheel: Image.Image, rim_scale: float, method: str):
    if car is None or wheel is None:
        return None, None, "⬆️ You need both a vehicle photo and a replacement-wheel photo."
    car = _prep(car)
    wheel = _prep(wheel)

    # --- AI path: local ComfyUI reconstructs the whole image with the new wheels ---
    if method.startswith("AI"):
        try:
            result = generate_replacement(car, wheel)
        except Exception as e:
            return None, None, f"⚠️ AI generation failed: {e}"

        status = "Generated locally via ComfyUI (Qwen-Image-Edit-2511)."
        # Score it — fidelity, lift over the original wheels, and background preservation.
        try:
            from evaluate import get_evaluator

            metrics = get_evaluator(DEVICE).evaluate(car, wheel, result, _find_wheels)
            status += (
                f"\n\n**Evaluation** — "
                f"wheel-design fidelity: **{metrics['fidelity_generated']}** "
                f"(vs original wheels {metrics['fidelity_baseline']}, "
                f"lift **{metrics['fidelity_lift']:+}**); "
                f"scene preserved: **{metrics['scene_similarity']}**. "
                f"Logged to eval_results.csv."
            )
        except Exception as e:
            status += f"\n\n(eval skipped: {e})"

        return np.array(result), None, status

    # --- Local path: fast, offline classical composite (rim only, tire kept) ---
    isolated = isolate_wheel(wheel, SAM, SAM_PROC, DEVICE)
    wheel_bgra = cv2.cvtColor(np.array(isolated), cv2.COLOR_RGBA2BGRA)

    wheels = _find_wheels(car)
    if not wheels:
        return None, isolated, "No wheels detected to replace."

    car_bgr = _pil_to_bgr(car)
    for mask, ellipse, _score in wheels:
        car_bgr = composite_rim(car_bgr, wheel_bgra, mask, ellipse, rim_scale)

    return (
        _bgr_to_rgb(car_bgr),
        isolated,
        f"Local composite: replaced the rim on {len(wheels)} wheel(s), tire kept. "
        f"Rim-size slider is at {rim_scale:.2f}. (This is the fast offline preview — "
        "switch to AI for a full reconstruction.)",
    )


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------
with gr.Blocks(title="Wheel Visualizer") as demo:
    gr.Markdown(
        "# 🛞 Wheel Visualizer\n"
        "Upload a vehicle photo and a wheel photo, detect the wheels, then swap them in."
    )
    with gr.Row():
        car_in = gr.Image(type="pil", label="Vehicle photo")
        wheel_in = gr.Image(type="pil", label="Replacement wheel")
    with gr.Row():
        detect_btn = gr.Button("1 · Detect wheels")
        replace_btn = gr.Button("2 · Replace wheels", variant="primary")
    method = gr.Radio(
        choices=[
            "AI — Qwen-Image-Edit (Replicate, best; ~$0.03/run)",
            "Local composite (fast, offline)",
        ],
        value="AI — Qwen-Image-Edit (Replicate, best; ~$0.03/run)",
        label="Replacement method",
    )
    rim_scale = gr.Slider(
        minimum=0.40,
        maximum=0.90,
        value=0.62,
        step=0.01,
        label="Rim size — local composite only (fraction of wheel to replace; lower keeps more tire)",
    )
    status = gr.Markdown()
    with gr.Row():
        detect_out = gr.Image(label="Detected wheels")
        isolated_out = gr.Image(label="Isolated wheel (background removed)")
        result_out = gr.Image(label="Result")

    detect_btn.click(on_detect, inputs=car_in, outputs=[detect_out, status])
    replace_btn.click(
        on_replace,
        inputs=[car_in, wheel_in, rim_scale, method],
        outputs=[result_out, isolated_out, status],
    )

    # On upload, bounce the decoded image back into the box as PNG so HEIC files
    # actually preview (and orientation is corrected) in non-Safari browsers.
    car_in.upload(_prep, inputs=car_in, outputs=car_in)
    wheel_in.upload(_prep, inputs=wheel_in, outputs=wheel_in)


if __name__ == "__main__":
    demo.launch()


# ---------------------------------------------------------------------------
# NEXT: evaluation harness. Use the detection masks (wheel_segment) to measure
# whether the AI actually replaced the wheels well:
#   - CLIP / DINOv2 image-embedding similarity between the uploaded wheel and the
#     wheel region of the output (did it preserve the design?)
#   - mask IoU / structural checks that the rest of the car is unchanged
# Log across many test cases to Weights & Biases. That measured comparison
# (AI vs local baseline) is the piece that reads as data science.
# ---------------------------------------------------------------------------