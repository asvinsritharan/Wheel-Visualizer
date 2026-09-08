"""
Isolate the wheel/rim from a reference product photo.

Reuses the already-loaded SAM model (no new dependency, no extra download): we prompt
SAM with a foreground point at the image center and background points at the corners,
so it segments the central object (the wheel) and drops the background. The result is
an RGBA image with a transparent background, tightly cropped to the wheel.

If you later need this to handle busy (non-plain) backgrounds, `rembg` is a drop-in
upgrade — swap isolate_wheel() for a call to rembg.remove().
"""

import cv2
import numpy as np
import torch
from PIL import Image


def isolate_wheel(image: Image.Image, sam, sam_proc, device) -> Image.Image:
    """Return an RGBA PIL image of just the wheel, background transparent, tightly cropped."""
    image = image.convert("RGB")
    W, H = image.size
    cx, cy = W / 2.0, H / 2.0

    # 1 foreground point (center) + 4 background points (corners).
    points = [[[cx, cy], [2, 2], [W - 2, 2], [2, H - 2], [W - 2, H - 2]]]
    labels = [[1, 0, 0, 0, 0]]

    inputs = sam_proc(image, input_points=points, input_labels=labels, return_tensors="pt")
    # MPS can't hold float64 (see wheel_segment.segment_box for the same fix).
    for k, v in inputs.items():
        if isinstance(v, torch.Tensor) and v.dtype == torch.float64:
            inputs[k] = v.to(torch.float32)
    inputs = inputs.to(device)

    with torch.no_grad():
        outputs = sam(**inputs)

    masks = sam_proc.image_processor.post_process_masks(
        outputs.pred_masks.cpu(),
        inputs["original_sizes"].cpu(),
        inputs["reshaped_input_sizes"].cpu(),
    )
    scores = outputs.iou_scores.cpu().numpy()[0, 0]
    best = int(np.argmax(scores))
    mask = masks[0][0, best].numpy().astype(bool)

    rgb = np.array(image)
    alpha = (mask.astype(np.uint8)) * 255

    ys, xs = np.where(mask)
    if len(xs) == 0:
        # Fallback: nothing segmented — return the whole image opaque.
        rgba = np.dstack([rgb, np.full((H, W), 255, np.uint8)])
        return Image.fromarray(rgba, "RGBA")

    x1, x2 = xs.min(), xs.max()
    y1, y2 = ys.min(), ys.max()
    rgba = np.dstack([rgb, alpha])[y1 : y2 + 1, x1 : x2 + 1]
    return Image.fromarray(rgba, "RGBA")