"""
Evaluation harness for the wheel visualizer.

Metrics per generated image:
  - color_generated / color_baseline / color_lift  (HEADLINE)
      HSV histogram correlation of the rim vs the reference wheel. Robust to crop
      size, sharpness, and viewpoint, so it reliably catches a design/color change
      (silver stock -> bronze BBS). Positive lift = the edit moved toward the reference.
  - fidelity_generated / fidelity_baseline / fidelity_lift  (SECONDARY, confounded)
      DINOv2 embedding similarity. Kept for completeness, but it's biased by wheel
      scale/sharpness: when the output reframes the car smaller, its wheels look soft
      and score low regardless of design. Don't trust it as the headline.
  - scene_similarity
      DINOv2 similarity of input vs output with wheels grayed out. ~1.0 = scene kept.

EXIF-safe: every input is passed through ImageOps.exif_transpose, so a sideways phone
photo can't corrupt the comparison (this was a real bug).

DEBUG: the exact rim crops that get compared are saved to eval_outputs/crops_<ts>/.
Look at them if a number seems wrong.

Everything runs locally. Reuses your detection stack (Grounding DINO + SAM).
"""

import csv
import os
from datetime import datetime

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

from wheel_segment import pick_device

DINO_EMBED_ID = "facebook/dinov2-small"
RESULTS_CSV = os.environ.get("EVAL_CSV", "eval_results.csv")
RESULTS_DIR = os.environ.get("EVAL_DIR", "eval_outputs")
RIM_SCALE = 0.62


def _upright(img):
    return ImageOps.exif_transpose(img.convert("RGB"))


def _rim_crop(image_rgb, mask, ellipse, rim_scale=RIM_SCALE):
    H, W = mask.shape
    region = np.zeros((H, W), np.uint8)
    if ellipse is not None:
        (cx, cy), (a, b), ang = ellipse
        cv2.ellipse(region, ((float(cx), float(cy)),
                             (float(a * rim_scale), float(b * rim_scale)), float(ang)), 255, -1)
        region = cv2.bitwise_and(region, mask.astype(np.uint8) * 255)
    if region.sum() == 0:
        region = mask.astype(np.uint8) * 255
    ys, xs = np.where(region > 0)
    if len(xs) == 0:
        return None
    x1, x2, y1, y2 = xs.min(), xs.max(), ys.min(), ys.max()
    crop = image_rgb[y1:y2 + 1, x1:x2 + 1].copy()
    keep = region[y1:y2 + 1, x1:x2 + 1] > 0
    crop[~keep] = 255
    return Image.fromarray(crop)


def _color_hist(pil):
    rgb = np.array(pil.convert("RGB"))
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    nonwhite = (~(rgb > 245).all(axis=2)).astype(np.uint8)
    hist = cv2.calcHist([hsv], [0, 1], nonwhite, [30, 32], [0, 180, 0, 256])
    cv2.normalize(hist, hist)
    return hist


def _color_sim(ref_hist, crop):
    return float(cv2.compareHist(ref_hist, _color_hist(crop), cv2.HISTCMP_CORREL))


def _gray_wheels(image, wheels):
    rgb = np.array(image.convert("RGB")).copy()
    union = np.zeros(rgb.shape[:2], dtype=bool)
    for mask, _e, _s in wheels:
        union |= mask
    if union.any():
        union = cv2.dilate(union.astype(np.uint8), np.ones((15, 15), np.uint8), 1).astype(bool)
    rgb[union] = 128
    return Image.fromarray(rgb)


def _mean(vals):
    vals = [v for v in vals if v is not None]
    return float(np.mean(vals)) if vals else None


class WheelEvaluator:
    def __init__(self, device=None):
        from transformers import AutoImageProcessor, AutoModel
        self.device = device or pick_device()
        self.proc = AutoImageProcessor.from_pretrained(DINO_EMBED_ID)
        self.model = AutoModel.from_pretrained(DINO_EMBED_ID).to(self.device).eval()

    @torch.no_grad()
    def embed(self, img):
        inputs = self.proc(images=img.convert("RGB"), return_tensors="pt").to(self.device)
        cls = self.model(**inputs).last_hidden_state[:, 0]
        return F.normalize(cls, dim=-1).cpu().numpy()[0]

    def _rim_crops(self, image, wheels):
        rgb = np.array(image.convert("RGB"))
        return [c for c in (_rim_crop(rgb, m, e) for m, e, _s in wheels) if c is not None]

    def evaluate(self, car, reference_wheel, output, find_wheels_fn, log=True):
        car = _upright(car)
        reference_wheel = _upright(reference_wheel)
        output = _upright(output)

        ref_emb = self.embed(reference_wheel)
        ref_hist = _color_hist(reference_wheel)

        out_wheels = find_wheels_fn(output)
        car_wheels = find_wheels_fn(car)
        out_crops = self._rim_crops(output, out_wheels)
        in_crops = self._rim_crops(car, car_wheels)

        fid_gen = _mean([float(np.dot(ref_emb, self.embed(c))) for c in out_crops])
        fid_base = _mean([float(np.dot(ref_emb, self.embed(c))) for c in in_crops])
        col_gen = _mean([_color_sim(ref_hist, c) for c in out_crops])
        col_base = _mean([_color_sim(ref_hist, c) for c in in_crops])

        scene = float(np.dot(self.embed(_gray_wheels(car, car_wheels)),
                             self.embed(_gray_wheels(output, out_wheels))))

        def _sub(a, b):
            return round(a - b, 4) if (a is not None and b is not None) else None

        metrics = {
            "color_generated": None if col_gen is None else round(col_gen, 4),
            "color_baseline": None if col_base is None else round(col_base, 4),
            "color_lift": _sub(col_gen, col_base),
            "fidelity_generated": None if fid_gen is None else round(fid_gen, 4),
            "fidelity_baseline": None if fid_base is None else round(fid_base, 4),
            "fidelity_lift": _sub(fid_gen, fid_base),
            "scene_similarity": round(scene, 4),
            "n_wheels_output": len(out_wheels),
            "n_wheels_input": len(car_wheels),
        }
        if log:
            _log_result(metrics, car, reference_wheel, output, in_crops, out_crops)
        return metrics


def _log_result(metrics, car, wheel, output, in_crops, out_crops):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    crop_dir = os.path.join(RESULTS_DIR, f"crops_{ts}")
    os.makedirs(crop_dir, exist_ok=True)
    wheel.convert("RGB").save(os.path.join(crop_dir, "reference.png"))
    for i, c in enumerate(in_crops):
        c.save(os.path.join(crop_dir, f"input_rim_{i}.png"))
    for i, c in enumerate(out_crops):
        c.save(os.path.join(crop_dir, f"output_rim_{i}.png"))

    h = 320
    def _fit(img):
        img = img.convert("RGB")
        return img.resize((int(img.width * h / img.height), h))
    tiles = [_fit(car), _fit(wheel), _fit(output)]
    montage = Image.new("RGB", (sum(t.width for t in tiles), h), "white")
    x = 0
    for t in tiles:
        montage.paste(t, (x, 0)); x += t.width
    montage.save(os.path.join(RESULTS_DIR, f"compare_{ts}.png"))

    row = {"timestamp": ts, **metrics, "crops": crop_dir}
    write_header = not os.path.exists(RESULTS_CSV)
    with open(RESULTS_CSV, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if write_header:
            w.writeheader()
        w.writerow(row)


def build_default_detector(device=None):
    from transformers import (AutoModelForZeroShotObjectDetection, AutoProcessor,
                              SamModel, SamProcessor)
    from wheel_segment import DINO_ID, SAM_ID, detect_wheels, fit_ellipse, segment_box

    device = device or pick_device()
    dino_proc = AutoProcessor.from_pretrained(DINO_ID)
    dino = AutoModelForZeroShotObjectDetection.from_pretrained(DINO_ID).to(device)
    sam_proc = SamProcessor.from_pretrained(SAM_ID)
    sam = SamModel.from_pretrained(SAM_ID).to(device)

    def find_wheels(image):
        boxes, scores = detect_wheels(image, dino, dino_proc, device)
        out = []
        for box, score in zip(boxes, scores):
            mask = segment_box(image, box, sam, sam_proc, device)
            out.append((mask, fit_ellipse(mask), float(score)))
        return out
    return find_wheels


_EVALUATOR = None


def get_evaluator(device=None):
    global _EVALUATOR
    if _EVALUATOR is None:
        _EVALUATOR = WheelEvaluator(device)
    return _EVALUATOR


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--car", required=True)
    ap.add_argument("--wheel", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    ev = get_evaluator()
    detector = build_default_detector(ev.device)
    metrics = ev.evaluate(Image.open(args.car), Image.open(args.wheel), Image.open(args.output), detector)
    print("\n=== Wheel replacement evaluation ===")
    for k, v in metrics.items():
        print(f"  {k:22s}: {v}")
    print(f"\nInspect the embedded crops in {RESULTS_DIR}/crops_*/ — logged to {RESULTS_CSV}")