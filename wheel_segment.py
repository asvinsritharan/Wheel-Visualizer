"""
Wheel Visualizer — Milestone 1
Local wheel detection + segmentation + ellipse geometry.

Runs on an M1/Apple-Silicon Mac (MPS) or CPU. No GPU rental needed for this stage.

Pipeline:
  1. Grounding DINO (zero-shot detection)  -> boxes for "wheel" via a text prompt
  2. SAM (Segment Anything)                -> precise mask for each box
  3. OpenCV fitEllipse                     -> perspective/pose of each wheel

Output: an annotated image (boxes + masks + fitted ellipses) and a list of
        per-wheel geometry you'll feed into the generative step later.

Setup (see README):
    conda create -n wheelviz python=3.11 -y && conda activate wheelviz
    pip install torch torchvision transformers opencv-python pillow numpy
    export PYTORCH_ENABLE_MPS_FALLBACK=1

Run:
    python wheel_segment.py --image path/to/car.jpg --out annotated.png

NOTE: Library APIs drift over time. If a call errors, check the model card:
    - https://huggingface.co/IDEA-Research/grounding-dino-tiny
    - https://huggingface.co/facebook/sam-vit-base
"""

import argparse
from dataclasses import dataclass

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps
from pillow_heif import register_heif_opener
from transformers import (
    AutoModelForZeroShotObjectDetection,
    AutoProcessor,
    SamModel,
    SamProcessor,
)

# Enable reading Apple HEIC/HEIF photos (e.g. straight off an iPhone) through Pillow.
# Runs at import, so anything that imports this module gets HEIC support too.
register_heif_opener()

# ----- model ids (small/stable variants chosen for a 16GB M1) -----
DINO_ID = "IDEA-Research/grounding-dino-tiny"
SAM_ID = "facebook/sam-vit-base"


def pick_device() -> str:
    # MPS = Apple Silicon GPU. Some ops still fall back to CPU (see env var above).
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


@dataclass
class WheelDetection:
    box: tuple            # (x1, y1, x2, y2) in pixels
    score: float
    mask: np.ndarray      # bool array, HxW
    ellipse: tuple | None  # ((cx, cy), (major, minor), angle_deg) or None


def detect_wheels(image: Image.Image, model, processor, device, box_thr=0.35, text_thr=0.25):
    """Grounding DINO zero-shot detection. Prompt must be lowercase, period-terminated."""
    inputs = processor(images=image, text="a wheel.", return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model(**inputs)
    results = processor.post_process_grounded_object_detection(
        outputs,
        inputs.input_ids,
        threshold=box_thr,  # renamed from box_threshold in transformers >= 4.55
        text_threshold=text_thr,
        target_sizes=[image.size[::-1]],  # (height, width)
    )[0]
    boxes = results["boxes"].cpu().numpy()
    scores = results["scores"].cpu().numpy()
    return boxes, scores


def segment_box(image: Image.Image, box, model, processor, device) -> np.ndarray:
    """SAM: turn one detection box into a precise boolean mask."""
    inputs = processor(image, input_boxes=[[box.tolist()]], return_tensors="pt")
    # MPS (Apple Silicon GPU) can't hold float64; the box coords come out as double.
    # Downcast only the float64 tensors — leave integer size tensors alone.
    for k, v in inputs.items():
        if isinstance(v, torch.Tensor) and v.dtype == torch.float64:
            inputs[k] = v.to(torch.float32)
    inputs = inputs.to(device)
    with torch.no_grad():
        outputs = model(**inputs)
    masks = processor.image_processor.post_process_masks(
        outputs.pred_masks.cpu(),
        inputs["original_sizes"].cpu(),
        inputs["reshaped_input_sizes"].cpu(),
    )
    # masks[0] shape: (num_boxes, num_candidates, H, W). Pick the highest-IoU candidate.
    scores = outputs.iou_scores.cpu().numpy()[0, 0]
    best = int(np.argmax(scores))
    return masks[0][0, best].numpy().astype(bool)


def fit_ellipse(mask: np.ndarray):
    """Fit an ellipse to the largest contour of the mask -> wheel pose in the image."""
    m = (mask.astype(np.uint8)) * 255
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    biggest = max(contours, key=cv2.contourArea)
    if len(biggest) < 5:  # fitEllipse needs >= 5 points
        return None
    return cv2.fitEllipse(biggest)  # ((cx, cy), (MA, ma), angle)


def run(image_path: str, out_path: str):
    device = pick_device()
    print(f"[info] device: {device}")

    image = Image.open(image_path)
    image = ImageOps.exif_transpose(image).convert("RGB")  # honor phone photo orientation

    print("[info] loading Grounding DINO ...")
    dino_proc = AutoProcessor.from_pretrained(DINO_ID)
    dino = AutoModelForZeroShotObjectDetection.from_pretrained(DINO_ID).to(device)

    print("[info] detecting wheels ...")
    boxes, scores = detect_wheels(image, dino, dino_proc, device)
    print(f"[info] found {len(boxes)} candidate wheel(s)")
    if len(boxes) == 0:
        print("[warn] no wheels detected — try lowering box_thr/text_thr in detect_wheels()")
        return

    # Free DINO before loading SAM to keep memory low on 16GB machines.
    del dino
    if device == "mps":
        torch.mps.empty_cache()

    print("[info] loading SAM ...")
    sam_proc = SamProcessor.from_pretrained(SAM_ID)
    sam = SamModel.from_pretrained(SAM_ID).to(device)

    detections: list[WheelDetection] = []
    for box, score in zip(boxes, scores):
        mask = segment_box(image, box, sam, sam_proc, device)
        ellipse = fit_ellipse(mask)
        detections.append(
            WheelDetection(box=tuple(box.tolist()), score=float(score), mask=mask, ellipse=ellipse)
        )

    # ----- visualize -----
    vis = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    overlay = vis.copy()
    for d in detections:
        overlay[d.mask] = (0, 180, 0)  # green mask fill
        x1, y1, x2, y2 = map(int, d.box)
        cv2.rectangle(vis, (x1, y1), (x2, y2), (255, 120, 0), 2)
        if d.ellipse is not None:
            cv2.ellipse(vis, d.ellipse, (0, 0, 255), 2)  # red fitted ellipse
    vis = cv2.addWeighted(overlay, 0.35, vis, 0.65, 0)
    cv2.imwrite(out_path, vis)
    print(f"[done] wrote {out_path}")

    # ----- geometry you'll pass to the generative step later -----
    for i, d in enumerate(detections):
        if d.ellipse:
            (cx, cy), (major, minor), angle = d.ellipse
            print(
                f"  wheel {i}: score={d.score:.2f} center=({cx:.0f},{cy:.0f}) "
                f"axes=({major:.0f},{minor:.0f}) angle={angle:.0f}deg"
            )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True, help="path to a car photo")
    ap.add_argument("--out", default="annotated.png", help="output visualization path")
    args = ap.parse_args()
    run(args.image, args.out)