# Wheel Visualizer

Swap the wheels on a photo of a car for a different set. Upload a vehicle photo and a
wheel photo, and get back the car wearing the new wheels. The generative step runs a
20B image editing model **entirely on Apple Silicon**, and every result is scored by a built-in evaluation harness.

> `docs/compare.png`

![Before / after](docs/compare.png)

---

## What it does

Given two images: a car and a wheel, it detects the wheels on the car, then produces a
photorealistic edit of the car with the new wheel design applied, matching perspective and
lighting. It offers two backends: a fast local **classical composite** (offline, deterministic)
and a **generative** backend (Qwen-Image-Edit-2511) that reconstructs the whole image.

The project was built to use AI for determining which wheels would look good on your own car. It is not just on getting a good-looking output, but on **measuring** how good it is.

---

## Pipeline

```mermaid
flowchart TD
    A[Car photo] -->|HEIC decode + EXIF orient| B[Grounding DINO<br/>zero-shot wheel detection]
    W[Wheel photo] -->|HEIC decode + EXIF orient| I[SAM background removal<br/>isolated rim RGBA]
    B --> S[SAM segmentation<br/>+ OpenCV ellipse geometry]
    S --> C{Replacement method}
    I --> C
    C -->|Local composite| CO[Rim-only affine composite<br/>tire preserved, oriented to ellipse]
    C -->|Generative| G[Qwen-Image-Edit-2511<br/>local via ComfyUI API]
    CO --> R[Result image]
    G --> R
    R --> E[Evaluation harness<br/>color match · scene preservation]
```

Each stage exercises a different skill:

- **Input handling:** — decodes iPhone HEIC files and normalizes EXIF orientation, so
  a sideways phone photo can't corrupt downstream geometry or evaluation.
- **Detection + segmentation:** [Grounding DINO](https://github.com/IDEA-Research/GroundingDINO)
  finds wheels from the text prompt `"a wheel."`; [SAM](https://github.com/facebookresearch/segment-anything)
  turns each detection into a pixel-precise mask; OpenCV fits an ellipse to each mask to
  recover the wheel's pose in the image.
- **Wheel isolation:** SAM removes the reference wheel's background into a clean RGBA cutout.
- **Replacement:** either a classical rim only composite (uses the fitted ellipse to place the
  new rim with an affine transform, preserving the original tire), or a generative reconstruction.
- **Evaluation:** quantifies design match and scene preservation for every generated image.

---

## Repository layout

| File | Role |
|------|------|
| `app.py` | Gradio UI; loads detection models once, routes to either backend, runs evaluation |
| `wheel_segment.py` | Grounding DINO + SAM detection/segmentation, ellipse fitting, HEIC/EXIF handling, MPS fixes |
| `wheel_isolate.py` | SAM based background removal of the reference wheel |
| `generate_local.py` | Fully local generative backend: drives ComfyUI (Qwen-Image-Edit) over its HTTP API |
| `evaluate.py` | Evaluation harness (color match, embedding, scene preservation) + local logging |
| `generate.py` | *(optional)* cloud backend via Replicate — not used in the local build |

---

## Evaluation

A wheel swap can *look* right and still be wrong, so the project measures three things per
result (`evaluate.py`), logging each run to `eval_results.csv` with a saved before/after montage
and the exact rim crops that were compared.

- **Color-match (headline).** HSV histogram correlation between the reference wheel and the
  detected rim regions, reported as a **lift** over the original wheels. Robust to wheel scale,
  sharpness, and viewpoint.
- **Scene preservation.** DINOv2 embedding similarity between input and output with the wheels
  masked out, how much of the rest of the car/scene survived (1.0 = untouched).
- **Embedding fidelity (secondary).** DINOv2 similarity of the rim regions. Reported honestly as
  *confounded* see below.

### Result (BBS LM bronze wheels onto a BMW 440i Convertible)

| Metric | Original wheels | Generated wheels | Lift |
|---|---|---|---|
| **Color match** (design) | 0.069 | **0.296** | **+0.227** |
| Scene preservation | — | **0.948** | — |
| Embedding fidelity *(confounded)* | 0.664 | 0.317 | −0.348 |

The color match metric more than **4×'d** the design similarity to the reference (bronze mesh vs.
silver stock), while **95%** of the surrounding scene was preserved.

> ```bash
> python evaluate.py --car car.png --wheel wheel.png --output result.png
> ```

### Why two metrics — and a lesson in validating them

The first fidelity metric I built (DINOv2 embedding similarity) **contradicted the obvious visual
result**: it scored the correct bronze swap *lower* than the untouched stock wheels. Investigation
showed the embedding was dominated by wheel **scale and sharpness**, the generative step reframes
the car slightly smaller, so its wheels render softer and score low regardless of design. Swapping
to a **scale-invariant color-histogram** metric produced a number that agrees with visual ground
truth (+0.23 lift). The embedding is kept as a labeled secondary metric rather than deleted, because
the *disagreement between the two* is the useful signal: it's a concrete example of why a single
metric should be validated before it's trusted.

---

## Setup

Built and tested on an Apple Silicon
Mac (M1 Pro, 16 GB) using [`uv`](https://github.com/astral-sh/uv).

### 1. The app (detection, isolation, composite, evaluation)

```bash
uv init --bare
uv add torch torchvision transformers opencv-python pillow numpy gradio pillow-heif requests scikit-image
export PYTORCH_ENABLE_MPS_FALLBACK=1
uv run python app.py
```

The **local composite** path and **evaluation** work immediately. Model weights (Grounding DINO,
SAM, DINOv2) download on first run and cache.

### 2. The generative backend (local ComfyUI + Qwen-Image-Edit)

The generative path talks to a local [ComfyUI](https://github.com/comfyanonymous/ComfyUI) instance
running Qwen-Image-Edit-2511. Summary (install ComfyUI separately with its own environment):

- Install the **ComfyUI-GGUF** custom node (loads quantized models).
- Download into ComfyUI's model folders: the Qwen-Image-Edit-2511 **GGUF** diffusion model
  (`models/unet/`), the Qwen2.5-VL text encoder (`models/text_encoders/`), the VAE (`models/vae/`),
  and the 4-step **Lightning LoRA** (`models/loras/`).
- Launch tuned for a 16 GB Mac:
  ```bash
  python main.py --lowvram --fp32-vae
  ```
  with turbo/few-step mode on and CFG 1.0.
- Export the workflow as API JSON and set the three node IDs in `generate_local.py`
  (`NODE_CAR_IMAGE`, `NODE_WHEEL_IMAGE`, `NODE_PROMPT`).

The app then uploads both images to ComfyUI, runs the edit on-device, and pulls the result back.

---

## Engineering notes

Getting a 20B editing model to run usefully on a 16 GB laptop was most of the work. Notable fixes:

- **12-hour generation → workable runtime.** The first successful generation took ~12 hours.
  Root causes, diagnosed and fixed in turn: a **BF16-on-MPS regression** (M1–M3 lack BF16
  acceleration): fixed by forcing FP16; the model running **full 20–40 steps** instead of the
  4-step Lightning path: fixed with turbo mode; and an **attention-path regression** where a
  split-attention flag materialized a 14 GB buffer: fixed by reverting to the default
  sub-quadratic attention.
- **Black images (NaNs).** FP16 overflowed to NaN in the VAE decode; forcing a **full-precision
  VAE** (`--fp32-vae`) produced valid images at the stable configuration.
- **EXIF orientation bug in evaluation.** The app normalized orientation but the standalone eval
  script did not, so it compared a sideways input to an upright output, silently invalidating
  every metric until the harness was made EXIF-safe.
- **Metric validation.** Described above, caught a confounded metric and replaced it with a
  scale-invariant one.

---

## Limitations & future work

- **Reframing.** The generative backend rescales/recomposes the output, so it isn't a
  pixel accurate version of the input photo. Constraining the ComfyUI output to the input's
  dimensions (or compositing the generated wheels back onto the original frame) would fix both the
  product and enable clean pixel level before/after evaluation.
- **Hardware ceiling.** On 16 GB the 20B model runs but is memory-tight and slow; more unified
  memory (or a GPU) would bring generation to seconds.
- **Evaluation breadth.** The results table currently reflects one validated pair; more car/wheel
  combinations across wheel colors would strengthen the claim.

---

## Tech stack

PyTorch (MPS) · Grounding DINO · Segment Anything (SAM) · DINOv2 · OpenCV ·
Qwen-Image-Edit-2511 (GGUF, via ComfyUI) · Gradio · pillow-heif · uv

All components are free and open source; all inference runs locally.

## License / model credits

Code: add your license (e.g. MIT). Models retain their own licenses: Qwen-Image-Edit and
SAM (Apache-2.0), Grounding DINO (Apache-2.0), DINOv2 (Apache-2.0). Review each before any
commercial use.