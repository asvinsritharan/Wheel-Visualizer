"""
Fully-local generative wheel replacement via ComfyUI's HTTP API.

This replaces the cloud (Replicate) backend: the model runs on your own Mac inside
ComfyUI, and this module just drives it. Nothing leaves the machine, nothing costs money.

Same interface as before — generate_replacement(car, wheel) -> PIL image — so switching
your app to local is a one-line import change in app.py:
    from generate_local import generate_replacement

Prerequisites:
    1. ComfyUI running locally with the Qwen-Image-Edit-2511 (GGUF) workflow loaded and
       producing good images by hand first.
    2. Export that workflow as API JSON: ComfyUI Settings -> enable "Dev mode",
       then the workflow menu shows "Save (API Format)". Save it next to this file as
       workflow_api.json (or point COMFY_WORKFLOW at it).
    3. Open workflow_api.json and fill in the three node IDs below. Each node is a
       top-level key like "12"; find them by their "class_type":
         - the two LoadImage nodes  (car and wheel)
         - the positive TextEncodeQwenImageEditPlus... node (your prompt)

Only free package used here is `requests` (already pulled in by gradio/transformers).
"""

import io
import json
import os
import time
import urllib.parse
import uuid

import requests
from PIL import Image

COMFY_HOST = os.environ.get("COMFY_HOST", "127.0.0.1:8188")
BASE = f"http://{COMFY_HOST}"
WORKFLOW_PATH = os.environ.get("COMFY_WORKFLOW", "workflow_api.json")

# ---- Fill these in from your exported workflow_api.json (see docstring) ----
NODE_CAR_IMAGE = "41"    # LoadImage node holding the car (image 1)
NODE_WHEEL_IMAGE = "83"  # LoadImage node holding the wheel (image 2)
NODE_PROMPT = "170:151"       # positive TextEncodeQwenImageEditPlus node
PROMPT_FIELD = "prompt"         # the text input field on that node

DEFAULT_PROMPT = (
    "Replace the rims and wheels on the car in image 1 with the wheels shown in image 2. "
    "Apply the new wheel design to every visible wheel. Keep the car's body, paint color, "
    "badges, background, ground, and camera angle exactly the same. Match the new wheels to "
    "the car's perspective, size, lighting, and reflections, with realistic contact shadows. "
    "Keep the existing tires. Photorealistic, seamless result."
)


def _upload_image(img: Image.Image, filename: str) -> str:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="PNG")
    buf.seek(0)
    r = requests.post(
        f"{BASE}/upload/image",
        files={"image": (filename, buf, "image/png")},
        data={"overwrite": "true"},
        timeout=30,
    )
    r.raise_for_status()
    return r.json()["name"]


def _queue(workflow: dict, client_id: str) -> str:
    r = requests.post(
        f"{BASE}/prompt", json={"prompt": workflow, "client_id": client_id}, timeout=30
    )
    r.raise_for_status()
    return r.json()["prompt_id"]


def _wait(prompt_id: str, timeout: int = 7200) -> dict:
    """Poll history until the generation finishes. Generous timeout: 16GB + swap is slow."""
    start = time.time()
    while time.time() - start < timeout:
        r = requests.get(f"{BASE}/history/{prompt_id}", timeout=30)
        r.raise_for_status()
        hist = r.json()
        if prompt_id in hist:
            return hist[prompt_id]["outputs"]
        time.sleep(2.0)
    raise TimeoutError("ComfyUI generation timed out — try a smaller quant or fewer steps.")


def _first_image(outputs: dict) -> Image.Image:
    for node_out in outputs.values():
        for img in node_out.get("images", []):
            q = urllib.parse.urlencode(
                {
                    "filename": img["filename"],
                    "subfolder": img.get("subfolder", ""),
                    "type": img.get("type", "output"),
                }
            )
            r = requests.get(f"{BASE}/view?{q}", timeout=60)
            r.raise_for_status()
            return Image.open(io.BytesIO(r.content)).convert("RGB")
    raise RuntimeError("ComfyUI returned no image.")


def generate_replacement(car: Image.Image, wheel: Image.Image, prompt: str | None = None) -> Image.Image:
    """Send car + wheel to the locally-running ComfyUI Qwen-Image-Edit workflow."""
    if "CHANGE_ME" in (NODE_CAR_IMAGE, NODE_WHEEL_IMAGE, NODE_PROMPT):
        raise RuntimeError(
            "Set NODE_CAR_IMAGE / NODE_WHEEL_IMAGE / NODE_PROMPT in generate_local.py "
            "from your exported workflow_api.json (see the module docstring)."
        )

    try:
        with open(WORKFLOW_PATH) as f:
            workflow = json.load(f)
    except FileNotFoundError:
        raise RuntimeError(
            f"Workflow file not found: {WORKFLOW_PATH}. Export it from ComfyUI as API format."
        )

    client_id = str(uuid.uuid4())
    try:
        car_name = _upload_image(car, f"wv_car_{client_id}.png")
        wheel_name = _upload_image(wheel, f"wv_wheel_{client_id}.png")
    except requests.ConnectionError:
        raise RuntimeError(
            f"Can't reach ComfyUI at {BASE}. Start it first "
            "(e.g. `python main.py --lowvram`) and confirm the port."
        )

    workflow[NODE_CAR_IMAGE]["inputs"]["image"] = car_name
    workflow[NODE_WHEEL_IMAGE]["inputs"]["image"] = wheel_name
    workflow[NODE_PROMPT]["inputs"][PROMPT_FIELD] = prompt or DEFAULT_PROMPT

    prompt_id = _queue(workflow, client_id)
    outputs = _wait(prompt_id)
    return _first_image(outputs)