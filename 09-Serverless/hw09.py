"""
ML Zoomcamp 2026 – Homework 9: Serverless Deep Learning
Single-file version with automatic download of model + sample image
"""

from __future__ import annotations

import json
import os
from io import BytesIO
from pathlib import Path
from urllib import request

import numpy as np
import onnxruntime as ort
from PIL import Image

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "hair_classifier_v1.onnx"
MODEL_DATA_PATH = BASE_DIR / "hair_classifier_v1.onnx.data"
SAMPLE_IMAGE_PATH = BASE_DIR / "sample.jpeg"

SAMPLE_URL = "https://habrastorage.org/webt/yf/_d/ok/yf_dokzqy3vcritme8ggnzqlvwa.jpeg"
PREFIX = "https://github.com/alexeygrigorev/large-datasets/releases/download/hairstyle"


def download_file(url: str, destination: Path):
    """Download a file if it does not already exist."""
    if destination.exists():
        print(f"✓ Already exists: {destination.name}")
        return

    print(f"↓ Downloading {destination.name} ...")
    try:
        request.urlretrieve(url, destination)
        print(f"✓ Downloaded: {destination.name}")
    except Exception as e:
        print(f"✗ Failed to download {destination.name}: {e}")
        raise


def download_assets():
    """Download the ONNX model + external data + sample image."""
    print("\n=== Downloading required assets ===")
    download_file(f"{PREFIX}/hair_classifier_v1.onnx", MODEL_PATH)
    download_file(f"{PREFIX}/hair_classifier_v1.onnx.data", MODEL_DATA_PATH)
    download_file(SAMPLE_URL, SAMPLE_IMAGE_PATH)
    print("=== Download complete ===\n")


# ---------------------------------------------------------------------------
# Download assets first
# ---------------------------------------------------------------------------
download_assets()

# ---------------------------------------------------------------------------
# Model session
# ---------------------------------------------------------------------------
session = ort.InferenceSession(
    str(MODEL_PATH),
    providers=["CPUExecutionProvider"],
)
INPUT_NAME = session.get_inputs()[0].name
OUTPUT_NAME = session.get_outputs()[0].name


# ---------------------------------------------------------------------------
# Image helpers
# ---------------------------------------------------------------------------
def download_image(url: str) -> Image.Image:
    with request.urlopen(url, timeout=30) as response:
        return Image.open(BytesIO(response.read())).convert("RGB")


def prepare_image(image: Image.Image) -> np.ndarray:
    image = image.resize((200, 200), Image.Resampling.BILINEAR)
    array = np.asarray(image, dtype=np.float32) / 255.0
    array = (array - np.array([0.485, 0.456, 0.406], dtype=np.float32)) / np.array(
        [0.229, 0.224, 0.225], dtype=np.float32
    )
    return np.transpose(array, (2, 0, 1))[None, ...]


def predict_image_url(image_url: str) -> dict[str, object]:
    image = download_image(image_url)
    tensor = prepare_image(image)
    output = session.run([OUTPUT_NAME], {INPUT_NAME: tensor})[0]
    probability = float(output.reshape(-1)[0])
    return {
        "straight_probability": round(probability, 6),
        "straight": probability >= 0.5,
    }


# ---------------------------------------------------------------------------
# Lambda-compatible handler
# ---------------------------------------------------------------------------
def lambda_handler(event: dict, context: object = None) -> dict[str, object]:
    payload = event
    if isinstance(event.get("body"), str):
        payload = json.loads(event["body"])

    result = predict_image_url(payload["image_url"])
    return {
        "statusCode": 200,
        "headers": {"Content-Type": "application/json"},
        "body": json.dumps(result),
    }


# ---------------------------------------------------------------------------
# Run everything
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 60)
    print("Question 1 – ONNX graph")
    print("Inputs :", [(i.name, i.shape) for i in session.get_inputs()])
    print("Outputs:", [(o.name, o.shape) for o in session.get_outputs()])
    print("→ Output node name:", OUTPUT_NAME)

    print("\nQuestion 2 – target size")
    print("→ 200x200")

    print("\nQuestion 3 – normalized input (first R-channel value)")
    # Use local sample if available, otherwise download
    if SAMPLE_IMAGE_PATH.exists():
        img = Image.open(SAMPLE_IMAGE_PATH).convert("RGB")
    else:
        img = download_image(SAMPLE_URL)
    tensor = prepare_image(img)
    r0 = float(tensor[0, 0, 0, 0])
    print(f"tensor[0, 0, 0, 0] = {r0:.3f}")

    print("\nQuestion 4 – local ONNX inference")
    result = predict_image_url(SAMPLE_URL)
    print(f"straight_probability = {result['straight_probability']:.3f}")
    print(f"straight             = {result['straight']}")

    print("\nLambda handler smoke test")
    event = {"image_url": SAMPLE_URL}
    response = lambda_handler(event)
    print(json.dumps(response, indent=2))

    print("\n" + "=" * 60)
    print("Question 7 – Practical idea from this module")
    print(
        "One practical idea: package the ONNX model (and its .onnx.data file) "
        "inside the official AWS Lambda Python base image and test the full "
        "handler locally with Docker. This gives you the exact same runtime "
        "that will run in production, lets you verify preprocessing + inference "
        "without deploying to AWS, and guarantees reproducible results thanks "
        "to pinned dependencies and checksummed assets."
    )
    print("=" * 60)
