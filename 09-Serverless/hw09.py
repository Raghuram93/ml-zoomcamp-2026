"""
ML Zoomcamp 2026 – Homework 9: Serverless Deep Learning
Complete single-file solution covering Questions 1 through 7.
"""

from __future__ import annotations

import json
import os
import shutil
import ssl
import subprocess
import tempfile
import time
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
LOCAL_MODEL_PATH = BASE_DIR / "hair_classifier_v1.onnx"
LOCAL_MODEL_DATA_PATH = BASE_DIR / "hair_classifier_v1.onnx.data"
CONTAINER_MODEL_PATH = BASE_DIR / "hair_classifier_empty.onnx"
SAMPLE_IMAGE_PATH = BASE_DIR / "sample.jpeg"

SAMPLE_URL = "https://habrastorage.org/webt/yf/_d/ok/yf_dokzqy3vcritme8ggnzqlvwa.jpeg"
PREFIX = "https://github.com/alexeygrigorev/large-datasets/releases/download/hairstyle"

# Detect if running inside the AWS Lambda container runtime
IN_LAMBDA = "AWS_LAMBDA_RUNTIME_API" in os.environ


def download_file(url: str, destination: Path) -> None:
    """Download a file if it does not already exist."""
    if destination.exists():
        print(f"✓ Already exists: {destination.name}")
        return

    print(f"↓ Downloading {destination.name} ...")
    request.urlretrieve(url, destination)
    print(f"✓ Downloaded: {destination.name}")


def download_assets() -> None:
    """Download the local ONNX model + external data + sample image."""
    print("\n=== Downloading required local assets ===")
    download_file(f"{PREFIX}/hair_classifier_v1.onnx", LOCAL_MODEL_PATH)
    download_file(f"{PREFIX}/hair_classifier_v1.onnx.data", LOCAL_MODEL_DATA_PATH)
    download_file(SAMPLE_URL, SAMPLE_IMAGE_PATH)
    print("=== Download complete ===\n")


# ---------------------------------------------------------------------------
# Model session initialization (switches model automatically in container)
# ---------------------------------------------------------------------------
if IN_LAMBDA and CONTAINER_MODEL_PATH.exists():
    ACTIVE_MODEL_PATH = CONTAINER_MODEL_PATH
else:
    if not IN_LAMBDA:
        download_assets()
    ACTIVE_MODEL_PATH = LOCAL_MODEL_PATH

session = ort.InferenceSession(
    str(ACTIVE_MODEL_PATH),
    providers=["CPUExecutionProvider"],
)
INPUT_NAME = session.get_inputs()[0].name
OUTPUT_NAME = session.get_outputs()[0].name


# ---------------------------------------------------------------------------
# Image helpers & inference
# ---------------------------------------------------------------------------
def download_image(url: str) -> Image.Image:
    ctx = ssl._create_unverified_context()
    with request.urlopen(url, timeout=30, context=ctx) as response:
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

    url = payload.get("url") or payload.get("image_url")
    result = predict_image_url(url)
    return {
        "statusCode": 200,
        "headers": {"Content-Type": "application/json"},
        "body": json.dumps(result),
    }


# ---------------------------------------------------------------------------
# Automated Docker Runner for Question 6
# ---------------------------------------------------------------------------
def run_docker_inference(image_url: str) -> dict[str, object]:
    """Builds the Docker image using this exact script and queries Lambda."""
    image_tag = "ml-zoomcamp-hw9-q6"
    container_name = "ml-zoomcamp-hw9-q6-runner"

    dockerfile_content = "\n".join(
        [
            "FROM agrigorev/model-2025-hairstyle:v1",
            "RUN python -m pip install --no-cache-dir "
            "--trusted-host pypi.org --trusted-host files.pythonhosted.org "
            "pillow numpy onnxruntime",
            "COPY lambda_function.py .",
            'CMD ["lambda_function.lambda_handler"]',
        ]
    )

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        shutil.copy2(__file__, tmp_path / "lambda_function.py")
        (tmp_path / "Dockerfile").write_text(dockerfile_content, encoding="utf-8")

        subprocess.run(
            ["docker", "build", "-t", image_tag, str(tmp_path)],
            check=True,
        )

        subprocess.run(
            ["docker", "rm", "-f", container_name],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

        try:
            subprocess.run(
                [
                    "docker",
                    "run",
                    "-d",
                    "--name",
                    container_name,
                    "-p",
                    "8080:8080",
                    image_tag,
                ],
                stdout=subprocess.DEVNULL,
                check=True,
            )

            # Bypass Windows corporate proxy for localhost
            no_proxy_opener = request.build_opener(request.ProxyHandler({}))
            endpoint = "http://127.0.0.1:8080/2015-03-31/functions/function/invocations"
            req = request.Request(
                endpoint,
                data=json.dumps({"url": image_url}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )

            last_err = None
            for _ in range(30):
                try:
                    with no_proxy_opener.open(req, timeout=30) as resp:
                        raw = resp.read().decode("utf-8")
                        lambda_resp = json.loads(raw)
                        if "body" in lambda_resp:
                            return json.loads(lambda_resp["body"])
                        raise RuntimeError(f"Lambda returned error payload: {lambda_resp}")
                except Exception as err:
                    last_err = err
                    time.sleep(1)

            logs = subprocess.check_output(
                ["docker", "logs", container_name],
                stderr=subprocess.STDOUT,
                text=True,
            )
            raise RuntimeError(
                f"Timed out waiting for Lambda response ({last_err}).\n"
                f"--- Container Logs ---\n{logs}"
            )
        finally:
            subprocess.run(
                ["docker", "rm", "-f", container_name],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )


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
    img = Image.open(SAMPLE_IMAGE_PATH).convert("RGB")
    tensor = prepare_image(img)
    r0 = float(tensor[0, 0, 0, 0])
    print(f"tensor[0, 0, 0, 0] = {r0:.3f}")

    print("\nQuestion 4 – local ONNX inference (hair_classifier_v1.onnx)")
    result = predict_image_url(SAMPLE_URL)
    print(f"straight_probability = {result['straight_probability']:.3f}")
    print(f"straight             = {result['straight']}")

    print("\nQuestion 5 – Lambda base image")
    print("→ public.ecr.aws/lambda/python:3.13")

    print("\nQuestion 6 – Docker container inference (hair_classifier_empty.onnx)")
    try:
        container_result = run_docker_inference(SAMPLE_URL)
        print(f"straight_probability = {container_result['straight_probability']:.3f}")
        print(f"straight             = {container_result['straight']}")
    except FileNotFoundError:
        print("✗ Docker CLI not found. Ensure Docker Desktop/Engine is running.")
    except Exception as exc:
        print(f"✗ Container test failed: {exc}")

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
