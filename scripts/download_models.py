"""
Model Downloader Script.

Downloads the necessary ONNX weights from HuggingFace to avoid PyTorch
dependencies during inference.
"""

import os
from pathlib import Path
from huggingface_hub import hf_hub_download
import logging

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

def main():
    models_dir = Path("models")
    models_dir.mkdir(exist_ok=True)
    
    logger.info("Downloading YOLOv8n-face (ONNX)...")
    try:
        yolo_path = hf_hub_download(
            repo_id="deepghs/yolo-face",
            filename="yolov8n-face.onnx",
            local_dir=str(models_dir)
        )
        logger.info(f"YOLOv8n-face saved to {yolo_path}")
    except Exception as e:
        logger.error(f"Failed to download YOLOv8n-face: {e}")

    logger.info("Downloading FaceNet (ONNX)...")
    try:
        facenet_path = hf_hub_download(
            repo_id="haikalmumtaz/facenet-onnx",
            filename="facenet.onnx",
            local_dir=str(models_dir)
        )
        logger.info(f"FaceNet saved to {facenet_path}")
    except Exception as e:
        logger.error(f"Failed to download FaceNet: {e}")

if __name__ == "__main__":
    main()
