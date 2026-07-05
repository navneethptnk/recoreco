import torch
import shutil
import os

# Patch torch.load to bypass weights_only restrictions in PyTorch 2.6+
orig_load = torch.load
def safe_load(*args, **kwargs):
    kwargs['weights_only'] = False
    return orig_load(*args, **kwargs)
torch.load = safe_load

from ultralytics import YOLO
from huggingface_hub import hf_hub_download

def main():
    print("Downloading PyTorch model for conversion...")
    path = hf_hub_download('Bingsu/adetailer', 'face_yolov8n.pt')
    print("Exporting to ONNX...")
    model = YOLO(path)
    out = model.export(format='onnx', imgsz=640)
    
    os.makedirs('models', exist_ok=True)
    dest = 'models/yolov8n-face.onnx'
    if os.path.exists(dest):
        os.remove(dest)
    shutil.move(out, dest)
    print(f"Successfully exported to {dest}")

if __name__ == "__main__":
    main()
