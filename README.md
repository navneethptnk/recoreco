# Lightweight Facial Detection & Recognition (ONNX)

A lightning-fast, ultra-lightweight real-time facial detection and recognition system. Built natively on **ONNX Runtime**, this project achieves massive performance gains and a minimal footprint by completely removing heavy frameworks like PyTorch or TensorFlow from the runtime environment.

## 🚀 Features

- **Ultra-Lightweight**: Requires < 150MB of dependencies (pure ONNX Runtime, NumPy, OpenCV).
- **High Performance**: Native C++ backend execution through ONNX Runtime for CPU/GPU.
- **YOLOv8-face**: State-of-the-art face detection optimized for edge devices.
- **MobileFaceNet**: Highly efficient embedding extractor for facial recognition.
- **Real-Time Tracking**: Centroid-based tracking maintains persistent identities across frames.
- **Universal**: Bring your own datasets—the system works with any face out of the box!

## 📦 Installation

1. Clone this repository:
   ```bash
   git clone <your-repo-url>
   cd facereco
   ```

2. Create a virtual environment and install dependencies:
   ```bash
   python -m venv .venv
   # Windows:
   .\.venv\Scripts\activate
   # Linux/Mac:
   # source .venv/bin/activate
   
   pip install -e .
   ```

3. Download the pre-trained ONNX models:
   ```bash
   facereco-download
   ```
   *(This script automatically fetches the required ONNX weights and places them in the `models/` directory).*

## 🎯 Usage

### 1. Real-Time Camera (Detection & Recognition)
To start the real-time webcam feed with bounding boxes and face identification:
```bash
facereco-realtime
```

* **Keyboard Controls during runtime:**
  * `r`: Register a new face (Hold `r` and type the name in the terminal).
  * `q`: Quit the application.

### 2. Batch Registration (Bring Your Own Dataset)
Want to register a bunch of known faces at once? Place their images (e.g., `elon_musk.jpg`, `jane_doe.png`) in a folder, then run:

```bash
facereco-register --img-dir path/to/your/images
```
*The script will automatically detect the largest face in each image, extract its embedding, and save it to `data/face_db.pkl`.*

## 🏗️ Architecture

- **Detector** (`src/detector.py`): YOLOv8 Nano Face (ONNX) with custom NumPy-based Non-Maximum Suppression (NMS).
- **Recognizer** (`src/recognizer.py`): MobileFaceNet (ONNX) mapping faces to 512-dimensional L2-normalized embeddings.
- **Database** (`src/face_db.py`): Thread-safe local Pickle-based vector store utilizing Cosine Similarity for fast identity matching.
- **Tracker** (`src/tracker.py`): Euclidean Centroid Tracker combined with the Hungarian algorithm for optimal frame-to-frame association.

## 🧪 Testing
To verify the system components:
```bash
pip install pytest
pytest tests/
```

## 📄 License
MIT License
