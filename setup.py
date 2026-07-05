import os
from setuptools import setup, find_packages

# Read requirements
with open("requirements.txt", "r", encoding="utf-8") as fh:
    requirements = [
        line.strip()
        for line in fh.readlines()
        if line.strip() and not line.startswith("#")
    ]

setup(
    name="recoreco",
    version="2.0.0",
    description="Ultra-Lightweight Real-Time Facial Detection & Recognition (ONNX)",
    author="Antigravity",
    packages=find_packages(),
    install_requires=requirements,
    entry_points={
        "console_scripts": [
            "recoreco-realtime=scripts.run_realtime:main",
            "recoreco-register=scripts.register_faces:main",
            "recoreco-video=scripts.run_video:main",
            "recoreco-download=scripts.download_models:main",
        ]
    },
    python_requires=">=3.8",
)
