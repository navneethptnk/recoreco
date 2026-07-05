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
    name="facereco",
    version="2.0.0",
    description="Ultra-Lightweight Real-Time Facial Detection & Recognition (ONNX)",
    author="Antigravity",
    packages=find_packages(),
    install_requires=requirements,
    entry_points={
        "console_scripts": [
            "facereco-realtime=scripts.run_realtime:main",
            "facereco-register=scripts.register_faces:main",
            "facereco-video=scripts.run_video:main",
            "facereco-download=scripts.download_models:main",
        ]
    },
    python_requires=">=3.8",
)
