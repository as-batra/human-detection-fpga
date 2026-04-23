#!/bin/bash
# =============================================================
#  setup.sh  —  Run this ONCE on the PYNQ-Z2 board
#  Installs all Python dependencies needed for human detection
# =============================================================
# Run with:   bash setup.sh
# =============================================================

set -e   # exit on any error

echo "=============================================="
echo " PYNQ-Z2 Human Detection — Dependency Setup  "
echo "=============================================="

# 1. Update pip first
echo "[1/5] Upgrading pip..."
pip3 install --upgrade pip

# 2. Install numpy (pin to version compatible with ARM + onnxruntime)
echo "[2/5] Installing numpy..."
pip3 install "numpy>=1.21,<1.25"

# 3. Install OpenCV for ARM (headless = no GUI deps, lighter)
#    If you need HDMI display, install full version:
#    pip3 install opencv-python
echo "[3/5] Installing OpenCV (headless)..."
pip3 install opencv-python-headless

# 4. Install ONNX Runtime — CPU-only build for ARM
#    This is the most important package.
#    The standard 'onnxruntime' package supports ARM Linux (aarch32 / armhf)
echo "[4/5] Installing ONNX Runtime (CPU, ARM)..."
pip3 install onnxruntime

# 5. Verify everything loaded correctly
echo "[5/5] Verifying installation..."
python3 -c "
import cv2
import onnxruntime as ort
import numpy as np
print('  numpy        :', np.__version__)
print('  opencv       :', cv2.__version__)
print('  onnxruntime  :', ort.__version__)
print('  providers    :', ort.get_available_providers())
print()
print('  All packages OK!')
"

echo ""
echo "=============================================="
echo "  Setup complete! Now copy best.onnx to this  "
echo "  folder and run:                              "
echo "    python3 detect_live.py --source 0         "
echo "=============================================="