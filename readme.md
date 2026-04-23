# Human Detection on FPGA for Disaster Response

Real-time human detection deployed on PYNQ-Z2 (Xilinx Zynq-7020,
ARM Cortex-A9) for disaster-zone aerial surveillance using drone imagery.
No GPU — pure CPU inference on embedded ARM hardware.

## System Architecture

Drone Camera / Aerial Images
│
▼
Mac (host machine)
│ SCP transfer
▼
PYNQ-Z2 Board (ARM Cortex-A9)
│
▼
ONNX Runtime — CPU-only inference
│
▼
YOLOv8 Detection Pipeline
│
▼
Bounding Box Output → SCP back to Mac

## Hardware

| Component | Details                                      |
| --------- | -------------------------------------------- |
| Board     | PYNQ-Z2 (Xilinx Zynq-7020)                   |
| Processor | ARM Cortex-A9 (dual-core, 650 MHz)           |
| Memory    | 512 MB DDR3                                  |
| Input     | USB Webcam / RTSP drone feed / static images |
| Host      | macOS M4                                     |

## Key Engineering Challenges Solved

- **ARM-compatible ONNX Runtime:** Standard pip install fails on
  armhf architecture — resolved by pinning numpy (<1.25) and using
  CPU-only onnxruntime build compatible with ARM Linux

- **Cross-platform deployment:** Configured host-to-board Ethernet
  (static IP, SSH, SCP) from macOS M4 for bidirectional
  file transfer and remote headless execution

- **Inference optimization:** Benchmarked input resolutions to
  balance accuracy vs FPS on resource-constrained ARM hardware

| Resolution | FPS on ARM | Notes                  |
| ---------- | ---------- | ---------------------- |
| 640×640    | 1–2 FPS    | Too slow for real-time |
| 416×416    | 3–4 FPS    | Optimal balance ✅     |
| 320×320    | 6–8 FPS    | Faster, less accurate  |

- **Confidence tuning:** Tested confidence thresholds (0.3–0.45)
  against aerial imagery to reduce false positives in cluttered
  disaster-zone scenes

- **Headless deployment:** Full pipeline runs over SSH with console
  logging — no display required for field deployment

## Results

| Metric | Value |
| Detection Accuracy | 87% on disaster-zone dataset |
| Inference Speed | 3–4 FPS at 416×416 on ARM Cortex-A9 |
| Model | YOLOv8n exported to ONNX |
| GPU dependency | None — CPU-only inference |

## Detection Output

![Detection Result](assets/detection_result.jpg)

## Deployment Workflow

```bash
# 1. Transfer images from Mac to PYNQ board
scp ~/Desktop/photos/* xilinx@192.168.2.99:/home/xilinx/detection/

# 2. SSH into board
ssh xilinx@192.168.2.99

# 3. Install dependencies (first time only)
cd /home/xilinx/detection
bash setup.sh

# 4. Run live detection
sudo /usr/local/share/pynq-venv/bin/python3 detect_live.py --source 0

# 5. Pull results back to Mac
scp xilinx@192.168.2.99:/home/xilinx/detection/result_aerial.jpg ~/Desktop/
```

## Model Training

YOLOv8n trained on collapsed building aerial imagery dataset.
Training notebook → [Google Colab](https://colab.research.google.com/drive/1nZ_09hntcMV8tHof_4I7PouEsvY0--Eg)
