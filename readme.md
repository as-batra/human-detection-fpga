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
