# Model

YOLOv8n (nano variant) trained on aerial disaster imagery
and exported to ONNX format for ARM deployment.

## Why YOLOv8n

The nano variant was chosen deliberately for ARM deployment:

- Smallest model size in the YOLOv8 family
- Lowest memory footprint — fits within PYNQ-Z2's 512 MB DDR3
- Fastest inference on CPU — critical for real-time performance
- Sufficient accuracy (87%) for disaster-zone detection use case

## Export Pipeline

Model trained in PyTorch via Ultralytics on Google Colab,
then exported to ONNX for cross-platform ARM deployment:

```python
from ultralytics import YOLO
model = YOLO("best.pt")
model.export(format="onnx", imgsz=416)
```

## Why ONNX

PyTorch has no official ARM Linux (armhf) support.
ONNX Runtime provides an official CPU-only ARM build —
this enables inference on the PYNQ-Z2 without any GPU
or CUDA dependency whatsoever.

## Model File

`best.onnx` not included in this repo due to file size.
Training notebook with full weights →
[Google Colab](https://colab.research.google.com/drive/1nZ_09hntcMV8tHof_4I7PouEsvY0--Eg)
