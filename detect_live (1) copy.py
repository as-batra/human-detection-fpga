"""
=============================================================
  YOLOv8 Human Detection - PYNQ-Z2 Live Camera Script
  Board  : PYNQ-Z2 (Xilinx Zynq-7020, ARM Cortex-A9)
  Camera : USB webcam (cv2.VideoCapture) OR RTSP drone feed
=============================================================
USAGE:
  python detect_live.py --source 0          # USB camera
  python detect_live.py --source rtsp://... # RTSP stream from drone
  python detect_live.py --source video.mp4  # test with a video file
  python detect_live.py --save              # save output to result.avi
=============================================================
"""

import cv2
import onnxruntime as ort
import numpy as np
import argparse
import time
import os
import sys

# ── CONFIG ─────────────────────────────────────────────────
MODEL_PATH         = "best.onnx"   # must be in same folder as this script
CONFIDENCE_THRESHOLD = 0.45
NMS_THRESHOLD        = 0.40

# ⚠️  PYNQ-Z2 Performance Tip:
#   640×640 → ~1–2 FPS on ARM  (accurate but slow)
#   416×416 → ~3–4 FPS on ARM  (good trade-off) ← recommended
#   320×320 → ~6–8 FPS on ARM  (faster, less accurate)
INFER_W = 416
INFER_H = 416

LABEL_COLOR = (0, 230, 64)   # bright green boxes
# ───────────────────────────────────────────────────────────


def load_model(model_path: str) -> ort.InferenceSession:
    """Load ONNX model. Forces CPU-only (no CUDA on PYNQ-Z2)."""
    if not os.path.exists(model_path):
        sys.exit(f"[ERROR] Model not found: {model_path}\n"
                 f"        Copy best.onnx to the same folder as this script.")

    print(f"[INFO] Loading model: {model_path}")
    sess_opts = ort.SessionOptions()
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess_opts.intra_op_num_threads = 2      # PYNQ-Z2 has 2 ARM cores
    sess_opts.inter_op_num_threads = 1

    session = ort.InferenceSession(
        model_path,
        sess_options=sess_opts,
        providers=["CPUExecutionProvider"]  # CPU only — no GPU on PYNQ-Z2
    )
    print(f"[INFO] Model loaded. Input: {session.get_inputs()[0].shape}")
    return session


def preprocess(frame: np.ndarray, infer_w: int, infer_h: int):
    """Resize + normalise frame for YOLOv8 ONNX input."""
    img_resized = cv2.resize(frame, (infer_w, infer_h))
    blob = img_resized.astype(np.float32) / 255.0
    blob = np.transpose(blob, (2, 0, 1))   # HWC → CHW
    blob = np.expand_dims(blob, axis=0)    # add batch dim → [1, 3, H, W]
    return blob, frame.shape               # also return original shape


def postprocess(raw_output: np.ndarray, original_shape,
                infer_w: int, infer_h: int,
                conf_thresh: float, nms_thresh: float):
    """
    YOLOv8 ONNX raw output shape: [1, 5, 8400]
      row layout: [x_center, y_center, w, h, confidence]
    """
    output = np.transpose(raw_output[0], (1, 0))   # [8400, 5]

    orig_h, orig_w = original_shape[:2]
    x_scale = orig_w / infer_w
    y_scale = orig_h / infer_h

    boxes, confidences = [], []

    for row in output:
        conf = float(row[4])
        if conf < conf_thresh:
            continue

        cx, cy, bw, bh = row[0], row[1], row[2], row[3]
        x = int((cx - bw / 2) * x_scale)
        y = int((cy - bh / 2) * y_scale)
        w = int(bw * x_scale)
        h = int(bh * y_scale)

        boxes.append([x, y, w, h])
        confidences.append(conf)

    indices = cv2.dnn.NMSBoxes(boxes, confidences, conf_thresh, nms_thresh)

    results = []
    for i in (indices.flatten() if len(indices) > 0 else []):
        results.append((boxes[i], confidences[i]))

    return results


def draw_detections(frame: np.ndarray, detections: list, color=LABEL_COLOR):
    """Draw bounding boxes + confidence labels on frame."""
    count = len(detections)
    for (x, y, w, h), conf in detections:
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        label = f"Human {conf:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.rectangle(frame, (x, y - th - 6), (x + tw + 4, y), color, -1)
        cv2.putText(frame, label, (x + 2, y - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    return count


def run_detection(source, save_output: bool = False):
    """Main detection loop."""

    # ── Open camera / video source ──────────────────────────
    if source.isdigit():
        source = int(source)   # e.g. "0" → device index 0

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        sys.exit(f"[ERROR] Cannot open source: {source}")

    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"[INFO] Camera opened  Resolution: {frame_w}×{frame_h}")

    # ── Load ONNX model ─────────────────────────────────────
    session  = load_model(MODEL_PATH)
    in_name  = session.get_inputs()[0].name
    out_name = session.get_outputs()[0].name

    # ── Optional: save output video ─────────────────────────
    writer = None
    if save_output:
        fourcc = cv2.VideoWriter_fourcc(*"MJPG")
        writer = cv2.VideoWriter("result.avi", fourcc, 10,
                                 (frame_w, frame_h))
        print("[INFO] Saving output to result.avi")

    # ── Main loop ───────────────────────────────────────────
    print("[INFO] Detection started. Press Ctrl+C to stop.")
    frame_count = 0
    fps_timer   = time.time()
    fps_display = 0.0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("[WARN] Frame grab failed — retrying...")
                time.sleep(0.05)
                continue

            t0 = time.time()

            # Inference
            blob, orig_shape = preprocess(frame, INFER_W, INFER_H)
            raw_out = session.run([out_name], {in_name: blob})
            detections = postprocess(raw_out[0], orig_shape,
                                     INFER_W, INFER_H,
                                     CONFIDENCE_THRESHOLD, NMS_THRESHOLD)

            infer_ms = (time.time() - t0) * 1000

            # Draw
            count = draw_detections(frame, detections)

            # FPS overlay (update every 10 frames)
            frame_count += 1
            if frame_count % 10 == 0:
                fps_display = 10 / (time.time() - fps_timer)
                fps_timer = time.time()

            overlay = (f"FPS:{fps_display:.1f}  Infer:{infer_ms:.0f}ms  "
                       f"Humans:{count}")
            cv2.putText(frame, overlay, (8, 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

            # Console log (useful when running headless / via SSH)
            if frame_count % 30 == 0:
                print(f"[{frame_count:05d}] {overlay}")

            # Write frame if saving
            if writer:
                writer.write(frame)

            # Show on HDMI/display (skip if running headless over SSH)
            # If you get an error here, comment out these two lines:
            cv2.imshow("Human Detection - PYNQ-Z2", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    except KeyboardInterrupt:
        print("\n[INFO] Stopped by user.")

    finally:
        cap.release()
        if writer:
            writer.release()
        cv2.destroyAllWindows()
        print("[INFO] Resources released.")


# ── Entry point ─────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="YOLOv8 Human Detection on PYNQ-Z2")
    parser.add_argument("--source", default="0",
                        help="Camera index (0), RTSP URL, or video file path")
    parser.add_argument("--save", action="store_true",
                        help="Save output video to result.avi")
    args = parser.parse_args()

    run_detection(source=str(args.source), save_output=args.save)
