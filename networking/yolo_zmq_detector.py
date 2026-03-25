#!/usr/bin/env python3
"""
networking/yolo_zmq_detector.py
================================
Standalone (no ROS2) laptop-side detector that:

  1. Receives time-synced stereo + disparity frames from stream_synced_images.py
     over a ZMQ PULL socket.
  2. Runs YOLO World inference on the chosen camera image.
  3. Computes the full 3-D camera-frame position (X, Y, Z) for each detection
     using the raw float disparity via stereo back-projection.
  4. (Optionally) pushes a semantic map  {"label": [X, Y, Z]}  back to the
     drone via SemanticMapSender on the return ZMQ channel.

Wire format received (msgpack, from stream_synced_images.py):
  {
    "ts":        [sec: int, nanosec: int],
    "pose":      {"x","y","z","qx","qy","qz","qw"},
    "left":      <bytes: JPEG>,
    "right":     <bytes: JPEG>,
    "disparity": <bytes: PNG grayscale (normalised for transport)>,
  }

Camera constants match the T265 half-res rectified calibration
(cfg/half_res.yaml).  Update them here if you use full-res images.

Usage examples
--------------
# Detect + display (no semantic map send):
    python3 yolo_zmq_detector.py --host 192.168.1.100 --no-send --show

# Full pipeline (receive → detect → send semantic map back):
    python3 yolo_zmq_detector.py --host 192.168.1.100 \\
        --classes "person bottle" --conf 0.15

# Tune detection:
    python3 yolo_zmq_detector.py --host 192.168.1.100 \\
        --camera right --classes "fire extinguisher door" --conf 0.05 --show
"""

import argparse
import sys
import os

import cv2
import msgpack
import numpy as np
import zmq

# SemanticMapSender lives in the same directory.
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
from semantic_map_sender import SemanticMapSender  # noqa: E402

try:
    from ultralytics import YOLOWorld
except ImportError:
    print("ERROR: ultralytics is not installed.  Run:  pip install ultralytics", file=sys.stderr)
    sys.exit(1)


# ---------------------------------------------------------------------------
# T265 Camera Constants  (half-res rectified output: 424 × 400 px)
# Taken from cfg/half_res.yaml  (raw values are at 848×800, halved for output)
# ---------------------------------------------------------------------------
FOCAL_LENGTH_X: float = 285.727813720703 / 2.0   # px
FOCAL_LENGTH_Y: float = 285.767211914062 / 2.0   # px
PRINCIPAL_X:    float = 414.698791503906 / 2.0   # cx
PRINCIPAL_Y:    float = 405.671203613281 / 2.0   # cy
BASELINE:       float = 0.064378                  # metres


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def decode_image(data: bytes) -> np.ndarray:
    """Decode JPEG or PNG bytes to a numpy array."""
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError("cv2.imdecode returned None — corrupt image bytes?")
    return img


def decode_disparity(frame: dict) -> np.ndarray:
    """
    Decode the disparity from a received frame dict.

    Supports two wire formats:
      - New (stream_synced_images.py current): raw float32 bytes in
        frame["disparity"] with shape in frame["disparity_shape"].
      - Legacy: PNG-encoded grayscale bytes (normalized 0-255).
    """
    data = frame["disparity"]
    shape = frame.get("disparity_shape")
    if shape is not None:
        # Raw float32 — fully metric
        arr = np.frombuffer(data, dtype=np.float32).reshape(shape)
        return arr.copy()  # copy to release msgpack buffer reference
    else:
        # Legacy PNG fallback
        img = decode_image(data)
        if img.ndim == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        return img.astype(np.float32)


def depth_to_3d(
    u: float, v: float, disparity: float,
    fx: float = FOCAL_LENGTH_X,
    fy: float = FOCAL_LENGTH_Y,
    cx: float = PRINCIPAL_X,
    cy: float = PRINCIPAL_Y,
    baseline: float = BASELINE,
) -> tuple[float, float, float]:
    """Back-project pixel (u,v) + disparity to 3-D camera frame (X,Y,Z)."""
    Z = (fx * baseline) / disparity
    X = (u - cx) * Z / fx
    Y = (v - cy) * Z / fy
    return X, Y, Z


def run_yolo_and_estimate(
    image: np.ndarray,
    disparity: np.ndarray,
    model: "YOLOWorld",
    conf: float,
) -> list[dict]:
    """
    Run YOLO World on *image* and compute 3-D pose for each detection using
    *disparity* (float32, per-pixel disparity in px or normalised units).

    Returns a list of detection dicts with keys:
        label, box, cx_px, cy_px, disparity, X, Y, Z
    """
    results = model.predict(image, conf=conf, verbose=False)
    detections = []

    for result in results:
        boxes = result.boxes.xyxy.cpu().numpy()
        clss  = result.boxes.cls.cpu().numpy()

        for box, cls in zip(boxes, clss):
            x1, y1, x2, y2 = map(int, box)
            label = model.names[int(cls)]

            # Clamp to disparity dimensions (images may differ in size)
            h, w = disparity.shape[:2]
            x1c, y1c = max(x1, 0), max(y1, 0)
            x2c, y2c = min(x2, w), min(y2, h)

            roi   = disparity[y1c:y2c, x1c:x2c]
            valid = roi[roi > 0]

            if valid.size == 0:
                continue  # no depth data in this region

            med_disp = float(np.median(valid))
            u = (x1 + x2) / 2.0
            v = (y1 + y2) / 2.0
            X, Y, Z = depth_to_3d(u, v, med_disp)

            detections.append({
                "label":     label,
                "box":       (x1, y1, x2, y2),
                "cx_px":     u,
                "cy_px":     v,
                "disparity": med_disp,
                "X": X, "Y": Y, "Z": Z,
            })

    return detections


def draw_detections(img: np.ndarray, detections: list[dict]) -> np.ndarray:
    """Return an annotated copy of *img* with bounding boxes and 3-D labels."""
    out   = img.copy() if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    color = (0, 255, 80)
    font  = cv2.FONT_HERSHEY_SIMPLEX

    for det in detections:
        x1, y1, x2, y2 = det["box"]
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        lines = [
            det["label"],
            f"X={det['X']:+.2f} Y={det['Y']:+.2f} Z={det['Z']:.2f}m",
        ]
        for i, text in enumerate(lines):
            ty = max(y1 - 10 + i * 15, 14)
            cv2.putText(out, text, (x1, ty), font, 0.45, color, 1, cv2.LINE_AA)

    return out


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="ZMQ receiver + YOLO World 3-D object detector",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--host",        default="localhost",
                   help="Drone / sender host to pull image frames from")
    p.add_argument("--port",        type=int, default=5555,
                   help="ZMQ PULL port (image stream from stream_synced_images.py)")
    p.add_argument("--return-host", default=None,
                   help="Host to push semantic maps to (default: same as --host)")
    p.add_argument("--return-port", type=int, default=5556,
                   help="ZMQ PUSH port for semantic map return channel")
    p.add_argument("--model",       default="yolov8s-worldv2.pt",
                   help="YOLO World model weights file")
    p.add_argument("--classes",     default="person bottle",
                   help="Space-separated list of classes to detect")
    p.add_argument("--camera",      choices=["left", "right"], default="left",
                   help="Which camera image to run YOLO on")
    p.add_argument("--conf",        type=float, default=0.1,
                   help="YOLO confidence threshold")
    p.add_argument("--show",        action="store_true",
                   help="Display annotated images with OpenCV (requires display)")
    p.add_argument("--no-send",     action="store_true",
                   help="Disable sending semantic map back to drone")
    p.add_argument("--n",           type=int, default=0,
                   help="Process at most N frames then exit (0 = run forever)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    return_host = args.return_host or args.host
    classes     = args.classes.split()

    # -- YOLO model ----------------------------------------------------------
    print(f"Loading YOLO World model: {args.model}")
    model = YOLOWorld(args.model)
    model.set_classes(classes)
    print(f"Detecting classes: {classes}")

    # -- Semantic map sender -------------------------------------------------
    sender: SemanticMapSender | None = None
    if not args.no_send:
        sender = SemanticMapSender(host=return_host, port=args.return_port)
        print(f"SemanticMapSender → tcp://{return_host}:{args.return_port}")

    # -- ZMQ PULL ------------------------------------------------------------
    ctx  = zmq.Context()
    sock = ctx.socket(zmq.PULL)
    sock.connect(f"tcp://{args.host}:{args.port}")
    print(f"ZMQ PULL connected to tcp://{args.host}:{args.port}")
    print("Waiting for frames…  (Ctrl-C to stop)\n")

    received = 0
    try:
        while True:
            if args.n > 0 and received >= args.n:
                print(f"Done — processed {received} frame(s).")
                break

            raw   = sock.recv()
            frame = msgpack.unpackb(raw, raw=False)

            sec, nanosec = frame["ts"]
            pose         = frame["pose"]
            received    += 1

            # -- Decode images -----------------------------------------------
            try:
                left_img  = decode_image(frame["left"])
                right_img = decode_image(frame["right"])
                disp_raw  = decode_disparity(frame)
            except Exception as e:
                print(f"  WARNING: image decode error: {e}", file=sys.stderr)
                continue

            # -- Resize disparity to match camera image if needed ------------
            cam_img = left_img if args.camera == "left" else right_img
            if cam_img.shape[:2] != disp_raw.shape[:2]:
                disp_raw = cv2.resize(
                    disp_raw,
                    (cam_img.shape[1], cam_img.shape[0]),
                    interpolation=cv2.INTER_NEAREST,
                )

            # -- YOLO + 3-D estimation ---------------------------------------
            detections = run_yolo_and_estimate(cam_img, disp_raw, model, args.conf)

            # -- Print results -----------------------------------------------
            stamp = f"{sec}_{nanosec:09d}"
            print(
                f"[{received:>6}] ts={stamp} | "
                f"pose=({pose['x']:+.2f},{pose['y']:+.2f},{pose['z']:+.2f}) | "
                f"{len(detections)} detection(s)"
            )
            for det in detections:
                print(
                    f"         {det['label']:<20} "
                    f"X={det['X']:+.3f}m  Y={det['Y']:+.3f}m  Z={det['Z']:.3f}m"
                )

            # -- Send semantic map -------------------------------------------
            if sender is not None and detections:
                semantic_map = {
                    det["label"]: [det["X"], det["Y"], det["Z"]]
                    for det in detections
                }
                sender.send(semantic_map)

            # -- Visualise ---------------------------------------------------
            if args.show:
                annotated = draw_detections(cam_img, detections)

                # Disparity colourmap for context
                disp_u8 = cv2.normalize(disp_raw, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
                disp_bgr = cv2.applyColorMap(disp_u8, cv2.COLORMAP_TURBO)
                disp_bgr = cv2.resize(disp_bgr, (annotated.shape[1], annotated.shape[0]))

                combined = np.hstack([annotated, disp_bgr])
                cv2.imshow("YOLO 3-D Detector  [q=quit]", combined)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    print("User quit.")
                    break

    except KeyboardInterrupt:
        print(f"\nInterrupted — processed {received} frame(s).")
    finally:
        sock.close()
        ctx.term()
        if sender is not None:
            sender.close()
        if args.show:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
