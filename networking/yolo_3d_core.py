"""
yolo_3d_core.py
================
Shared library for YOLO World + stereo 3-D pose estimation.

Imported by:
  - yolo_3d_standalone.py   (offline test with local image files)
  - yolo_zmq_detector.py    (live ZMQ pipeline from drone)

T265 camera constants are sourced from cfg/half_res.yaml (K1, T vector).
"""

import zlib

import cv2
import numpy as np

try:
    from ultralytics import YOLOWorld
except ImportError:
    YOLOWorld = None  # allow import without ultralytics for type-checking


# ---------------------------------------------------------------------------
# T265 Camera Constants  (half-res rectified output: 424 × 400 px)
# Raw calibration is at 848×800; all pixel quantities are halved for half-res.
# ---------------------------------------------------------------------------
FOCAL_LENGTH_X: float = 285.727813720703 / 2.0   # fx  (px)
FOCAL_LENGTH_Y: float = 285.767211914062 / 2.0   # fy  (px)
PRINCIPAL_X:    float = 414.698791503906 / 2.0   # cx  (px)
PRINCIPAL_Y:    float = 405.671203613281 / 2.0   # cy  (px)
BASELINE:       float = 0.064378                  # metres


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------

def depth_to_3d(
    u: float,
    v: float,
    disparity: float,
    fx: float = FOCAL_LENGTH_X,
    fy: float = FOCAL_LENGTH_Y,
    cx: float = PRINCIPAL_X,
    cy: float = PRINCIPAL_Y,
    baseline: float = BASELINE,
) -> tuple[float, float, float]:
    """
    Back-project pixel (u, v) + disparity to camera-frame (X, Y, Z).

    Convention:
        Z = forward (depth),  X = right,  Y = down
    """
    Z = (fx * baseline) / disparity
    X = (u - cx) * Z / fx
    Y = (v - cy) * Z / fy
    return X, Y, Z


# ---------------------------------------------------------------------------
# Detection
# ---------------------------------------------------------------------------

def load_model(weights: str, classes: list[str]) -> "YOLOWorld":
    """Load a YOLO World model and set the active class list."""
    if YOLOWorld is None:
        raise ImportError("ultralytics is not installed.  Run: pip install ultralytics")
    model = YOLOWorld(weights)
    model.set_classes(classes)
    return model


def run_yolo_and_estimate(
    image: np.ndarray,
    disparity: np.ndarray,
    model: "YOLOWorld",
    conf: float,
) -> list[dict]:
    """
    Run YOLO World on *image* and compute 3-D pose for each detection using
    *disparity* (float32, per-pixel disparity values in pixels).

    Returns a list of dicts with keys:
        label, box (x1,y1,x2,y2), cx_px, cy_px, disparity, X, Y, Z
    """
    results = model.predict(image, conf=conf, verbose=False)
    detections = []
    h_d, w_d = disparity.shape[:2]

    for result in results:
        boxes = result.boxes.xyxy.cpu().numpy()
        clss  = result.boxes.cls.cpu().numpy()

        for box, cls in zip(boxes, clss):
            x1, y1, x2, y2 = map(int, box)
            label = model.names[int(cls)]

            # Clamp ROI to disparity bounds
            roi   = disparity[max(y1, 0):min(y2, h_d), max(x1, 0):min(x2, w_d)]
            valid = roi[roi > 0]

            if valid.size == 0:
                continue  # no depth data — skip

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


# ---------------------------------------------------------------------------
# Visualisation
# ---------------------------------------------------------------------------

def draw_detections(
    img: np.ndarray,
    detections: list[dict],
    color: tuple = (0, 255, 80),
) -> np.ndarray:
    """Return an annotated BGR copy of *img* with boxes and 3-D labels."""
    out  = img.copy() if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    font = cv2.FONT_HERSHEY_SIMPLEX
    for det in detections:
        x1, y1, x2, y2 = det["box"]
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        for i, text in enumerate([
            det["label"],
            f"X={det['X']:+.2f} Y={det['Y']:+.2f} Z={det['Z']:.2f}m",
        ]):
            ty = max(y1 - 10 + i * 15, 14)
            cv2.putText(out, text, (x1, ty), font, 0.45, color, 1, cv2.LINE_AA)
    return out


def disparity_colormap(disp: np.ndarray, target_size: tuple | None = None) -> np.ndarray:
    """Normalise a float32 disparity map and return a Turbo-colourmap BGR image."""
    u8 = cv2.normalize(disp, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    bgr = cv2.applyColorMap(u8, cv2.COLORMAP_TURBO)
    if target_size is not None:
        bgr = cv2.resize(bgr, target_size)
    return bgr


# ---------------------------------------------------------------------------
# Wire-format decoding  (used by yolo_zmq_detector / zmq_receiver)
# ---------------------------------------------------------------------------

def decode_image(data: bytes) -> np.ndarray:
    """Decode JPEG or PNG bytes → numpy array (BGR or grayscale)."""
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError("cv2.imdecode returned None — corrupt image bytes?")
    return img


def decode_disparity(frame: dict) -> np.ndarray:
    """
    Decode disparity from a msgpack frame dict.

    Supports two wire formats:
      - New  (stream_synced_images.py ≥ current): raw float32 bytes in
        frame["disparity"] with frame["disparity_shape"] = [h, w].
      - Legacy: PNG-encoded uint8 grayscale (normalised 0-255).
    Returns float32 ndarray.
    """
    data  = frame["disparity"]
    shape = frame.get("disparity_shape")
    if shape is not None:
        if frame.get("disparity_compressed", False):
            data = zlib.decompress(data)
        arr = np.frombuffer(data, dtype=np.float32).reshape(shape)
        return arr.copy()
    # Legacy PNG path
    img = decode_image(data)
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img.astype(np.float32)


# ---------------------------------------------------------------------------
# Console helpers
# ---------------------------------------------------------------------------

def print_detections(detections: list[dict]) -> None:
    """Print a formatted table of detections to stdout."""
    print(f"\n{'─'*60}")
    print(f"{'Label':<20} {'X(m)':>8} {'Y(m)':>8} {'Z(m)':>8}  {'Disparity':>10}")
    print(f"{'─'*60}")
    for det in detections:
        print(
            f"{det['label']:<20} {det['X']:>+8.3f} {det['Y']:>+8.3f} {det['Z']:>8.3f}"
            f"  {det['disparity']:>10.1f}px"
        )
    print(f"{'─'*60}")
