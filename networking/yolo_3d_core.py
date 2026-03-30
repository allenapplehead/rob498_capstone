"""
yolo_3d_core.py
================
Shared library for YOLO World + stereo 3-D pose estimation.

Imported by:
  - yolo_3d_standalone.py   (offline test with local image files)
    - yolo_3d_semantic_node.py (live pipeline from drone)

T265 camera constants are sourced from cfg/half_res.yaml (K1, T vector).
"""

import zlib
from collections import Counter

import cv2
import numpy as np

try:
    from ultralytics import YOLOWorld
except ImportError:
    YOLOWorld = None  # allow import without ultralytics for type-checking


# ---------------------------------------------------------------------------
# Foundation Stereo Camera Constants (from foundation_stereo_ros/K.txt)
# Input resolution: 400 × 488 px (the depth maps published to /stereo/depth)
# These intrinsics must match the depth source exactly.
# ---------------------------------------------------------------------------
FOCAL_LENGTH_X: float = 285.60444641   # fx (px) for 400x488 depth
FOCAL_LENGTH_Y: float = 285.55964661   # fy (px) for 400x488 depth
PRINCIPAL_X:    float = 208.47247314   # cx (px) - principal point column
PRINCIPAL_Y:    float = 200.56034851   # cy (px) - principal point row


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------

def depth_value_to_3d(
    u: float,
    v: float,
    depth_m: float,
    fx: float = FOCAL_LENGTH_X,
    fy: float = FOCAL_LENGTH_Y,
    cx: float = PRINCIPAL_X,
    cy: float = PRINCIPAL_Y,
) -> tuple[float, float, float]:
    """
    Back-project pixel (u, v) + metric depth to camera-frame (X, Y, Z).
    
    This function converts from 2D image coordinates to 3D camera space using
    metric depth (in meters) and camera intrinsics. No disparity conversion needed.
    
    Formula:
        Z = depth_m                    (depth is already in meters)
        X = (u - cx) * Z / fx          (horizontal offset scaled by depth)
        Y = (v - cy) * Z / fy          (vertical offset scaled by depth)
    
    Convention:
        Z = forward (depth),  X = right,  Y = down
        All outputs in meters.
    """
    Z = depth_m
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


def run_yolo_and_estimate_from_depth(
    image: np.ndarray,
    depth: np.ndarray,
    model: "YOLOWorld",
    conf: float,
) -> list[dict]:
    """
    Run YOLO World on *image* and compute 3-D pose for each detection using
    *depth* (float32 metres, per-pixel metric depth — NOT disparity).
    
    For each detection, extracts the median depth value from the bounding box
    region, then back-projects the detection centre pixel to 3D camera-frame
    coordinates using camera intrinsics.

    Returns a list of dicts with keys:
        label, label_class, box (x1,y1,x2,y2), cx_px, cy_px, depth, X, Y, Z
        where X, Y, Z are in meters in camera frame (Z forward, X right, Y down).
    """
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

    results = model.predict(image, conf=conf, verbose=False)
    detections = []
    h_d, w_d = depth.shape[:2]

    for result in results:
        boxes = result.boxes.xyxy.cpu().numpy()
        clss = result.boxes.cls.cpu().numpy()

        for box, cls in zip(boxes, clss):
            x1, y1, x2, y2 = map(int, box)
            label = model.names[int(cls)]

            roi = depth[max(y1, 0):min(y2, h_d), max(x1, 0):min(x2, w_d)]
            valid = roi[np.isfinite(roi) & (roi > 0)]
            if valid.size == 0:
                continue

            med_depth = float(np.median(valid))
            u = (x1 + x2) / 2.0
            v = (y1 + y2) / 2.0
            X, Y, Z = depth_value_to_3d(u, v, med_depth)

            detections.append({
                "label": label,
                "label_class": label,
                "box": (x1, y1, x2, y2),
                "cx_px": u,
                "cy_px": v,
                "depth": med_depth,
                "X": X,
                "Y": Y,
                "Z": Z,
            })
            print(detections[-1])

    counts = Counter(d["label_class"] for d in detections)
    seen: dict[str, int] = {}
    for det in detections:
        cls = det["label_class"]
        if counts[cls] > 1:
            idx = seen.get(cls, 0)
            det["label"] = f"{cls}_{idx}"
            seen[cls] = idx + 1

    return detections


# ---------------------------------------------------------------------------
# Visualisation
# ---------------------------------------------------------------------------

def draw_3d_axes(
    img: np.ndarray,
    detections: list[dict],
    axis_len_m: float = 0.05,
    fx: float = FOCAL_LENGTH_X,
) -> np.ndarray:
    """
    Project camera-frame XYZ axes onto *img* at each detection centre.
    
    Uses metric depth values from detections to compute projection scale.
    Assumes detections contain metric depth (in meters), not disparity.

    For each object at camera-frame position (X, Y, Z):
      - Red   arrow : +X camera axis (right)
      - Green arrow : +Y camera axis (down)
      - Blue  circle: radius ∝ 1/Z so smaller = farther away
      - White dot   : the exact pixel where depth was sampled (cx_px, cy_px)

    Arrow pixel length = axis_len_m * fx / Z  →  scales naturally with depth.

    Sanity-check guide:
      - White dot should sit at the visually correct object centre.
      - Blue circle radius should shrink as the object moves farther away.
      - Red/green arrows should align with image horizontal/vertical.
    """
    out = img.copy() if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

    for det in detections:
        cx = int(round(det["cx_px"]))
        cy = int(round(det["cy_px"]))
        Z  = det["Z"]
        if Z <= 0:
            continue

        px_len = max(int(axis_len_m * fx / Z), 8)
        origin = (cx, cy)

        # +X axis (camera right) — red
        cv2.arrowedLine(out, origin, (cx + px_len, cy), (0, 0, 220), 2,
                        tipLength=0.35, line_type=cv2.LINE_AA)
        # +Y axis (camera down)  — green
        cv2.arrowedLine(out, origin, (cx, cy + px_len), (0, 180, 0), 2,
                        tipLength=0.35, line_type=cv2.LINE_AA)
        # Z depth — blue circle (radius shrinks with distance)
        cv2.circle(out, origin, max(int(px_len * 0.8), 4), (220, 60, 0), 2, cv2.LINE_AA)

        # White dot = sampled pixel
        cv2.circle(out, origin, 3, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(out, origin, 3, (0, 0, 0),        1, cv2.LINE_AA)

    return out


def draw_detections(
    img: np.ndarray,
    detections: list[dict],
    color: tuple = (0, 255, 80),
    axes: bool = True,
) -> np.ndarray:
    """
    Return an annotated BGR copy of *img* with bounding boxes, 3-D labels,
    and (when *axes=True*) projected camera-frame axis arrows at each centre.
    """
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

    if axes:
        out = draw_3d_axes(out, detections)

    return out


def depth_colormap(depth: np.ndarray, target_size: tuple | None = None) -> np.ndarray:
    """Normalise a float32 depth map (metres) and return a Turbo-colourmap BGR image.

    Zero values are treated as invalid and rendered black.
    """
    valid = depth > 0
    norm = np.zeros_like(depth, dtype=np.uint8)
    if valid.any():
        mn = float(depth[valid].min())
        mx = float(depth[valid].max())
        rng = mx - mn if mx > mn else 1e-6
        norm[valid] = ((depth[valid] - mn) / rng * 255).clip(0, 255).astype(np.uint8)
    bgr = cv2.applyColorMap(norm, cv2.COLORMAP_TURBO)
    bgr[~valid] = 0
    if target_size is not None:
        bgr = cv2.resize(bgr, target_size)
    return bgr


# ---------------------------------------------------------------------------
# Wire-format decoding  (used by yolo_3d_semantic_node / stereo_stream_receiver)
# ---------------------------------------------------------------------------

def decode_image(data: bytes) -> np.ndarray:
    """Decode JPEG or PNG bytes → numpy array (BGR or grayscale)."""
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError("cv2.imdecode returned None — corrupt image bytes?")
    return img


# ---------------------------------------------------------------------------
# Console helpers
# ---------------------------------------------------------------------------

def print_detections(detections: list[dict]) -> None:
    """Print a formatted table of detections to stdout."""
    print(f"\n{'─'*60}")
    print(f"{'Label':<20} {'X(m)':>8} {'Y(m)':>8} {'Z(m)':>8}  {'Depth(m)':>10}")
    print(f"{'─'*60}")
    for det in detections:
        print(
            f"{det['label']:<20} {det['X']:>+8.3f} {det['Y']:>+8.3f} {det['Z']:>8.3f}"
            f"  {det['depth']:>10.3f}m"
        )
    print(f"{'─'*60}")
