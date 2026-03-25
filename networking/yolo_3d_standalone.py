#!/usr/bin/env python3
"""
yw_depth_2.py
=============
YOLO World detection + stereo 3-D pose estimation.

For each detected bounding box the script computes:
  Z  (depth, metres)  = f * B / d          (stereo formula)
  X  (right positive) = (u - cx) * Z / f   (back-projected horizontal)
  Y  (down  positive) = (v - cy) * Z / f   (back-projected vertical)

where (u, v) is the bounding-box centre pixel and d is the median valid
disparity inside the box ROI.

Camera constants are taken directly from the T265 half-res rectified
calibration (cfg/half_res.yaml).  If you feed full-res images (848×800)
use the full-res focal lengths instead — they are identical because the
calibration was done at the same physical sensor resolution.

Usage:
    python3 yw_depth_2.py                          # uses built-in test images
    python3 yw_depth_2.py --image path/to/left.png --disparity path/to/disp.png
    python3 yw_depth_2.py --classes "person bottle cup" --conf 0.01
"""

import argparse
import sys

import cv2
import numpy as np
from ultralytics import YOLOWorld

# ---------------------------------------------------------------------------
# T265 Stereo Camera Constants  (half-res rectified, 424×400 output)
# ---------------------------------------------------------------------------
# Focal lengths from K1 in cfg/half_res.yaml — after rectification the
# rectified focal length is typically very close to the raw fx.
# At half-res output (424×400) the image is sub-sampled by ×0.5, so all
# pixel-space quantities (f, cx, cy) are halved from the raw values.
FOCAL_LENGTH_X: float = 285.727813720703 / 2.0   # px   (half-res output)
FOCAL_LENGTH_Y: float = 285.767211914062 / 2.0   # px
PRINCIPAL_X:    float = 414.698791503906 / 2.0   # cx   (half-res output)
PRINCIPAL_Y:    float = 405.671203613281 / 2.0   # cy
BASELINE:       float = 0.064378                  # metres  (from cfg T vector)

# Use fx for the depth formula; fy is recorded for completeness.
F = FOCAL_LENGTH_X


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def depth_to_3d(u: float, v: float, disparity: float) -> tuple[float, float, float]:
    """Convert a pixel (u,v) + disparity value into camera-frame (X,Y,Z)."""
    Z = (F * BASELINE) / disparity
    X = (u - PRINCIPAL_X) * Z / F
    Y = (v - PRINCIPAL_Y) * Z / F
    return X, Y, Z


def detect_and_estimate(
    image: np.ndarray,
    disparity_raw: np.ndarray,
    model: YOLOWorld,
    conf: float,
) -> list[dict]:
    """
    Run YOLO World on *image* and estimate 3-D camera-frame poses using
    *disparity_raw* (float32, raw disparity values in pixels).

    Returns a list of dicts:
        {
          "label":     str,
          "box":       (x1, y1, x2, y2),
          "cx_px":     float,  # bounding-box centre u
          "cy_px":     float,  # bounding-box centre v
          "disparity": float,  # median disparity in ROI (px)
          "X": float, "Y": float, "Z": float,  # metres, camera frame
        }
    """
    results = model.predict(image, conf=conf, verbose=False)
    detections = []

    for result in results:
        boxes = result.boxes.xyxy.cpu().numpy()
        clss  = result.boxes.cls.cpu().numpy()

        for box, cls in zip(boxes, clss):
            x1, y1, x2, y2 = map(int, box)
            label = model.names[int(cls)]

            # --- depth from disparity ROI ---
            roi = disparity_raw[y1:y2, x1:x2]
            valid = roi[roi > 0]

            if valid.size == 0:
                print(f"  [{label}] no valid disparity in ROI — skipping depth.")
                continue

            med_disp = float(np.median(valid))

            # bounding-box centre pixel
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


def draw_detections(
    img: np.ndarray,
    detections: list[dict],
    color: tuple = (0, 255, 0),
) -> np.ndarray:
    """Draw bounding boxes and 3-D labels onto a copy of *img*."""
    out = img.copy()
    for det in detections:
        x1, y1, x2, y2 = det["box"]
        label = det["label"]
        X, Y, Z = det["X"], det["Y"], det["Z"]

        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)

        text_line1 = f"{label}"
        text_line2 = f"X={X:+.2f} Y={Y:+.2f} Z={Z:.2f}m"

        font       = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.45
        thickness  = 1

        for i, text in enumerate([text_line1, text_line2]):
            ty = max(y1 - 10 + i * 14, 12)
            cv2.putText(out, text, (x1, ty), font, font_scale, color, thickness)

    return out


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="YOLO World + stereo 3-D pose estimation",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--image",     default="test_left.png",      help="Input image path")
    p.add_argument("--disparity", default="test_disparity.png", help="Disparity image path (grayscale or float)")
    p.add_argument("--model",     default="yolov8s-worldv2.pt", help="YOLO World model weights")
    p.add_argument("--classes",   default="hand",               help="Space-separated class names to detect")
    p.add_argument("--conf",      type=float, default=0.005,    help="YOLO confidence threshold")
    p.add_argument("--out-image", default="output_test_3d.png", help="Annotated output image path")
    p.add_argument("--out-disp",  default="output_disp_3d.png", help="Annotated disparity output path")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    # -- Load model ----------------------------------------------------------
    model = YOLOWorld(args.model)
    model.set_classes(args.classes.split())
    print(f"Classes: {model.names}")

    # -- Load images ---------------------------------------------------------
    image = cv2.imread(args.image)
    if image is None:
        print(f"ERROR: cannot read image '{args.image}'", file=sys.stderr)
        sys.exit(1)

    disp_raw = cv2.imread(args.disparity, cv2.IMREAD_GRAYSCALE)
    if disp_raw is None:
        print(f"ERROR: cannot read disparity '{args.disparity}'", file=sys.stderr)
        sys.exit(1)
    disp_raw = disp_raw.astype(np.float32)

    # -- Detect & estimate ---------------------------------------------------
    detections = detect_and_estimate(image, disp_raw, model, args.conf)

    print(f"\n{'─'*60}")
    print(f"{'Label':<20} {'X(m)':>8} {'Y(m)':>8} {'Z(m)':>8}  {'Disparity':>10}")
    print(f"{'─'*60}")
    for det in detections:
        print(
            f"{det['label']:<20} {det['X']:>+8.3f} {det['Y']:>+8.3f} {det['Z']:>8.3f}"
            f"  {det['disparity']:>10.1f}px"
        )
    print(f"{'─'*60}\n")

    # -- Visualise & save ----------------------------------------------------
    # Annotated colour image
    out_img = draw_detections(image, detections)
    cv2.imwrite(args.out_image, out_img)

    # Annotated disparity (BGR for drawing)
    disp_vis = cv2.normalize(disp_raw, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    disp_vis = cv2.cvtColor(disp_vis, cv2.COLOR_GRAY2BGR)
    disp_out = draw_detections(disp_vis, detections, color=(0, 200, 255))
    cv2.imwrite(args.out_disp, disp_out)

    print(f"Saved: {args.out_image}  {args.out_disp}")


if __name__ == "__main__":
    main()
