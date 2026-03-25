#!/usr/bin/env python3
"""
yolo_3d_standalone.py
======================
Offline YOLO World + stereo 3-D pose estimation from local image files.

All detection logic lives in yolo_3d_core.py.

Usage:
    python3 yolo_3d_standalone.py --image left.png --disparity disp.png \\
        --classes "person bottle" --conf 0.01
"""

import argparse
import sys
import os

import cv2
import numpy as np

# Core library (same directory)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from yolo_3d_core import (  # noqa: E402
    load_model,
    run_yolo_and_estimate,
    draw_detections,
    disparity_colormap,
    print_detections,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Offline YOLO World 3-D detection from local image files",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--image",     default="archive/bottle/test_left.png",
                   help="Input camera image path")
    p.add_argument("--disparity", default="archive/bottle/test_disparity.png",
                   help="Disparity image path (grayscale PNG or float32 .npy)")
    p.add_argument("--model",     default="yolov8s-worldv2.pt",
                   help="YOLO World model weights")
    p.add_argument("--classes",   default="person bottle",
                   help="Space-separated class names to detect")
    p.add_argument("--conf",      type=float, default=0.01,
                   help="YOLO confidence threshold")
    p.add_argument("--out-image", default="output_3d.png",
                   help="Annotated output image path")
    p.add_argument("--out-disp",  default="output_3d_disp.png",
                   help="Annotated disparity output path")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    # Load model
    model = load_model(args.model, args.classes.split())
    print(f"Classes: {list(model.names.values())}")

    # Load image
    image = cv2.imread(args.image)
    if image is None:
        print(f"ERROR: cannot read image '{args.image}'", file=sys.stderr)
        sys.exit(1)

    # Load disparity — support both .npy (raw float32) and grayscale PNG
    if args.disparity.endswith(".npy"):
        disp_raw = np.load(args.disparity).astype(np.float32)
    else:
        disp_raw = cv2.imread(args.disparity, cv2.IMREAD_GRAYSCALE)
        if disp_raw is None:
            print(f"ERROR: cannot read disparity '{args.disparity}'", file=sys.stderr)
            sys.exit(1)
        disp_raw = disp_raw.astype(np.float32)

    # Detect + estimate
    detections = run_yolo_and_estimate(image, disp_raw, model, args.conf)
    print_detections(detections)

    # Save annotated outputs
    cv2.imwrite(args.out_image, draw_detections(image, detections))
    cv2.imwrite(args.out_disp,  draw_detections(disparity_colormap(disp_raw), detections))
    print(f"\nSaved: {args.out_image}  {args.out_disp}")


if __name__ == "__main__":
    main()
