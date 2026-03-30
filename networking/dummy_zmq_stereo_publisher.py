#!/usr/bin/env python3
"""
Publish dummy stereo frames over ZMQ in the same msgpack format used by stream_synced_images.py.

Payload per frame:
{
  "ts": [sec, nanosec],
  "pose": {"x","y","z","qx","qy","qz","qw"},
  "left":  <JPEG bytes>,
  "right": <JPEG bytes>
}

Default resolution is exactly 400x488 (H x W).
"""

from __future__ import annotations

import argparse
import os
import time

import cv2
import msgpack
import numpy as np
import zmq


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Publish dummy stereo images over ZMQ for pipeline testing.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--host", default="0.0.0.0", help="Host/IP to bind the ZMQ PUSH socket")
    parser.add_argument("--port", type=int, default=5555, help="ZMQ port")
    parser.add_argument("--fps", type=float, default=15.0, help="Publish rate")
    parser.add_argument("--jpeg-quality", type=int, default=85, help="JPEG quality (1-100)")
    parser.add_argument("--height", type=int, default=400, help="Image height")
    parser.add_argument("--width", type=int, default=488, help="Image width")
    parser.add_argument("--hwm", type=int, default=2, help="ZMQ send high-water mark")
    parser.add_argument(
        "--dataset-dir",
        default="",
        help=(
            "Directory containing left/ and right/ image files (matching names). "
            "If provided, images are streamed in a loop instead of synthetic generation."
        ),
    )
    return parser.parse_args()


def make_dummy_stereo(height: int, width: int, frame_idx: int) -> tuple[np.ndarray, np.ndarray]:
    yy, xx = np.indices((height, width), dtype=np.int32)

    # Smooth base gradients with moving color bars to emulate visual texture.
    left = np.zeros((height, width, 3), dtype=np.uint8)
    left[..., 0] = ((xx + frame_idx * 3) % 256).astype(np.uint8)
    left[..., 1] = ((yy * 2 + frame_idx * 5) % 256).astype(np.uint8)
    left[..., 2] = (((xx // 2 + yy // 2) + frame_idx * 7) % 256).astype(np.uint8)

    # Add a moving square to make disparity-like structure visible.
    square_size = 60
    cx = (frame_idx * 4) % max(1, (width - square_size))
    cy = (frame_idx * 2) % max(1, (height - square_size))
    left[cy:cy + square_size, cx:cx + square_size] = (240, 240, 30)

    # Stereo pair: right image is a small horizontal shift of left.
    shift_px = 8
    right = np.roll(left, shift=-shift_px, axis=1)

    return left, right


def encode_jpeg(img: np.ndarray, quality: int) -> bytes:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("Failed to encode JPEG")
    return buf.tobytes()


def load_dataset_pairs(dataset_dir: str) -> list[tuple[str, str]]:
    left_dir = os.path.join(dataset_dir, "left")
    right_dir = os.path.join(dataset_dir, "right")
    if not os.path.isdir(left_dir) or not os.path.isdir(right_dir):
        raise RuntimeError(f"dataset-dir must contain left/ and right/ folders: {dataset_dir}")

    left_files = sorted([f for f in os.listdir(left_dir) if f.lower().endswith((".jpg", ".jpeg", ".png"))])
    right_files = sorted([f for f in os.listdir(right_dir) if f.lower().endswith((".jpg", ".jpeg", ".png"))])

    common = sorted(set(left_files) & set(right_files))
    if not common:
        raise RuntimeError(f"No matching left/right image filenames found in {dataset_dir}")

    return [(os.path.join(left_dir, n), os.path.join(right_dir, n)) for n in common]


def load_pair(left_path: str, right_path: str, height: int, width: int) -> tuple[np.ndarray, np.ndarray]:
    left = cv2.imread(left_path, cv2.IMREAD_COLOR)
    right = cv2.imread(right_path, cv2.IMREAD_COLOR)
    if left is None:
        raise RuntimeError(f"Failed reading image: {left_path}")
    if right is None:
        raise RuntimeError(f"Failed reading image: {right_path}")

    if (left.shape[0], left.shape[1]) != (height, width):
        left = cv2.resize(left, (width, height), interpolation=cv2.INTER_LINEAR)
    if (right.shape[0], right.shape[1]) != (height, width):
        right = cv2.resize(right, (width, height), interpolation=cv2.INTER_LINEAR)

    return left, right


def main() -> None:
    args = parse_args()

    if args.height != 400 or args.width != 488:
        print(f"WARNING: requested resolution is {args.height}x{args.width}, not 400x488")

    ctx = zmq.Context()
    sock = ctx.socket(zmq.PUSH)
    sock.setsockopt(zmq.SNDHWM, args.hwm)
    sock.setsockopt(zmq.LINGER, 0)
    bind_addr = f"tcp://{args.host}:{args.port}"
    sock.bind(bind_addr)

    period = 1.0 / max(args.fps, 0.1)
    frame_idx = 0

    pairs = []
    if args.dataset_dir:
        pairs = load_dataset_pairs(args.dataset_dir)
        print(f"Loaded {len(pairs)} stereo pairs from {args.dataset_dir}")

    print(f"Dummy ZMQ stereo publisher bound to {bind_addr}")
    print(f"Publishing {args.height}x{args.width} frames at ~{args.fps:.2f} FPS")

    try:
        while True:
            t0_ns = time.time_ns()
            sec = t0_ns // 1_000_000_000
            nanosec = t0_ns % 1_000_000_000

            if pairs:
                idx = frame_idx % len(pairs)
                left, right = load_pair(pairs[idx][0], pairs[idx][1], args.height, args.width)
            else:
                left, right = make_dummy_stereo(args.height, args.width, frame_idx)
            left_jpg = encode_jpeg(left, args.jpeg_quality)
            right_jpg = encode_jpeg(right, args.jpeg_quality)

            payload = {
                "ts": [int(sec), int(nanosec)],
                "pose": {
                    "x": 0.0,
                    "y": 0.0,
                    "z": 0.0,
                    "qx": 0.0,
                    "qy": 0.0,
                    "qz": 0.0,
                    "qw": 1.0,
                },
                "left": left_jpg,
                "right": right_jpg,
            }

            packed = msgpack.packb(payload, use_bin_type=True)
            try:
                sock.send(packed, flags=zmq.NOBLOCK)
            except zmq.Again:
                # Drop frame if receiver is behind.
                pass

            frame_idx += 1
            if frame_idx % 30 == 0:
                print(f"sent {frame_idx} frames")

            elapsed = (time.time_ns() - t0_ns) / 1e9
            sleep_time = period - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)

    except KeyboardInterrupt:
        print("\nStopped dummy publisher.")
    finally:
        sock.close()
        ctx.term()


if __name__ == "__main__":
    main()
