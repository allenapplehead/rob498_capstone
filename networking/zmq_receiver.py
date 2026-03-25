#!/usr/bin/env python3
"""
Standalone (no ROS2) ZMQ receiver for frames sent by stream_synced_images.py.

Receives msgpack frames containing:
  - ts:        [sec, nanosec]
  - pose:      {x, y, z, qx, qy, qz, qw}
  - left:      JPEG bytes
  - right:     JPEG bytes
  - disparity: PNG bytes (grayscale)

Usage:
    # Just print pose + timestamps:
    python3 zmq_receiver.py --host 192.168.1.100 --port 5555

    # Save 50 frames to disk:
    python3 zmq_receiver.py --host 192.168.1.100 --port 5555 --out ./received --n 50

    # Live display (requires a display):
    python3 zmq_receiver.py --host 192.168.1.100 --port 5555 --show
"""

import argparse
import os
import sys

import cv2
import msgpack
import numpy as np
import zmq


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def decode_image(data: bytes) -> np.ndarray:
    """Decode JPEG or PNG bytes to a numpy array (BGR or grayscale)."""
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError("cv2.imdecode returned None — corrupt image bytes?")
    return img


def decode_disparity(frame: dict) -> np.ndarray:
    """
    Decode disparity from a frame dict.  Supports:
      - New format: raw float32 bytes + "disparity_shape" key.
      - Legacy:     PNG grayscale (normalised 0-255).
    Returns float32 array.
    """
    data  = frame["disparity"]
    shape = frame.get("disparity_shape")
    if shape is not None:
        arr = np.frombuffer(data, dtype=np.float32).reshape(shape)
        return arr.copy()
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError("cv2.imdecode returned None for disparity")
    return img.astype(np.float32)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="ZMQ receiver for stream_synced_images frames.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--host",  default="localhost",   help="ZMQ sender host/IP to connect to")
    parser.add_argument("--port",  type=int, default=5555, help="ZMQ port")
    parser.add_argument("--out",   default=None,           help="Directory to save frames (optional)")
    parser.add_argument("--n",     type=int, default=0,    help="Stop after N frames (0 = run forever)")
    parser.add_argument("--show",  action="store_true",    help="Display images live with OpenCV")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # -- Output directories ------------------------------------------------
    if args.out:
        for subdir in ("left", "right", "disparity"):
            os.makedirs(os.path.join(args.out, subdir), exist_ok=True)
        print(f"Saving frames to: {args.out}")

    # -- ZMQ setup ---------------------------------------------------------
    ctx  = zmq.Context()
    sock = ctx.socket(zmq.PULL)
    sock.connect(f"tcp://{args.host}:{args.port}")
    print(f"Connected to tcp://{args.host}:{args.port}  (Ctrl-C to stop)")

    received = 0
    try:
        while True:
            if args.n > 0 and received >= args.n:
                print(f"Done — received {received} frame(s).")
                break

            raw = sock.recv()
            frame = msgpack.unpackb(raw, raw=False)

            sec, nanosec = frame["ts"]
            pose = frame["pose"]
            stamp_str = f"{sec}_{nanosec:09d}"
            received += 1

            print(
                f"[{received:>6}] ts={stamp_str} | "
                f"pos=({pose['x']:+.3f}, {pose['y']:+.3f}, {pose['z']:+.3f}) | "
                f"quat=({pose['qx']:+.3f}, {pose['qy']:+.3f}, "
                f"{pose['qz']:+.3f}, {pose['qw']:+.3f})"
            )

            try:
                left_img  = decode_image(frame["left"])
                right_img = decode_image(frame["right"])
                disp_img  = decode_disparity(frame)
            except Exception as e:
                print(f"  WARNING: image decode error: {e}", file=sys.stderr)
                continue

            # -- Save to disk ----------------------------------------------
            if args.out:
                stem = f"{received:06d}_{stamp_str}"
                cv2.imwrite(os.path.join(args.out, "left",      stem + ".jpg"), left_img)
                cv2.imwrite(os.path.join(args.out, "right",     stem + ".jpg"), right_img)
                cv2.imwrite(os.path.join(args.out, "disparity", stem + ".png"), disp_img)

            # -- Live display ----------------------------------------------
            if args.show:
                # Stack left+right side-by-side
                stereo = np.hstack([left_img, right_img])
                if stereo.ndim == 2:
                    stereo = cv2.cvtColor(stereo, cv2.COLOR_GRAY2BGR)

                # Disparity: normalise float32 → colormap
                disp_u8  = cv2.normalize(disp_img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
                disp_bgr = cv2.applyColorMap(disp_u8, cv2.COLORMAP_TURBO)

                h, w = stereo.shape[:2]
                disp_resized = cv2.resize(disp_bgr, (w, h))

                combined = np.vstack([stereo, disp_resized])
                cv2.imshow("ZMQ receiver  [q to quit]", combined)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    print("User quit.")
                    break

    except KeyboardInterrupt:
        print(f"\nInterrupted — received {received} frame(s).")
    finally:
        sock.close()
        ctx.term()
        if args.show:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
