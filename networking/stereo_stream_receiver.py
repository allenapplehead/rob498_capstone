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
    python3 stereo_stream_receiver.py --host 192.168.1.100 --port 5555

    # Save 50 frames to disk:
    python3 stereo_stream_receiver.py --host 192.168.1.100 --port 5555 --out ./received --n 50

    # Live display (requires a display):
    python3 stereo_stream_receiver.py --host 192.168.1.100 --port 5555 --show
"""

import argparse
import os
import sys
import time

import cv2
import msgpack
import numpy as np
import zmq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from yolo_3d_core import decode_image, decode_disparity, disparity_colormap  # noqa: E402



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
    t_last = None
    try:
        while True:
            if args.n > 0 and received >= args.n:
                print(f"Done — received {received} frame(s).")
                break

            raw = sock.recv()
            t_now = time.monotonic()
            frame = msgpack.unpackb(raw, raw=False)

            sec, nanosec = frame["ts"]
            pose = frame["pose"]
            stamp_str = f"{sec}_{nanosec:09d}"
            received += 1

            payload_kb = len(raw) / 1024
            fps = 1.0 / (t_now - t_last) if t_last is not None else 0.0
            t_last = t_now

            try:
                left_img  = decode_image(frame["left"])
                right_img = decode_image(frame["right"])
                disp_img  = decode_disparity(frame)
            except Exception as e:
                print(f"  WARNING: image decode error: {e}", file=sys.stderr)
                continue

            print(
                f"[{received:>6}] ts={stamp_str} | "
                f"res={left_img.shape[1]}x{left_img.shape[0]} | "
                f"{payload_kb:.1f} KB | "
                f"{fps:.1f} fps | "
                f"pos=({pose['x']:+.3f}, {pose['y']:+.3f}, {pose['z']:+.3f})"
            )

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
                disp_resized = disparity_colormap(disp_img, (stereo.shape[1], stereo.shape[0]))

                combined = np.vstack([stereo, disp_resized])
                cv2.imshow("Stereo stream receiver  [q to quit]", combined)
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
