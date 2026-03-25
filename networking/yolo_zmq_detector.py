#!/usr/bin/env python3
"""
yolo_zmq_detector.py
=====================
Laptop-side pipeline: receive stereo frames over ZMQ → YOLO World 3-D
detection → send semantic map back to the drone.

All detection logic lives in yolo_3d_core.py.

Usage:
    # Full pipeline:
    python3 yolo_zmq_detector.py --host <drone_ip> --classes "person bottle" --show

    # Test mode (no send-back):
    python3 yolo_zmq_detector.py --host <drone_ip> --no-send --show
"""

import argparse
import sys
import os

import cv2
import msgpack
import numpy as np
import zmq

# Core library (same directory)
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
from yolo_3d_core import (  # noqa: E402
    load_model,
    run_yolo_and_estimate,
    draw_detections,
    disparity_colormap,
    decode_image,
    decode_disparity,
)
from semantic_map_sender import SemanticMapSender  # noqa: E402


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

    # -- Model ---------------------------------------------------------------
    model = load_model(args.model, args.classes.split())
    print(f"Detecting: {list(model.names.values())}")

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

            frame        = msgpack.unpackb(sock.recv(), raw=False)
            sec, nanosec = frame["ts"]
            pose         = frame["pose"]
            received    += 1

            # Decode images
            try:
                left_img = decode_image(frame["left"])
                right_img = decode_image(frame["right"])
                disp_raw  = decode_disparity(frame)
            except Exception as e:
                print(f"  WARNING: image decode error: {e}", file=sys.stderr)
                continue

            # Pick camera; resize disparity if needed
            cam_img = left_img if args.camera == "left" else right_img
            if cam_img.shape[:2] != disp_raw.shape[:2]:
                disp_raw = cv2.resize(
                    disp_raw, (cam_img.shape[1], cam_img.shape[0]),
                    interpolation=cv2.INTER_NEAREST,
                )

            # Detect + estimate
            detections = run_yolo_and_estimate(cam_img, disp_raw, model, args.conf)

            # Print
            print(
                f"[{received:>6}] ts={sec}_{nanosec:09d} | "
                f"pose=({pose['x']:+.2f},{pose['y']:+.2f},{pose['z']:+.2f}) | "
                f"{len(detections)} detection(s)"
            )
            for det in detections:
                print(f"         {det['label']:<20} "
                      f"X={det['X']:+.3f}m  Y={det['Y']:+.3f}m  Z={det['Z']:.3f}m")

            # Send semantic map
            if sender is not None and detections:
                sender.send({det["label"]: [det["X"], det["Y"], det["Z"]]
                             for det in detections})

            # Display
            if args.show:
                annotated = draw_detections(cam_img, detections)
                disp_bgr  = disparity_colormap(disp_raw, (annotated.shape[1], annotated.shape[0]))
                cv2.imshow("YOLO 3-D Detector  [q=quit]", np.hstack([annotated, disp_bgr]))
                if cv2.waitKey(1) & 0xFF == ord("q"):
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
