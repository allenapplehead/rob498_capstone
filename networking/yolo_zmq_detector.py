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
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation as R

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


class Track:
    def __init__(self, label: str, x: float, y: float, z: float, ts: float):
        self.label = label
        self.history = [(x, y, z, ts)]
        self.confirmed = False

    def update(self, x: float, y: float, z: float, ts: float):
        self.history.append((x, y, z, ts))
        if ts - self.history[0][3] > 2.0:
            self.confirmed = True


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

    # -- Matplotlib Setup for World Frame BEV --
    if args.show:
        plt.ion()
        fig = plt.figure("BEV World Map")
        ax_bev = fig.add_subplot(111)
        
    # Tracking State
    tracks = []
    traj_x = []
    traj_z = []
    map_bounds = {"xmin": -5.0, "xmax": 5.0, "zmin": -2.0, "zmax": 8.0}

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

            # --- Transform detected objects to World Frame ---
            # pose has keys: x, y, z, qx, qy, qz, qw
            p_cam = np.array([pose["x"], pose["y"], pose["z"]])
            rot_cam = R.from_quat([pose["qx"], pose["qy"], pose["qz"], pose["qw"]])
            
            curr_time = sec + nanosec * 1e-9
            
            if True: # keep trajectory
                if not traj_x or np.hypot(p_cam[0]-traj_x[-1], p_cam[2]-traj_z[-1]) > 0.05:
                    traj_x.append(p_cam[0])
                    traj_z.append(p_cam[2])

            for det in detections:
                p_obj_cam = np.array([det["X"], det["Y"], det["Z"]])
                p_obj_world = rot_cam.apply(p_obj_cam) + p_cam
                det["X_w"] = float(p_obj_world[0])
                det["Y_w"] = float(p_obj_world[1])
                det["Z_w"] = float(p_obj_world[2])
                
                # Expand global bounds dynamically
                map_bounds["xmin"] = min(map_bounds["xmin"], det["X_w"] - 2.0)
                map_bounds["xmax"] = max(map_bounds["xmax"], det["X_w"] + 2.0)
                map_bounds["zmin"] = min(map_bounds["zmin"], det["Z_w"] - 2.0)
                map_bounds["zmax"] = max(map_bounds["zmax"], det["Z_w"] + 2.0)
                
                # Match to existing tracks
                best_track = None
                min_dist = 1.0 # 1 meter grouping radius
                for t in tracks:
                    if t.label == det["label_class"]:
                        last_x, last_y, last_z, _ = t.history[-1]
                        dist = np.sqrt((det["X_w"] - last_x)**2 + (det["Y_w"] - last_y)**2 + (det["Z_w"] - last_z)**2)
                        if dist < min_dist:
                            min_dist = dist
                            best_track = t
                            
                if best_track is not None:
                    best_track.update(det["X_w"], det["Y_w"], det["Z_w"], curr_time)
                else:
                    tracks.append(Track(det["label_class"], det["X_w"], det["Y_w"], det["Z_w"], curr_time))

            # Print
            print(
                f"[{received:>6}] ts={sec}_{nanosec:09d} | "
                f"pose=({pose['x']:+.2f},{pose['y']:+.2f},{pose['z']:+.2f}) | "
                f"{len(detections)} detection(s)"
            )
            for det in detections:
                print(f"         {det['label']:<20} "
                      f"World XYZ=({det['X_w']:+.3f}, {det['Y_w']:+.3f}, {det['Z_w']:.3f})m")

            # Send semantic map
            if sender is not None and detections:
                sender.send({det["label"]: [det["X"], det["Y"], det["Z"]]
                             for det in detections})

            # Display
            if args.show:
                annotated = draw_detections(cam_img, detections)
                disp_bgr  = disparity_colormap(disp_raw, (annotated.shape[1], annotated.shape[0]))
                cv2.imshow("YOLO 3-D Detector  [q=quit]", np.hstack([annotated, disp_bgr]))
                
                # Plot world frame BEV
                ax_bev.cla()
                ax_bev.set_title("BEV World Map (X-Z)")
                ax_bev.set_xlabel("X (m) - Right")
                ax_bev.set_ylabel("Z (m) - Forward")
                
                # Plot camera trajectory
                if traj_x:
                    ax_bev.plot(traj_x, traj_z, 'r-', alpha=0.5, label='Drone Trajectory')
                ax_bev.scatter(p_cam[0], p_cam[2], c='r', marker='^', s=100, label='Current Drone', zorder=5)
                
                # Plot tracks
                for t in tracks:
                    lx, ly, lz, _ = t.history[-1]
                    if t.confirmed:
                        ax_bev.scatter(lx, lz, c='b', marker='s', s=80, zorder=4)
                        ax_bev.text(lx, lz + 0.1, f"{t.label}", size=10, weight='bold', color='blue', ha='center')
                    else:
                        ax_bev.scatter(lx, lz, c='gray', marker='o', s=30, alpha=0.5, zorder=3)
                
                ax_bev.legend(loc='lower left', prop={'size': 8})
                ax_bev.grid(True)
                
                # Expand limits to include drone trajectory
                if traj_x:
                    map_bounds["xmin"] = min(map_bounds["xmin"], min(traj_x) - 2.0)
                    map_bounds["xmax"] = max(map_bounds["xmax"], max(traj_x) + 2.0)
                    map_bounds["zmin"] = min(map_bounds["zmin"], min(traj_z) - 2.0)
                    map_bounds["zmax"] = max(map_bounds["zmax"], max(traj_z) + 2.0)
                
                # Show full global map
                ax_bev.set_xlim([map_bounds["xmin"], map_bounds["xmax"]])
                ax_bev.set_ylim([map_bounds["zmin"], map_bounds["zmax"]])
                ax_bev.set_aspect('equal', adjustable='datalim')
                
                plt.pause(0.001)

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
