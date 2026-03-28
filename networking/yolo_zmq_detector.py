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
        
        # EMA smoothed state
        self.kf_x = x
        self.kf_y = y
        self.kf_z = z
        self.last_ts = ts
        self.alpha = 0.2  # Smoothing factor (lower = smoother but lags)

    def update(self, x: float, y: float, z: float, ts: float):
        self.history.append((x, y, z, ts))
        if len(self.history) > 100:
            self.history.pop(0)
            
        self.last_ts = ts
        if ts - self.history[0][3] > 2.0:
            self.confirmed = True
            
        # Exponential Moving Average for pose stability
        self.kf_x = self.alpha * x + (1.0 - self.alpha) * self.kf_x
        self.kf_y = self.alpha * y + (1.0 - self.alpha) * self.kf_y
        self.kf_z = self.alpha * z + (1.0 - self.alpha) * self.kf_z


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
    traj_y = []
    map_bounds = None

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
            
            # Initialize map limits on the very first pose
            if map_bounds is None:
                map_bounds = {
                    "xmin": p_cam[0] - 5.0, 
                    "xmax": p_cam[0] + 5.0, 
                    "ymin": p_cam[1] - 5.0, 
                    "ymax": p_cam[1] + 5.0
                }
            
            curr_time = sec + nanosec * 1e-9
            
            if True: # keep trajectory
                if not traj_x or np.hypot(p_cam[0]-traj_x[-1], p_cam[1]-traj_y[-1]) > 0.05:
                    traj_x.append(p_cam[0])
                    traj_y.append(p_cam[1])

            for det in detections:
                # The detector returns points in standard optical frame: 
                # +X is Right, +Y is Down, +Z is Forward
                #
                # The camera_pose_frame (ROS convention) expects:
                # +X is Forward, +Y is Left, +Z is Up
                p_obj_body = np.array([det["Z"], -det["X"], -det["Y"]])
                p_obj_world = rot_cam.apply(p_obj_body) + p_cam
                det["X_w"] = -float(p_obj_world[0])  # flip to match MAVROS frame (mirrors redirect_pose.py)
                det["Y_w"] = -float(p_obj_world[1])
                det["Z_w"] =  float(p_obj_world[2])
                
                # Expand global bounds dynamically
                map_bounds["xmin"] = min(map_bounds["xmin"], det["X_w"] - 2.0)
                map_bounds["xmax"] = max(map_bounds["xmax"], det["X_w"] + 2.0)
                map_bounds["ymin"] = min(map_bounds["ymin"], det["Y_w"] - 2.0)
                map_bounds["ymax"] = max(map_bounds["ymax"], det["Y_w"] + 2.0)
                
                # -------------------------------------------------------------
                # Track Association: Greedy Bipartite Matching
                # -------------------------------------------------------------
            distances = []
            for d_idx, det in enumerate(detections):
                # We use the smoothed kf_x state for robust matching
                for t_idx, t in enumerate(tracks):
                    if t.label == det["label_class"]:
                        dist = np.sqrt((det["X_w"] - t.kf_x)**2 + (det["Y_w"] - t.kf_y)**2 + (det["Z_w"] - t.kf_z)**2)
                        if dist < 2.0:  # Increased match tolerance to 2.0m for noise
                            distances.append((dist, d_idx, t_idx))
            
            distances.sort(key=lambda x: x[0])  # Sort by closest first
            
            matched_d_idxs = set()
            matched_t_idxs = set()
            
            # Map detections to unique tracks
            for dist, d_idx, t_idx in distances:
                if d_idx not in matched_d_idxs and t_idx not in matched_t_idxs:
                    matched_d_idxs.add(d_idx)
                    matched_t_idxs.add(t_idx)
                    det = detections[d_idx]
                    tracks[t_idx].update(det["X_w"], det["Y_w"], det["Z_w"], curr_time)
            
            # Spawn new tracks for completely unmatched detections (with 3D NMS)
            for d_idx, det in enumerate(detections):
                if d_idx not in matched_d_idxs:
                    # 3D NMS check: is this detection super close to an existing track anyway?
                    # (this happens when YOLO outputs 2 boxes for 1 object in the exact same frame)
                    too_close = False
                    for t in tracks:
                        if t.label == det["label_class"]:
                            dist = np.sqrt((det["X_w"] - t.kf_x)**2 + (det["Y_w"] - t.kf_y)**2 + (det["Z_w"] - t.kf_z)**2)
                            if dist < 2.0:
                                too_close = True
                                break
                    if not too_close:
                        tracks.append(Track(det["label_class"], det["X_w"], det["Y_w"], det["Z_w"], curr_time))

            # Glob (Merge) any duplicate tracks that drift too close to each other
            merged_tracks = []
            for t in tracks:
                merged = False
                for mt in merged_tracks:
                    if t.label == mt.label:
                        dist = np.sqrt((t.kf_x - mt.kf_x)**2 + (t.kf_y - mt.kf_y)**2 + (t.kf_z - mt.kf_z)**2)
                        if dist < 2.0:  # 2.0 meter merge radius
                            # Blend their states
                            mt.kf_x = (mt.kf_x + t.kf_x) / 2.0
                            mt.kf_y = (mt.kf_y + t.kf_y) / 2.0
                            mt.kf_z = (mt.kf_z + t.kf_z) / 2.0
                            if t.history[0][3] < mt.history[0][3]: # keep earliest first_seen
                                mt.history.insert(0, t.history[0])
                            mt.last_ts = max(mt.last_ts, t.last_ts)
                            # Or operator for confirmed state
                            mt.confirmed = mt.confirmed or t.confirmed
                            merged = True
                            break
                if not merged:
                    merged_tracks.append(t)
            tracks = merged_tracks

            # Prune unconfirmed ghost tracks unseen for 1.0 second
            alive_tracks = []
            for t in tracks:
                if t.confirmed or (curr_time - t.last_ts < 1.0):
                    alive_tracks.append(t)
            tracks = alive_tracks
            
            # Print
            confirmed_tracks = [t for t in tracks if t.confirmed]
            print(
                f"[{received:>6}] ts={sec}_{nanosec:09d} | "
                f"pose=({pose['x']:+.2f},{pose['y']:+.2f},{pose['z']:+.2f}) | "
                f"{len(detections)} detection(s) -> {len(confirmed_tracks)} Confirmed Tracks"
            )
            for i, t in enumerate(confirmed_tracks):
                print(f"         {t.label}_{i:<12} World XYZ=({t.kf_x:+.3f}, {t.kf_y:+.3f}, {t.kf_z:+.3f})m")

            # Send semantic map
            if sender is not None and detections:
                sender.send({det["label"]: [det["X_w"], det["Y_w"], det["Z_w"]]
                             for det in detections})

            # Display
            if args.show:
                annotated = draw_detections(cam_img, detections)
                disp_bgr  = disparity_colormap(disp_raw, (annotated.shape[1], annotated.shape[0]))
                cv2.imshow("YOLO 3-D Detector  [q=quit]", np.hstack([annotated, disp_bgr]))
                
                # Plot world frame BEV
                ax_bev.cla()
                ax_bev.set_title("BEV World Map (X-Y)")
                ax_bev.set_xlabel("X (m)")
                ax_bev.set_ylabel("Y (m)")
                
                # Plot camera trajectory
                if traj_x:
                    ax_bev.plot(traj_x, traj_y, 'r-', alpha=0.5, label='Drone Trajectory')
                
                # Plot current drone pose as a rotated arrow
                # Flipping the arrow 180 degrees per request (+X in camera body frame)
                fwd_world = rot_cam.apply(np.array([1.0, 0.0, 0.0]))
                mag = 0.5  # half-meter arrow length
                ax_bev.arrow(p_cam[0], p_cam[1], fwd_world[0]*mag, fwd_world[1]*mag, 
                             head_width=0.3, head_length=0.3, fc='r', ec='r', zorder=5, label='Current Drone')
                ax_bev.scatter(p_cam[0], p_cam[1], c='k', marker='o', s=20, zorder=6) # Center dot
                
                # Plot tracks
                for t in tracks:
                    if t.confirmed:
                        ax_bev.scatter(t.kf_x, t.kf_y, c='b', marker='s', s=80, zorder=4)
                        ax_bev.text(t.kf_x, t.kf_y + 0.1, f"{t.label}", size=10, weight='bold', color='blue', ha='center')
                    else:
                        ax_bev.scatter(t.kf_x, t.kf_y, c='gray', marker='o', s=30, alpha=0.5, zorder=3)
                
                ax_bev.legend(loc='lower left', prop={'size': 8})
                ax_bev.grid(True)
                
                # Expand limits to include drone trajectory
                if traj_x:
                    map_bounds["xmin"] = min(map_bounds["xmin"], min(traj_x) - 2.0)
                    map_bounds["xmax"] = max(map_bounds["xmax"], max(traj_x) + 2.0)
                    map_bounds["ymin"] = min(map_bounds["ymin"], min(traj_y) - 2.0)
                    map_bounds["ymax"] = max(map_bounds["ymax"], max(traj_y) + 2.0)
                
                # Show full global map
                ax_bev.set_xlim([map_bounds["xmin"], map_bounds["xmax"]])
                ax_bev.set_ylim([map_bounds["ymin"], map_bounds["ymax"]])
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
