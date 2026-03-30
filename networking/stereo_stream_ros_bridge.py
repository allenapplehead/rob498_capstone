#!/usr/bin/env python3
"""
stereo_stream_ros_bridge.py
==============================
Lightweight ZMQ-to-ROS republisher for incoming stereo packets.

This node intentionally does NOT run FoundationStereo inference. It only
re-publishes data from the ZMQ stream so another node (for example
foundation_stereo_ros) can handle inference and downstream outputs.

Published topics:
    /camera/left/image_rect   (sensor_msgs/Image, bgr8)
    /camera/right/image_rect  (sensor_msgs/Image, bgr8)
    /camera/pose/sample       (nav_msgs/Odometry)

Expected msgpack payload per frame:
{
  "ts":   [sec, nanosec],
  "pose": {"x","y","z","qx","qy","qz","qw"},
  "left": <bytes: JPEG>,
  "right": <bytes: JPEG>
}
"""

from __future__ import annotations

import argparse
import os
import sys

import cv2
import msgpack
import numpy as np
import rclpy
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Image
import zmq

# ---------------------------------------------------------------------------
# Make foundation_stereo_ros importable (sibling directory)
# ---------------------------------------------------------------------------
_HERE    = os.path.dirname(os.path.abspath(__file__))
_FS_ROOT = os.path.abspath(os.path.join(_HERE, "..", "..", "foundation_stereo_ros"))
if _FS_ROOT not in sys.path:
    sys.path.insert(0, _FS_ROOT)

# yolo_3d_core lives next to this file
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from yolo_3d_core import decode_image  # noqa: E402  JPEG bytes → BGR ndarray

# ---------------------------------------------------------------------------
# Helper: JPEG bytes → RGB ndarray (as expected by Foundation Stereo)
# ---------------------------------------------------------------------------

def _jpeg_to_rgb(data: bytes) -> np.ndarray:
    bgr = decode_image(data)
    if bgr.ndim == 2:
        bgr = cv2.cvtColor(bgr, cv2.COLOR_GRAY2BGR)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


# ---------------------------------------------------------------------------
# Helper: build a ROS2 Image message from a numpy array (no cv_bridge)
# ---------------------------------------------------------------------------

def _np_to_image_msg(arr: np.ndarray, stamp, frame_id: str, encoding: str) -> Image:
    msg = Image()
    msg.header.stamp    = stamp
    msg.header.frame_id = frame_id
    msg.height = arr.shape[0]
    msg.width  = arr.shape[1]
    msg.encoding = encoding
    msg.is_bigendian = False
    if encoding == "bgr8":
        msg.step = arr.shape[1] * 3
        msg.data = arr.astype(np.uint8).tobytes()
    elif encoding == "32fc1":
        msg.step = arr.shape[1] * 4
        msg.data = arr.astype(np.float32).tobytes()
    else:
        raise ValueError(f"Unsupported encoding: {encoding}")
    return msg


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="ZMQ stereo receiver → ROS2 republisher (left/right images + pose)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    # ZMQ
    p.add_argument("--host",   default="localhost",
                   help="Drone host to pull frames from")
    p.add_argument("--port",   type=int, default=5555,
                   help="ZMQ PULL port (matches stream_synced_images.py PUSH port)")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()

    # --- ZMQ PULL socket ---
    ctx  = zmq.Context()
    sock = ctx.socket(zmq.PULL)
    sock.setsockopt(zmq.RCVHWM, 2)   # keep only 2 freshest frames
    sock.setsockopt(zmq.LINGER, 0)
    sock.connect(f"tcp://{args.host}:{args.port}")
    print(f"ZMQ PULL connected to tcp://{args.host}:{args.port}")

    # --- ROS2 publishers ---
    rclpy.init()
    node = rclpy.create_node("stereo_stream_ros_bridge")
    pub_left   = node.create_publisher(Image,       "/camera/left/image_rect", 10)
    pub_right  = node.create_publisher(Image,       "/camera/right/image_rect", 10)
    pub_pose   = node.create_publisher(Odometry,    "/camera/pose/sample",      10)

    print("Publishing to /camera/left/image_rect, /camera/right/image_rect, /camera/pose/sample")
    print("Waiting for frames…  (Ctrl-C to stop)\n")

    received = 0
    try:
        while rclpy.ok():
            try:
                raw = sock.recv()
            except zmq.ZMQError as exc:
                print(f"ZMQ error: {exc}", flush=True)
                break

            try:
                frame = msgpack.unpackb(raw, raw=False)
                sec, nanosec = frame["ts"]
                pose_dict    = frame["pose"]
                left_rgb  = _jpeg_to_rgb(frame["left"])
                right_rgb = _jpeg_to_rgb(frame["right"])
            except Exception as exc:
                print(f"  WARNING: frame decode error: {exc}", flush=True)
                rclpy.spin_once(node, timeout_sec=0)
                continue

            received += 1

            # Build ROS2 stamp
            stamp = rclpy.time.Time(seconds=sec, nanoseconds=nanosec).to_msg()

            # 1. Left image (BGR)
            left_bgr = cv2.cvtColor(left_rgb, cv2.COLOR_RGB2BGR)
            pub_left.publish(_np_to_image_msg(left_bgr, stamp, "camera_left", "bgr8"))

            # 2. Right image (BGR)
            right_bgr = cv2.cvtColor(right_rgb, cv2.COLOR_RGB2BGR)
            pub_right.publish(_np_to_image_msg(right_bgr, stamp, "camera_right", "bgr8"))

            # 3. Camera pose (Odometry)
            odom = Odometry()
            odom.header.stamp    = stamp
            odom.header.frame_id = "odom"
            odom.child_frame_id  = "camera_left"
            odom.pose.pose.position.x    = pose_dict["x"]
            odom.pose.pose.position.y    = pose_dict["y"]
            odom.pose.pose.position.z    = pose_dict["z"]
            odom.pose.pose.orientation.x = pose_dict["qx"]
            odom.pose.pose.orientation.y = pose_dict["qy"]
            odom.pose.pose.orientation.z = pose_dict["qz"]
            odom.pose.pose.orientation.w = pose_dict["qw"]
            pub_pose.publish(odom)

            print(
                f"[{received:>6}] ts={sec}_{nanosec:09d} | "
                f"pose=({pose_dict['x']:+.2f},{pose_dict['y']:+.2f},{pose_dict['z']:+.2f})"
            )

            # Allow ROS2 to flush events without blocking
            rclpy.spin_once(node, timeout_sec=0)

    except KeyboardInterrupt:
        print(f"\nInterrupted — processed {received} frame(s).")
    finally:
        sock.close()
        ctx.term()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
