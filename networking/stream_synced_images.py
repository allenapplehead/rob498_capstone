#!/usr/bin/env python3
"""
ROS2 node that streams time-synced rectified stereo images, disparity, and
camera pose over ZMQ (PUSH socket) using msgpack serialisation.

Wire format (msgpack dict per frame):
  {
    "ts":                   [sec: int, nanosec: int],
    "pose":                 {"x","y","z","qx","qy","qz","qw"},  # latest /camera/pose/sample
    "left":                 <bytes: JPEG>,
    "right":                <bytes: JPEG>,
    "disparity":            <bytes: zlib-compressed float32 little-endian array>,
    "disparity_shape":      [height: int, width: int],
    "disparity_compressed": True,
  }

  The float32 disparity preserves metric values for accurate 3-D estimation.

Usage (inside Docker / ROS2 environment):
    ros2 run jinglers stream_synced_images.py --host 0.0.0.0 --port 5555
"""

from __future__ import annotations

import argparse
import sys
import zlib

import cv2
import msgpack
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from nav_msgs.msg import Odometry
import message_filters
import zmq


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def imgmsg_to_cv2(msg: Image) -> np.ndarray:
    """Convert sensor_msgs/Image to OpenCV mat (no cv_bridge dependency)."""
    encoding = msg.encoding.lower()
    if encoding in ("mono8", "8uc1"):
        return np.frombuffer(msg.data, dtype=np.uint8).reshape((msg.height, msg.width))
    elif encoding in ("bgr8", "rgb8", "8uc3"):
        img = np.frombuffer(msg.data, dtype=np.uint8).reshape((msg.height, msg.width, 3))
        if encoding == "rgb8":
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        return img
    elif encoding in ("mono16", "16uc1"):
        return np.frombuffer(msg.data, dtype=np.uint16).reshape((msg.height, msg.width))
    elif encoding in ("32fc1",):
        return np.frombuffer(msg.data, dtype=np.float32).reshape((msg.height, msg.width))
    else:
        raise ValueError(f"Unsupported encoding: {msg.encoding}")


def encode_disparity_compressed(img: np.ndarray) -> tuple[bytes, list[int]]:
    """zlib-compress disparity as float32 bytes; return (compressed_bytes, [h, w])."""
    arr = img.astype(np.float32)
    return zlib.compress(arr.tobytes(), level=1), list(arr.shape[:2])


def encode_jpeg(img: np.ndarray, quality: int) -> bytes:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return buf.tobytes()


def encode_png(img: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise RuntimeError("PNG encoding failed")
    return buf.tobytes()


# ---------------------------------------------------------------------------
# Node
# ---------------------------------------------------------------------------

class StreamSyncedImages(Node):
    def __init__(
        self,
        left_topic: str,
        right_topic: str,
        disparity_topic: str,
        pose_topic: str,
        zmq_host: str,
        zmq_port: int,
        jpeg_quality: int,
        max_sync_slop_s: float,
        subsample: int,
    ):
        super().__init__("stream_synced_images")

        self.jpeg_quality = jpeg_quality
        self.frame_count = 0
        self._subsample = subsample
        self._sync_count = 0

        # Latest pose (updated independently — T265 publishes at a different rate)
        self._latest_pose: dict = {
            "x": 0.0, "y": 0.0, "z": 0.0,
            "qx": 0.0, "qy": 0.0, "qz": 0.0, "qw": 1.0,
        }
        self._received_first_pose = False

        # ZMQ setup
        self._ctx = zmq.Context()
        self._sock = self._ctx.socket(zmq.PUSH)
        self._sock.setsockopt(zmq.SNDHWM, 2)          # drop old frames rather than blocking
        self._sock.setsockopt(zmq.LINGER, 0)
        self._sock.bind(f"tcp://{zmq_host}:{zmq_port}")
        self.get_logger().info(f"ZMQ PUSH socket bound to tcp://{zmq_host}:{zmq_port}")

        # Subscribe to pose topic with ALL possible QoS profiles 
        # (ROS 2 quietly drops messages if the subscriber QoS is less reliable than the publisher, or mismatched durability)
        from rclpy.qos import qos_profile_sensor_data, qos_profile_system_default
        self.create_subscription(Odometry, pose_topic, self._pose_cb, 10)
        self.create_subscription(Odometry, pose_topic, self._pose_cb, qos_profile_sensor_data)
        self.create_subscription(Odometry, pose_topic, self._pose_cb, qos_profile_system_default)

        # Image subscribers + approx-time sync
        self._sub_left  = message_filters.Subscriber(self, Image, left_topic)
        self._sub_right = message_filters.Subscriber(self, Image, right_topic)
        self._sub_disp  = message_filters.Subscriber(self, Image, disparity_topic)

        self._sync = message_filters.ApproximateTimeSynchronizer(
            [self._sub_left, self._sub_right, self._sub_disp],
            queue_size=30,
            slop=max_sync_slop_s,
        )
        self._sync.registerCallback(self._image_cb)

        self.get_logger().info(
            f"Streaming from:\n"
            f"  left:      {left_topic}\n"
            f"  right:     {right_topic}\n"
            f"  disparity: {disparity_topic}\n"
            f"  pose:      {pose_topic}"
        )

    # ------------------------------------------------------------------

    def _pose_cb(self, msg: Odometry) -> None:
        if not self._received_first_pose:
            print(f">>>> SUCCESS: Received first Odometry pose message on {msg.header.frame_id}! <<<<", flush=True)
            self._received_first_pose = True

        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        self._latest_pose = {
            "x":  p.x, "y":  p.y, "z":  p.z,
            "qx": q.x, "qy": q.y, "qz": q.z, "qw": q.w,
        }

    def _image_cb(
        self,
        left_msg:  Image,
        right_msg: Image,
        disp_msg:  Image,
    ) -> None:
        self._sync_count += 1
        if self._sync_count % self._subsample != 0:
            return

        ts = left_msg.header.stamp

        try:
            left_cv  = imgmsg_to_cv2(left_msg)
            right_cv = imgmsg_to_cv2(right_msg)
            disp_cv  = imgmsg_to_cv2(disp_msg)
        except Exception as e:
            self.get_logger().error(f"Image conversion error: {e}")
            return

        # Encode
        left_bytes              = encode_jpeg(left_cv,  self.jpeg_quality)
        right_bytes             = encode_jpeg(right_cv, self.jpeg_quality)
        disp_bytes, disp_shape  = encode_disparity_compressed(disp_cv)

        payload = {
            "ts":                   [ts.sec, ts.nanosec],
            "pose":                 self._latest_pose.copy(),
            "left":                 left_bytes,
            "right":                right_bytes,
            "disparity":            disp_bytes,
            "disparity_shape":      disp_shape,
            "disparity_compressed": True,
        }

        try:
            self._sock.send(msgpack.packb(payload, use_bin_type=True), zmq.NOBLOCK)
        except zmq.Again:
            self.get_logger().warn("ZMQ send buffer full — frame dropped")
            return

        self.frame_count += 1
        self.get_logger().info(
            f"[{self.frame_count:>6}] streamed frame ts={ts.sec}_{ts.nanosec:09d}"
        )

    def destroy_node(self) -> None:
        self._sock.close()
        self._ctx.term()
        super().destroy_node()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stream time-synced stereo + disparity + pose over ZMQ.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--host",     default="0.0.0.0",           help="ZMQ bind host")
    parser.add_argument("--port",     type=int, default=5555,       help="ZMQ port")
    parser.add_argument("--left",     default="/camera/fisheye1/image_raw/rectified")
    parser.add_argument("--right",    default="/camera/fisheye2/image_raw/rectified")
    parser.add_argument("--disparity",default="/disparity")
    parser.add_argument("--pose",     default="/camera/pose/sample", help="Odometry pose topic")
    parser.add_argument("--jpeg-quality", type=int, default=80,     help="JPEG quality 1-100")
    parser.add_argument("--slop",     type=float, default=0.01,     help="Sync slop (seconds)")
    parser.add_argument("--subsample", type=int, default=1,         help="Send every Nth synced frame (1=all, 2=every other, etc.)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rclpy.init()
    node = StreamSyncedImages(
        left_topic=args.left,
        right_topic=args.right,
        disparity_topic=args.disparity,
        pose_topic=args.pose,
        zmq_host=args.host,
        zmq_port=args.port,
        jpeg_quality=args.jpeg_quality,
        max_sync_slop_s=args.slop,
        subsample=args.subsample,
    )
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
