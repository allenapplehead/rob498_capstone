#!/usr/bin/env python3
"""
ROS2 node that streams time-synced rectified stereo images and camera pose
over ZMQ (PUSH socket) using msgpack serialisation.

Disparity is no longer sent — it is computed on the laptop using Foundation
Stereo (stereo_stream_ros_bridge.py).

Wire format (msgpack dict per frame):
  {
    "ts":    [sec: int, nanosec: int],
    "pose":  {"x","y","z","qx","qy","qz","qw"},  # latest /camera/pose/sample
    "left":  <bytes: JPEG>,
    "right": <bytes: JPEG>,
  }

Usage (inside Docker / ROS2 environment):
    ros2 run jinglers stream_synced_images.py --host 0.0.0.0 --port 5555
"""

from __future__ import annotations

import argparse
import collections
import sys

import cv2
import msgpack
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from geometry_msgs.msg import PoseStamped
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


def encode_jpeg(img: np.ndarray, quality: int) -> bytes:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return buf.tobytes()


# ---------------------------------------------------------------------------
# Node
# ---------------------------------------------------------------------------

class StreamSyncedImages(Node):
    def __init__(
        self,
        left_topic: str,
        right_topic: str,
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

        # Flag to flip yaw 180 degrees if we are using the mavros vision pose
        # self._apply_yaw_flip = (pose_topic == "/mavros/vision_pose/pose")
        self._apply_yaw_flip = False

        # Pose buffer: deque of (timestamp_ns: int, pose: dict) sorted by time.
        # Keeps the last N poses so we can find the closest one to an image stamp.
        self._pose_buffer: collections.deque = collections.deque(maxlen=200)
        self._received_first_pose = False

        # ZMQ setup
        self._ctx = zmq.Context()
        self._sock = self._ctx.socket(zmq.PUSH)
        self._sock.setsockopt(zmq.SNDHWM, 2)          # drop old frames rather than blocking
        self._sock.setsockopt(zmq.LINGER, 0)
        self._sock.bind(f"tcp://{zmq_host}:{zmq_port}")
        self.get_logger().info(f"ZMQ PUSH socket bound to tcp://{zmq_host}:{zmq_port}")

        # Subscribe to pose topic with ALL possible QoS profiles
        from rclpy.qos import qos_profile_sensor_data, qos_profile_system_default
        self.create_subscription(PoseStamped, pose_topic, self._pose_cb, 10)
        self.create_subscription(PoseStamped, pose_topic, self._pose_cb, qos_profile_sensor_data)
        self.create_subscription(PoseStamped, pose_topic, self._pose_cb, qos_profile_system_default)

        # Image subscribers + approx-time sync (left + right only; no disparity)
        self._sub_left  = message_filters.Subscriber(self, Image, left_topic)
        self._sub_right = message_filters.Subscriber(self, Image, right_topic)

        self._sync = message_filters.ApproximateTimeSynchronizer(
            [self._sub_left, self._sub_right],
            queue_size=30,
            slop=max_sync_slop_s,
        )
        self._sync.registerCallback(self._image_cb)

        self.get_logger().info(
            f"Streaming from:\n"
            f"  left:  {left_topic}\n"
            f"  right: {right_topic}\n"
            f"  pose:  {pose_topic}"
        )
        
        if self._apply_yaw_flip:
            self.get_logger().warn("Applying 180-degree yaw flip for /mavros/vision_pose/pose")

    # ------------------------------------------------------------------

    def _pose_cb(self, msg: PoseStamped) -> None:
        if not self._received_first_pose:
            print(f">>>> SUCCESS: Received first Pose message on {msg.header.frame_id}! <<<<", flush=True)
            self._received_first_pose = True

        x, y, z = msg.pose.position.x, msg.pose.position.y, msg.pose.position.z
        qx, qy, qz, qw = msg.pose.orientation.x, msg.pose.orientation.y, msg.pose.orientation.z, msg.pose.orientation.w

        if self._apply_yaw_flip:
            # Apply 180-degree rotation around the Z-axis (Yaw)
            # 1. Flip position coordinates (X and Y invert across the origin)
            # Remove the `-` signs here if you ONLY want to rotate the camera orientation, not its position.
            x, y = -x, -y
            
            # 2. Multiply quaternion by q_rot = [0, 0, 1, 0] (x, y, z, w format for a 180 deg Z rotation)
            # Resulting math: q_new = q_rot * q_orig
            qx, qy, qz, qw = -qy, qx, qw, -qz

        pose_ts_ns = (msg.header.stamp.sec * 1_000_000_000 +
                      msg.header.stamp.nanosec)
        self._pose_buffer.append((
            pose_ts_ns,
            {"x": x, "y": y, "z": z,
             "qx": qx, "qy": qy, "qz": qz, "qw": qw},
        ))

    def _image_cb(
        self,
        left_msg:  Image,
        right_msg: Image,
    ) -> None:
        self._sync_count += 1
        if self._sync_count % self._subsample != 0:
            return

        ts = left_msg.header.stamp
        img_ts_ns = ts.sec * 1_000_000_000 + ts.nanosec

        if not self._pose_buffer:
            self.get_logger().warn("No pose received yet — skipping frame")
            return

        # Find the buffered pose whose timestamp is closest to the image stamp.
        best_pose = min(self._pose_buffer, key=lambda entry: abs(entry[0] - img_ts_ns))[1]

        try:
            left_cv  = imgmsg_to_cv2(left_msg)
            right_cv = imgmsg_to_cv2(right_msg)
        except Exception as e:
            self.get_logger().error(f"Image conversion error: {e}")
            return

        left_bytes  = encode_jpeg(left_cv,  self.jpeg_quality)
        right_bytes = encode_jpeg(right_cv, self.jpeg_quality)

        payload = {
            "ts":   [ts.sec, ts.nanosec],
            "pose": best_pose.copy(),
            "left": left_bytes,
            "right": right_bytes,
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
        description="Stream time-synced stereo images + pose over ZMQ.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--host",     default="0.0.0.0",           help="ZMQ bind host")
    parser.add_argument("--port",     type=int, default=5555,      help="ZMQ port")
    parser.add_argument("--left",     default="/camera/fisheye1/image_raw/rectified")
    parser.add_argument("--right",    default="/camera/fisheye2/image_raw/rectified")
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