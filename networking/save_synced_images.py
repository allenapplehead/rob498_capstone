#!/usr/bin/env python3
"""
ROS2 node that subscribes to time-synchronised rectified stereo images and
disparity, saving N triplets to disk for debugging.

Usage:
    ros2 run jinglers save_synced_images.py --n 20 --out /tmp/synced_debug

The node shuts down automatically after saving N triplets.
"""

import argparse
import os
import sys

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
import message_filters


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def imgmsg_to_cv2(msg: Image) -> np.ndarray:
    """Convert sensor_msgs/Image to OpenCV mat (no cv_bridge dependency)."""
    encoding = msg.encoding.lower()

    if encoding in ("mono8", "8uc1"):
        return np.frombuffer(msg.data, dtype=np.uint8).reshape(
            (msg.height, msg.width)
        )
    elif encoding in ("bgr8", "rgb8", "8uc3"):
        img = np.frombuffer(msg.data, dtype=np.uint8).reshape(
            (msg.height, msg.width, 3)
        )
        if encoding == "rgb8":
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        return img
    elif encoding in ("bgra8", "rgba8", "8uc4"):
        img = np.frombuffer(msg.data, dtype=np.uint8).reshape(
            (msg.height, msg.width, 4)
        )
        if encoding == "rgba8":
            img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGRA)
        return img
    elif encoding in ("mono16", "16uc1"):
        return np.frombuffer(msg.data, dtype=np.uint16).reshape(
            (msg.height, msg.width)
        )
    elif encoding in ("32fc1",):
        return np.frombuffer(msg.data, dtype=np.float32).reshape(
            (msg.height, msg.width)
        )
    else:
        raise ValueError(f"Unsupported encoding: {msg.encoding}")


def normalize_for_vis(img: np.ndarray) -> np.ndarray:
    """Normalize a float/16-bit image to 0-255 uint8 for saving as PNG."""
    if img.dtype == np.uint8:
        return img
    valid = img[img > 0] if img.dtype in (np.float32, np.float64) else img[img > 0]
    if valid.size == 0:
        return np.zeros_like(img, dtype=np.uint8)
    lo, hi = np.percentile(valid, [2, 98])
    normed = np.clip((img.astype(np.float64) - lo) / max(hi - lo, 1e-6), 0, 1)
    return (normed * 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Node
# ---------------------------------------------------------------------------

class SyncedImageSaver(Node):
    def __init__(
        self,
        left_topic: str,
        right_topic: str,
        disparity_topic: str,
        out_dir: str,
        n: int,
        max_sync_slop_s: float,
    ):
        super().__init__("synced_image_saver")
        self.out_dir = out_dir
        self.n = n
        self.saved = 0

        # Create output directories
        for subdir in ("left", "right", "disparity"):
            os.makedirs(os.path.join(out_dir, subdir), exist_ok=True)

        # All three topics are sensor_msgs/Image
        self.sub_left = message_filters.Subscriber(
            self, Image, left_topic
        )
        self.sub_right = message_filters.Subscriber(
            self, Image, right_topic
        )
        self.sub_disp = message_filters.Subscriber(
            self, Image, disparity_topic
        )

        # Approximate time synchroniser
        self.sync = message_filters.ApproximateTimeSynchronizer(
            [self.sub_left, self.sub_right, self.sub_disp],
            queue_size=30,
            slop=max_sync_slop_s,
        )
        self.sync.registerCallback(self.callback)

        self.get_logger().info(
            f"Waiting for synchronised messages on:\n"
            f"  left:      {left_topic}\n"
            f"  right:     {right_topic}\n"
            f"  disparity: {disparity_topic}\n"
            f"  saving {n} triplets to {out_dir}"
        )

    def callback(
        self,
        left_msg: Image,
        right_msg: Image,
        disp_msg: Image,
    ):
        if self.saved >= self.n:
            return

        ts = left_msg.header.stamp
        stamp_str = f"{ts.sec}_{ts.nanosec:09d}"

        # Convert
        left_img = imgmsg_to_cv2(left_msg)
        right_img = imgmsg_to_cv2(right_msg)
        disp_img = imgmsg_to_cv2(disp_msg)

        stem = f"{self.saved:06d}_{stamp_str}"

        # Save left & right as PNG
        cv2.imwrite(os.path.join(self.out_dir, "left", stem + ".png"), left_img)
        cv2.imwrite(os.path.join(self.out_dir, "right", stem + ".png"), right_img)

        # Save disparity: raw .npy + normalised PNG for quick viewing
        if disp_img.dtype != np.uint8:
            np.save(
                os.path.join(self.out_dir, "disparity", stem + ".npy"), disp_img
            )
        disp_vis = normalize_for_vis(disp_img)
        cv2.imwrite(
            os.path.join(self.out_dir, "disparity", stem + ".png"), disp_vis
        )

        self.saved += 1
        self.get_logger().info(
            f"[{self.saved:>4}/{self.n}] saved triplet  ts={stamp_str}"
        )

        if self.saved >= self.n:
            self.get_logger().info(
                f"Done — saved {self.saved} triplet(s) to '{self.out_dir}'"
            )
            raise SystemExit(0)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Save N time-synced stereo + disparity images to disk.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--n", type=int, default=10, help="Number of triplets to save"
    )
    parser.add_argument(
        "--left",
        default="/camera/fisheye1/image_raw/rectified",
        help="Left rectified image topic",
    )
    parser.add_argument(
        "--right",
        default="/camera/fisheye2/image_raw/rectified",
        help="Right rectified image topic",
    )
    parser.add_argument(
        "--disparity",
        default="/disparity",
        help="Disparity topic",
    )
    parser.add_argument(
        "--out",
        default="./synced_debug",
        help="Output directory",
    )
    parser.add_argument(
        "--slop",
        type=float,
        default=0.01,
        help="Max time difference (seconds) for synchronisation",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rclpy.init()
    node = SyncedImageSaver(
        left_topic=args.left,
        right_topic=args.right,
        disparity_topic=args.disparity,
        out_dir=args.out,
        n=args.n,
        max_sync_slop_s=args.slop,
    )
    try:
        rclpy.spin(node)
    except SystemExit:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
