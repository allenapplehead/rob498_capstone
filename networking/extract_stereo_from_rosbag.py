#!/usr/bin/env python3
"""
Extract paired stereo images from a ROS 2 bag and save the first N pairs to disk.

Topics (defaults):
  - /camera/fisheye1/image_raw/rectified
  - /camera/fisheye2/image_raw/rectified

Output layout:
  out_dir/
    left/000000.jpg
    right/000000.jpg
    manifest.json
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from typing import List

import cv2
import numpy as np
from rclpy.serialization import deserialize_message
from rosbag2_py import ConverterOptions, SequentialReader, StorageOptions
from rosidl_runtime_py.utilities import get_message


@dataclass
class Frame:
    stamp_ns: int
    image: np.ndarray


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract first N stereo image pairs from a ROS 2 bag.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("bag", help="Path to rosbag directory")
    parser.add_argument("--left-topic", default="/camera/fisheye1/image_raw/rectified")
    parser.add_argument("--right-topic", default="/camera/fisheye2/image_raw/rectified")
    parser.add_argument("--num", type=int, default=30, help="Number of stereo pairs to save")
    parser.add_argument("--out", default="./stereo_samples", help="Output directory")
    parser.add_argument("--height", type=int, default=400, help="Output image height")
    parser.add_argument("--width", type=int, default=488, help="Output image width")
    parser.add_argument("--jpeg-quality", type=int, default=95, help="JPEG quality for saved images")
    return parser.parse_args()


def imgmsg_to_bgr(msg) -> np.ndarray:
    encoding = msg.encoding.lower()

    if encoding in ("mono8", "8uc1"):
        mono = np.frombuffer(msg.data, dtype=np.uint8).reshape((msg.height, msg.width))
        return cv2.cvtColor(mono, cv2.COLOR_GRAY2BGR)

    if encoding in ("bgr8", "8uc3"):
        return np.frombuffer(msg.data, dtype=np.uint8).reshape((msg.height, msg.width, 3)).copy()

    if encoding == "rgb8":
        rgb = np.frombuffer(msg.data, dtype=np.uint8).reshape((msg.height, msg.width, 3))
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    if encoding in ("bgra8", "8uc4"):
        bgra = np.frombuffer(msg.data, dtype=np.uint8).reshape((msg.height, msg.width, 4))
        return cv2.cvtColor(bgra, cv2.COLOR_BGRA2BGR)

    if encoding == "rgba8":
        rgba = np.frombuffer(msg.data, dtype=np.uint8).reshape((msg.height, msg.width, 4))
        return cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR)

    raise ValueError(f"Unsupported encoding: {msg.encoding}")


def open_reader(bag_path: str) -> SequentialReader:
    reader = SequentialReader()
    storage_options = StorageOptions(uri=bag_path, storage_id="sqlite3")
    converter_options = ConverterOptions(input_serialization_format="cdr", output_serialization_format="cdr")
    reader.open(storage_options, converter_options)
    return reader


def save_pairs(left_frames: List[Frame], right_frames: List[Frame], out_dir: str, height: int, width: int, jpeg_quality: int) -> int:
    count = min(len(left_frames), len(right_frames))
    os.makedirs(os.path.join(out_dir, "left"), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "right"), exist_ok=True)

    manifest = {
        "count": count,
        "height": height,
        "width": width,
        "format": "jpg",
        "pairs": [],
    }

    for i in range(count):
        left = left_frames[i].image
        right = right_frames[i].image

        if (left.shape[0], left.shape[1]) != (height, width):
            left = cv2.resize(left, (width, height), interpolation=cv2.INTER_LINEAR)
        if (right.shape[0], right.shape[1]) != (height, width):
            right = cv2.resize(right, (width, height), interpolation=cv2.INTER_LINEAR)

        name = f"{i:06d}.jpg"
        left_path = os.path.join(out_dir, "left", name)
        right_path = os.path.join(out_dir, "right", name)

        ok_l, _ = cv2.imencode(".jpg", left, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
        ok_r, _ = cv2.imencode(".jpg", right, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
        if not (ok_l and ok_r):
            raise RuntimeError(f"Failed JPEG encode for pair index {i}")

        cv2.imwrite(left_path, left, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
        cv2.imwrite(right_path, right, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])

        manifest["pairs"].append(
            {
                "index": i,
                "left": f"left/{name}",
                "right": f"right/{name}",
                "left_stamp_ns": left_frames[i].stamp_ns,
                "right_stamp_ns": right_frames[i].stamp_ns,
            }
        )

    with open(os.path.join(out_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    return count


def main() -> None:
    args = parse_args()
    if args.num <= 0:
        raise RuntimeError("--num must be > 0")

    reader = open_reader(args.bag)
    topics = {info.name: info.type for info in reader.get_all_topics_and_types()}

    if args.left_topic not in topics:
        raise RuntimeError(f"Left topic not found in bag: {args.left_topic}")
    if args.right_topic not in topics:
        raise RuntimeError(f"Right topic not found in bag: {args.right_topic}")

    left_type = get_message(topics[args.left_topic])
    right_type = get_message(topics[args.right_topic])

    left_frames: List[Frame] = []
    right_frames: List[Frame] = []

    target_count = args.num
    while reader.has_next() and (len(left_frames) < target_count or len(right_frames) < target_count):
        topic, data, stamp_ns = reader.read_next()

        if topic == args.left_topic and len(left_frames) < target_count:
            msg = deserialize_message(data, left_type)
            left_frames.append(Frame(stamp_ns=stamp_ns, image=imgmsg_to_bgr(msg)))
        elif topic == args.right_topic and len(right_frames) < target_count:
            msg = deserialize_message(data, right_type)
            right_frames.append(Frame(stamp_ns=stamp_ns, image=imgmsg_to_bgr(msg)))

    saved = save_pairs(
        left_frames=left_frames,
        right_frames=right_frames,
        out_dir=args.out,
        height=args.height,
        width=args.width,
        jpeg_quality=args.jpeg_quality,
    )

    print(f"Saved {saved} stereo pairs to: {args.out}")
    if saved < args.num:
        print(
            f"WARNING: Requested {args.num} pairs but only found left={len(left_frames)} right={len(right_frames)}"
        )


if __name__ == "__main__":
    main()
