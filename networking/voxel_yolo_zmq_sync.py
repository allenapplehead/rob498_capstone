#!/usr/bin/env python3
"""
voxel_yolo_zmq_sync.py
======================
ROS2 node that synchronizes voxel map centres and YOLO detections,
then publishes them over ZMQ for remote consumption.

Subscribes to:
    /voxel_centres  (geometry_msgs/PoseArray)         — voxel map obstacle centres
    /semantic_map   (jinglers/SemanticDetections)  — YOLO detections with timestamp

Publishes (over ZMQ PUSH socket):
    Combined payload with both voxel data and detections

Wire format (msgpack dict per frame):
  {
    "ts":           [sec: int, nanosec: int],
    "voxel_centres": [{"x": float, "y": float, "z": float}, ...],
    "detections":    [{"label": str, "x": float, "y": float, "z": float}, ...],
  }

Usage:
    ros2 run jinglers voxel_yolo_zmq_sync.py --host 192.168.191.99 --port 5556
"""

import argparse
import sys

import msgpack
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseArray
from jinglers.msg import SemanticDetections
import message_filters
import zmq


class VoxelYoloZmqSync(Node):
    def __init__(
        self,
        voxel_topic: str,
        semantic_topic: str,
        zmq_host: str,
        zmq_port: int,
        max_sync_slop_s: float,
    ):
        super().__init__("voxel_yolo_zmq_sync")

        self.frame_count = 0
        self._sync_count = 0

        # ZMQ setup: sender connects to remote PULL receiver.
        self._ctx = zmq.Context()
        self._sock = self._ctx.socket(zmq.PUSH)
        self._sock.setsockopt(zmq.SNDHWM, 2)          # drop old frames rather than blocking
        self._sock.setsockopt(zmq.LINGER, 0)
        endpoint = f"tcp://{zmq_host}:{zmq_port}"
        try:
            self._sock.connect(endpoint)
        except zmq.ZMQError as exc:
            raise RuntimeError(
                f"Failed to connect ZMQ PUSH socket to {endpoint}. "
                "Set --host to the receiver machine IP (not 0.0.0.0)."
            ) from exc
        self.get_logger().info(f"ZMQ PUSH socket connected to {endpoint}")

        # Setup message synchronizer for voxel centres and semantic map
        self._sub_voxel = message_filters.Subscriber(
            self, PoseArray, voxel_topic
        )
        self._sub_semantic = message_filters.Subscriber(
            self, SemanticDetections, semantic_topic
        )

        self._sync = message_filters.ApproximateTimeSynchronizer(
            [self._sub_voxel, self._sub_semantic],
            queue_size=30,
            slop=max_sync_slop_s,
        )
        self._sync.registerCallback(self._sync_cb)

        self.get_logger().info(
            f"Syncing:\n"
            f"  voxel_centres: {voxel_topic}\n"
            f"  semantic_map:  {semantic_topic}\n"
            f"  ZMQ output:    tcp://{zmq_host}:{zmq_port}"
        )

    def _sync_cb(
        self,
        voxel_msg: PoseArray,
        semantic_msg: SemanticDetections,
    ) -> None:
        """Callback when voxel and semantic messages are time-synchronized."""
        self._sync_count += 1

        # Use voxel_centres timestamp (typically more reliable)
        ts = voxel_msg.header.stamp

        # Convert voxel centres to list of dicts
        voxel_centres = []
        for pose in voxel_msg.poses:
            p = pose.position
            voxel_centres.append({
                "x": float(p.x),
                "y": float(p.y),
                "z": float(p.z),
            })

        # Convert detections to list of dicts
        detections = []
        for det in semantic_msg.detections:
            detections.append({
                "label": det.label,
                "x": float(det.position.x),
                "y": float(det.position.y),
                "z": float(det.position.z),
            })

        # Build payload
        payload = {
            "ts": [ts.sec, ts.nanosec],
            "voxel_centres": voxel_centres,
            "detections": detections,
        }

        # Send over ZMQ
        try:
            self._sock.send(msgpack.packb(payload, use_bin_type=True), zmq.NOBLOCK)
        except zmq.Again:
            self.get_logger().warn("ZMQ send buffer full — frame dropped")
            return

        self.frame_count += 1
        self.get_logger().info(
            f"[{self.frame_count:>6}] synced voxel+semantic ts={ts.sec}_{ts.nanosec:09d} | "
            f"voxels={len(voxel_centres)} detections={len(detections)}"
        )


def main():
    rclpy.init()

    parser = argparse.ArgumentParser(description="Voxel + YOLO ZMQ sync node")
    parser.add_argument(
        "--voxel-topic",
        type=str,
        default="/voxel_centres",
        help="ROS topic for voxel centres (default: /voxel_centres)",
    )
    parser.add_argument(
        "--semantic-topic",
        type=str,
        default="/semantic_map",
        help="ROS topic for semantic map (default: /semantic_map)",
    )
    parser.add_argument(
        "--host",
        type=str,
        default="0.0.0.0",
        help="ZMQ receiver address to connect to (default: localhost)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=5556,
        help="ZMQ PUSH port (default: 5556)",
    )
    parser.add_argument(
        "--slop",
        type=float,
        default=0.1,
        help="Max time sync slop in seconds (default: 0.1)",
    )

    args = parser.parse_args()

    node = VoxelYoloZmqSync(
        voxel_topic=args.voxel_topic,
        semantic_topic=args.semantic_topic,
        zmq_host=args.host,
        zmq_port=args.port,
        max_sync_slop_s=args.slop,
    )

    rclpy.spin(node)
    rclpy.shutdown()


if __name__ == "__main__":
    main()
