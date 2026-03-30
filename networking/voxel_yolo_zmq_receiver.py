#!/usr/bin/env python3
"""
voxel_yolo_zmq_receiver.py
===========================
ROS2 node that receives time-synced voxel centres and YOLO detections
over ZMQ (PULL socket) and republishes them to ROS topics.

Publishes:
    /voxel_centres  (geometry_msgs/PoseArray)   — from ZMQ payload
    /semantic_map   (std_msgs/String)           — from ZMQ payload

Usage (on drone):
    ros2 run jinglers voxel_yolo_zmq_receiver.py --host 0.0.0.0 --port 5556

Wire format received (msgpack dict):
  {
    "ts":           [sec: int, nanosec: int],
    "voxel_centres": [{"x": float, "y": float, "z": float}, ...],
    "semantic_map":  {"label": [x, y, z], ...},
  }
"""

import argparse
import json
import threading

import msgpack
import zmq
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseArray, Pose, Point, Quaternion
from std_msgs.msg import String


class VoxelYoloZmqReceiver(Node):
    """ZMQ PULL → ROS2 voxel_centres + semantic_map bridge."""

    def __init__(self, zmq_host: str, zmq_port: int) -> None:
        super().__init__("voxel_yolo_zmq_receiver")

        # ZMQ: drone binds (server), laptop connects and pushes
        self._ctx = zmq.Context()
        self._sock = self._ctx.socket(zmq.PULL)
        self._sock.setsockopt(zmq.RCVHWM, 2)      # keep only the 2 freshest frames
        self._sock.setsockopt(zmq.LINGER, 0)
        self._sock.setsockopt(zmq.RCVTIMEO, 500)  # ms — allows clean shutdown
        self._sock.bind(f"tcp://{zmq_host}:{zmq_port}")
        self.get_logger().info(
            f"ZMQ PULL socket bound to tcp://{zmq_host}:{zmq_port}"
        )

        # ROS2 publishers
        self._pub_voxel = self.create_publisher(PoseArray, "/voxel_centres", 10)
        self._pub_semantic = self.create_publisher(String, "/semantic_map", 10)

        self._recv_count = 0
        self._running = True

        # Background thread: blocking ZMQ recv so rclpy.spin() is not blocked
        self._thread = threading.Thread(
            target=self._zmq_recv_loop, daemon=True, name="zmq_voxel_yolo_recv"
        )
        self._thread.start()

        self.get_logger().info("VoxelYoloZmqReceiverNode ready.")

    # ------------------------------------------------------------------
    # ZMQ receive loop (runs in daemon thread)
    # ------------------------------------------------------------------

    def _zmq_recv_loop(self) -> None:
        while self._running:
            # Blocking recv with a 500 ms timeout so we can check _running
            try:
                raw = self._sock.recv()
            except zmq.Again:
                # Timeout — loop back and re-check _running
                continue
            except zmq.ZMQError as exc:
                if self._running:
                    try:
                        self.get_logger().error(f"ZMQ recv error: {exc}")
                    except Exception:
                        pass
                break

            # Deserialise
            try:
                payload = msgpack.unpackb(raw, raw=False)
                sec, nanosec = payload["ts"]
                voxel_centres_list = payload["voxel_centres"]
                semantic_map = payload["semantic_map"]
            except Exception as exc:
                try:
                    self.get_logger().warn(f"Malformed voxel+yolo payload: {exc}")
                except Exception:
                    pass
                continue

            # Build ROS2 timestamp
            stamp = rclpy.time.Time(seconds=sec, nanoseconds=nanosec).to_msg()

            # -- Publish voxel_centres as PoseArray --
            voxel_msg = PoseArray()
            voxel_msg.header.stamp = stamp
            voxel_msg.header.frame_id = "map"

            for vc in voxel_centres_list:
                pose = Pose()
                pose.position = Point(x=vc["x"], y=vc["y"], z=vc["z"])
                # Identity quaternion (no rotation data in voxel centres)
                pose.orientation = Quaternion(x=0.0, y=0.0, z=0.0, w=1.0)
                voxel_msg.poses.append(pose)

            self._pub_voxel.publish(voxel_msg)

            # -- Publish semantic_map as String JSON --
            semantic_msg = String()
            semantic_msg.data = json.dumps(semantic_map)
            self._pub_semantic.publish(semantic_msg)

            self._recv_count += 1
            try:
                self.get_logger().info(
                    f"[{self._recv_count:>6}] received synced msg ts={sec}_{nanosec:09d} | "
                    f"voxels={len(voxel_centres_list)} detections={len(semantic_map)}"
                )
            except Exception:
                pass

    def destroy_node(self) -> None:
        """Clean shutdown."""
        self._running = False
        self._sock.close()
        self._ctx.term()
        super().destroy_node()


def main():
    rclpy.init()

    parser = argparse.ArgumentParser(description="Voxel + YOLO ZMQ receiver node")
    parser.add_argument(
        "--host",
        type=str,
        default="0.0.0.0",
        help="ZMQ bind address (default: 0.0.0.0)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=5556,
        help="ZMQ PULL port (default: 5556)",
    )

    args = parser.parse_args()

    node = VoxelYoloZmqReceiver(
        zmq_host=args.host,
        zmq_port=args.port,
    )

    rclpy.spin(node)
    rclpy.shutdown()


if __name__ == "__main__":
    main()
