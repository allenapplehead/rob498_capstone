#!/usr/bin/env python3
"""
networking/map_snapshot_loader.py
==================================
Reads a snapshot file saved by map_snapshot_saver.py and republishes the
data to /semantic_map (std_msgs/String) and /voxel_centres
(geometry_msgs/PoseArray) at 2 Hz.

This is a drop-in replacement for semantic_map_bridge.py when you need to
resume navigation from a saved map after a power loss.

Usage:
    ros2 run jinglers map_snapshot_loader.py --input /tmp/map_snapshot.json

Expected file format (written by map_snapshot_saver.py):
{
  "semantic_map":  {"label": [x, y, z], ...},
  "voxel_centres": [{"x": float, "y": float, "z": float}, ...]
}
"""

import argparse
import json
import rclpy
from rclpy.node import Node
from std_msgs.msg import String
from geometry_msgs.msg import PoseArray, Pose


class MapSnapshotLoaderNode(Node):

    def __init__(self, input_path: str) -> None:
        super().__init__("map_snapshot_loader")

        self._pub       = self.create_publisher(String,    "/semantic_map",  10)
        self._voxel_pub = self.create_publisher(PoseArray, "/voxel_centres", 10)

        # Load snapshot once at startup
        self._sem_msg   = None
        self._voxel_msg = None
        self._load(input_path)

        # Publish at 2 Hz to match the live bridge behaviour
        self.create_timer(0.5, self._publish_cb)

    # ------------------------------------------------------------------

    def _load(self, path: str) -> None:
        self.get_logger().info(f"Loading snapshot from: {path}")
        try:
            with open(path) as f:
                payload = json.load(f)
        except (OSError, json.JSONDecodeError) as exc:
            self.get_logger().fatal(f"Cannot read snapshot file: {exc}")
            raise SystemExit(1)

        # /semantic_map
        sem = payload.get("semantic_map", {})
        msg = String()
        msg.data = json.dumps(sem)
        self._sem_msg = msg

        # /voxel_centres
        voxels = payload.get("voxel_centres", [])
        pa = PoseArray()
        pa.header.frame_id = "map"
        for v in voxels:
            p = Pose()
            p.position.x = float(v["x"])
            p.position.y = float(v["y"])
            p.position.z = float(v["z"])
            pa.poses.append(p)
        self._voxel_msg = pa

        self.get_logger().info(
            f"Snapshot loaded — "
            f"semantic keys={list(sem.keys())}  "
            f"voxels={len(voxels)}"
        )

    # ------------------------------------------------------------------

    def _publish_cb(self) -> None:
        if self._sem_msg is None:
            return

        self._pub.publish(self._sem_msg)

        if self._voxel_msg is not None:
            # Refresh stamp so downstream nodes don't treat data as stale
            self._voxel_msg.header.stamp = self.get_clock().now().to_msg()
            self._voxel_pub.publish(self._voxel_msg)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Republish a saved map snapshot to /semantic_map + /voxel_centres.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--input", default="/tmp/map_snapshot.json",
        help="Path to the JSON snapshot file written by map_snapshot_saver.py",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rclpy.init()
    node = MapSnapshotLoaderNode(input_path=args.input)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
