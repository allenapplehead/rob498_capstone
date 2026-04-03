#!/usr/bin/env python3
"""
networking/map_snapshot_saver.py
=================================
Subscribes to /semantic_map (std_msgs/String JSON) and /voxel_centres
(geometry_msgs/PoseArray) and continuously auto-saves the latest snapshot
to a JSON file on disk.

The file is overwritten every time a new message arrives on either topic
(as long as at least one message from each topic has been received).
Press Enter to force-save immediately and print the save path.

This lets you recover a frozen semantic map + voxel grid after a power loss
between the mapping and navigation steps.

Saved file format
-----------------
{
  "semantic_map":  {"label": [x, y, z], ...},
  "voxel_centres": [{"x": float, "y": float, "z": float}, ...]
}

Usage:
    ros2 run jinglers map_snapshot_saver.py --output /tmp/map_snapshot.json
"""

import argparse
import json
import threading
import time
import rclpy
from rclpy.node import Node
from std_msgs.msg import String
from geometry_msgs.msg import PoseArray


class MapSnapshotSaverNode(Node):

    def __init__(self, output_path: str) -> None:
        super().__init__("map_snapshot_saver")

        self._output_path = output_path
        self._lock        = threading.Lock()
        self._sem_data    = None   # latest semantic_map dict
        self._voxel_data  = None   # latest voxel list of {x, y, z}
        self._save_count  = 0

        self.create_subscription(String,    "/semantic_map",  self._sem_cb,   10)
        self.create_subscription(PoseArray, "/voxel_centres", self._voxel_cb, 10)

        self.get_logger().info(
            f"MapSnapshotSaver ready.  Saving to: {self._output_path}\n"
            "Auto-saves whenever both topics have been received.\n"
            "Press Enter to force-save and confirm the path."
        )

    # ------------------------------------------------------------------
    # Callbacks
    # ------------------------------------------------------------------

    def _sem_cb(self, msg: String) -> None:
        try:
            data = json.loads(msg.data)
        except json.JSONDecodeError as exc:
            self.get_logger().warn(f"Bad /semantic_map JSON: {exc}")
            return
        with self._lock:
            self._sem_data = data
        self._try_save()

    def _voxel_cb(self, msg: PoseArray) -> None:
        voxels = [
            {"x": p.position.x, "y": p.position.y, "z": p.position.z}
            for p in msg.poses
        ]
        with self._lock:
            self._voxel_data = voxels
        self._try_save()

    # ------------------------------------------------------------------
    # Save logic
    # ------------------------------------------------------------------

    def _try_save(self) -> bool:
        """Write snapshot if both topics have data. Returns True on success."""
        with self._lock:
            if self._sem_data is None or self._voxel_data is None:
                return False
            payload = {
                "semantic_map":  self._sem_data,
                "voxel_centres": self._voxel_data,
            }
            save_count = self._save_count + 1

        try:
            with open(self._output_path, "w") as f:
                json.dump(payload, f)
            with self._lock:
                self._save_count = save_count
        except OSError as exc:
            self.get_logger().error(f"Failed to save snapshot: {exc}")
            return False

        if save_count == 1:
            self.get_logger().info(
                f"First snapshot saved → {self._output_path}  "
                f"(keys={list(payload['semantic_map'].keys())}, "
                f"voxels={len(payload['voxel_centres'])})"
            )
        return True

    def force_save(self) -> None:
        """Called from main thread on Enter keypress."""
        ok = self._try_save()
        with self._lock:
            count = self._save_count
            sem   = self._sem_data
            vox   = self._voxel_data
        if ok:
            print(
                f"[SAVED #{count}] {self._output_path}  "
                f"keys={list(sem.keys()) if sem else []}  "
                f"voxels={len(vox) if vox else 0}"
            )
        else:
            missing = []
            if sem is None:
                missing.append("/semantic_map")
            if vox is None:
                missing.append("/voxel_centres")
            print(f"[NOT SAVED] still waiting for: {', '.join(missing)}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Save /semantic_map + /voxel_centres snapshot to disk.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--output", default="/tmp/map_snapshot.json",
        help="Path to write the JSON snapshot file",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rclpy.init()
    node = MapSnapshotSaverNode(output_path=args.output)

    ros_thread = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    ros_thread.start()

    print("\nPress Enter to force-save.  Ctrl-C to exit.\n")
    try:
        while rclpy.ok():
            input()
            node.force_save()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
