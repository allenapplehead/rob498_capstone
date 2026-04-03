#!/usr/bin/env python3
"""
networking/semantic_map_bridge.py
==================================
ROS2 node that receives semantic map updates from the remote laptop over ZMQ
(PULL socket bound on the drone) and republishes them to the ROS2
/semantic_map topic as std_msgs/String JSON.

The published format is byte-for-byte identical to yolo_detector.py so
llm_agent_node.py can subscribe to either source without modification.

Also accepts the combined voxel+semantic payload from voxel_yolo_zmq_sync.py
and publishes voxel centres to /voxel_centres as geometry_msgs/PoseArray.

Freeze / unfreeze
-----------------
Press Enter in the terminal to toggle between LIVE and FROZEN modes:
  LIVE   — updates from ZMQ are published as they arrive (default)
  FROZEN — ZMQ updates are ignored; last received snapshot is re-published
           at 2 Hz so downstream nodes always have a fresh timestamp

Publications
------------
  /semantic_map   (std_msgs/String)         JSON: {"label": [x, y, z], ...}
  /voxel_centres  (geometry_msgs/PoseArray) obstacle voxel centres (if present)

Usage (inside Docker / ROS2 environment):
    ros2 run jinglers semantic_map_bridge.py --host 0.0.0.0 --port 5556

Wire format received (msgpack dict):
  {
    "ts":            [sec: int, nanosec: int],
    "semantic_map":  {"label": [x, y, z], ...}   # values may be None
    "voxel_centres": [{"x": float, "y": float, "z": float}, ...]  # optional
  }
"""

import argparse
import json
import threading
import msgpack
import zmq
import rclpy
from rclpy.node import Node
from std_msgs.msg import String
from geometry_msgs.msg import PoseArray, Pose


class SemanticMapBridgeNode(Node):
    """ZMQ PULL → ROS2 /semantic_map bridge with press-Enter freeze/unfreeze."""

    def __init__(self, zmq_host: str, zmq_port: int) -> None:
        super().__init__("semantic_map_bridge")

        # ZMQ: drone binds (server), laptop connects and pushes
        self._ctx  = zmq.Context()
        self._sock = self._ctx.socket(zmq.PULL)
        self._sock.setsockopt(zmq.RCVHWM, 2)      # keep only the 2 freshest maps
        self._sock.setsockopt(zmq.LINGER, 0)
        self._sock.setsockopt(zmq.RCVTIMEO, 500)  # ms — allows clean shutdown
        self._sock.bind(f"tcp://{zmq_host}:{zmq_port}")
        self.get_logger().info(
            f"ZMQ PULL socket bound to tcp://{zmq_host}:{zmq_port}"
        )

        # ROS2 publishers
        self._pub        = self.create_publisher(String,    "/semantic_map",  10)
        self._voxel_pub  = self.create_publisher(PoseArray, "/voxel_centres", 10)

        # Freeze state
        self._lock              = threading.Lock()
        self._frozen            = False
        self._frozen_sem_json   = None   # last semantic_map JSON string
        self._frozen_voxel_pa   = None   # last PoseArray

        self._recv_count = 0
        self._running    = True

        # Background thread: blocking ZMQ recv so rclpy.spin() is not blocked
        self._thread = threading.Thread(
            target=self._zmq_recv_loop, daemon=True, name="zmq_map_recv"
        )
        self._thread.start()

        # Timer: re-publishes frozen snapshot at 2 Hz
        self.create_timer(0.5, self._frozen_republish_cb)

        self.get_logger().info(
            "SemanticMapBridgeNode ready.  Press Enter to freeze/unfreeze the map."
        )

    # ------------------------------------------------------------------
    # Public: toggle freeze (called from main thread)
    # ------------------------------------------------------------------

    def toggle_freeze(self) -> bool:
        """Flip frozen state. Returns new state (True = frozen)."""
        with self._lock:
            self._frozen = not self._frozen
            return self._frozen

    # ------------------------------------------------------------------
    # ZMQ receive loop (runs in daemon thread)
    # ------------------------------------------------------------------

    def _zmq_recv_loop(self) -> None:
        while self._running:
            try:
                raw = self._sock.recv()
            except zmq.Again:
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
                if "semantic_map" in payload:
                    semantic_map = payload["semantic_map"]
                elif "detections" in payload:
                    semantic_map = {
                        d["label"]: [d["x"], d["y"], d["z"]]
                        for d in payload["detections"]
                    }
                else:
                    raise KeyError("payload missing both 'semantic_map' and 'detections'")
                json_str = json.dumps(semantic_map)
            except Exception as exc:
                try:
                    self.get_logger().warn(f"Malformed semantic map payload: {exc}")
                except Exception:
                    pass
                continue

            # Build voxel PoseArray (if present)
            voxel_centres = payload.get("voxel_centres")
            pa = None
            if voxel_centres:
                pa = PoseArray()
                sec, nsec = payload.get("ts", [0, 0])
                pa.header.stamp.sec     = sec
                pa.header.stamp.nanosec = nsec
                pa.header.frame_id      = "map"
                for v in voxel_centres:
                    p = Pose()
                    p.position.x = float(v["x"])
                    p.position.y = float(v["y"])
                    p.position.z = float(v["z"])
                    pa.poses.append(p)

            with self._lock:
                frozen = self._frozen
                if not frozen:
                    # Only update snapshot while live; once frozen, values are locked
                    self._frozen_sem_json = json_str
                    if pa is not None:
                        self._frozen_voxel_pa = pa

            if frozen:
                # Drain ZMQ but don't publish — frozen_republish_cb handles it
                continue

            # Live mode: publish immediately
            msg      = String()
            msg.data = json_str
            self._pub.publish(msg)
            if pa is not None:
                self._voxel_pub.publish(pa)

            self._recv_count += 1
            sec, nsec = payload.get("ts", [0, 0])
            try:
                voxel_count = len(voxel_centres) if voxel_centres else 0
                self.get_logger().info(
                    f"[{self._recv_count:>6}] published /semantic_map  "
                    f"ts={sec}_{nsec:09d}  keys={list(semantic_map.keys())}  "
                    f"voxels={voxel_count}"
                )
            except Exception:
                pass

    # ------------------------------------------------------------------
    # Frozen re-publish timer (2 Hz)
    # ------------------------------------------------------------------

    def _frozen_republish_cb(self) -> None:
        with self._lock:
            if not self._frozen:
                return
            json_str = self._frozen_sem_json
            pa       = self._frozen_voxel_pa

        if json_str is None:
            return

        msg      = String()
        msg.data = json_str
        self._pub.publish(msg)

        if pa is not None:
            # Refresh timestamp so downstream nodes don't think data is stale
            pa.header.stamp = self.get_clock().now().to_msg()
            self._voxel_pub.publish(pa)

    # ------------------------------------------------------------------
    # Voxel outlier filter
    # ------------------------------------------------------------------

    def filter_frozen_voxels(self, radius: float = 0.5, min_neighbors: int = 2) -> int:
        """
        Radius-based outlier removal on the frozen voxel snapshot.

        A voxel is *kept* only if at least `min_neighbors` other voxels exist
        within `radius` metres of it.  Isolated or lightly-connected voxels
        (e.g. single floating points) are discarded.

        Returns the number of voxels removed.
        """
        with self._lock:
            pa = self._frozen_voxel_pa
        if pa is None or len(pa.poses) == 0:
            return 0

        pts = [(p.position.x, p.position.y, p.position.z) for p in pa.poses]
        r2  = radius * radius
        keep: list[int] = []
        for i, (xi, yi, zi) in enumerate(pts):
            neighbour_count = 0
            for j, (xj, yj, zj) in enumerate(pts):
                if i == j:
                    continue
                if (xi - xj) ** 2 + (yi - yj) ** 2 + (zi - zj) ** 2 <= r2:
                    neighbour_count += 1
                    if neighbour_count >= min_neighbors:
                        break
            if neighbour_count >= min_neighbors:
                keep.append(i)

        removed = len(pts) - len(keep)
        if removed > 0:
            new_pa        = PoseArray()
            new_pa.header = pa.header
            new_pa.poses  = [pa.poses[i] for i in keep]
            with self._lock:
                self._frozen_voxel_pa = new_pa

        return removed

    # ------------------------------------------------------------------
    # Shutdown
    # ------------------------------------------------------------------

    def destroy_node(self) -> None:
        self._running = False
        self._thread.join(timeout=1.5)
        self._sock.close()
        self._ctx.term()
        super().destroy_node()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="ZMQ → ROS2 bridge: receives semantic maps from laptop, "
                    "publishes to /semantic_map.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--host", default="0.0.0.0",
                        help="ZMQ bind host (0.0.0.0 = all interfaces)")
    parser.add_argument("--port", type=int, default=5556,
                        help="ZMQ port")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rclpy.init()
    node = SemanticMapBridgeNode(zmq_host=args.host, zmq_port=args.port)

    # ROS2 spins on daemon thread; main thread waits for Enter presses
    ros_thread = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    ros_thread.start()

    print('\nPress Enter to freeze/unfreeze the map. Ctrl-C to exit.\n')
    try:
        while rclpy.ok():
            input()   # blocks until Enter
            frozen = node.toggle_freeze()
            if frozen:
                print('[FROZEN] map locked — re-publishing last snapshot at 2 Hz')

                # ── Voxel outlier filter ────────────────────────────────
                # Comment out this block to disable neighbourhood filtering.
                _FILTER_RADIUS       = 0.5   # metres — search radius
                _FILTER_MIN_NEIGHBORS = 2    # voxels required within radius
                _removed = node.filter_frozen_voxels(
                    radius=_FILTER_RADIUS,
                    min_neighbors=_FILTER_MIN_NEIGHBORS,
                )
                print(f'[FILTER]  removed {_removed} isolated voxel(s) '
                      f'(radius={_FILTER_RADIUS} m, '
                      f'min_neighbours={_FILTER_MIN_NEIGHBORS})')
                # ── end voxel outlier filter ────────────────────────────

            else:
                print('[LIVE]   resuming live updates from ZMQ')
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
