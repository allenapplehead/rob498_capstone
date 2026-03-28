#!/usr/bin/env python3
"""
networking/semantic_map_bridge.py
==================================
ROS2 node that receives semantic map updates from the remote laptop over ZMQ
(PULL socket bound on the drone) and republishes them to the ROS2
/semantic_map topic as std_msgs/String JSON.

The published format is byte-for-byte identical to yolo_detector.py so
llm_agent_node.py can subscribe to either source without modification.

Publications
------------
  /semantic_map   (std_msgs/String)   JSON: {"label": [x, y, z], ...}

Usage (inside Docker / ROS2 environment):
    ros2 run jinglers semantic_map_bridge.py --host 0.0.0.0 --port 5556

Wire format received (msgpack dict):
  {
    "ts":           [sec: int, nanosec: int],
    "semantic_map": {"label": [x, y, z], ...}   # values may be None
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


class SemanticMapBridgeNode(Node):
    """ZMQ PULL → ROS2 /semantic_map bridge."""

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

        # ROS2 publisher — same QoS depth as yolo_detector.py
        self._pub = self.create_publisher(String, "/semantic_map", 10)

        self._recv_count = 0
        self._running    = True

        # Background thread: blocking ZMQ recv so rclpy.spin() is not blocked
        self._thread = threading.Thread(
            target=self._zmq_recv_loop, daemon=True, name="zmq_map_recv"
        )
        self._thread.start()

        self.get_logger().info("SemanticMapBridgeNode ready.")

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

            # Deserialise and republish
            try:
                payload      = msgpack.unpackb(raw, raw=False)
                semantic_map = payload["semantic_map"]
                json_str     = json.dumps(semantic_map)
            except Exception as exc:
                try:
                    self.get_logger().warn(f"Malformed semantic map payload: {exc}")
                except Exception:
                    pass
                continue

            msg      = String()
            msg.data = json_str
            self._pub.publish(msg)

            self._recv_count += 1
            sec, nsec = payload.get("ts", [0, 0])
            try:
                self.get_logger().info(
                    f"[{self._recv_count:>6}] published /semantic_map  "
                    f"ts={sec}_{nsec:09d}  keys={list(semantic_map.keys())}"
                )
            except Exception:
                pass

    # ------------------------------------------------------------------
    # Shutdown
    # ------------------------------------------------------------------

    def destroy_node(self) -> None:
        self._running = False
        # Give the recv loop time to notice the flag (at most RCVTIMEO + margin)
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
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
