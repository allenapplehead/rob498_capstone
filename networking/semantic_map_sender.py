#!/usr/bin/env python3
"""
networking/semantic_map_sender.py
==================================
Standalone (no ROS2) ZMQ utility that pushes semantic map updates back to
the drone over a PUSH → PULL pipeline (return channel for the image stream).

Wire format (msgpack dict per update):
  {
    "ts":           [sec: int, nanosec: int],   # laptop wall-clock time
    "semantic_map": {"label": [x, y, z], ...}   # same schema as yolo_detector.py
  }

Class usage (import from detection pipeline):
    from semantic_map_sender import SemanticMapSender
    sender = SemanticMapSender(host="192.168.1.100", port=5556)
    sender.send({"apple": [1.2, 0.3, 0.5], "bottle": None})
    sender.close()

    # Or as a context manager:
    with SemanticMapSender(host="192.168.1.100", port=5556) as sender:
        sender.send(my_map)

CLI usage (integration testing):
    python3 semantic_map_sender.py --host 192.168.1.100 --port 5556 \\
        --map '{"apple": [1.0, 0.5, 1.2]}' --interval 1.0 --n 0
"""

import argparse
import json
import time

import msgpack
import zmq


class SemanticMapSender:
    """ZMQ PUSH sender for semantic map updates (no ROS2 required)."""

    def __init__(self, host: str = "localhost", port: int = 5556) -> None:
        self._ctx = zmq.Context()
        self._sock = self._ctx.socket(zmq.PUSH)
        self._sock.setsockopt(zmq.SNDHWM, 2)   # drop stale maps, never block
        self._sock.setsockopt(zmq.LINGER, 0)
        self._sock.connect(f"tcp://{host}:{port}")
        self._closed = False

    def send(self, semantic_map: dict) -> None:
        """
        Pack and push one semantic map update.

        semantic_map: dict mapping label strings to [x, y, z] or None.
                      e.g. {"apple": [1.0, 0.5, 1.2], "bottle": None}

        Silently drops the update if the HWM is full (zmq.Again).
        """
        if self._closed:
            raise RuntimeError("SemanticMapSender is already closed.")
        ns = time.time_ns()
        payload = {
            "ts":           [ns // 1_000_000_000, ns % 1_000_000_000],
            "semantic_map": semantic_map,
        }
        raw = msgpack.packb(payload, use_bin_type=True)
        try:
            self._sock.send(raw, zmq.NOBLOCK)
        except zmq.Again:
            pass   # HWM full — drop silently, prefer freshness

    def close(self) -> None:
        """Close socket and terminate ZMQ context. Idempotent."""
        if not self._closed:
            self._closed = True
            self._sock.close()
            self._ctx.term()

    def __enter__(self) -> "SemanticMapSender":
        return self

    def __exit__(self, *_) -> None:
        self.close()


# ---------------------------------------------------------------------------
# CLI – integration / smoke testing
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Push test semantic maps to the drone ZMQ return channel.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--host",     default="localhost",
                        help="Drone IP or hostname")
    parser.add_argument("--port",     type=int, default=5556,
                        help="ZMQ port")
    parser.add_argument("--map",      default='{"apple": [1.0, 0.5, 1.2], "bottle": [2.0, 0.0, 0.8]}',
                        help="JSON semantic map string")
    parser.add_argument("--interval", type=float, default=1.0,
                        help="Seconds between sends (0 = send once and exit)")
    parser.add_argument("--n",        type=int, default=0,
                        help="Number of sends; 0 = run forever")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    semantic_map = json.loads(args.map)
    print(f"Connecting to tcp://{args.host}:{args.port}")
    print(f"Map: {semantic_map}")
    print("Press Ctrl-C to stop.\n")

    sent = 0
    with SemanticMapSender(host=args.host, port=args.port) as sender:
        try:
            while True:
                sender.send(semantic_map)
                sent += 1
                print(f"[{sent:>6}] sent: {semantic_map}")
                if args.n > 0 and sent >= args.n:
                    break
                if args.interval <= 0:
                    break
                time.sleep(args.interval)
        except KeyboardInterrupt:
            pass

    print(f"\nDone. Sent {sent} update(s).")


if __name__ == "__main__":
    main()
