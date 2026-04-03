#!/usr/bin/env python3
"""
yolo_3d_semantic_node.py
=====================
Laptop-side ROS2 node: subscribes to stereo depth topics produced by
stereo_stream_ros_bridge.py, runs YOLO World 3-D detection, and publishes
the semantic map on a ROS topic.

Subscribed topics (published by stereo_stream_ros_bridge.py):
    /camera/left/image_rect   (sensor_msgs/Image)
    /stereo/depth             (sensor_msgs/Image, 32FC1 metres)
    /camera/pose/sample       (nav_msgs/Odometry)

All detection logic lives in yolo_3d_core.py.

Usage:
    # Full pipeline:
    ros2 run jinglers yolo_3d_semantic_node.py --classes "person bottle" --show

    # Test mode (no semantic_map publish):
    ros2 run jinglers yolo_3d_semantic_node.py --no-send --show
"""

import argparse
import copy
import sys
import os
import threading

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Point
from jinglers.msg import SemanticDetections, Detection
import message_filters
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation as R

# Core library (same directory)
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
from yolo_3d_core import (  # noqa: E402
    load_model,
    run_yolo_and_estimate_from_depth,
    draw_detections,
    depth_colormap,
)


# ---------------------------------------------------------------------------
# Image decoding helper (no cv_bridge)
# ---------------------------------------------------------------------------

def imgmsg_to_cv2(msg: Image) -> np.ndarray:
    """Convert sensor_msgs/Image to numpy array (no cv_bridge dependency)."""
    encoding = msg.encoding.lower()
    if encoding in ("bgr8", "8uc3"):
        return np.frombuffer(msg.data, dtype=np.uint8).reshape(
            (msg.height, msg.width, 3)
        ).copy()
    elif encoding == "rgb8":
        img = np.frombuffer(msg.data, dtype=np.uint8).reshape(
            (msg.height, msg.width, 3)
        )
        return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    elif encoding in ("mono8", "8uc1"):
        return np.frombuffer(msg.data, dtype=np.uint8).reshape(
            (msg.height, msg.width)
        ).copy()
    elif encoding == "32fc1":
        return np.frombuffer(msg.data, dtype=np.float32).reshape(
            (msg.height, msg.width)
        ).copy()
    else:
        raise ValueError(f"Unsupported image encoding: {msg.encoding}")


# ---------------------------------------------------------------------------
# Track
# ---------------------------------------------------------------------------

class Track:
    def __init__(self, uid: int, label: str, x: float, y: float, z: float, ts: float):
        self.uid = uid
        self.label = label
        self.history = [(x, y, z, ts)]
        self.confirmed = False

        # EMA smoothed state
        self.kf_x = x
        self.kf_y = y
        self.kf_z = z
        self.last_ts = ts
        self.alpha = 0.2  # Smoothing factor (lower = smoother but lags)

    def update(self, x: float, y: float, z: float, ts: float):
        self.history.append((x, y, z, ts))
        if len(self.history) > 100:
            self.history.pop(0)

        self.last_ts = ts
        if ts - self.history[0][3] > 3.0:
            self.confirmed = True

        # Exponential Moving Average for pose stability
        self.kf_x = self.alpha * x + (1.0 - self.alpha) * self.kf_x
        self.kf_y = self.alpha * y + (1.0 - self.alpha) * self.kf_y
        self.kf_z = self.alpha * z + (1.0 - self.alpha) * self.kf_z


# ---------------------------------------------------------------------------
# ROS2 node
# ---------------------------------------------------------------------------

class YoloDetectorNode(Node):
    def __init__(
        self,
        model_path: str,
        classes: list[str],
        conf: float,
        show: bool,
        send: bool,
        sync_slop: float,
        queue_size: int,
        n_max: int,
    ) -> None:
        super().__init__("yolo_3d_semantic_node")

        # -- Model -----------------------------------------------------------
        self._model = load_model(model_path, classes)
        self.get_logger().info(f"Detecting: {list(self._model.names.values())}")

        self._conf   = conf
        self._show   = show
        self._n_max  = n_max
        self._received = 0

        # -- Tracking state --------------------------------------------------
        self._tracks: list[Track] = []
        self._traj_x: list[float] = []
        self._traj_y: list[float] = []
        self._map_bounds: dict | None = None
        self._assoc_dist_m = 10.0
        self._merge_dist_m = 10.0
        self._merge_recent_sec = 3.5
        self._next_track_uid = 0
        self._yaw_offset_rad = np.pi
        self._viz_should_quit = False
        self._freeze_lock = threading.Lock()
        self._semantic_frozen = False
        self._frozen_tracks: list[Track] | None = None
        self._freeze_stop = False

        # -- Combined visualisation ------------------------------------------
        self._viz_snapshot: dict | None = None  # written by detection cb, read by timer
        if show:
            plt.ion()
            self._fig = plt.figure("YOLO 3-D Combined View", figsize=(18, 6), constrained_layout=True)
            gs = self._fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 1.25])
            self._ax_det = self._fig.add_subplot(gs[0, 0])
            self._ax_depth = self._fig.add_subplot(gs[0, 1])
            self._ax_bev = self._fig.add_subplot(gs[0, 2])
            self._fig.canvas.mpl_connect("key_press_event", self._on_viz_keypress)
            self.create_timer(0.1, self._viz_cb)  # 10 Hz render loop

        # -- Semantic map ROS publisher --------------------------------------
        self._pub_map: SemanticDetections | None = None
        if send:
            self._pub_map = self.create_publisher(SemanticDetections, "/semantic_map", 10)
            self.get_logger().info("Publishing semantic map to /semantic_map")

        # -- Subscriptions + synchroniser ------------------------------------
        self._sub_left  = message_filters.Subscriber(
            self, Image, "/camera/left/image_rect"
        )
        self._sub_depth = message_filters.Subscriber(
            self, Image, "/stereo/depth"
        )
        self._sub_pose  = message_filters.Subscriber(
            self, Odometry, "/camera/pose/sample"
        )

        self._sync = message_filters.ApproximateTimeSynchronizer(
            [self._sub_left, self._sub_depth, self._sub_pose],
            queue_size=queue_size,
            slop=sync_slop,
        )
        self._sync.registerCallback(self._detection_cb)

        self.get_logger().info(
            "Subscribed to /camera/left/image_rect, /stereo/depth, /camera/pose/sample"
        )

        self._freeze_thread = threading.Thread(
            target=self._freeze_input_loop,
            daemon=True,
            name="semantic_map_freeze_input",
        )
        self._freeze_thread.start()

    def _on_viz_keypress(self, event) -> None:
        """Allow quitting from the matplotlib figure with the q key."""
        if event.key == "q":
            self._viz_should_quit = True

    def _freeze_input_loop(self) -> None:
        self.get_logger().info("Press Enter in this terminal to freeze/unfreeze the semantic map.")
        while not self._freeze_stop:
            try:
                input()
            except EOFError:
                return
            self._toggle_semantic_freeze()

    def _toggle_semantic_freeze(self) -> None:
        with self._freeze_lock:
            self._semantic_frozen = not self._semantic_frozen
            if self._semantic_frozen:
                # Snapshot the current semantic map. Internal tracking keeps running,
                # but published /visualized map content stays fixed until unfreeze.
                self._frozen_tracks = copy.deepcopy([t for t in self._tracks if t.confirmed])
            else:
                self._frozen_tracks = None
            frozen = self._semantic_frozen

        if frozen:
            self.get_logger().info("Semantic map frozen. Tracking continues internally; published map stays static.")
        else:
            self.get_logger().info("Semantic map unfrozen. Resuming live map updates.")

    @staticmethod
    def _label_with_instance_ids(tracks: list[Track]) -> dict[int, str]:
        """Assign label suffixes only when a class has multiple active tracks."""
        grouped: dict[str, list[Track]] = {}
        for t in tracks:
            grouped.setdefault(t.label, []).append(t)

        out: dict[int, str] = {}
        for base_label, group in grouped.items():
            if len(group) == 1:
                out[group[0].uid] = base_label
                continue

            # Stable ordering keeps suffixes deterministic frame-to-frame.
            for idx, t in enumerate(sorted(group, key=lambda tr: tr.uid)):
                out[t.uid] = f"{base_label}_{idx}"
        return out

    # ------------------------------------------------------------------

    def _detection_cb(
        self,
        left_msg:  Image,
        depth_msg: Image,
        pose_msg:  Odometry,
    ) -> None:
        # Optional frame limit
        if self._n_max > 0 and self._received >= self._n_max:
            self.get_logger().info(f"Done — processed {self._received} frame(s).")
            rclpy.shutdown()
            return

        sec     = left_msg.header.stamp.sec
        nanosec = left_msg.header.stamp.nanosec
        curr_time = sec + nanosec * 1e-9

        try:
            cam_img = imgmsg_to_cv2(left_msg)
            depth   = imgmsg_to_cv2(depth_msg)   # float32 metres, shape (H, W)
        except Exception as exc:
            self.get_logger().warn(f"Image decode error: {exc}")
            return

        # Resize depth to match image if scale was applied during inference
        if cam_img.shape[:2] != depth.shape[:2]:
            depth = cv2.resize(
                depth, (cam_img.shape[1], cam_img.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            )

        # YOLO World + 3-D estimation directly from metric depth
        detections = run_yolo_and_estimate_from_depth(cam_img, depth, self._model, self._conf)

        with self._freeze_lock:
            semantic_frozen = self._semantic_frozen
            frozen_tracks = self._frozen_tracks

        p  = pose_msg.pose.pose.position
        q  = pose_msg.pose.pose.orientation
        p_cam   = np.array([p.x, p.y, p.z])
        rot_cam_raw = R.from_quat([q.x, q.y, q.z, q.w])
        # The robot heading is offset by 180 deg around Z relative to our world frame.
        # Correct orientation only; keep position unchanged.
        rot_cam = R.from_euler("z", self._yaw_offset_rad) * rot_cam_raw

        if not self._traj_x or np.hypot(
            p_cam[0] - self._traj_x[-1], p_cam[1] - self._traj_y[-1]
        ) > 0.05:
            self._traj_x.append(p_cam[0])
            self._traj_y.append(p_cam[1])

        self._received += 1

        # Initialise map limits on first pose
        if self._map_bounds is None:
            self._map_bounds = {
                "xmin": p_cam[0] - 5.0,
                "xmax": p_cam[0] + 5.0,
                "ymin": p_cam[1] - 5.0,
                "ymax": p_cam[1] + 5.0,
            }

        for det in detections:
            # Optical frame (+X right, +Y down, +Z forward) →
            # body frame (+X forward, +Y left, +Z up)
            p_obj_body  = np.array([det["Z"], -det["X"], -det["Y"]])
            p_obj_world = rot_cam.apply(p_obj_body) + p_cam
            # Keep detections in the same world frame as odometry/trajectory.
            # A manual sign flip here creates a frame mismatch and large BEV offsets.
            det["X_w"] = float(p_obj_world[0])
            det["Y_w"] = float(p_obj_world[1])
            det["Z_w"] = float(p_obj_world[2])

            # Expand global bounds
            self._map_bounds["xmin"] = min(self._map_bounds["xmin"], det["X_w"] - 2.0)
            self._map_bounds["xmax"] = max(self._map_bounds["xmax"], det["X_w"] + 2.0)
            self._map_bounds["ymin"] = min(self._map_bounds["ymin"], det["Y_w"] - 2.0)
            self._map_bounds["ymax"] = max(self._map_bounds["ymax"], det["Y_w"] + 2.0)

        # --- Track Association: Greedy Bipartite Matching ---
        distances = []
        for d_idx, det in enumerate(detections):
            for t_idx, t in enumerate(self._tracks):
                if t.label == det["label_class"]:
                    dist = np.sqrt(
                        (det["X_w"] - t.kf_x) ** 2 +
                        (det["Y_w"] - t.kf_y) ** 2 +
                        (det["Z_w"] - t.kf_z) ** 2
                    )
                    if dist < self._assoc_dist_m:
                        distances.append((dist, d_idx, t_idx))

        distances.sort(key=lambda x: x[0])

        matched_d_idxs: set[int] = set()
        matched_t_idxs: set[int] = set()

        for dist, d_idx, t_idx in distances:
            if d_idx not in matched_d_idxs and t_idx not in matched_t_idxs:
                matched_d_idxs.add(d_idx)
                matched_t_idxs.add(t_idx)
                det = detections[d_idx]
                self._tracks[t_idx].update(det["X_w"], det["Y_w"], det["Z_w"], curr_time)

        # Spawn new tracks for unmatched detections (with 3-D NMS)
        for d_idx, det in enumerate(detections):
            if d_idx not in matched_d_idxs:
                too_close = any(
                    t.label == det["label_class"] and
                    np.sqrt(
                        (det["X_w"] - t.kf_x) ** 2 +
                        (det["Y_w"] - t.kf_y) ** 2 +
                        (det["Z_w"] - t.kf_z) ** 2
                    ) < self._assoc_dist_m
                    for t in self._tracks
                )
                if not too_close:
                    new_uid = self._next_track_uid
                    self._next_track_uid += 1
                    self._tracks.append(
                        Track(new_uid, det["label_class"], det["X_w"], det["Y_w"], det["Z_w"], curr_time)
                    )

        # Merge duplicate tracks that drift too close
        merged: list[Track] = []
        for t in self._tracks:
            did_merge = False
            for mt in merged:
                if t.label == mt.label:
                    dist = np.sqrt(
                        (t.kf_x - mt.kf_x) ** 2 +
                        (t.kf_y - mt.kf_y) ** 2 +
                        (t.kf_z - mt.kf_z) ** 2
                    )
                    recent_enough = (
                        (curr_time - t.last_ts) <= self._merge_recent_sec and
                        (curr_time - mt.last_ts) <= self._merge_recent_sec
                    )
                    if dist < self._merge_dist_m and recent_enough:
                        # Keep merged position anchored to the stronger (better-established) track
                        # to avoid midpoint drift that can move far from any real detection.
                        t_strength = len(t.history)
                        mt_strength = len(mt.history)
                        if t.last_ts > mt.last_ts or (t.last_ts == mt.last_ts and t_strength > mt_strength):
                            primary, secondary = t, mt
                        else:
                            primary, secondary = mt, t

                        mt.kf_x = primary.kf_x
                        mt.kf_y = primary.kf_y
                        mt.kf_z = primary.kf_z

                        if secondary.history[0][3] < mt.history[0][3]:
                            mt.history.insert(0, secondary.history[0])
                        mt.last_ts = max(mt.last_ts, secondary.last_ts)
                        mt.confirmed = mt.confirmed or secondary.confirmed
                        did_merge = True
                        break
            if not did_merge:
                merged.append(t)
        self._tracks = merged

        # Prune unconfirmed ghost tracks unseen for 1.0 second
        self._tracks = [
            t for t in self._tracks
            if t.confirmed or (curr_time - t.last_ts < 1.0)
        ]

        confirmed_tracks = [t for t in self._tracks if t.confirmed]

        with self._freeze_lock:
            output_tracks = copy.deepcopy(self._frozen_tracks) if semantic_frozen and self._frozen_tracks is not None else confirmed_tracks

        # self.get_logger().info(
        #     f"[{self._received:>6}] ts={sec}_{nanosec:09d} | "
        #     f"pose=({p_cam[0]:+.2f},{p_cam[1]:+.2f},{p_cam[2]:+.2f}) | "
        #     f"{len(detections)} det(s) → {len(confirmed_tracks)} confirmed"
        # )
        # for i, t in enumerate(confirmed_tracks):
        #     self.get_logger().info(
        #         f"         {t.label}_{i:<12} World XYZ=({t.kf_x:+.3f}, {t.kf_y:+.3f}, {t.kf_z:+.3f})m"
        #     )

        # Publish semantic map (ROS topic)
        if self._pub_map is not None:
            msg = SemanticDetections()
            msg.header.stamp = left_msg.header.stamp
            msg.header.frame_id = "world"

            track_labels = self._label_with_instance_ids(output_tracks)
            
            # Publish the persistent world map, not just per-frame detections.
            for t in output_tracks:
                detection = Detection()
                detection.label = track_labels.get(t.uid, t.label)
                detection.position.x = float(t.kf_x)
                detection.position.y = float(t.kf_y)
                detection.position.z = float(t.kf_z)
                msg.detections.append(detection)
            
            self._pub_map.publish(msg)

        # Store a snapshot for the viz timer — no blocking GUI calls here.
        if self._show:
            viz_tracks = copy.deepcopy(output_tracks)
            self._viz_snapshot = {
                "cam_img":    cam_img,
                "depth":      depth,
                "detections": detections,
                "tracks":     viz_tracks,
                "traj_x":     list(self._traj_x),
                "traj_y":     list(self._traj_y),
                "p_cam":      p_cam.copy(),
                "rot_cam":    rot_cam,
                "map_bounds": dict(self._map_bounds) if self._map_bounds else None,
            }

    def _viz_cb(self) -> None:
        """10 Hz timer: render the latest snapshot without blocking detection."""
        snap = self._viz_snapshot
        if snap is None:
            return

        if self._viz_should_quit:
            self.get_logger().info("User quit.")
            rclpy.shutdown()
            return

        if not plt.fignum_exists(self._fig.number):
            self.get_logger().info("Visualization window closed.")
            rclpy.shutdown()
            return

        cam_img    = snap["cam_img"]
        depth      = snap["depth"]
        detections = snap["detections"]
        tracks     = snap["tracks"]
        track_labels = self._label_with_instance_ids(tracks)
        traj_x     = snap["traj_x"]
        traj_y     = snap["traj_y"]
        p_cam      = snap["p_cam"]
        rot_cam    = snap["rot_cam"]
        map_bounds = snap["map_bounds"]

        # 2-D detections panel
        annotated = draw_detections(cam_img, detections)
        annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
        self._ax_det.cla()
        self._ax_det.imshow(annotated_rgb)
        self._ax_det.set_title("2-D Detections")
        self._ax_det.axis("off")

        # Depth panel
        depth_bgr = depth_colormap(depth, (annotated.shape[1], annotated.shape[0]))
        depth_rgb = cv2.cvtColor(depth_bgr, cv2.COLOR_BGR2RGB)
        self._ax_depth.cla()
        self._ax_depth.imshow(depth_rgb)
        self._ax_depth.set_title("Depth (Colormap)")
        self._ax_depth.axis("off")

        # BEV world map
        ax = self._ax_bev
        ax.cla()
        ax.set_title("BEV World Map (X-Y)")
        ax.set_xlabel("X (m)")
        ax.set_ylabel("Y (m)")

        if traj_x:
            ax.plot(traj_x, traj_y, "r-", alpha=0.5, label="Drone Trajectory")

        fwd_world = rot_cam.apply(np.array([1.0, 0.0, 0.0]))
        mag = 0.5
        ax.arrow(
            p_cam[0], p_cam[1],
            fwd_world[0] * mag, fwd_world[1] * mag,
            head_width=0.3, head_length=0.3, fc="r", ec="r",
            zorder=5, label="Current Drone",
        )
        ax.scatter(p_cam[0], p_cam[1], c="k", marker="o", s=20, zorder=6)

        for t in tracks:
            display_label = track_labels.get(t.uid, t.label)
            if t.confirmed:
                ax.scatter(t.kf_x, t.kf_y, c="b", marker="s", s=80, zorder=4)
                ax.text(t.kf_x, t.kf_y + 0.1, display_label,
                        size=10, weight="bold", color="blue", ha="center")
            else:
                ax.scatter(t.kf_x, t.kf_y, c="gray", marker="o", s=30,
                           alpha=0.5, zorder=3)

        ax.legend(loc="lower left", prop={"size": 8})
        ax.grid(True)

        if map_bounds and traj_x:
            map_bounds["xmin"] = min(map_bounds["xmin"], min(traj_x) - 2.0)
            map_bounds["xmax"] = max(map_bounds["xmax"], max(traj_x) + 2.0)
            map_bounds["ymin"] = min(map_bounds["ymin"], min(traj_y) - 2.0)
            map_bounds["ymax"] = max(map_bounds["ymax"], max(traj_y) + 2.0)

        if map_bounds:
            ax.set_xlim([map_bounds["xmin"], map_bounds["xmax"]])
            ax.set_ylim([map_bounds["ymin"], map_bounds["ymax"]])
        ax.set_aspect("equal", adjustable="datalim")

        self._fig.canvas.draw_idle()
        self._fig.canvas.flush_events()

    def destroy_node(self) -> None:
        self._freeze_stop = True
        if self._show:
            plt.close(self._fig)
        super().destroy_node()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="ROS2 YOLO World 3-D detector (subscribes to depth topics)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--model",       default="yolov8s-worldv2.pt",
                   help="YOLO World model weights file")
    p.add_argument("--classes",     default="person bottle",
                   help="Space-separated list of classes to detect")
    p.add_argument("--conf",        type=float, default=0.1,
                   help="YOLO confidence threshold")
    p.add_argument("--show",        action="store_true",
                   help="Display one combined figure (2-D detections, depth, BEV); press q to quit")
    p.add_argument("--no-send",     action="store_true",
                   help="Disable publishing /semantic_map")
    p.add_argument("--n",           type=int, default=0,
                   help="Process at most N frames then exit (0 = run forever)")
    p.add_argument("--sync-slop",   type=float, default=0.05,
                   help="ApproximateTimeSynchronizer slop (seconds)")
    p.add_argument("--queue-size",  type=int, default=10,
                   help="Subscriber queue size for time synchroniser")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    rclpy.init()
    node = YoloDetectorNode(
        model_path=args.model,
        classes=args.classes.split(";"),
        conf=args.conf,
        show=args.show,
        send=not args.no_send,
        sync_slop=args.sync_slop,
        queue_size=args.queue_size,
        n_max=args.n,
    )
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        print(f"\nInterrupted — processed {node._received} frame(s).")
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
