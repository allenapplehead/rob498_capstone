#!/usr/bin/env python3
"""
live_visualizer.py
==================
ROS2 node that shows a live 3-D matplotlib window of the drone position,
voxel obstacle map, planned path, and detected objects.  Refreshes at ~5 Hz.

Subscriptions
-------------
  /voxel_centres              (geometry_msgs/PoseArray)   obstacle voxels
  mavros/local_position/pose  (geometry_msgs/PoseStamped) live drone pose
  /motion_planner/path        (nav_msgs/Path)             current planned path
  /motion_planner/goal        (geometry_msgs/PoseStamped) goal shown immediately on LLM dispatch
  /motion_planner/status      (std_msgs/String)           clears path+goal on DONE/FAILED/ERROR
  /semantic_map               (std_msgs/String)           detected objects (JSON)

Usage
-----
  ros2 run jinglers live_visualizer.py

Requirements
------------
  pip install matplotlib numpy
  sudo apt install python3-tk   # if TkAgg backend is missing
"""

import json
import threading

import rclpy
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy

from geometry_msgs.msg import PoseArray, PoseStamped
from nav_msgs.msg import Path
from std_msgs.msg import String

import matplotlib
matplotlib.use('TkAgg')   # interactive window; works over X11 forwarding
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401


# ---------------------------------------------------------------------------
# ROS2 Node — collects data in callbacks, exposes a thread-safe snapshot()
# ---------------------------------------------------------------------------

class LiveVisualizerNode(Node):

    def __init__(self):
        super().__init__('live_visualizer')
        self.declare_parameter('voxel_size', 0.25)

        best_effort = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )
        reliable = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )

        self._lock    = threading.Lock()
        self._voxels  = []          # [(x, y, z), ...]
        self._pose    = None        # (x, y, z)
        self._path    = []          # [(x, y, z), ...]
        self._goal    = None        # (x, y, z) — set immediately on LLM dispatch
        self._sem_map = {}          # {label: [x, y, z] or None}

        self.create_subscription(PoseArray,   '/voxel_centres',             self._voxel_cb,  reliable)
        self.create_subscription(PoseStamped, 'mavros/local_position/pose', self._pose_cb,   best_effort)
        self.create_subscription(Path,        '/motion_planner/path',       self._path_cb,   reliable)
        self.create_subscription(String,      '/semantic_map',              self._map_cb,    reliable)
        self.create_subscription(PoseStamped, '/motion_planner/goal',       self._goal_cb,   reliable)
        self.create_subscription(String,      '/motion_planner/status',     self._status_cb, reliable)

        self.get_logger().info('LiveVisualizer ready.')

    # ------------------------------------------------------------------
    # Callbacks
    # ------------------------------------------------------------------

    def _voxel_cb(self, msg: PoseArray) -> None:
        voxels = [(p.position.x, p.position.y, p.position.z) for p in msg.poses]
        with self._lock:
            self._voxels = voxels

    def _pose_cb(self, msg: PoseStamped) -> None:
        p = msg.pose.position
        with self._lock:
            self._pose = (p.x, p.y, p.z)

    def _path_cb(self, msg: Path) -> None:
        path = [(ps.pose.position.x, ps.pose.position.y, ps.pose.position.z)
                for ps in msg.poses]
        with self._lock:
            self._path = path

    def _map_cb(self, msg: String) -> None:
        try:
            data = json.loads(msg.data)
            with self._lock:
                self._sem_map = data
        except json.JSONDecodeError:
            pass

    def _goal_cb(self, msg: PoseStamped) -> None:
        p = msg.pose.position
        with self._lock:
            self._goal = (p.x, p.y, p.z)

    def _status_cb(self, msg: String) -> None:
        if any(k in msg.data for k in ('DONE', 'FAILED', 'ERROR')):
            with self._lock:
                self._path = []
                self._goal = None

    # ------------------------------------------------------------------
    # Thread-safe snapshot for the plot loop
    # ------------------------------------------------------------------

    def snapshot(self):
        with self._lock:
            return (
                list(self._voxels),
                self._pose,
                list(self._path),
                self._goal,
                dict(self._sem_map),
            )


# ---------------------------------------------------------------------------
# Main — matplotlib runs on the main thread, ROS2 spins in a daemon thread
# ---------------------------------------------------------------------------

_MAX_VOXELS = 200   # bar3d is per-call — keep low for real-time redraws


def main(args=None):
    rclpy.init(args=args)
    node = LiveVisualizerNode()

    ros_thread = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    ros_thread.start()

    plt.ion()
    fig = plt.figure(figsize=(10, 8))
    ax  = fig.add_subplot(111, projection='3d')
    fig.canvas.manager.set_window_title('Live Drone Visualizer')

    try:
        vs = node.get_parameter('voxel_size').value

        while plt.fignum_exists(fig.number):
            voxels, pose, path, goal, sem_map = node.snapshot()

            ax.cla()

            # --- Obstacles as filled cubes ---------------------------------
            if voxels:
                pts = voxels
                if len(pts) > _MAX_VOXELS:
                    step = len(pts) // _MAX_VOXELS
                    pts  = pts[::step]
                half = vs / 2.0
                for cx, cy, cz in pts:
                    ax.bar3d(cx - half, cy - half, cz - half,
                             vs, vs, vs, color='peru', alpha=0.4, shade=True)
                # invisible point for legend
                ax.scatter([], [], [], s=20, c='peru', alpha=0.6,
                           label=f'obstacles ({len(voxels)})')

            # --- Goal (shown immediately on LLM dispatch) ------------------
            if goal:
                ax.scatter(*goal, s=200, c='red', marker='*',
                           zorder=10, label='goal')

            # --- Planned path ----------------------------------------------
            if path and len(path) >= 2:
                px, py, pz = zip(*path)
                ax.plot(px, py, pz, '-', color='royalblue',
                        linewidth=2, alpha=0.7, label=f'path ({len(path)} wpts)')

            # --- Semantic map objects --------------------------------------
            for label, xyz in sem_map.items():
                if xyz and len(xyz) >= 3 and xyz[2] is not None:
                    ax.scatter(xyz[0], xyz[1], xyz[2], s=120, c='darkorange',
                               marker='*', zorder=10)
                    ax.text(xyz[0], xyz[1], xyz[2] + 0.12, label,
                            fontsize=8, color='darkorange', ha='center')

            # --- Drone position (on top of everything) --------------------
            if pose:
                ax.scatter(*pose, s=220, c='lime', marker='^',
                           zorder=11, label='drone')
                pos_str = f'({pose[0]:.2f}, {pose[1]:.2f}, {pose[2]:.2f}) m'
            else:
                pos_str = 'unknown'

            ax.set_xlabel('X (m)')
            ax.set_ylabel('Y (m)')
            ax.set_zlabel('Z (m)')
            ax.set_title(f'Drone: {pos_str}', fontsize=11)
            handles, labels = ax.get_legend_handles_labels()
            if handles:
                ax.legend(handles, labels, loc='upper left', fontsize=8)

            fig.canvas.draw_idle()
            plt.pause(0.2)   # 5 Hz refresh; also processes window events

    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()
        plt.close('all')


if __name__ == '__main__':
    main()
