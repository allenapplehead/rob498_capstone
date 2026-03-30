#!/usr/bin/env python3
"""
visualize_plan.py
=================
ROS2 node that listens for a motion plan and immediately plots the result.

Subscribes
----------
  /voxel_centres          (geometry_msgs/PoseArray)  — obstacle voxels
  /motion_planner/path    (nav_msgs/Path)             — planned waypoints
  mavros/local_position/pose (geometry_msgs/PoseStamped) — drone position

The moment a new path arrives, a 3-D matplotlib figure pops up showing
the obstacle cloud, the planned path, and the drone's current position.

Usage
-----
  python3 visualize_plan.py          # run standalone (no colcon needed)
  ros2 run jinglers visualize_plan.py
"""

import os
import sys
import threading

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from geometry_msgs.msg import PoseArray, PoseStamped
from nav_msgs.msg import Path

import matplotlib
matplotlib.use('Agg')  # non-interactive — saves to file, no display needed
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
import numpy as np


_MAX_CUBES = 300   # subsample above this — bar3d is per-call so cap it


class PlanVisualizer(Node):
    def __init__(self):
        super().__init__('plan_visualizer')
        self.declare_parameter('voxel_size', 0.1)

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

        self._voxels = []   # list of (x, y, z)
        self._pose   = None  # (x, y, z) drone position
        self._lock   = threading.Lock()

        self.create_subscription(PoseArray,   '/voxel_centres',          self._voxel_cb, reliable)
        self.create_subscription(PoseStamped, 'mavros/local_position/pose', self._pose_cb, best_effort)
        self.create_subscription(Path,        '/motion_planner/path',    self._path_cb,  reliable)

        self.get_logger().info('Waiting for a path on /motion_planner/path ...')

    def _voxel_cb(self, msg: PoseArray):
        with self._lock:
            self._voxels = [(p.position.x, p.position.y, p.position.z) for p in msg.poses]

    def _pose_cb(self, msg: PoseStamped):
        with self._lock:
            p = msg.pose.position
            self._pose = (p.x, p.y, p.z)

    def _path_cb(self, msg: Path):
        with self._lock:
            voxels = list(self._voxels)
            pose   = self._pose
            path   = [(ps.pose.position.x, ps.pose.position.y, ps.pose.position.z)
                      for ps in msg.poses]

        if not path:
            self.get_logger().warn('Received empty path — nothing to plot.')
            return

        self.get_logger().info(
            f'Path received: {len(path)} waypoints, {len(voxels)} voxels cached. Plotting ...'
        )
        self._plot(voxels, path, pose)

    def _plot(self, voxels, path, drone_pos):
        vs  = self.get_parameter('voxel_size').value
        fig = plt.figure(figsize=(12, 9))
        ax  = fig.add_subplot(111, projection='3d')

        # --- Entire voxel map as filled cubes ---
        if voxels:
            pts = voxels
            if len(pts) > _MAX_CUBES:
                step = len(pts) // _MAX_CUBES
                pts  = pts[::step]
            half = vs / 2.0
            for cx, cy, cz in pts:
                ax.bar3d(cx - half, cy - half, cz - half,
                         vs, vs, vs, color='peru', alpha=0.4, shade=True)
            # invisible scatter for the legend entry
            ax.scatter([], [], [], s=40, c='peru', alpha=0.6,
                       label=f'voxels ({len(voxels)})')

        # --- Motion plan on top ---
        px = [p[0] for p in path]
        py = [p[1] for p in path]
        pz = [p[2] for p in path]
        ax.plot(px, py, pz, '-o', color='royalblue', linewidth=3,
                markersize=6, zorder=10, label=f'path ({len(path)} waypoints)')
        ax.scatter(*path[0],  s=200, c='lime',    marker='*', zorder=11, label='start')
        ax.scatter(*path[-1], s=200, c='red',     marker='*', zorder=11, label='goal')

        if drone_pos:
            ax.scatter(*drone_pos, s=200, c='magenta', marker='^', zorder=11, label='drone')

        ax.set_xlabel('X (m)')
        ax.set_ylabel('Y (m)')
        ax.set_zlabel('Z (m)')
        ax.set_title(f'Motion planner — {len(voxels)} voxels, {len(path)} waypoints')
        ax.legend()
        plt.tight_layout()
        out = os.path.expanduser('~/motion_plan_result.png')
        plt.savefig(out, dpi=140, bbox_inches='tight')
        plt.close()
        self.get_logger().info(f'Saved plot to {out}')


def main():
    rclpy.init()
    node = PlanVisualizer()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
