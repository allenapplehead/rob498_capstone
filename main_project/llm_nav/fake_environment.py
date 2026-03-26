#!/usr/bin/env python3
# Copyright (c) 2024 ROB498 Capstone Team. All rights reserved.
# SPDX-License-Identifier: MIT
"""
fake_environment.py
===================
ROS2 node that simulates the sensor pipeline so the LLM navigation stack
can be tested without a camera or a flying drone.

Publishes three topics that the rest of the stack depends on:

  /semantic_map                  (std_msgs/String)
      JSON dict of { label: [x, y, z] } — the fake "YOLO detector" output.

  mavros/local_position/pose     (geometry_msgs/PoseStamped)
      Fake drone position (configurable, static by default).

  /voxel_centres                 (geometry_msgs/PoseArray)
      Fake obstacle voxels — a handful of pillars between the drone and
      the objects so the motion planner has something to route around.

Parameters
----------
  semantic_map       string  JSON object map.  Default has apple, bottle,
                             chair, and person (no depth).
  drone_x            float   Drone X position [m].   Default: 0.0
  drone_y            float   Drone Y position [m].   Default: 0.0
  drone_z            float   Drone Z position [m].   Default: 1.0
  obstacles_enabled  bool    Publish pillar obstacles. Default: True
  voxel_size         float   Voxel edge length [m].   Default: 0.1

Usage
-----
  # Default environment (apple, bottle, chair; 3 pillars)
  ros2 run jinglers fake_environment.py

  # Custom object positions
  ros2 run jinglers fake_environment.py --ros-args \\
      -p semantic_map:='{"apple":[1.0,1.5,1.0],"bottle":[2.5,0.5,1.0]}'

  # No obstacles (open space)
  ros2 run jinglers fake_environment.py --ros-args -p obstacles_enabled:=false

  # Move the fake drone
  ros2 run jinglers fake_environment.py --ros-args \\
      -p drone_x:=1.0 -p drone_y:=0.5 -p drone_z:=1.2

Run the full pipeline
---------------------
  Terminal 1 — fake sensor data:
    ros2 run jinglers fake_environment.py

  Terminal 2 — LLM agent (Tkinter GUI):
    ros2 run jinglers llm_agent_node.py

  Terminal 3 — motion planner:
    ros2 run jinglers fast_motion_planner.py --ros-args \\
        -p voxel_size:=0.1 -p safety_margin:=0.2 \\
        -p planning_bounds:="[-0.5, 4.0, -0.5, 4.0, 0.0, 2.5]"

  Terminal 4 — visualise result (saves ~/motion_plan_result.png):
    ros2 run jinglers visualize_plan.py

  Then type "navigate to the apple" in the LLM agent GUI.
"""

import json
import math
import threading

import rclpy
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy

from geometry_msgs.msg import PoseArray, PoseStamped, Quaternion
from std_msgs.msg import String


# ---------------------------------------------------------------------------
# Default fake semantic map
# ---------------------------------------------------------------------------

_DEFAULT_SEMANTIC_MAP = json.dumps({
    "apple":  [1.0, 1.5, 1.0],
    "bottle": [2.5, 0.5, 1.0],
    "chair":  [3.0, 3.0, 0.5],
    "person": None,
})


# ---------------------------------------------------------------------------
# Obstacle geometry helpers
# ---------------------------------------------------------------------------

def _pillar_voxels(cx: float, cy: float, z_min: float, z_max: float,
                   voxel_size: float) -> list:
    """Return voxel centre positions for a 1-voxel-wide pillar."""
    voxels = []
    z = z_min
    while z <= z_max + 1e-6:
        voxels.append((cx, cy, z))
        z = round(z + voxel_size, 6)
    return voxels


def build_obstacles(voxel_size: float) -> list:
    """
    Dense pillar field matching the standalone test environment.
    Each pillar is a 2×2 voxel (0.2 × 0.2 m) column at varying heights.
    """
    pillar_specs = [
        # first wall (x ≈ 1.0)
        (1.0, 0.4,  0.1, 1.8),
        (1.0, 1.0,  0.1, 2.0),
        (1.0, 1.8,  0.1, 1.5),
        (1.0, 2.6,  0.1, 1.8),
        # mid wall (x ≈ 2.0)
        (2.0, 0.2,  0.1, 1.6),
        (2.0, 1.2,  0.1, 2.2),
        (2.0, 2.0,  0.1, 1.4),
        (2.0, 3.2,  0.1, 1.9),
        # back field scatter
        (2.6, 0.8,  0.1, 1.3),
        (2.8, 2.5,  0.1, 2.0),
        (3.2, 1.5,  0.1, 1.7),
        (3.4, 0.4,  0.1, 1.2),
        (2.7, 2.4,  0.1, 1.5),
        # low horizontal shelf forcing altitude changes
        (1.4, 0.6,  0.6, 0.9),
        (1.4, 0.8,  0.6, 0.9),
        (1.4, 1.0,  0.6, 0.9),
        (1.4, 1.2,  0.6, 0.9),
        (1.4, 1.4,  0.6, 0.9),
        (1.4, 1.6,  0.6, 0.9),
    ]
    voxels = []
    for cx, cy, z_lo, z_hi in pillar_specs:
        for dx in (0.0, voxel_size):
            for dy in (0.0, voxel_size):
                voxels.extend(_pillar_voxels(cx + dx, cy + dy, z_lo, z_hi, voxel_size))
    return voxels


# ---------------------------------------------------------------------------
# Node
# ---------------------------------------------------------------------------

class FakeEnvironmentNode(Node):

    def __init__(self):
        super().__init__('fake_environment')

        # ---- Parameters ----
        self.declare_parameter('semantic_map',      _DEFAULT_SEMANTIC_MAP)
        self.declare_parameter('drone_x',           0.0)
        self.declare_parameter('drone_y',           0.0)
        self.declare_parameter('drone_z',           1.0)
        self.declare_parameter('obstacles_enabled', True)
        self.declare_parameter('voxel_size',        0.1)
        self.declare_parameter('drone_speed',       1.0)   # m/s simulated flight speed

        sem_json       = self.get_parameter('semantic_map').value
        self._dx       = self.get_parameter('drone_x').value
        self._dy       = self.get_parameter('drone_y').value
        self._dz       = self.get_parameter('drone_z').value
        obs_on         = self.get_parameter('obstacles_enabled').value
        vs             = self.get_parameter('voxel_size').value
        self._speed    = self.get_parameter('drone_speed').value

        # Simulated setpoint (where the motion planner wants us to go)
        self._sp_x     = self._dx
        self._sp_y     = self._dy
        self._sp_z     = self._dz
        self._lock     = threading.Lock()

        # Parse + validate semantic map
        try:
            sem_map = json.loads(sem_json)
            assert isinstance(sem_map, dict)
        except (json.JSONDecodeError, AssertionError):
            self.get_logger().error(
                f'semantic_map parameter is not valid JSON — using default.\n  Got: {sem_json}'
            )
            sem_map = json.loads(_DEFAULT_SEMANTIC_MAP)

        self._sem_map_msg = String()
        self._sem_map_msg.data = json.dumps(sem_map)

        # Build obstacle list
        self._obstacle_voxels = build_obstacles(vs) if obs_on else []

        # ---- QoS ----
        reliable = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )
        sensor = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )

        # ---- Publishers ----
        self._pub_map    = self.create_publisher(String,      '/semantic_map',              reliable)
        self._pub_pose   = self.create_publisher(PoseStamped, 'mavros/local_position/pose', sensor)
        self._pub_voxels = self.create_publisher(PoseArray,   '/voxel_centress',             reliable)

        # ---- Subscribers ----
        # Follow the motion planner's setpoints to simulate the drone flying
        self.create_subscription(PoseStamped, 'mavros/setpoint_position/local',
                                 self._setpoint_cb, sensor)

        # ---- Timers ----
        # Pose at 20 Hz (matches real MAVROS rate)
        self.create_timer(0.05,  self._publish_pose)
        # Semantic map + voxel map at 1 Hz (objects don't move)
        self.create_timer(1.0,   self._publish_map)
        self.create_timer(1.0,   self._publish_voxels)

        # Log startup summary
        self.get_logger().info('FakeEnvironmentNode started.')
        self.get_logger().info(f'  Drone position : ({self._dx:.2f}, {self._dy:.2f}, {self._dz:.2f}) m')
        self.get_logger().info(f'  Drone speed    : {self._speed:.1f} m/s (simulated)')
        self.get_logger().info(f'  Objects        : {list(sem_map.keys())}')
        self.get_logger().info(f'  Obstacles      : {"enabled (" + str(len(self._obstacle_voxels)) + " voxels)" if obs_on else "disabled"}')

    # ------------------------------------------------------------------
    # Timer callbacks
    # ------------------------------------------------------------------

    def _setpoint_cb(self, msg: PoseStamped) -> None:
        """Track the motion planner's current setpoint."""
        with self._lock:
            self._sp_x = msg.pose.position.x
            self._sp_y = msg.pose.position.y
            self._sp_z = msg.pose.position.z

    def _publish_pose(self) -> None:
        """Move the simulated drone toward the current setpoint at drone_speed m/s."""
        dt = 0.05  # matches 20 Hz timer
        with self._lock:
            tx, ty, tz = self._sp_x, self._sp_y, self._sp_z

        dx = tx - self._dx
        dy = ty - self._dy
        dz = tz - self._dz
        dist = math.sqrt(dx * dx + dy * dy + dz * dz)
        step = self._speed * dt

        if dist > step:
            scale = step / dist
            self._dx += dx * scale
            self._dy += dy * scale
            self._dz += dz * scale
        else:
            self._dx, self._dy, self._dz = tx, ty, tz

        msg = PoseStamped()
        msg.header.stamp    = self.get_clock().now().to_msg()
        msg.header.frame_id = 'map'
        msg.pose.position.x = self._dx
        msg.pose.position.y = self._dy
        msg.pose.position.z = self._dz
        msg.pose.orientation.w = 1.0
        self._pub_pose.publish(msg)

    def _publish_map(self) -> None:
        self._pub_map.publish(self._sem_map_msg)

    def _publish_voxels(self) -> None:
        pa = PoseArray()
        pa.header.stamp    = self.get_clock().now().to_msg()
        pa.header.frame_id = 'map'
        for x, y, z in self._obstacle_voxels:
            from geometry_msgs.msg import Pose, Point
            p = Pose()
            p.position.x = x
            p.position.y = y
            p.position.z = z
            p.orientation.w = 1.0
            pa.poses.append(p)
        self._pub_voxels.publish(pa)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main(args=None):
    rclpy.init(args=args)
    node = FakeEnvironmentNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
