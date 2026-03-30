#!/usr/bin/env python3
"""
nav_comm_node.py
================
Interactive comm node for the LLM navigation demo.

Handles takeoff, OFFBOARD keepalive, and landing while the LLM agent +
fast_motion_planner handle the actual navigation goals.

Key behaviour
-------------
* Press Enter to LAUNCH — drone ascends to HOVER_HEIGHT above takeoff.
* Press Enter again once stable — enters HOVER mode where the LLM can fly.
* In HOVER mode this node continuously publishes hold-position setpoints so
  PX4 stays in OFFBOARD mode between navigation commands.
* When fast_motion_planner reports "EXECUTING" this node suppresses its own
  setpoints and lets the planner drive.  When the planner reports DONE /
  FAILED / ERROR this node resumes publishing the hold setpoint (updated to
  wherever the drone stopped).
* Press Enter to LAND — soft descend at LAND_STEP m/tick.
* Ctrl-C at any stage → safe land.

Run order
---------
  ros2 launch jinglers mavros.launch.py
  ros2 run jinglers redirect_pose.py
  ros2 run jinglers semantic_map_bridge.py
  ros2 run jinglers fast_motion_planner.py
  ros2 run jinglers llm_agent_node.py
  ros2 run jinglers nav_comm_node.py          # ← this file
"""

import math
import threading
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from geometry_msgs.msg import PoseStamped
from std_msgs.msg import String

# ── Tuning ────────────────────────────────────────────────────────────────────
HOVER_HEIGHT    = 0.5    # m above takeoff point
CONTROL_RATE_HZ = 20
LAND_STEP       = 0.025  # m descended per control tick during LAND


class NavCommNode(Node):

    def __init__(self):
        super().__init__('nav_comm_node')

        self._lock               = threading.Lock()
        self._pose               = None   # latest PoseStamped from MAVROS
        self._mode               = 'IDLE'
        self._hover              = None   # (x, y, z) hold target
        self._landing_z          = None
        self._planner_executing  = False  # True while fast_motion_planner owns setpoints

        qos_be = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )
        qos_rel = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )

        self.create_subscription(PoseStamped, 'mavros/local_position/pose',
                                 self._pose_cb, qos_be)
        self.create_subscription(String, '/motion_planner/status',
                                 self._status_cb, qos_rel)

        self._pub = self.create_publisher(PoseStamped,
                                          'mavros/setpoint_position/local', 10)
        self.create_timer(1.0 / CONTROL_RATE_HZ, self._tick)

    # ── Callbacks ─────────────────────────────────────────────────────────────

    def _pose_cb(self, msg: PoseStamped):
        with self._lock:
            self._pose = msg

    def _status_cb(self, msg: String):
        status = msg.data
        with self._lock:
            if 'EXECUTING' in status:
                if not self._planner_executing:
                    self.get_logger().info('Motion planner EXECUTING — ceding setpoints.')
                self._planner_executing = True
            elif any(k in status for k in ('DONE', 'FAILED', 'ERROR')):
                if self._planner_executing:
                    self.get_logger().info('Motion planner idle — resuming hover keepalive.')
                    # Update hover to wherever the drone stopped
                    if self._pose is not None:
                        p = self._pose.pose.position
                        self._hover = (p.x, p.y, p.z)
                self._planner_executing = False

    # ── Public control API (called from main thread) ──────────────────────────

    def pose_valid(self) -> bool:
        with self._lock:
            p = self._pose
        if p is None:
            return False
        o = p.pose.orientation
        return not (o.x == 0.0 and o.y == 0.0 and o.z == 0.0 and o.w == 0.0)

    def launch(self):
        with self._lock:
            if self._pose is None:
                raise RuntimeError('No pose — is redirect_pose.py running?')
            p = self._pose.pose.position
            self._hover = (p.x, p.y, p.z + HOVER_HEIGHT)
            self._mode  = 'LAUNCH'
        self.get_logger().info(f'LAUNCH — hover target {self._hover}')

    def start_hover(self):
        """Transition from LAUNCH to HOVER (LLM mode active)."""
        with self._lock:
            if self._hover is None:
                raise RuntimeError('Call launch() first.')
            self._mode = 'HOVER'
        self.get_logger().info('HOVER — LLM navigation active.')

    def land(self):
        with self._lock:
            self._landing_z = None
            self._mode      = 'LAND'
        self.get_logger().info('LAND')

    # ── Control loop ──────────────────────────────────────────────────────────

    def _publish(self, x, y, z, yaw=None):
        msg = PoseStamped()
        msg.header.stamp    = self.get_clock().now().to_msg()
        msg.header.frame_id = 'map'
        msg.pose.position.x = float(x)
        msg.pose.position.y = float(y)
        msg.pose.position.z = float(z)
        if yaw is not None:
            msg.pose.orientation.z = math.sin(yaw / 2.0)
            msg.pose.orientation.w = math.cos(yaw / 2.0)
        else:
            with self._lock:
                pose = self._pose
            if pose:
                msg.pose.orientation = pose.pose.orientation
            else:
                msg.pose.orientation.w = 1.0
        self._pub.publish(msg)

    def _tick(self):
        with self._lock:
            mode               = self._mode
            hover              = self._hover
            landing_z          = self._landing_z
            planner_executing  = self._planner_executing

        if mode == 'IDLE' or not self.pose_valid():
            return

        if mode == 'LAUNCH':
            hx, hy, hz = hover
            self._publish(hx, hy, hz)

        elif mode == 'HOVER':
            if planner_executing:
                return  # fast_motion_planner is driving, stay silent
            hx, hy, hz = hover
            self._publish(hx, hy, hz)

        elif mode == 'LAND':
            hx = hover[0] if hover else self._pose.pose.position.x
            hy = hover[1] if hover else self._pose.pose.position.y
            with self._lock:
                if self._landing_z is None:
                    self._landing_z = self._pose.pose.position.z
                self._landing_z = max(self._landing_z - LAND_STEP, -0.05)
                landing_z = self._landing_z
            self._publish(hx, hy, landing_z)


# ── Interactive entry point ───────────────────────────────────────────────────

def main():
    rclpy.init()
    node = NavCommNode()

    ros_thread = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    ros_thread.start()

    print('\n' + '='*50)
    print(' LLM Nav Comm Node')
    print('='*50 + '\n')

    try:
        print('Waiting for pose...')
        while not node.pose_valid():
            time.sleep(0.1)
        print('Pose received.\n')

        input('[PRESS ENTER] to LAUNCH (drone ascends to hover)...')
        node.launch()
        print('>>> Ascending. Wait until stable.\n')

        input('[PRESS ENTER] once stable to enable LLM navigation...')
        node.start_hover()
        print('>>> HOVER mode active. Use the LLM agent to navigate.\n')

        input('[PRESS ENTER] to LAND...')
        node.land()
        print('>>> Landing.\n')

        input('[PRESS ENTER] to exit...')

    except KeyboardInterrupt:
        print('\n[!] Ctrl-C — commanding land.')
        node.land()

    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
