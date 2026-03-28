#!/usr/bin/env python3
"""
simple_square_mission_node.py – ROB498 Capstone
Square mission: takeoff → 4 corners × 2 laps → return to origin → land.

Yaw snaps at each corner to face the centre of the square (90° turn per corner).
Heading is held constant along each edge.

Start:  ros2 service call /square_mission/start std_srvs/srv/Trigger
"""

import math
import numpy as np
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped
from std_srvs.srv import Trigger
from rclpy.qos import QoSProfile, QoSReliabilityPolicy

# ── Mission parameters ────────────────────────────────────────────────────────
HOVER_HEIGHT     = 0.5    # m above take-off ground
WAYPOINT_RADIUS  = 0.20   # arrival threshold (m)
LAND_STEP        = 0.025  # m descended per tick during landing
CONTROL_RATE_HZ  = 20

# Corner offsets (dx, dy) relative to take-off position, repeated for 2 laps
CORNER_OFFSETS = [
    (-1.0,  0.0),   # bottom-left
    (-1.0, +2.0),   # top-left
    (+1.0, +2.0),   # top-right
    (+1.0,  0.0),   # bottom-right
] * 2  # two full laps



class SimpleSquareMissionNode(Node):

    def __init__(self):
        super().__init__('simple_square_mission')

        qos = QoSProfile(reliability=QoSReliabilityPolicy.RELIABLE, depth=10)

        self.create_service(Trigger, 'square_mission/start', self.callback_launch)
        self.create_subscription(PoseStamped, 'mavros/local_position/pose', self.callback_pose, qos)
        self.pub_setpoint = self.create_publisher(PoseStamped, '/mavros/setpoint_position/local', qos)
        self.create_timer(1.0 / CONTROL_RATE_HZ, self.control_loop)

        self.state           = 'Idle'
        self.current_pose    = None   # np.array [x, y, z]
        self.initial_pos     = None   # captured on launch
        self.waypoints       = None   # list of np.array [x, y, z]
        self.yaws            = None   # yaw (rad) for each waypoint leg
        self.wp_index        = 0
        self.landing_z       = None

        self.get_logger().info(
            'SimpleSquareMissionNode ready.\n'
            '  ros2 service call /square_mission/start std_srvs/srv/Trigger'
        )

    # ── Callbacks ─────────────────────────────────────────────────────────────

    def callback_launch(self, request, response):
        if self.state not in ('Idle', 'Done'):
            response.success = False
            response.message = f'Already running (state={self.state})'
            return response
        self.state       = 'Launch'
        self.wp_index    = 0
        self.initial_pos = None
        self.waypoints   = None
        self.yaws        = None
        self.landing_z   = None
        self.get_logger().info('Launch requested – taking off.')
        response.success = True
        response.message = 'Drone taking off.'
        return response

    def callback_pose(self, msg: PoseStamped):
        self.current_pose = np.array([
            msg.pose.position.x,
            msg.pose.position.y,
            msg.pose.position.z,
        ])
        if self.initial_pos is None and self.state == 'Launch':
            self.initial_pos = self.current_pose.copy()
            self.get_logger().info(
                f'Initial position captured: {self.initial_pos}'
            )

    # ── Control loop ──────────────────────────────────────────────────────────

    def control_loop(self):
        if self.state == 'Idle' or self.state == 'Done':
            return
        if self.current_pose is None or self.initial_pos is None:
            return

        if self.state == 'Launch':
            target = self.initial_pos + np.array([0.0, 0.0, HOVER_HEIGHT])
            self.publish_setpoint(target)
            if self.reached(target):
                self._build_waypoints()
                self.state = 'Mission'
                self.get_logger().info('Hover reached – starting square mission.')

        elif self.state == 'Mission':
            target = self.waypoints[self.wp_index]
            yaw    = self.yaws[self.wp_index]
            self.publish_setpoint(target, yaw=yaw)
            self.get_logger().info(
                f'WP {self.wp_index + 1}/{len(self.waypoints)} '
                f'target={target}  dist={np.linalg.norm(self.current_pose - target):.3f} m',
                throttle_duration_sec=1.0,
            )
            if self.reached(target):
                self.get_logger().info(f'Reached waypoint {self.wp_index + 1}.')
                self.wp_index += 1
                if self.wp_index >= len(self.waypoints):
                    self.state = 'Return'
                    self.get_logger().info('All waypoints done – returning to origin.')

        elif self.state == 'Return':
            target = self.initial_pos + np.array([0.0, 0.0, HOVER_HEIGHT])
            self.publish_setpoint(target)
            if self.reached(target):
                self.state = 'Land'
                self.get_logger().info('At origin – landing.')

        elif self.state == 'Land':
            if self.landing_z is None:
                self.landing_z = self.current_pose[2]
            self.landing_z = max(self.landing_z - LAND_STEP, -0.05)
            self.publish_setpoint(
                np.array([self.initial_pos[0], self.initial_pos[1], self.landing_z])
            )
            if self.landing_z <= -0.05:
                self.get_logger().info('Landed. Mission done.')
                self.state = 'Done'

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _build_waypoints(self):
        """Build the flat waypoint list and precompute per-leg yaws.

        Yaw for each leg = right-hand perpendicular of the travel direction,
        which points inward (toward the square interior) for clockwise flight.
        Formula: travel dir (tdx, tdy) → inward yaw = atan2(-tdx, tdy)

        Headings per leg for the standard 2×2 m square:
          approach  (0,0)→(-1, 0): yaw =  90° (facing +y, into square)
          left edge (-1,0)→(-1,+2): yaw =   0° (facing +x)   ← 90° snap at corner 0
          top  edge (-1,2)→(+1,+2): yaw = -90° (facing -y)
          right edge(+1,2)→(+1, 0): yaw = 180° (facing -x)
        """
        self.waypoints = []
        self.yaws      = []

        prev = self.initial_pos[:2]               # start from take-off XY
        for dx, dy in CORNER_OFFSETS:
            wp  = self.initial_pos + np.array([dx, dy, HOVER_HEIGHT])
            cur = self.initial_pos[:2] + np.array([dx, dy])

            # Normalised travel direction for this leg
            tvec = cur - prev
            tvec = tvec / np.linalg.norm(tvec)
            tdx, tdy = tvec

            # Inward yaw = right-hand perpendicular of travel direction
            yaw = math.atan2(-tdx, tdy)

            self.waypoints.append(wp)
            self.yaws.append(yaw)
            prev = cur

        self.get_logger().info(
            f'Waypoints built ({len(self.waypoints)} total):\n' +
            '\n'.join(
                f'  [{i}] {wp}  yaw={math.degrees(y):.1f}°'
                for i, (wp, y) in enumerate(zip(self.waypoints, self.yaws))
            )
        )

    def reached(self, target):
        return np.linalg.norm(self.current_pose - target) < WAYPOINT_RADIUS

    def publish_setpoint(self, position, yaw=None):
        msg = PoseStamped()
        msg.header.stamp    = self.get_clock().now().to_msg()
        msg.header.frame_id = 'map'
        msg.pose.position.x = float(position[0])
        msg.pose.position.y = float(position[1])
        msg.pose.position.z = float(position[2])
        if yaw is not None:
            msg.pose.orientation.z = math.sin(yaw / 2.0)
            msg.pose.orientation.w = math.cos(yaw / 2.0)
        self.pub_setpoint.publish(msg)


# ── Entry point ───────────────────────────────────────────────────────────────

def main(args=None):
    rclpy.init(args=args)
    node = SimpleSquareMissionNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
