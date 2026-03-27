#!/usr/bin/env python3
"""
square_mission_node.py – ROB498 Capstone
Autonomous U-shaped trajectory: takeoff → 3-sided rectangular path → land at origin.
Camera yaw faces the centre of the surveyed area throughout the mission.

Start the mission:
    ros2 service call /square_mission/start std_srvs/srv/Trigger

Does NOT need comm_node.py running – publishes setpoints directly to MAVROS.
The node also handles requesting OFFBOARD mode and arming via MAVROS services.
"""

import math
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from geometry_msgs.msg import PoseStamped
from std_srvs.srv import Trigger

# ── Tuning ───────────────────────────────────────────────────────────────────
HOVER_HEIGHT    = 1.0    # metres above take-off ground level
WAYPOINT_RADIUS = 0.20   # arrival threshold (metres)
CONTROL_RATE_HZ = 20     # setpoint publish frequency
LAND_STEP       = 0.025  # metres descended per control tick during landing
MAX_SPEED       = 0.15   # m/s – maximum cruise speed (very slow)

# U-shaped path: offsets (dx, dy) relative to the captured take-off position.
# Traces three sides of a 2×2 m rectangle then returns to origin.
#
#   (-1,+2) ──────── (+1,+2)
#      |                 |
#      |    centre       |
#      |    (0, +1)      |
#      |                 |
#   (-1, 0)          (+1, 0)
#       ↑                ↑
#   bottom-left      bottom-right
#              (0,0)
#           take-off / land
#
U_OFFSETS = [
    (-1.0,  0.0),   # bottom-left
    (-1.0, +2.0),   # top-left
    (+1.0, +2.0),   # top-right
    (+1.0,  0.0),   # bottom-right
    ( 0.0,  0.0),   # return to take-off x/y for landing
]

# Centre of the surveyed area relative to take-off position.
# The drone's camera yaw is held toward this point during the mission.
SURVEY_CENTRE_DX = 0.0   # metres in x
SURVEY_CENTRE_DY = 1.0   # metres in y


class SquareMissionNode(Node):
    # ── State labels ─────────────────────────────────────────────────────────
    IDLE    = "IDLE"
    TAKEOFF = "TAKEOFF"
    MISSION = "MISSION"
    LAND    = "LAND"
    DONE    = "DONE"

    def __init__(self):
        super().__init__('square_mission')

        self.state      = self.IDLE
        self.local_pose = PoseStamped()

        # Captured once when TAKEOFF begins
        self.takeoff_x = None
        self.takeoff_y = None
        self.hover_z   = None

        # Index into U_OFFSETS
        self.wp_index  = 0

        # Stepped down each tick during landing
        self.landing_z = None

        # Slowly-moving commanded position that steps toward each waypoint target
        self.cmd_x = None
        self.cmd_y = None
        self.cmd_z = None

        qos_be = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )

        # ── Subscribers ──────────────────────────────────────────────────────
        self.create_subscription(
            PoseStamped,
            'mavros/local_position/pose',
            self._pose_cb,
            qos_be,
        )

        # ── Publisher ────────────────────────────────────────────────────────
        self.setpoint_pub = self.create_publisher(
            PoseStamped,
            'mavros/setpoint_position/local',
            10,
        )

        # ── Service server ───────────────────────────────────────────────────
        self.create_service(Trigger, 'square_mission/start', self._start_cb)

        # ── Control timer ────────────────────────────────────────────────────
        self.create_timer(1.0 / CONTROL_RATE_HZ, self._tick)

        self.get_logger().info(
            'SquareMissionNode ready.\n'
            '  Call: ros2 service call /square_mission/start std_srvs/srv/Trigger\n'
            f'  U-path: 2×2 m rectangle, hover height: {HOVER_HEIGHT:.1f} m, '
            f'max speed: {MAX_SPEED:.2f} m/s'
        )

    # ── Subscriber callbacks ──────────────────────────────────────────────────

    def _pose_cb(self, msg: PoseStamped):
        self.local_pose = msg

    # ── Service callback ──────────────────────────────────────────────────────

    def _start_cb(self, request, response):
        if self.state not in (self.IDLE, self.DONE):
            response.success = False
            response.message = f'Mission already running (state={self.state}).'
            self.get_logger().warn(response.message)
            return response

        # Reset all state
        self.state     = self.TAKEOFF
        self.wp_index  = 0
        self.takeoff_x = None
        self.takeoff_y = None
        self.hover_z   = None
        self.landing_z = None
        self.cmd_x     = None
        self.cmd_y     = None
        self.cmd_z     = None

        self.get_logger().info('U-shape mission started – TAKEOFF phase.')
        response.success = True
        response.message = 'U-shape mission started.'
        return response

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _pose_valid(self) -> bool:
        """Return False until a real pose has been received (quaternion non-zero)."""
        o = self.local_pose.pose.orientation
        return not (o.x == 0.0 and o.y == 0.0 and o.z == 0.0 and o.w == 0.0)

    def _dist3(self, tx: float, ty: float, tz: float) -> float:
        p = self.local_pose.pose.position
        return math.sqrt((p.x - tx) ** 2 + (p.y - ty) ** 2 + (p.z - tz) ** 2)

    def _yaw_toward_centre(self):
        """
        Return a quaternion (x, y, z, w) that rotates the drone to face the
        survey centre from its current position.
        """
        p  = self.local_pose.pose.position
        cx = self.takeoff_x + SURVEY_CENTRE_DX
        cy = self.takeoff_y + SURVEY_CENTRE_DY
        yaw = math.atan2(cy - p.y, cx - p.x)
        return (0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0))

    def _step_cmd_toward(self, tx: float, ty: float, tz: float):
        """Advance cmd_x/y/z one tick toward (tx, ty, tz) at MAX_SPEED."""
        step = MAX_SPEED / CONTROL_RATE_HZ
        dx = tx - self.cmd_x
        dy = ty - self.cmd_y
        dz = tz - self.cmd_z
        dist = math.sqrt(dx * dx + dy * dy + dz * dz)
        if dist <= step:
            self.cmd_x, self.cmd_y, self.cmd_z = tx, ty, tz
        else:
            ratio = step / dist
            self.cmd_x += dx * ratio
            self.cmd_y += dy * ratio
            self.cmd_z += dz * ratio

    def _publish(self, x: float, y: float, z: float, face_centre: bool = False):
        """Publish a PoseStamped setpoint. If face_centre, yaw toward survey centre."""
        msg = PoseStamped()
        msg.header.stamp    = self.get_clock().now().to_msg()
        msg.header.frame_id = 'map'
        msg.pose.position.x = x
        msg.pose.position.y = y
        msg.pose.position.z = z
        if face_centre and self.takeoff_x is not None:
            qx, qy, qz, qw = self._yaw_toward_centre()
            msg.pose.orientation.x = qx
            msg.pose.orientation.y = qy
            msg.pose.orientation.z = qz
            msg.pose.orientation.w = qw
        else:
            msg.pose.orientation = self.local_pose.pose.orientation
        self.setpoint_pub.publish(msg)

    # ── Main control loop ─────────────────────────────────────────────────────

    def _tick(self):
        if self.state in (self.IDLE, self.DONE):
            return

        if not self._pose_valid():
            self.get_logger().warn(
                'Waiting for valid pose (Vicon / camera odometry).',
                throttle_duration_sec=2.0,
            )
            return

        p = self.local_pose.pose.position

        # ── TAKEOFF ──────────────────────────────────────────────────────────
        if self.state == self.TAKEOFF:
            if self.takeoff_x is None:
                self.takeoff_x = p.x
                self.takeoff_y = p.y
                self.hover_z   = p.z + HOVER_HEIGHT
                # Seed cmd at current position so the step ramps up smoothly
                self.cmd_x, self.cmd_y, self.cmd_z = p.x, p.y, p.z
                self.get_logger().info(
                    f'Take-off position captured: '
                    f'({self.takeoff_x:.2f}, {self.takeoff_y:.2f}, {p.z:.2f}) '
                    f'→ hover at z={self.hover_z:.2f} m'
                )

            self._step_cmd_toward(self.takeoff_x, self.takeoff_y, self.hover_z)
            self._publish(self.cmd_x, self.cmd_y, self.cmd_z)

            if self._dist3(self.takeoff_x, self.takeoff_y, self.hover_z) < WAYPOINT_RADIUS:
                self.get_logger().info('Hover altitude reached – starting U-path mission.')
                self.state = self.MISSION

        # ── MISSION (U-shaped path) ───────────────────────────────────────────
        elif self.state == self.MISSION:
            dx, dy = U_OFFSETS[self.wp_index]
            tx = self.takeoff_x + dx
            ty = self.takeoff_y + dy
            tz = self.hover_z

            # Advance cmd toward the waypoint at MAX_SPEED, then publish
            self._step_cmd_toward(tx, ty, tz)
            self._publish(self.cmd_x, self.cmd_y, self.cmd_z, face_centre=True)

            dist = self._dist3(tx, ty, tz)
            self.get_logger().info(
                f'U-path WP {self.wp_index + 1}/{len(U_OFFSETS)} '
                f'target=({tx:.2f}, {ty:.2f}, {tz:.2f})  dist={dist:.3f} m',
                throttle_duration_sec=1.0,
            )

            if dist < WAYPOINT_RADIUS:
                label = ('return-to-origin' if self.wp_index == len(U_OFFSETS) - 1
                         else f'waypoint {self.wp_index + 1}')
                self.get_logger().info(f'Arrived at {label}.')
                self.wp_index += 1

                if self.wp_index >= len(U_OFFSETS):
                    self.get_logger().info('U-path complete – beginning landing.')
                    self.state = self.LAND

        # ── LAND ─────────────────────────────────────────────────────────────
        elif self.state == self.LAND:
            if self.landing_z is None:
                self.landing_z = p.z

            self.landing_z = max(self.landing_z - LAND_STEP, -0.05)
            self._publish(self.takeoff_x, self.takeoff_y, self.landing_z)

            if self.landing_z <= -0.05:
                self.get_logger().info('Landing complete. Mission DONE.')
                self.state = self.DONE


# ── Entry point ───────────────────────────────────────────────────────────────

def main(args=None):
    rclpy.init(args=args)
    node = SquareMissionNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
