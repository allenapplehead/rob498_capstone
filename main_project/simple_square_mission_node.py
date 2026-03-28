#!/usr/bin/env python3
"""
simple_square_mission_node.py – ROB498 Capstone
Simplified square mission: takeoff → 4 corner waypoints → return to origin → land.

Camera yaw snaps to face the square centre at each corner departure.
The heading is held constant for the entire leg between corners (no continuous rotation).
For a symmetric square the snap at each corner is exactly 90 degrees.

Square layout (offsets relative to captured take-off position):

    (-1,+2) ──────── (+1,+2)
       |     centre      |
       |     (0, +1)     |
    (-1, 0) ──────── (+1, 0)
               (0, 0)
            take-off / land

Start the mission:
    ros2 service call /square_mission/start std_srvs/srv/Trigger
"""

import math
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from geometry_msgs.msg import PoseStamped
from std_srvs.srv import Trigger

# ── Tuning ────────────────────────────────────────────────────────────────────
HOVER_HEIGHT    = 0.5    # metres above take-off ground level
WAYPOINT_RADIUS = 0.20   # arrival threshold (metres)
CONTROL_RATE_HZ = 20     # setpoint publish frequency
LAND_STEP       = 0.025  # metres descended per control tick during landing
MAX_SPEED       = 0.15   # m/s – maximum cruise speed

# Four corners of the square (dx, dy) relative to the captured take-off position.
SQUARE_CORNERS = [
    (-1.0,  0.0),   # 0: bottom-left
    (-1.0, +2.0),   # 1: top-left
    (+1.0, +2.0),   # 2: top-right
    (+1.0,  0.0),   # 3: bottom-right
]

# Centre of the square (relative to take-off).
# All yaw snaps point from the current corner toward this point.
SURVEY_CENTRE_DX = 0.0
SURVEY_CENTRE_DY = 1.0

TOTAL_LAPS = 2   # number of full squares to fly before returning to origin


def _yaw_to_quat(yaw: float):
    """Convert a yaw angle (radians, ROS convention) to (x, y, z, w) quaternion."""
    return (0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0))


class SimpleSquareMissionNode(Node):
    IDLE    = "IDLE"
    TAKEOFF = "TAKEOFF"
    MISSION = "MISSION"
    RETURN  = "RETURN"
    LAND    = "LAND"
    DONE    = "DONE"

    def __init__(self):
        super().__init__('simple_square_mission')

        self.state      = self.IDLE
        self.local_pose = PoseStamped()

        # Captured once when TAKEOFF begins
        self.takeoff_x = None
        self.takeoff_y = None
        self.hover_z   = None

        # Index into SQUARE_CORNERS (current target)
        self.wp_index  = 0
        self.lap       = 0          # current lap (0-indexed); flies TOTAL_LAPS laps total

        # Fixed yaw quaternion for the current leg (snapped at each corner)
        self.edge_yaw_quat = None

        self.landing_z = None

        # Stepped position command that ramps toward each target at MAX_SPEED
        self.cmd_x = None
        self.cmd_y = None
        self.cmd_z = None

        qos_be = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )

        self.create_subscription(
            PoseStamped,
            'mavros/local_position/pose',
            self._pose_cb,
            qos_be,
        )

        self.setpoint_pub = self.create_publisher(
            PoseStamped,
            'mavros/setpoint_position/local',
            10,
        )

        self.create_service(Trigger, 'square_mission/start', self._start_cb)
        self.create_timer(1.0 / CONTROL_RATE_HZ, self._tick)

        self.get_logger().info(
            'SimpleSquareMissionNode ready.\n'
            '  Call: ros2 service call /square_mission/start std_srvs/srv/Trigger\n'
            f'  Square: 2×2 m, {len(SQUARE_CORNERS)} corners, '
            f'hover height: {HOVER_HEIGHT:.1f} m, max speed: {MAX_SPEED:.2f} m/s'
        )

    # ── Callbacks ─────────────────────────────────────────────────────────────

    def _pose_cb(self, msg: PoseStamped):
        self.local_pose = msg

    def _start_cb(self, request, response):
        if self.state not in (self.IDLE, self.DONE):
            response.success = False
            response.message = f'Mission already running (state={self.state}).'
            self.get_logger().warn(response.message)
            return response

        self.state         = self.TAKEOFF
        self.wp_index      = 0
        self.lap           = 0
        self.takeoff_x     = None
        self.takeoff_y     = None
        self.hover_z       = None
        self.landing_z     = None
        self.cmd_x         = None
        self.cmd_y         = None
        self.cmd_z         = None
        self.edge_yaw_quat = None

        self.get_logger().info('Square mission started – TAKEOFF phase.')
        response.success = True
        response.message = 'Square mission started.'
        return response

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _pose_valid(self) -> bool:
        o = self.local_pose.pose.orientation
        return not (o.x == 0.0 and o.y == 0.0 and o.z == 0.0 and o.w == 0.0)

    def _dist3(self, tx: float, ty: float, tz: float) -> float:
        p = self.local_pose.pose.position
        return math.sqrt((p.x - tx)**2 + (p.y - ty)**2 + (p.z - tz)**2)

    def _snap_yaw_from(self, px: float, py: float):
        """
        Snap self.edge_yaw_quat to face from (px, py) toward the survey centre.
        Logs the resulting heading angle for debugging.
        """
        cx  = self.takeoff_x + SURVEY_CENTRE_DX
        cy  = self.takeoff_y + SURVEY_CENTRE_DY
        yaw = math.atan2(cy - py, cx - px)
        self.edge_yaw_quat = _yaw_to_quat(yaw)
        self.get_logger().info(
            f'  → yaw snap to {math.degrees(yaw):.1f}° '
            f'(from ({px:.2f},{py:.2f}) toward centre ({cx:.2f},{cy:.2f}))'
        )

    def _step_cmd_toward(self, tx: float, ty: float, tz: float):
        """Advance the commanded position one tick toward (tx, ty, tz) at MAX_SPEED."""
        step = MAX_SPEED / CONTROL_RATE_HZ
        dx   = tx - self.cmd_x
        dy   = ty - self.cmd_y
        dz   = tz - self.cmd_z
        dist = math.sqrt(dx*dx + dy*dy + dz*dz)
        if dist <= step:
            self.cmd_x, self.cmd_y, self.cmd_z = tx, ty, tz
        else:
            ratio       = step / dist
            self.cmd_x += dx * ratio
            self.cmd_y += dy * ratio
            self.cmd_z += dz * ratio

    def _publish(self, x: float, y: float, z: float, quat=None):
        msg = PoseStamped()
        msg.header.stamp    = self.get_clock().now().to_msg()
        msg.header.frame_id = 'map'
        msg.pose.position.x = x
        msg.pose.position.y = y
        msg.pose.position.z = z
        if quat is not None:
            msg.pose.orientation.x = quat[0]
            msg.pose.orientation.y = quat[1]
            msg.pose.orientation.z = quat[2]
            msg.pose.orientation.w = quat[3]
        else:
            msg.pose.orientation = self.local_pose.pose.orientation
        self.setpoint_pub.publish(msg)

    # ── Control loop ──────────────────────────────────────────────────────────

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
                self.cmd_x, self.cmd_y, self.cmd_z = p.x, p.y, p.z
                self.get_logger().info(
                    f'Take-off captured: ({self.takeoff_x:.2f}, {self.takeoff_y:.2f}, '
                    f'{p.z:.2f}) → hover z={self.hover_z:.2f} m'
                )

            self._step_cmd_toward(self.takeoff_x, self.takeoff_y, self.hover_z)
            self._publish(self.cmd_x, self.cmd_y, self.cmd_z)

            if self._dist3(self.takeoff_x, self.takeoff_y, self.hover_z) < WAYPOINT_RADIUS:
                # Snap initial yaw from take-off position toward centre
                self.get_logger().info('Hover altitude reached – entering square mission.')
                self._snap_yaw_from(self.takeoff_x, self.takeoff_y)
                self.state = self.MISSION

        # ── MISSION: visit 4 corners ──────────────────────────────────────────
        elif self.state == self.MISSION:
            dx, dy = SQUARE_CORNERS[self.wp_index]
            tx = self.takeoff_x + dx
            ty = self.takeoff_y + dy
            tz = self.hover_z

            self._step_cmd_toward(tx, ty, tz)
            self._publish(self.cmd_x, self.cmd_y, self.cmd_z, quat=self.edge_yaw_quat)

            dist = self._dist3(tx, ty, tz)
            self.get_logger().info(
                f'Corner {self.wp_index + 1}/{len(SQUARE_CORNERS)} '
                f'target=({tx:.2f}, {ty:.2f}, {tz:.2f})  dist={dist:.3f} m',
                throttle_duration_sec=1.0,
            )

            if dist < WAYPOINT_RADIUS:
                # Snap yaw from the corner we just reached (for the next leg)
                self._snap_yaw_from(tx, ty)
                self.wp_index += 1

                if self.wp_index >= len(SQUARE_CORNERS):
                    self.lap += 1
                    self.wp_index = 0
                    if self.lap >= TOTAL_LAPS:
                        self.get_logger().info(
                            f'Lap {self.lap}/{TOTAL_LAPS} complete – returning to origin.'
                        )
                        self.state = self.RETURN
                    else:
                        self.get_logger().info(
                            f'Lap {self.lap}/{TOTAL_LAPS} complete – starting next lap.'
                        )
                else:
                    self.get_logger().info(
                        f'Arrived at corner {self.wp_index - 1} '
                        f'(lap {self.lap + 1}/{TOTAL_LAPS}).'
                    )

        # ── RETURN to take-off XY ─────────────────────────────────────────────
        elif self.state == self.RETURN:
            tx, ty, tz = self.takeoff_x, self.takeoff_y, self.hover_z
            self._step_cmd_toward(tx, ty, tz)
            self._publish(self.cmd_x, self.cmd_y, self.cmd_z, quat=self.edge_yaw_quat)

            dist = self._dist3(tx, ty, tz)
            self.get_logger().info(
                f'Returning to origin  dist={dist:.3f} m',
                throttle_duration_sec=1.0,
            )

            if dist < WAYPOINT_RADIUS:
                self.get_logger().info('Returned to origin – beginning landing.')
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
    node = SimpleSquareMissionNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
