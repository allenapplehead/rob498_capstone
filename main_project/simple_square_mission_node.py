#!/usr/bin/env python3
"""
simple_square_mission_node.py
=============================
Run with:  python3 simple_square_mission_node.py

No separate comm node needed. Prompts you at each stage.
Flies a 2x2 m square (2 laps) with inward-facing yaw at each corner.

Run order:
  ros2 run jinglers redirect_pose.py
  ros2 launch jinglers mavros.launch.py
  <start camera node>
  python3 main_project/simple_square_mission_node.py
"""

import math
import threading

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from geometry_msgs.msg import PoseStamped
from std_msgs.msg import String

# ── Tuning ────────────────────────────────────────────────────────────────────
HOVER_HEIGHT    = 0.8    # height during square survey
LLM_HEIGHT      = 1.5   # height at origin before handing over to LLM
# HOVER_HEIGHT    = 0.4
WAYPOINT_RADIUS = 0.20
YAW_THRESHOLD   = 0.15  # radians (~9°) — must reach this yaw error before advancing
CONTROL_RATE_HZ = 20
LAND_STEP       = 0.025

# Waypoints: (dx, dy, yaw_deg)
#   dx, dy   – position offset from take-off (metres)
#   yaw_deg  – heading to reach at this waypoint, or None to maintain current heading
#
# Each physical corner has two entries:
#   1. (dx, dy, None)    – fly to the corner while holding the current heading
#   2. (dx, dy, yaw_deg) – hold position, rotate in place to the new heading
#
# Inward-facing yaws for this geometry:
#   top-left    ( 0,  0.5) outgoing edge → left  (-x) → face +y →  90°
#   bottom-left (-1,  0.5) outgoing edge → down  (-y) → face -x → 180°
#   bottom-right(-1, -0.5) outgoing edge → right (+x) → face -y → -90°
#   top-right   ( 0, -0.5) outgoing edge → up    (+y) → face +x →   0°
# CORNER_OFFSETS = [
#     ( 0,   0.5,  None),   # fly to top-left  (hold heading)
#     ( 0,   0.5,  90.0),   # rotate to  90° in place
#     (-1,   0.5,  None),   # fly to bottom-left  (hold heading)
#     (-1,   0.5, 180.0),   # rotate to 180° in place
#     (-1,  -0.5,  None),   # fly to bottom-right (hold heading)
#     (-1,  -0.5, -90.0),   # rotate to -90° in place
#     ( 0,  -0.5,  None),   # fly to top-right (hold heading)
#     ( 0,  -0.5,   0.0),   # rotate to   0° in place
# ] * 2                     # two full laps

# flight arena bounds
# CORNER_OFFSETS = [
#     ( 0,   1.5,  None),   # fly to top-left  (hold heading)
#     ( 0,   1.5,  90.0),   # rotate to  90° in place
#     (-3,   1.5,  None),   # fly to bottom-left  (hold heading)
#     (-3,   1.5, 180.0),   # rotate to 180° in place
#     (-3,  -1.5,  None),   # fly to bottom-right (hold heading)
#     (-3,  -1.5, -90.0),   # rotate to -90° in place
#     ( 0,  -1.5,  None),   # fly to top-right (hold heading)
#     ( 0,  -1.5,   0.0),   # rotate to   0° in place
# ] * 2                     # two full laps
CORNER_OFFSETS = [
    ( 0,   2,  None),   # fly to top-left  (hold heading)
    ( 0,   2,  90.0),   # rotate to  90° in place
    (-4,   2,  None),   # fly to bottom-left  (hold heading)
    (-4,   2, 180.0),   # rotate to 180° in place
    (-4,  -2,  None),   # fly to bottom-right (hold heading)
    (-4,  -2, -90.0),   # rotate to -90° in place
    ( 0,  -2,  None),   # fly to top-right (hold heading)
    ( 0,  -2,   0.0),   # rotate to   0° in place
] * 2                     # two full laps



class FlightNode(Node):

    def __init__(self):
        super().__init__('simple_square_mission')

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

        self._lock               = threading.Lock()
        self._pose               = None   # latest PoseStamped
        self._mode               = 'IDLE'
        self._origin             = None   # (x, y, z) of ground at takeoff — never changes
        self._hover              = None   # (x, y, z) captured on launch
        self._waypoints          = []     # list of (x, y, z, yaw)
        self._wp_index           = 0
        self._landing_z          = None
        self._planner_executing  = False  # True while fast_motion_planner owns setpoints

        self.create_subscription(PoseStamped, 'mavros/local_position/pose', self._pose_cb, qos_be)
        self.create_subscription(String, '/motion_planner/status', self._status_cb, qos_rel)
        self._pub = self.create_publisher(PoseStamped, 'mavros/setpoint_position/local', 10)
        self.create_timer(1.0 / CONTROL_RATE_HZ, self._tick)

    # ── Pose callback ─────────────────────────────────────────────────────────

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
                    self.get_logger().info('Motion planner idle — resuming hover.')
                    if self._pose is not None:
                        p = self._pose.pose.position
                        self._hover = (p.x, p.y, p.z)
                self._planner_executing = False

    def _get_pose(self):
        with self._lock:
            return self._pose

    def pose_valid(self) -> bool:
        p = self._get_pose()
        if p is None:
            return False
        o = p.pose.orientation
        return not (o.x == 0.0 and o.y == 0.0 and o.z == 0.0 and o.w == 0.0)

    # ── Public control methods (called from main thread) ──────────────────────

    def launch(self):
        """Capture takeoff position and start hovering."""
        pose = self._get_pose()
        if pose is None:
            raise RuntimeError('No pose received — is redirect_pose.py running?')
        p = pose.pose.position
        with self._lock:
            self._origin = (p.x, p.y, p.z)
            self._hover  = (p.x, p.y, p.z + HOVER_HEIGHT)
            self._mode   = 'LAUNCH'
        self.get_logger().info(f'LAUNCH — hover target {self._hover}')

    def start_mission(self):
        """Build square waypoints from hover position and start flying."""
        with self._lock:
            hover = self._hover
        if hover is None:
            raise RuntimeError('Call launch() first.')

        hx, hy, hz = hover
        waypoints = []
        for dx, dy, yaw_deg in CORNER_OFFSETS:
            yaw = math.radians(yaw_deg) if yaw_deg is not None else None
            waypoints.append((hx + dx, hy + dy, hz, yaw))

        with self._lock:
            self._waypoints = waypoints
            self._wp_index  = 0
            self._mode      = 'MISSION'

        self.get_logger().info(
            f'MISSION — {len(waypoints)} waypoints:\n' +
            '\n'.join(
                f'  [{i}] ({x:.2f}, {y:.2f}, {z:.2f})  yaw={math.degrees(yaw):.1f}°' if yaw is not None else
                f'  [{i}] ({x:.2f}, {y:.2f}, {z:.2f})  yaw=none'
                for i, (x, y, z, yaw) in enumerate(waypoints)
            )
        )

    def land(self):
        with self._lock:
            self._landing_z = None
            self._mode      = 'LAND'
        self.get_logger().info('LAND')

    # ── Control loop (ROS2 spin thread) ───────────────────────────────────────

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
            pose = self._get_pose()
            if pose:
                msg.pose.orientation = pose.pose.orientation
        self._pub.publish(msg)

    def _dist(self, x, y, z) -> float:
        pose = self._get_pose()
        if pose is None:
            return float('inf')
        p = pose.pose.position
        return math.sqrt((p.x - x)**2 + (p.y - y)**2 + (p.z - z)**2)

    def _yaw_error(self, target_yaw: float) -> float:
        """Absolute angular error (radians) between current drone yaw and target_yaw."""
        pose = self._get_pose()
        if pose is None:
            return float('inf')
        q = pose.pose.orientation
        current_yaw = 2.0 * math.atan2(q.z, q.w)
        err = (target_yaw - current_yaw + math.pi) % (2 * math.pi) - math.pi
        return abs(err)

    def _tick(self):
        with self._lock:
            mode               = self._mode
            hover              = self._hover
            waypoints          = self._waypoints
            wp_index           = self._wp_index
            landing_z          = self._landing_z
            planner_executing  = self._planner_executing

        if mode == 'IDLE' or not self.pose_valid():
            return

        if mode == 'LAUNCH':
            hx, hy, hz = hover
            self._publish(hx, hy, hz)

        elif mode == 'HOVER':
            if planner_executing:
                return  # motion planner is publishing its own setpoints — stay silent
            hx, hy, hz = hover
            self._publish(hx, hy, hz)

        elif mode == 'RETURN':
            with self._lock:
                ox, oy, oz = self._origin
            tx, ty, tz = ox, oy, oz + LLM_HEIGHT
            self._publish(tx, ty, tz)
            if self._dist(tx, ty, tz) < WAYPOINT_RADIUS:
                with self._lock:
                    if self._mode == 'RETURN':
                        self._hover = (tx, ty, tz)
                        self._mode  = 'READY'
                        self.get_logger().info(
                            f'At origin ({tx:.2f}, {ty:.2f}, {tz:.2f}) — '
                            'waiting for LLM handover.'
                        )

        elif mode == 'READY':
            # Hold origin position, waiting for user to press Enter
            hx, hy, hz = hover
            self._publish(hx, hy, hz)

        elif mode == 'MISSION':
            if wp_index >= len(waypoints):
                # All waypoints done — fly back to origin at LLM_HEIGHT
                with self._lock:
                    if self._mode == 'MISSION':
                        self._mode = 'RETURN'
                        self.get_logger().info(
                            'Square mission complete — returning to origin.'
                        )
                return
            x, y, z, yaw = waypoints[wp_index]
            self._publish(x, y, z, yaw)
            dist = self._dist(x, y, z)
            self.get_logger().info(
                f'WP {wp_index + 1}/{len(waypoints)} '
                f'({x:.2f}, {y:.2f}, {z:.2f}) yaw={math.degrees(yaw):.1f}° dist={dist:.3f} m' if yaw is not None else
                f'({x:.2f}, {y:.2f}, {z:.2f}) dist={dist:.3f} m',
                throttle_duration_sec=1.0,
            )
            yaw_ok = (yaw is None) or (self._yaw_error(yaw) < YAW_THRESHOLD)
            if dist < WAYPOINT_RADIUS and yaw_ok:
                self.get_logger().info(f'Reached WP {wp_index + 1}.')
                with self._lock:
                    self._wp_index += 1
            elif dist < WAYPOINT_RADIUS and not yaw_ok:
                self.get_logger().info(
                    f'Position reached, waiting for yaw '
                    f'(err={math.degrees(self._yaw_error(yaw)):.1f}°)',
                    throttle_duration_sec=1.0,
                )

        elif mode == 'LAND':
            hx = hover[0] if hover else self._get_pose().pose.position.x
            hy = hover[1] if hover else self._get_pose().pose.position.y
            pose = self._get_pose()
            with self._lock:
                if self._landing_z is None:
                    self._landing_z = pose.pose.position.z
                self._landing_z = max(self._landing_z - LAND_STEP, -0.05)
                landing_z = self._landing_z
            self._publish(hx, hy, landing_z)


# ── Interactive entry point ───────────────────────────────────────────────────

def main():
    rclpy.init()
    node = FlightNode()

    ros_thread = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    ros_thread.start()

    print('\n' + '='*50)
    print(' Square Mission')
    print('='*50 + '\n')

    try:
        import time

        # 1. Wait for pose
        print('Waiting for pose...')
        while not node.pose_valid():
            time.sleep(0.1)
        print('Pose received.\n')

        # 2. Launch
        input('[PRESS ENTER] to LAUNCH (drone ascends to hover)...')
        node.launch()
        print('>>> Ascending. Wait until stable.\n')

        # 3. Start square mission
        input('[PRESS ENTER] once stable to start square mission...')
        node.start_mission()
        print('>>> Flying square (2 laps). Will auto-enter nav mode when done.\n')

        # 4. Wait for drone to return to origin after survey
        print('>>> Flying square. Will return to origin when done...\n')
        while True:
            time.sleep(0.2)
            with node._lock:
                mode = node._mode
            if mode == 'READY':
                break
        print('>>> Back at origin (1 m). Square survey complete.')
        print('    Start the LLM agent and motion planner now.\n')

        # 5. Hand over to LLM
        input('[PRESS ENTER] to enable LLM navigation...')
        with node._lock:
            node._mode = 'HOVER'
        print('>>> HOVER/nav mode active. LLM agent can now navigate.\n')

        # 6. Land when ready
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
