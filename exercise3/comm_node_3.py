#!/usr/bin/env python3
"""
comm_node.py – ROB498 Exercise 3
Handles LAUNCH / TEST / LAND / ABORT commands from the ground control server.

LAUNCH  → ascend to HOVER_HEIGHT and hover
TEST    → fly through four waypoints in sequence (received on /rob498_drone_9/comm/waypoints)
LAND    → descend softly to ground
ABORT   → emergency disarm

Works with both Vicon (mavros/local_position/pose) and camera odometry, because
redirect_pose.py already normalises both sources onto /mavros/vision_pose/pose and
MAVROS fuses that into mavros/local_position/pose.
"""

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from geometry_msgs.msg import Pose, PoseStamped
from geometry_msgs.msg import PoseArray          # waypoint list from GCS
from mavros_msgs.msg import State
from mavros_msgs.srv import CommandBool
from std_srvs.srv import Trigger
import math

# ---------------------------------------------------------------------------
# Tuning parameters
# ---------------------------------------------------------------------------
HOVER_HEIGHT      = 0.50   # metres above take-off point
WAYPOINT_RADIUS   = 0.10   # metres – considered "arrived" when within this radius
CONTROL_RATE_HZ   = 20     # timer frequency
LAND_STEP         = 0.025  # metres descended per control tick during LAND


class CommNode(Node):
    def __init__(self):
        super().__init__('rob498_jinglers')

        # ------------------------------------------------------------------
        # State
        # ------------------------------------------------------------------
        self.mode          = "NONE"
        self.local_pose    = Pose()             # latest EKF-fused pose
        self.curr_state    = State()
        self.last_req      = self.get_clock().now()

        # LAUNCH / hover state
        self.hover         = None               # (z, y, x, qz, qy, qx, qw) at take-off

        # LAND state
        self.landing_z     = None

        # TEST / waypoint state
        self.waypoints     = None                 # list of (x, y, z) tuples
        self.wp_index      = 0                  # index of current waypoint target

        # ------------------------------------------------------------------
        # QoS
        # ------------------------------------------------------------------
        qos_be = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=10
        )

        # ------------------------------------------------------------------
        # Subscribers
        # ------------------------------------------------------------------
        # MAVROS flight-controller state (armed / mode)
        self.state_sub = self.create_subscription(
            State,
            'mavros/state',
            self.state_callback,
            qos_be
        )

        # EKF-fused local position (fed by redirect_pose.py from Vicon OR camera)
        self.local_pos_sub = self.create_subscription(
            PoseStamped,
            'mavros/local_position/pose',
            self.pose_callback,
            qos_be
        )

        # Waypoints sent by the ground control server before / alongside TEST
        # Expected: PoseArray with 4 Pose entries (z = flight altitude for each WP)
        self.waypoint_sub = self.create_subscription(
            PoseArray,
            'rob498_drone_9/comm/waypoints',
            self.waypoint_callback,
            10
        )

        # ------------------------------------------------------------------
        # Publisher
        # ------------------------------------------------------------------
        self.local_pos_pub = self.create_publisher(
            PoseStamped,
            'mavros/setpoint_position/local',
            10
        )

        # ------------------------------------------------------------------
        # Services (called by the ground control server)
        # ------------------------------------------------------------------
        self.srv_launch = self.create_service(
            Trigger,
            'rob498_drone_9/comm/launch',
            self.callback_launch
        )
        self.srv_test = self.create_service(
            Trigger,
            'rob498_drone_9/comm/test',
            self.callback_test
        )
        self.srv_land = self.create_service(
            Trigger,
            'rob498_drone_9/comm/land',
            self.callback_land
        )
        self.srv_abort = self.create_service(
            Trigger,
            'rob498_drone_9/comm/abort',
            self.callback_abort
        )

        # ------------------------------------------------------------------
        # Service clients
        # ------------------------------------------------------------------
        self.arming_client = self.create_client(CommandBool, 'mavros/cmd/arming')

        # ------------------------------------------------------------------
        # Control timer
        # ------------------------------------------------------------------
        self.timer = self.create_timer(1.0 / CONTROL_RATE_HZ, self.timer_callback)

        self.get_logger().info('CommNode initialised (HOVER_HEIGHT=%.2f m, WP_RADIUS=%.2f m)'
                               % (HOVER_HEIGHT, WAYPOINT_RADIUS))

    # -----------------------------------------------------------------------
    # Subscriber callbacks
    # -----------------------------------------------------------------------

    def state_callback(self, msg):
        self.curr_state = msg

    def pose_callback(self, msg):
        """Store the latest EKF-fused pose (Vicon or camera, normalised by redirect_pose.py)."""
        self.local_pose = msg.pose

    def waypoint_callback(self, msg: PoseArray):
        """
        Receive the four test waypoints from the ground control server.
        Each Pose in the PoseArray encodes a waypoint:
          position.x, position.y  – horizontal targets (Vicon/EKF frame)
          position.z              – desired flight altitude for that waypoint
        Orientation is ignored; the drone keeps its current yaw throughout.
        """
        if self.waypoints is not None:
            return

        self.waypoints = [
            (p.position.x, p.position.y, p.position.z)
            for p in msg.poses
        ]
        self.wp_index = 0
        self.get_logger().info(
            'Waypoints received: %s' % str(self.waypoints)
        )

    # -----------------------------------------------------------------------
    # Service callbacks
    # -----------------------------------------------------------------------

    def callback_launch(self, request, response):
        self.mode  = "LAUNCH"
        self.hover = None           # re-capture hover position on next tick
        self.get_logger().info('LAUNCH received – ascending to %.2f m.' % HOVER_HEIGHT)
        response.success = True
        response.message = ''
        return response

    def callback_test(self, request, response):
        if not self.waypoints:
            self.get_logger().warn(
                'TEST received but no waypoints loaded yet! '
                'Publish waypoints to rob498_drone_9/comm/waypoints first.'
            )
        self.mode     = "TEST"
        self.wp_index = 0
        self.get_logger().info(
            'TEST received – beginning waypoint navigation (%d waypoints).'
            % len(self.waypoints)
        )
        response.success = True
        response.message = ''
        return response

    def callback_land(self, request, response):
        self.mode      = "LAND"
        self.landing_z = None       # will be initialised from hover on first tick
        self.get_logger().info('LAND received – descending.')
        response.success = True
        response.message = ''
        return response

    def callback_abort(self, request, response):
        self.mode = "ABORT"
        self.get_logger().warn('ABORT received – emergency landing!')
        response.success = True
        response.message = ''
        return response

    # -----------------------------------------------------------------------
    # Helpers
    # -----------------------------------------------------------------------

    def _pose_stamped(self, x, y, z) -> PoseStamped:
        """Build a PoseStamped at (x, y, z) with the drone's current yaw."""
        p = PoseStamped()
        p.header.stamp    = self.get_clock().now().to_msg()
        p.header.frame_id = 'map'
        p.pose.position.x = x
        p.pose.position.y = y
        p.pose.position.z = z
        # Preserve current orientation (yaw) so the FC does not spin the drone
        p.pose.orientation = self.local_pose.orientation
        return p

    def _dist_to_waypoint(self, wp) -> float:
        """3-D Euclidean distance from current position to waypoint (x, y, z)."""
        dx = self.local_pose.position.x - wp[0]
        dy = self.local_pose.position.y - wp[1]
        dz = self.local_pose.position.z - wp[2]
        return math.sqrt(dx*dx + dy*dy + dz*dz)

    def _pose_is_valid(self) -> bool:
        """Return False if the pose has never been updated (all-zero quaternion)."""
        o = self.local_pose.orientation
        return not (o.x == 0.0 and o.y == 0.0 and o.z == 0.0 and o.w == 0.0)

    # -----------------------------------------------------------------------
    # Main control loop
    # -----------------------------------------------------------------------

    def timer_callback(self):
        """Runs at CONTROL_RATE_HZ. Publishes setpoints according to current mode."""

        # ── NONE ────────────────────────────────────────────────────────────
        if self.mode == "NONE":
            return

        # ── Guard: pose must be initialised before we do anything ───────────
        if not self._pose_is_valid():
            self.get_logger().warn(
                'Pose not yet initialised – waiting for Vicon/camera data.',
                throttle_duration_sec=2.0
            )
            return

        # ── LAUNCH ──────────────────────────────────────────────────────────
        if self.mode == "LAUNCH":
            # Lock in the hover target once on the first valid tick
            if self.hover is None:
                self.hover = (
                    self.local_pose.position.x,
                    self.local_pose.position.y,
                    self.local_pose.position.z + HOVER_HEIGHT,
                )
                self.get_logger().info(
                    'Hover target locked: (%.2f, %.2f, %.2f)' % self.hover
                )

            hx, hy, hz = self.hover
            self.local_pos_pub.publish(self._pose_stamped(hx, hy, hz))

        # ── TEST ────────────────────────────────────────────────────────────
        elif self.mode == "TEST":
            if not self.waypoints:
                # No waypoints yet – keep hovering at current hover position or
                # current altitude so the drone stays safe.
                if self.hover:
                    hx, hy, hz = self.hover
                else:
                    hx = self.local_pose.position.x
                    hy = self.local_pose.position.y
                    hz = self.local_pose.position.z
                self.local_pos_pub.publish(self._pose_stamped(hx, hy, hz))
                self.get_logger().warn(
                    'TEST mode but no waypoints – hovering in place.',
                    throttle_duration_sec=2.0
                )
                return

            # If all waypoints visited, hover at the last one
            if self.wp_index >= len(self.waypoints):
                wp = self.waypoints[-1]
                self.local_pos_pub.publish(self._pose_stamped(*wp))
                self.get_logger().info(
                    'All waypoints completed – holding at final waypoint.',
                    throttle_duration_sec=5.0
                )
                return

            # Fly toward current waypoint
            wp = self.waypoints[self.wp_index]
            self.local_pos_pub.publish(self._pose_stamped(*wp))

            # Check arrival
            dist = self._dist_to_waypoint(wp)
            self.get_logger().info(
                'Navigating to WP %d/%d (%.2f, %.2f, %.2f) – dist=%.3f m'
                % (self.wp_index + 1, len(self.waypoints), wp[0], wp[1], wp[2], dist),
                throttle_duration_sec=1.0
            )

            if dist < WAYPOINT_RADIUS:
                self.get_logger().info(
                    'Arrived at WP %d (%.2f, %.2f, %.2f).'
                    % (self.wp_index + 1, wp[0], wp[1], wp[2])
                )
                self.wp_index += 1

        # ── LAND ────────────────────────────────────────────────────────────
        elif self.mode == "LAND":
            # Determine the horizontal hold position and starting altitude
            if self.hover is not None:
                hx, hy, hz = self.hover
            else:
                # Fall back to current position if LAND arrives before LAUNCH
                hx = self.local_pose.position.x
                hy = self.local_pose.position.y
                hz = self.local_pose.position.z

            # Initialise landing_z on first tick
            if self.landing_z is None:
                self.landing_z = self.local_pose.position.z

            # Step down, floor at slightly below ground so the FC disarms
            self.landing_z = max(self.landing_z - LAND_STEP, -0.05)

            self.local_pos_pub.publish(self._pose_stamped(hx, hy, self.landing_z))

        # ── ABORT ───────────────────────────────────────────────────────────
        elif self.mode == "ABORT":
            # Command zero-altitude immediately to force FC to land
            self.local_pos_pub.publish(
                self._pose_stamped(
                    self.local_pose.position.x,
                    self.local_pose.position.y,
                    0.0
                )
            )

            # Periodically send disarm request
            current_time = self.get_clock().now()
            elapsed_ns   = (current_time - self.last_req).nanoseconds
            if self.curr_state.armed and elapsed_ns > 5e9:
                if self.arming_client.service_is_ready():
                    req         = CommandBool.Request()
                    req.value   = False
                    future      = self.arming_client.call_async(req)
                    future.add_done_callback(self.disarm_callback)
                    self.last_req = current_time

    def disarm_callback(self, future):
        try:
            result = future.result()
            if result.success:
                self.get_logger().info('Vehicle disarmed.')
        except Exception as exc:
            self.get_logger().error('Disarm call failed: %s' % str(exc))


# ---------------------------------------------------------------------------

def main(args=None):
    rclpy.init(args=args)
    node = CommNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
