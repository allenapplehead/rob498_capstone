#!/usr/bin/env python3
"""
fast_motion_planner.py
======================
ROS2 node for fast 3-D collision-free path planning using voxel-grid A*.

Since the obstacle map is already a voxel grid, we can run A* directly on
that grid instead of building an expensive Probabilistic Roadmap each query.
This gives:

  * No build phase  — planning starts immediately on goal receipt.
  * O(1) collision lookup  — inflated obstacle set stored as a hash set.
  * Deterministic  — always finds the optimal path if one exists.
  * 10-100x faster than PRM for typical indoor/outdoor drone environments.

After the raw grid path is found, an optional greedy shortcutting pass
removes redundant waypoints by attempting straight-line jumps, reducing
the number of setpoints sent to MAVROS.

Subscriptions
-------------
  /voxel_centres                  (geometry_msgs/PoseArray)
  mavros/local_position/pose      (geometry_msgs/PoseStamped)
  /motion_planner/goal            (geometry_msgs/PoseStamped)

Publications
------------
  mavros/setpoint_position/local  (geometry_msgs/PoseStamped)
  /motion_planner/path            (nav_msgs/Path)
  /motion_planner/status          (std_msgs/String)

Parameters
----------
  safety_margin      float   Minimum clearance from obstacles [m]. Default: 0.3
  voxel_size         float   Must match pointcloud_to_voxelmap [m]. Default: 0.1
  waypoint_thresh    float   Arrival radius [m].                Default: 0.15
  control_rate       float   Setpoint publish rate [Hz].        Default: 20.0
  replan_on_update   bool    Replan on each map update.         Default: False
  shortcut_path      bool    Greedy straight-line shortcutting.  Default: True
  planning_bounds    list    [xmin,xmax,ymin,ymax,zmin,zmax].
                             Default: [-5.0, 5.0, -5.0, 5.0, 0.0, 3.0]

Usage
-----
  ros2 run jinglers fast_motion_planner.py
  ros2 run jinglers fast_motion_planner.py --ros-args \
      -p safety_margin:=0.4 -p voxel_size:=0.1

  # Send a goal:
  ros2 topic pub /motion_planner/goal geometry_msgs/PoseStamped \
      '{header: {frame_id: map}, pose: {position: {x: 2.0, y: 1.0, z: 1.2},
        orientation: {w: 1.0}}}'
"""

import math
import heapq
import threading
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy

from geometry_msgs.msg import PoseArray, PoseStamped, Quaternion
from nav_msgs.msg import Path
from std_msgs.msg import String

try:
    from scipy.spatial import KDTree as _KDTree
    _HAS_SCIPY = True
except ImportError:
    _HAS_SCIPY = False


# ===========================================================================
# 26-connected neighbourhood (precomputed)
# ===========================================================================

_NEIGHBORS_26: List[Tuple[int, int, int]] = [
    (dx, dy, dz)
    for dx in (-1, 0, 1)
    for dy in (-1, 0, 1)
    for dz in (-1, 0, 1)
    if not (dx == 0 and dy == 0 and dz == 0)
]
# Edge cost: sqrt(1), sqrt(2), or sqrt(3) depending on number of axes moved
_NEIGHBOR_COSTS: List[float] = [
    math.sqrt(abs(dx) + abs(dy) + abs(dz))
    for dx, dy, dz in _NEIGHBORS_26
]


# ===========================================================================
# Voxel-grid A* planner
# ===========================================================================

class VoxelAStarPlanner:
    """
    Fast 3-D path planner on an inflated voxel grid.

    Workflow
    --------
    1. Call ``update_obstacles(pts)`` whenever the voxel map changes.
    2. Call ``query(start, goal)`` to get a waypoint list.
    3. Optionally call ``shortcut(path)`` to reduce the waypoint count.

    Obstacle inflation
    ------------------
    Each raw obstacle voxel is expanded by ``inflate_cells`` voxels in every
    direction (a cube dilation), creating a conservative inflated free-space
    map that encodes the safety margin.  The inflation is rebuilt in O(N * r³)
    where N = obstacle count, r = inflate_cells.
    """

    def __init__(self, safety_margin: float = 0.3, voxel_size: float = 0.1,
                 bounds: Optional[Tuple[float, float, float, float, float, float]] = None):
        self.safety_margin   = safety_margin
        self.voxel_size      = voxel_size
        self._inflate_cells  = max(1, int(math.ceil(safety_margin / voxel_size)))
        self.bounds          = bounds  # (xmin,xmax,ymin,ymax,zmin,zmax) or None

        # Hash set of blocked (inflated) grid cells
        self._blocked: Set[Tuple[int, int, int]] = set()

        # Precomputed grid bounds (updated whenever self.bounds is set)
        self._grid_bounds: Optional[Tuple[int, int, int, int, int, int]] = None
        self._update_grid_bounds()

    # ------------------------------------------------------------------
    # Obstacle management
    # ------------------------------------------------------------------

    def set_bounds(self, bounds: Tuple[float, float, float, float, float, float]) -> None:
        """Set the planning volume.  Cells outside are treated as blocked."""
        self.bounds = bounds
        self._update_grid_bounds()

    def _update_grid_bounds(self) -> None:
        if self.bounds is None:
            self._grid_bounds = None
            return
        vs = self.voxel_size
        xmin, xmax, ymin, ymax, zmin, zmax = self.bounds
        self._grid_bounds = (
            int(math.floor(xmin / vs)), int(math.ceil(xmax / vs)),
            int(math.floor(ymin / vs)), int(math.ceil(ymax / vs)),
            int(math.floor(zmin / vs)), int(math.ceil(zmax / vs)),
        )

    def update_obstacles(self, pts: List[Tuple[float, float, float]]) -> None:
        """Rebuild the inflated blocked-cell set from raw voxel centres."""
        if not pts:
            self._blocked = set()
            return

        vs      = self.voxel_size
        inflate = self._inflate_cells
        blocked: Set[Tuple[int, int, int]] = set()

        for x, y, z in pts:
            cx = int(round(x / vs))
            cy = int(round(y / vs))
            cz = int(round(z / vs))
            for dx in range(-inflate, inflate + 1):
                for dy in range(-inflate, inflate + 1):
                    for dz in range(-inflate, inflate + 1):
                        blocked.add((cx + dx, cy + dy, cz + dz))

        self._blocked = blocked

    # ------------------------------------------------------------------
    # Grid ↔ world helpers
    # ------------------------------------------------------------------

    def _to_grid(self, p: Tuple[float, float, float]) -> Tuple[int, int, int]:
        vs = self.voxel_size
        return (int(round(p[0] / vs)), int(round(p[1] / vs)), int(round(p[2] / vs)))

    def _to_world(self, g: Tuple[int, int, int]) -> Tuple[float, float, float]:
        vs = self.voxel_size
        return (g[0] * vs, g[1] * vs, g[2] * vs)

    def _free(self, g: Tuple[int, int, int]) -> bool:
        if g in self._blocked:
            return False
        if self._grid_bounds is not None:
            ix0, ix1, iy0, iy1, iz0, iz1 = self._grid_bounds
            if not (ix0 <= g[0] <= ix1 and iy0 <= g[1] <= iy1 and iz0 <= g[2] <= iz1):
                return False
        return True

    # ------------------------------------------------------------------
    # A* query
    # ------------------------------------------------------------------

    def query(
        self,
        start: Tuple[float, float, float],
        goal:  Tuple[float, float, float],
    ) -> Optional[List[Tuple[float, float, float]]]:
        """
        Return a collision-free path from *start* to *goal*, or None.

        The path consists of voxel-snapped world coordinates, with the first
        and last points replaced by the exact start/goal values.
        """
        gs = self._to_grid(start)
        gg = self._to_grid(goal)

        if not self._free(gs):
            return None
        if not self._free(gg):
            return None
        if gs == gg:
            return [start, goal]

        def h(g: Tuple[int, int, int]) -> float:
            """Octile distance heuristic (admissible for 26-connectivity)."""
            dx = abs(g[0] - gg[0])
            dy = abs(g[1] - gg[1])
            dz = abs(g[2] - gg[2])
            s0, s1, s2 = sorted((dx, dy, dz))
            return s0 * math.sqrt(3) + (s1 - s0) * math.sqrt(2) + (s2 - s1)

        open_set: List[Tuple[float, Tuple[int, int, int]]] = []
        heapq.heappush(open_set, (h(gs), gs))
        came_from: Dict[Tuple[int, int, int], Tuple[int, int, int]] = {}
        g_score: Dict[Tuple[int, int, int], float] = {gs: 0.0}

        while open_set:
            _, cur = heapq.heappop(open_set)

            if cur == gg:
                # Reconstruct grid path
                grid_path = []
                c = cur
                while c in came_from:
                    grid_path.append(c)
                    c = came_from[c]
                grid_path.append(gs)
                grid_path.reverse()

                # Convert to world coordinates
                world = [self._to_world(g) for g in grid_path]
                world[0]  = start   # exact start
                world[-1] = goal    # exact goal
                return world

            cur_g = g_score[cur]
            for (dx, dy, dz), cost in zip(_NEIGHBORS_26, _NEIGHBOR_COSTS):
                nbr = (cur[0] + dx, cur[1] + dy, cur[2] + dz)
                if not self._free(nbr):
                    continue
                tg = cur_g + cost
                if tg < g_score.get(nbr, float('inf')):
                    came_from[nbr] = cur
                    g_score[nbr]   = tg
                    heapq.heappush(open_set, (tg + h(nbr), nbr))

        return None  # no path exists

    # ------------------------------------------------------------------
    # Path shortcutting
    # ------------------------------------------------------------------

    def shortcut(
        self,
        path: List[Tuple[float, float, float]],
        step: float = 0.05,
    ) -> List[Tuple[float, float, float]]:
        """
        Greedily reduce waypoints by skipping over intermediate nodes
        when the straight-line segment is collision-free.

        Uses the inflated grid for collision checking, so the safety margin
        is still respected.
        """
        if len(path) <= 2:
            return path

        simplified = [path[0]]
        i = 0
        while i < len(path) - 1:
            # Try to jump as far forward as possible
            j = len(path) - 1
            while j > i + 1:
                if self._segment_free(path[i], path[j], step):
                    break
                j -= 1
            simplified.append(path[j])
            i = j
        return simplified

    def _segment_free(
        self,
        a: Tuple[float, float, float],
        b: Tuple[float, float, float],
        step: float = 0.05,
    ) -> bool:
        """Walk along a→b in world space and check each sampled cell."""
        dx = b[0] - a[0]
        dy = b[1] - a[1]
        dz = b[2] - a[2]
        length = math.sqrt(dx * dx + dy * dy + dz * dz)
        if length < 1e-9:
            return self._free(self._to_grid(a))
        n_steps = max(2, int(math.ceil(length / step)))
        for i in range(n_steps + 1):
            t = i / n_steps
            p = (a[0] + t * dx, a[1] + t * dy, a[2] + t * dz)
            if not self._free(self._to_grid(p)):
                return False
        return True


# ===========================================================================
# Utility functions
# ===========================================================================

def _dist3(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> float:
    return math.sqrt((a[0]-b[0])**2 + (a[1]-b[1])**2 + (a[2]-b[2])**2)


def _quat_to_yaw(q) -> float:
    siny = 2.0 * (q.w * q.z + q.x * q.y)
    cosy = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    return math.atan2(siny, cosy)


def _yaw_to_quat(yaw: float) -> Quaternion:
    q = Quaternion()
    q.w = math.cos(yaw / 2.0)
    q.x = 0.0
    q.y = 0.0
    q.z = math.sin(yaw / 2.0)
    return q


def _attach_yaw(
    xyz_path: List[Tuple[float, float, float]],
    initial_yaw: float,
    final_yaw: float,
) -> List[Tuple[float, float, float, float]]:
    """Hold initial_yaw for all intermediate waypoints; rotate at the goal."""
    n = len(xyz_path)
    return [
        (x, y, z, final_yaw if i == n - 1 else initial_yaw)
        for i, (x, y, z) in enumerate(xyz_path)
    ]


def _fmt(p: Tuple[float, float, float]) -> str:
    return f'({p[0]:.2f}, {p[1]:.2f}, {p[2]:.2f})'


# ===========================================================================
# ROS2 Node
# ===========================================================================

class FastMotionPlannerNode(Node):
    """
    ROS2 wrapper around VoxelAStarPlanner.

    On receiving a goal:
      1. Runs voxel-grid A* immediately (no build phase).
      2. Optionally shortcuts the path.
      3. Executes the path by publishing setpoints to MAVROS.
    """

    def __init__(self):
        super().__init__('fast_motion_planner')

        # ---- Parameters ----
        self.declare_parameter('safety_margin',    0.3)
        self.declare_parameter('voxel_size',       0.1)
        self.declare_parameter('waypoint_thresh',  0.15)
        self.declare_parameter('control_rate',     20.0)
        self.declare_parameter('replan_on_update', False)
        self.declare_parameter('shortcut_path',    True)
        self.declare_parameter(
            'planning_bounds', [-5.0, 5.0, -5.0, 5.0, 0.0, 3.0]
        )

        sm    = self.get_parameter('safety_margin').value
        vs    = self.get_parameter('voxel_size').value
        rate  = self.get_parameter('control_rate').value

        self._waypoint_thresh  = self.get_parameter('waypoint_thresh').value
        self._replan_on_update = self.get_parameter('replan_on_update').value
        self._shortcut_path    = self.get_parameter('shortcut_path').value

        # ---- Planner ----
        self._planner = VoxelAStarPlanner(safety_margin=sm, voxel_size=vs,
                                          bounds=tuple(self.get_parameter('planning_bounds').value))

        # ---- State ----
        self._current_pose: Optional[PoseStamped] = None
        self._goal_pose:    Optional[PoseStamped] = None
        self._path:         List[Tuple[float, float, float, float]] = []
        self._waypoint_idx: int  = 0
        self._executing:    bool = False
        self._planning_lock: threading.Lock = threading.Lock()

        # ---- QoS profiles ----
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

        # ---- Subscribers ----
        self.create_subscription(PoseArray,   '/voxel_centress',             self._voxel_cb, reliable)
        self.create_subscription(PoseStamped, 'mavros/local_position/pose', self._pose_cb,  sensor)
        self.create_subscription(PoseStamped, '/motion_planner/goal',       self._goal_cb,  reliable)

        # ---- Publishers ----
        self._pub_setpoint = self.create_publisher(PoseStamped, 'mavros/setpoint_position/local', 10)
        self._pub_path     = self.create_publisher(Path,        '/motion_planner/path', 10)
        self._pub_status   = self.create_publisher(String,      '/motion_planner/status', 10)

        # ---- Control timer ----
        self.create_timer(1.0 / rate, self._control_loop)

        self.get_logger().info(
            f'FastMotionPlannerNode ready | safety_margin={sm} m | '
            f'voxel_size={vs} m | inflate_cells={self._planner._inflate_cells} | '
            f'shortcut={self._shortcut_path}'
        )

    # ------------------------------------------------------------------
    # Callbacks
    # ------------------------------------------------------------------

    def _pose_cb(self, msg: PoseStamped) -> None:
        self._current_pose = msg

    def _voxel_cb(self, msg: PoseArray) -> None:
        pts = [(p.position.x, p.position.y, p.position.z) for p in msg.poses]
        self._planner.update_obstacles(pts)

        if self._replan_on_update and self._executing and self._goal_pose is not None:
            self.get_logger().info('Map updated — triggering replan.')
            self._spawn_plan()

    def _goal_cb(self, msg: PoseStamped) -> None:
        gx, gy, gz = msg.pose.position.x, msg.pose.position.y, msg.pose.position.z
        self.get_logger().info(f'New goal: ({gx:.2f}, {gy:.2f}, {gz:.2f})')
        self._goal_pose = msg
        self._spawn_plan()

    # ------------------------------------------------------------------
    # Planning (background thread)
    # ------------------------------------------------------------------

    def _spawn_plan(self) -> None:
        t = threading.Thread(target=self._run_plan, daemon=True)
        t.start()

    def _run_plan(self) -> None:
        with self._planning_lock:
            if self._current_pose is None:
                self._set_status('ERROR: No pose available — cannot plan.')
                return
            if self._goal_pose is None:
                self._set_status('ERROR: No goal set.')
                return

            start = (
                self._current_pose.pose.position.x,
                self._current_pose.pose.position.y,
                self._current_pose.pose.position.z,
            )
            goal = (
                self._goal_pose.pose.position.x,
                self._goal_pose.pose.position.y,
                self._goal_pose.pose.position.z,
            )

            self._executing = False
            self._set_status('PLANNING: Running voxel A*…')
            self.get_logger().info(f'Voxel A* planning: {_fmt(start)} → {_fmt(goal)}')

            xyz_path = self._planner.query(start, goal)

            if xyz_path is None:
                self._set_status(
                    'FAILED: No collision-free path found. '
                    'Try reducing safety_margin or checking planning_bounds.'
                )
                self.get_logger().warn('Voxel A*: no path from start to goal.')
                return

            if self._shortcut_path and len(xyz_path) > 2:
                self._set_status('PLANNING: Shortcutting path…')
                xyz_path = self._planner.shortcut(xyz_path)

            initial_yaw = _quat_to_yaw(self._current_pose.pose.orientation)
            goal_yaw    = _quat_to_yaw(self._goal_pose.pose.orientation)
            self._path  = _attach_yaw(xyz_path, initial_yaw, goal_yaw)
            self._waypoint_idx = 0
            self._executing    = True

            self._publish_path(xyz_path)
            self._set_status(f'EXECUTING: {len(self._path)} waypoints planned.')
            self.get_logger().info(f'Path found: {len(self._path)} waypoints.')

    # ------------------------------------------------------------------
    # Control loop
    # ------------------------------------------------------------------

    def _control_loop(self) -> None:
        if not self._executing or self._current_pose is None:
            return

        if self._waypoint_idx >= len(self._path):
            self._executing = False
            self._set_status('DONE: Goal reached.')
            self.get_logger().info('Fast motion planner: goal reached.')
            return

        wp_x, wp_y, wp_z, wp_yaw = self._path[self._waypoint_idx]

        dx = self._current_pose.pose.position.x - wp_x
        dy = self._current_pose.pose.position.y - wp_y
        dz = self._current_pose.pose.position.z - wp_z
        dist = math.sqrt(dx * dx + dy * dy + dz * dz)

        if dist < self._waypoint_thresh:
            self._waypoint_idx += 1
            remaining = len(self._path) - self._waypoint_idx
            if remaining > 0:
                self._set_status(f'EXECUTING: Waypoint reached, {remaining} remaining.')
            return

        sp = PoseStamped()
        sp.header.stamp    = self.get_clock().now().to_msg()
        sp.header.frame_id = 'map'
        sp.pose.position.x = wp_x
        sp.pose.position.y = wp_y
        sp.pose.position.z = wp_z
        sp.pose.orientation = _yaw_to_quat(wp_yaw)
        self._pub_setpoint.publish(sp)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _publish_path(self, xyz_path: List[Tuple[float, float, float]]) -> None:
        msg = Path()
        msg.header.stamp    = self.get_clock().now().to_msg()
        msg.header.frame_id = 'map'
        for x, y, z in xyz_path:
            ps = PoseStamped()
            ps.header           = msg.header
            ps.pose.position.x  = x
            ps.pose.position.y  = y
            ps.pose.position.z  = z
            ps.pose.orientation.w = 1.0
            msg.poses.append(ps)
        self._pub_path.publish(msg)

    def _set_status(self, text: str) -> None:
        msg = String()
        msg.data = text
        self._pub_status.publish(msg)


# ===========================================================================
# Entry point
# ===========================================================================

def main(args=None):
    rclpy.init(args=args)
    node = FastMotionPlannerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
