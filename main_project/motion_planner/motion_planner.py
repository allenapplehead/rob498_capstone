#!/usr/bin/env python3
"""
motion_planner.py
=================
ROS2 node for 3-D collision-free path planning using a
Probabilistic Roadmap (PRM) over the voxel obstacle map.

Subscriptions
-------------
  /voxel_centres                  (geometry_msgs/PoseArray)
      3-D centres of occupied voxels from pointcloud_to_voxelmap.py.
  mavros/local_position/pose      (geometry_msgs/PoseStamped)
      EKF-fused drone pose from MAVROS (current position + orientation).
  /motion_planner/goal            (geometry_msgs/PoseStamped)
      Desired goal pose. Publishing here triggers a new plan.

Publications
------------
  mavros/setpoint_position/local  (geometry_msgs/PoseStamped)
      Waypoint setpoints fed to the PX4 autopilot at control_rate Hz.
  /motion_planner/path            (nav_msgs/Path)
      Full planned path for RViz visualisation.
  /motion_planner/status          (std_msgs/String)
      Human-readable status string (IDLE / PLANNING / EXECUTING / DONE / FAILED).

Parameters
----------
  safety_margin      float   Minimum clearance from any obstacle [m]. Default: 0.3
  num_samples        int     Number of PRM free-space samples.      Default: 500
  k_neighbors        int     Nearest neighbours per roadmap node.   Default: 10
  waypoint_thresh    float   Arrival radius to advance waypoints [m]. Default: 0.15
  voxel_size         float   Must match pointcloud_to_voxelmap [m]. Default: 0.1
  planning_bounds    list    [xmin,xmax,ymin,ymax,zmin,zmax] of sampling volume.
                             Default: [-5.0, 5.0, -5.0, 5.0, 0.0, 3.0]
  control_rate       float   Setpoint publish rate [Hz].           Default: 20.0
  replan_on_update   bool    Replan automatically on map updates.  Default: False

Usage
-----
  ros2 run jinglers motion_planner.py
  ros2 run jinglers motion_planner.py --ros-args \
      -p safety_margin:=0.5 -p num_samples:=800 \
      -p planning_bounds:="[-4.0, 4.0, -4.0, 4.0, 0.1, 2.5]"

  # Send a goal:
  ros2 topic pub /motion_planner/goal geometry_msgs/PoseStamped \
      '{header: {frame_id: map}, pose: {position: {x: 2.0, y: 1.0, z: 1.2},
        orientation: {w: 1.0}}}'
"""

import math
import heapq
import random
import threading
from typing import Dict, List, Optional, Tuple

import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy

from geometry_msgs.msg import PoseArray, PoseStamped, Quaternion
from nav_msgs.msg import Path
from std_msgs.msg import String

# scipy KDTree dramatically speeds up nearest-neighbour queries.
# Fall back to brute-force numpy if not installed.
try:
    from scipy.spatial import KDTree as _KDTree
    _HAS_SCIPY = True
except ImportError:
    _HAS_SCIPY = False


# ===========================================================================
# Pure-Python PRM planner  (no ROS2 dependencies)
# ===========================================================================

class PRMPlanner:
    """
    3-D Probabilistic Roadmap planner.

    Workflow
    --------
    1. Call ``update_obstacles(points)`` whenever the voxel map changes.
    2. Call ``build_roadmap(bounds)`` to sample free-space nodes and
       connect them into a collision-free graph.
    3. Call ``query(start, goal)`` to run A* and return a waypoint list.

    Obstacle inflation
    ------------------
    Every obstacle voxel centre is treated as the centre of a sphere with
    radius ``safety_margin``.  A point or edge is in collision if it comes
    within that radius of any obstacle centre.
    """

    def __init__(
        self,
        safety_margin: float = 0.2,
        num_samples: int = 2000,
        k_neighbors: int = 20,
        collision_step: float = 0.05,
    ):
        self.safety_margin = safety_margin
        self.num_samples = num_samples
        self.k_neighbors = k_neighbors
        # Resolution for edge collision checks (sample spacing along edge).
        self.collision_step = collision_step

        self._obs: np.ndarray = np.empty((0, 3), dtype=np.float64)
        self._obs_tree = None  # KDTree over obstacles (optional)

        # Roadmap state
        self._nodes: List[Tuple[float, float, float]] = []
        # Undirected adjacency list: node_idx -> [(neighbor_idx, dist), ...]
        self._adj: Dict[int, List[Tuple[int, float]]] = {}

    # ------------------------------------------------------------------
    # Obstacle management
    # ------------------------------------------------------------------

    def update_obstacles(self, pts: List[Tuple[float, float, float]]) -> None:
        """Replace obstacle set with a new list of (x, y, z) voxel centres."""
        if not pts:
            self._obs = np.empty((0, 3), dtype=np.float64)
            self._obs_tree = None
            return
        self._obs = np.array(pts, dtype=np.float64)
        self._obs_tree = _KDTree(self._obs) if _HAS_SCIPY else None

    # ------------------------------------------------------------------
    # Collision primitives
    # ------------------------------------------------------------------

    def _point_free(self, p: Tuple[float, float, float]) -> bool:
        """Return True if p is not within safety_margin of any obstacle."""
        if len(self._obs) == 0:
            return True
        if self._obs_tree is not None:
            d, _ = self._obs_tree.query(p, k=1)
            return float(d) >= self.safety_margin
        # Brute-force fallback
        diffs = self._obs - np.array(p, dtype=np.float64)
        return bool(np.min(np.linalg.norm(diffs, axis=1)) >= self.safety_margin)

    def _edge_free(
        self,
        a: Tuple[float, float, float],
        b: Tuple[float, float, float],
    ) -> bool:
        """
        Return True if the straight-line segment a→b is collision-free.
        Samples the segment at intervals of self.collision_step.
        """
        dx, dy, dz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
        length = math.sqrt(dx * dx + dy * dy + dz * dz)
        if length < 1e-9:
            return self._point_free(a)
        steps = max(2, int(math.ceil(length / self.collision_step)))
        for i in range(steps + 1):
            t = i / steps
            p = (a[0] + t * dx, a[1] + t * dy, a[2] + t * dz)
            if not self._point_free(p):
                return False
        return True

    # ------------------------------------------------------------------
    # Roadmap construction
    # ------------------------------------------------------------------

    def build_roadmap(
        self,
        bounds: Tuple[float, float, float, float, float, float],
    ) -> None:
        """
        Sample free-space configurations and build the PRM graph.

        Parameters
        ----------
        bounds : (xmin, xmax, ymin, ymax, zmin, zmax)
        """
        xmin, xmax, ymin, ymax, zmin, zmax = bounds

        # ---- Sample free-space nodes ----
        nodes: List[Tuple[float, float, float]] = []
        attempts = 0
        max_attempts = self.num_samples * 20
        while len(nodes) < self.num_samples and attempts < max_attempts:
            attempts += 1
            p = (
                random.uniform(xmin, xmax),
                random.uniform(ymin, ymax),
                random.uniform(zmin, zmax),
            )
            if self._point_free(p):
                nodes.append(p)

        n = len(nodes)
        self._nodes = nodes
        self._adj = {i: [] for i in range(n)}

        if n == 0:
            return

        arr = np.array(nodes, dtype=np.float64)

        # ---- Build k-NN pairs ----
        if _HAS_SCIPY and n > 1:
            node_tree = _KDTree(arr)
            k = min(self.k_neighbors + 1, n)
            dists_all, idxs_all = node_tree.query(arr, k=k)
        else:
            dists_all, idxs_all = None, None

        # ---- Add collision-free edges (undirected, no duplicates) ----
        for i in range(n):
            if _HAS_SCIPY and idxs_all is not None:
                candidates = [
                    (int(idxs_all[i, j]), float(dists_all[i, j]))
                    for j in range(1, len(idxs_all[i]))
                ]
            else:
                diffs = arr - arr[i]
                raw_dists = np.linalg.norm(diffs, axis=1)
                order = np.argsort(raw_dists)
                candidates = [
                    (int(order[j]), float(raw_dists[order[j]]))
                    for j in range(1, min(self.k_neighbors + 1, n))
                ]

            for j, dist in candidates:
                if j <= i:
                    # Already processed this pair (or self-loop)
                    continue
                if self._edge_free(nodes[i], nodes[j]):
                    self._adj[i].append((j, dist))
                    self._adj[j].append((i, dist))

    # ------------------------------------------------------------------
    # Query  (A* on the roadmap)
    # ------------------------------------------------------------------

    def query(
        self,
        start: Tuple[float, float, float],
        goal: Tuple[float, float, float],
    ) -> Optional[List[Tuple[float, float, float]]]:
        """
        Find a collision-free path from *start* to *goal*.

        Returns a list of (x, y, z) waypoints (including start and goal),
        or None if no path exists.

        The start and goal are connected to the existing roadmap as virtual
        nodes without mutating self._nodes or self._adj.
        """
        if not self._point_free(start):
            return None
        if not self._point_free(goal):
            return None

        # Shortcut: direct line is free
        if self._edge_free(start, goal):
            return [start, goal]

        n = len(self._nodes)
        START = n        # virtual index
        GOAL = n + 1     # virtual index

        # Connect terminals to the roadmap
        start_nbrs = self._connect_terminal(start, goal, GOAL)
        goal_nbrs = self._connect_terminal(goal, start, START)

        # Reverse lookup so roadmap nodes can reach the terminals
        back_start: Dict[int, List[Tuple[int, float]]] = {}
        for j, d in start_nbrs:
            back_start.setdefault(j, []).append((START, d))

        back_goal: Dict[int, List[Tuple[int, float]]] = {}
        for j, d in goal_nbrs:
            back_goal.setdefault(j, []).append((GOAL, d))

        def neighbors(idx: int) -> List[Tuple[int, float]]:
            if idx == START:
                return start_nbrs
            if idx == GOAL:
                return goal_nbrs
            result = list(self._adj.get(idx, []))
            result.extend(back_start.get(idx, []))
            result.extend(back_goal.get(idx, []))
            return result

        def pos(idx: int) -> Tuple[float, float, float]:
            if idx == START:
                return start
            if idx == GOAL:
                return goal
            return self._nodes[idx]

        # A* search
        open_set: List[Tuple[float, int]] = []
        heapq.heappush(open_set, (0.0, START))
        came_from: Dict[int, int] = {}
        g: Dict[int, float] = {START: 0.0}

        while open_set:
            _, cur = heapq.heappop(open_set)

            if cur == GOAL:
                # Reconstruct
                path = []
                while cur in came_from:
                    path.append(pos(cur))
                    cur = came_from[cur]
                path.append(pos(cur))  # start
                path.reverse()
                return path

            for nbr, dist in neighbors(cur):
                tg = g[cur] + dist
                if nbr not in g or tg < g[nbr]:
                    came_from[nbr] = cur
                    g[nbr] = tg
                    gp = pos(nbr)
                    h = _dist3(gp, goal)
                    heapq.heappush(open_set, (tg + h, nbr))

        return None  # no path found

    def _connect_terminal(
        self,
        p: Tuple[float, float, float],
        other_terminal: Tuple[float, float, float],
        other_idx: int,
    ) -> List[Tuple[int, float]]:
        """
        Return a list of (node_idx, dist) edges connecting *p* to
        k nearest collision-free roadmap nodes.  Also includes a direct
        edge to the other terminal if unobstructed.
        """
        edges: List[Tuple[int, float]] = []

        if self._nodes:
            arr = np.array(self._nodes, dtype=np.float64)
            diffs = arr - np.array(p, dtype=np.float64)
            raw_dists = np.linalg.norm(diffs, axis=1)
            order = np.argsort(raw_dists)
            # Try candidates until we have k_neighbors valid edges
            for j in order:
                if self._edge_free(p, self._nodes[j]):
                    edges.append((int(j), float(raw_dists[j])))
                    if len(edges) >= self.k_neighbors:
                        break

        # Direct link to the other terminal
        d_other = _dist3(p, other_terminal)
        if self._edge_free(p, other_terminal):
            edges.append((other_idx, d_other))

        return edges


# ===========================================================================
# Utility functions
# ===========================================================================

def _dist3(
    a: Tuple[float, float, float],
    b: Tuple[float, float, float],
) -> float:
    return math.sqrt(
        (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2
    )


def _quat_to_yaw(q) -> float:
    """Extract yaw from a geometry_msgs/Quaternion."""
    siny = 2.0 * (q.w * q.z + q.x * q.y)
    cosy = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    return math.atan2(siny, cosy)


def _yaw_to_quat(yaw: float) -> Quaternion:
    """Build a geometry_msgs/Quaternion representing a pure yaw rotation."""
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
    """
    Attach yaw to each waypoint.

    All intermediate waypoints hold ``initial_yaw`` (the drone's heading at
    the moment planning began) so the drone flies without rotating during
    navigation — identical to the behaviour in comm_node.py.  Only the final
    waypoint rotates to ``final_yaw`` (from the goal orientation).
    """
    n = len(xyz_path)
    return [
        (x, y, z, final_yaw if i == n - 1 else initial_yaw)
        for i, (x, y, z) in enumerate(xyz_path)
    ]


# ===========================================================================
# ROS2 Node
# ===========================================================================

class MotionPlannerNode(Node):
    """
    ROS2 wrapper around PRMPlanner.

    On receiving a goal via /motion_planner/goal:
      1. Updates the planner with the latest obstacle map.
      2. Builds a fresh PRM roadmap over the configured bounding volume.
      3. Queries A* for a collision-free path.
      4. Executes the path by publishing successive setpoints to MAVROS.

    Planning runs in a background thread so the ROS spin loop is not blocked.
    """

    def __init__(self):
        super().__init__('motion_planner')

        # ---- Parameters ----
        self.declare_parameter('safety_margin',   0.3)
        self.declare_parameter('num_samples',     500)
        self.declare_parameter('k_neighbors',     10)
        self.declare_parameter('waypoint_thresh', 0.15)
        self.declare_parameter('voxel_size',      0.1)
        self.declare_parameter('control_rate',    20.0)
        self.declare_parameter('replan_on_update', False)
        self.declare_parameter(
            'planning_bounds', [-5.0, 5.0, -5.0, 5.0, 0.0, 3.0]
        )

        sm     = self.get_parameter('safety_margin').value
        ns     = self.get_parameter('num_samples').value
        kn     = self.get_parameter('k_neighbors').value
        vs     = self.get_parameter('voxel_size').value
        rate   = self.get_parameter('control_rate').value
        bounds = tuple(self.get_parameter('planning_bounds').value)

        self._waypoint_thresh  = self.get_parameter('waypoint_thresh').value
        self._replan_on_update = self.get_parameter('replan_on_update').value
        self._bounds           = bounds  # (xmin,xmax,ymin,ymax,zmin,zmax)

        # ---- PRM planner ----
        self._planner = PRMPlanner(
            safety_margin=sm,
            num_samples=ns,
            k_neighbors=kn,
            collision_step=vs / 2.0,
        )

        # ---- State ----
        self._current_pose: Optional[PoseStamped] = None
        self._goal_pose:    Optional[PoseStamped] = None
        # Path = list of (x, y, z, yaw); index of next waypoint to execute
        self._path:          List[Tuple[float, float, float, float]] = []
        self._waypoint_idx:  int  = 0
        self._executing:     bool = False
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
        self.create_subscription(
            PoseArray,
            '/voxel_centres',
            self._voxel_cb,
            reliable,
        )
        self.create_subscription(
            PoseStamped,
            'mavros/local_position/pose',
            self._pose_cb,
            sensor,
        )
        self.create_subscription(
            PoseStamped,
            '/motion_planner/goal',
            self._goal_cb,
            reliable,
        )

        # ---- Publishers ----
        self._pub_setpoint = self.create_publisher(
            PoseStamped, 'mavros/setpoint_position/local', 10
        )
        self._pub_path = self.create_publisher(
            Path, '/motion_planner/path', 10
        )
        self._pub_status = self.create_publisher(
            String, '/motion_planner/status', 10
        )

        # ---- Control timer ----
        self.create_timer(1.0 / rate, self._control_loop)

        self.get_logger().info(
            f'MotionPlannerNode ready | safety_margin={sm} m | '
            f'num_samples={ns} | k_neighbors={kn} | '
            f'waypoint_thresh={self._waypoint_thresh} m | '
            f'scipy={"yes" if _HAS_SCIPY else "no (brute-force fallback)"}'
        )

    # ------------------------------------------------------------------
    # Callbacks
    # ------------------------------------------------------------------

    def _pose_cb(self, msg: PoseStamped) -> None:
        self._current_pose = msg

    def _voxel_cb(self, msg: PoseArray) -> None:
        """Update obstacle list from the latest voxel centres."""
        pts = [(p.position.x, p.position.y, p.position.z) for p in msg.poses]
        self._planner.update_obstacles(pts)

        if (
            self._replan_on_update
            and self._executing
            and self._goal_pose is not None
        ):
            self.get_logger().info('Map updated — triggering replan.')
            self._spawn_plan()

    def _goal_cb(self, msg: PoseStamped) -> None:
        gx = msg.pose.position.x
        gy = msg.pose.position.y
        gz = msg.pose.position.z
        self.get_logger().info(
            f'New goal: ({gx:.2f}, {gy:.2f}, {gz:.2f})'
        )
        self._goal_pose = msg
        self._spawn_plan()

    # ------------------------------------------------------------------
    # Planning (runs in a background thread)
    # ------------------------------------------------------------------

    def _spawn_plan(self) -> None:
        """Launch planning in a daemon thread to avoid blocking ROS spin."""
        t = threading.Thread(target=self._run_plan, daemon=True)
        t.start()

    def _run_plan(self) -> None:
        """Build roadmap + A* query.  Called from background thread."""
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
            self._set_status('PLANNING: Building roadmap…')
            self.get_logger().info(
                f'PRM planning: {_fmt(start)} → {_fmt(goal)}'
            )

            self._planner.build_roadmap(self._bounds)

            self._set_status('PLANNING: Running A*…')
            xyz_path = self._planner.query(start, goal)

            if xyz_path is None:
                self._set_status(
                    'FAILED: No collision-free path found. '
                    'Try increasing num_samples, reducing safety_margin, '
                    'or expanding planning_bounds.'
                )
                self.get_logger().warn('PRM: no path from start to goal.')
                return

            initial_yaw = _quat_to_yaw(self._current_pose.pose.orientation)
            goal_yaw    = _quat_to_yaw(self._goal_pose.pose.orientation)
            self._path  = _attach_yaw(xyz_path, initial_yaw, goal_yaw)
            self._waypoint_idx = 0
            self._executing = True

            self._publish_path(xyz_path)
            self._set_status(f'EXECUTING: {len(self._path)} waypoints planned.')
            self.get_logger().info(
                f'PRM: path found with {len(self._path)} waypoints.'
            )

    # ------------------------------------------------------------------
    # Control loop  (runs at control_rate Hz on the ROS spin thread)
    # ------------------------------------------------------------------

    def _control_loop(self) -> None:
        if not self._executing or self._current_pose is None:
            return

        if self._waypoint_idx >= len(self._path):
            self._executing = False
            self._set_status('DONE: Goal reached.')
            self.get_logger().info('Motion planner: goal reached.')
            return

        wp_x, wp_y, wp_z, wp_yaw = self._path[self._waypoint_idx]

        # Check arrival at current waypoint
        dx = self._current_pose.pose.position.x - wp_x
        dy = self._current_pose.pose.position.y - wp_y
        dz = self._current_pose.pose.position.z - wp_z
        dist = math.sqrt(dx * dx + dy * dy + dz * dz)

        if dist < self._waypoint_thresh:
            self._waypoint_idx += 1
            remaining = len(self._path) - self._waypoint_idx
            if remaining > 0:
                self._set_status(
                    f'EXECUTING: Waypoint reached, {remaining} remaining.'
                )
            return

        # Publish setpoint to MAVROS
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

    def _publish_path(
        self, xyz_path: List[Tuple[float, float, float]]
    ) -> None:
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


def _fmt(p: Tuple[float, float, float]) -> str:
    return f'({p[0]:.2f}, {p[1]:.2f}, {p[2]:.2f})'


# ===========================================================================
# Entry point
# ===========================================================================

def main(args=None):
    rclpy.init(args=args)
    node = MotionPlannerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
