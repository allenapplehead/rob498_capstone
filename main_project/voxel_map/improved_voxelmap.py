#!/usr/bin/env python3
"""
voxelmap_improved.py – Main Project
=====================================
ROS2 node that converts an incoming PointCloud2 into a 3-D voxel occupancy map
with continuous probabilistic alpha/beta sampling.

Subscriptions
-------------
  <input_topic>  (sensor_msgs/PointCloud2)
      Raw point cloud. Default: /points
  /camera/pose/sample (nav_msgs/Odometry)
      Drone pose. Triggers voxel map update via raycasting.

Publications
------------
  /voxel_map      (nav_msgs/OccupancyGrid)
      2-D top-down (XY) projection of the occupied voxels for RViz.
  /voxel_centres  (geometry_msgs/PoseArray)
      3-D centre position of every occupied voxel. The .orientation.w encodes probability.
"""

import collections
import math
import struct
import threading

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy

from geometry_msgs.msg import Pose, PoseArray
from nav_msgs.msg import OccupancyGrid, Odometry
from sensor_msgs.msg import PointCloud2


# ---------------------------------------------------------------------------
# Math & Transformation
# ---------------------------------------------------------------------------

def q_rotate(q, v):
    """Rotate 3D vector v by quaternion q (x, y, z, w)."""
    qx, qy, qz, qw = q
    vx, vy, vz = v
    tx = 2 * (qy * vz - qz * vy)
    ty = 2 * (qz * vx - qx * vz)
    tz = 2 * (qx * vy - qy * vx)
    cx = qy * tz - qz * ty
    cy = qz * tx - qx * tz
    cz = qx * ty - qy * tx
    return (
        vx + qw * tx + cx,
        vy + qw * ty + cy,
        vz + qw * tz + cz
    )


def transform_point(p, trans, rot):
    """Transform point p using translation trans and rotation rot."""
    # test
    return (p[0], p[1], p[2])
    pr = q_rotate(rot, p)
    return (pr[0] + trans[0], pr[1] + trans[1], pr[2] + trans[2])


def bresenham_3d(x1, y1, z1, x2, y2, z2):
    """Yields all integer coordinates on the 3D line from (x1,y1,z1) to (x2,y2,z2) inclusive."""
    dx = abs(x2 - x1)
    dy = abs(y2 - y1)
    dz = abs(z2 - z1)
    
    xs = 1 if x2 > x1 else -1
    ys = 1 if y2 > y1 else -1
    zs = 1 if z2 > z1 else -1
    
    if dx >= dy and dx >= dz:
        p1 = 2 * dy - dx
        p2 = 2 * dz - dx
        while x1 != x2:
            yield x1, y1, z1
            x1 += xs
            if p1 >= 0:
                y1 += ys
                p1 -= 2 * dx
            if p2 >= 0:
                z1 += zs
                p2 -= 2 * dx
            p1 += 2 * dy
            p2 += 2 * dz
        yield x1, y1, z1
    elif dy >= dx and dy >= dz:
        p1 = 2 * dx - dy
        p2 = 2 * dz - dy
        while y1 != y2:
            yield x1, y1, z1
            y1 += ys
            if p1 >= 0:
                x1 += xs
                p1 -= 2 * dy
            if p2 >= 0:
                z1 += zs
                p2 -= 2 * dy
            p1 += 2 * dx
            p2 += 2 * dz
        yield x1, y1, z1
    else:
        p1 = 2 * dy - dz
        p2 = 2 * dx - dz
        while z1 != z2:
            yield x1, y1, z1
            z1 += zs
            if p1 >= 0:
                y1 += ys
                p1 -= 2 * dz
            if p2 >= 0:
                x1 += xs
                p2 -= 2 * dz
            p1 += 2 * dy
            p2 += 2 * dx
        yield x1, y1, z1


# ---------------------------------------------------------------------------
# PointCloud2 parsing
# ---------------------------------------------------------------------------

def _get_field_offset(cloud_msg: PointCloud2, field_name: str) -> int:
    for f in cloud_msg.fields:
        if f.name == field_name:
            return f.offset
    raise KeyError("PointCloud2 has no field '%s'" % field_name)


def _iter_xyz(cloud_msg: PointCloud2, min_range: float, max_range: float):
    """Yield filtered (x, y, z) tuples from a PointCloud2 message."""
    data  = bytes(cloud_msg.data)
    step  = cloud_msg.point_step
    n_pts = cloud_msg.width * cloud_msg.height

    ox = _get_field_offset(cloud_msg, 'x')
    oy = _get_field_offset(cloud_msg, 'y')
    oz = _get_field_offset(cloud_msg, 'z')

    for f in cloud_msg.fields:
        if f.name == 'x':
            dtype = f.datatype
            break

    if dtype == 7:
        fmt = 'f'
    elif dtype == 8:
        fmt = 'd'
    else:
        raise TypeError("Unsupported PointCloud2 field datatype: %d" % dtype)

    min_r2 = min_range * min_range
    max_r2 = max_range * max_range

    for i in range(n_pts):
        base = i * step
        x = struct.unpack_from(fmt, data, base + ox)[0]
        y = struct.unpack_from(fmt, data, base + oy)[0]
        z = struct.unpack_from(fmt, data, base + oz)[0]

        if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
            continue
        r2 = x * x + y * y + z * z
        if r2 < min_r2 or r2 > max_r2:
            continue

        yield x, y, z


def _build_frame_voxels(points, voxel_size: float, min_points: int) -> set:
    """Bin points into voxels and return only those with >= min_points raw points."""
    counts = {}
    for x, y, z in points:
        key = (
            int(math.floor(x / voxel_size)),
            int(math.floor(y / voxel_size)),
            int(math.floor(z / voxel_size)),
        )
        counts[key] = counts.get(key, 0) + 1
    return {k for k, n in counts.items() if n >= min_points}


# ---------------------------------------------------------------------------
# ROS2 Node
# ---------------------------------------------------------------------------

class VoxelmapImproved(Node):
    """
    Continuous temporal voxel map node mapped to the global frame.

    Accumulates PointCloud messages. On receiving an Odometry pose update:
    Transforms pending points to the global frame, performs raycasting to count
    free vs occupied observations (beta/alpha), and publishes the probabilities.
    """

    def __init__(self):
        super().__init__('voxelmap_improved')

        # ------------------------------------------------------------------
        # Parameters
        # ------------------------------------------------------------------
        self.declare_parameter('voxel_size',       0.1)
        self.declare_parameter('input_topic',      '/points2')
        self.declare_parameter('min_range',        0.5)
        self.declare_parameter('max_range',        3.0)
        self.declare_parameter('min_z',            0.1)
        self.declare_parameter('max_z',            2.5)
        self.declare_parameter('min_voxel_points', 2)
        self.declare_parameter('min_votes',        2)

        self.voxel_size       = self.get_parameter('voxel_size').value
        input_topic           = self.get_parameter('input_topic').value
        self.min_range        = self.get_parameter('min_range').value
        self.max_range        = self.get_parameter('max_range').value
        self.min_z            = self.get_parameter('min_z').value
        self.max_z            = self.get_parameter('max_z').value
        self.min_voxel_points = self.get_parameter('min_voxel_points').value
        self.min_votes        = self.get_parameter('min_votes').value

        if self.voxel_size <= 0.0:
            self.get_logger().error('voxel_size must be positive; resetting to 0.1.')
            self.voxel_size = 0.1

        # Buffer for incoming points since last pose update
        self._pending_points = []
        self._lock = threading.Lock()

        # Alpha/Beta mapping dictionaries
        # alpha = occupied hits
        # beta = free space pass-throughs
        self._alpha = collections.defaultdict(int)
        self._beta = collections.defaultdict(int)

        # ------------------------------------------------------------------
        # QoS
        # ------------------------------------------------------------------
        qos_sensor = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )

        # ------------------------------------------------------------------
        # Subscriber / Publishers
        # ------------------------------------------------------------------
        self.create_subscription(PointCloud2, input_topic, self._cloud_cb, qos_sensor)
        self.create_subscription(Odometry, '/camera/pose/sample', self._pose_cb, qos_sensor)
        
        self.pub_centres = self.create_publisher(PoseArray,     '/voxel_centres', 10)
        self.pub_grid    = self.create_publisher(OccupancyGrid, '/voxel_map',     10)

        self.get_logger().info(
            'VoxelmapImproved ready '
            '(topic=%s, voxel=%.2fm, range=%.1f-%.1fm, z=%.1f-%.1fm, '
            'min_pts=%d, min_observations=%d)'
            % (input_topic, self.voxel_size, self.min_range, self.max_range,
               self.min_z, self.max_z, self.min_voxel_points, self.min_votes)
        )

    # -----------------------------------------------------------------------
    # Callbacks
    # -----------------------------------------------------------------------

    def _cloud_cb(self, msg: PointCloud2):
        # 1. Parse and apply relative range filters
        points = list(_iter_xyz(
            msg,
            min_range=self.min_range,
            max_range=self.max_range,
        ))
        
        # 2. Add to pending points buffer
        with self._lock:
            self._pending_points.extend(points)

    def _pose_cb(self, msg: Odometry):
        # 1. Fetch pending points and clear the buffer
        with self._lock:
            if not self._pending_points:
                return
            points_to_process = self._pending_points
            self._pending_points = []
            
        # 2. Extract translation and rotation from Pose
        pos = msg.pose.pose.position
        ori = msg.pose.pose.orientation
        trans = (pos.x, pos.y, pos.z)
        rot = (ori.x, ori.y, ori.z, ori.w)
        
        # 3. Transform points to global frame and apply global height filter
        global_points = []
        for p in points_to_process:
            gp = transform_point(p, trans, rot)
            if self.min_z <= gp[2] <= self.max_z:
                global_points.append(gp)

        # 4. Build per-update end voxel set
        update_voxels = _build_frame_voxels(global_points, self.voxel_size, self.min_voxel_points)

        # 5. Raycasting for Alpha/Beta
        vs = self.voxel_size
        cx = int(math.floor(trans[0] / vs))
        cy = int(math.floor(trans[1] / vs))
        cz = int(math.floor(trans[2] / vs))

        for v in update_voxels:
            # Hit means it's occupied -> increment Alpha
            self._alpha[v] += 1
            
            # Pass-through means free space -> increment Beta
            for rx, ry, rz in bresenham_3d(cx, cy, cz, v[0], v[1], v[2]):
                ray_v = (rx, ry, rz)
                if ray_v != v and ray_v != (cx, cy, cz):
                    self._beta[ray_v] += 1

        # 6. Evaluate probabilities and filter
        stable_voxels = set()
        probs = {}
        for v in list(self._alpha.keys()):
            a = self._alpha[v]
            b = self._beta[v]
            if a + b >= self.min_votes:
                p = a / float(a + b)
                if p > 0.0:  # Publish all voxels with >0% probability
                    stable_voxels.add(v)
                    probs[v] = p

        self.get_logger().info(
            'Update: Raycasted %d occupied endpoints. Tracking %d global voxels (with %d stable).'
            % (len(update_voxels), len(self._alpha), len(stable_voxels)),
            throttle_duration_sec=1.0,
        )

        stamp    = msg.header.stamp
        frame_id = msg.header.frame_id or 'map'

        self._publish_centres(stable_voxels, probs, stamp, frame_id)
        self._publish_grid(stable_voxels, probs, stamp, frame_id)

    # -----------------------------------------------------------------------
    # Publishers
    # -----------------------------------------------------------------------

    def _publish_centres(self, voxel_set: set, probs: dict, stamp, frame_id: str):
        msg = PoseArray()
        msg.header.stamp    = stamp
        msg.header.frame_id = frame_id

        vs   = self.voxel_size
        half = vs * 0.5

        for v in voxel_set:
            ix, iy, iz = v
            p = Pose()
            p.position.x = ix * vs + half
            p.position.y = iy * vs + half
            p.position.z = iz * vs + half
            # Encode probability into quaternion w mapping component
            p.orientation.w = float(probs[v])
            msg.poses.append(p)

        self.pub_centres.publish(msg)

    def _publish_grid(self, voxel_set: set, probs: dict, stamp, frame_id: str):
        if not voxel_set:
            return

        xs = [v[0] for v in voxel_set]
        ys = [v[1] for v in voxel_set]
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)

        width  = max_x - min_x + 1
        height = max_y - min_y + 1

        grid_data   = [0] * (width * height)
        for v in voxel_set:
            ix, iy, iz = v
            p_val = int(probs[v] * 100)
            idx = (iy - min_y) * width + (ix - min_x)
            # Take max probability over vertical pillar
            if grid_data[idx] < p_val:
                grid_data[idx] = p_val

        vs = self.voxel_size

        grid                           = OccupancyGrid()
        grid.header.stamp              = stamp
        grid.header.frame_id           = frame_id
        grid.info.resolution           = vs
        grid.info.width                = width
        grid.info.height               = height
        grid.info.origin.position.x    = min_x * vs
        grid.info.origin.position.y    = min_y * vs
        grid.info.origin.position.z    = 0.0
        grid.info.origin.orientation.w = 1.0
        grid.data                      = grid_data

        self.pub_grid.publish(grid)


# ---------------------------------------------------------------------------

def main(args=None):
    rclpy.init(args=args)
    node = VoxelmapImproved()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
