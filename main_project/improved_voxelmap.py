#!/usr/bin/env python3
"""
voxelmap_improved.py – Main Project
=====================================
ROS2 node that converts an incoming PointCloud2 into a 3-D voxel occupancy map
with sliding-window temporal accumulation.

Subscriptions
-------------
  <input_topic>  (sensor_msgs/PointCloud2)
      Raw point cloud. Default: /points

Publications
------------
  /voxel_map      (nav_msgs/OccupancyGrid)
      2-D top-down (XY) projection of the occupied voxels for RViz.
  /voxel_centres  (geometry_msgs/PoseArray)
      3-D centre position of every occupied voxel.

Parameters
----------
  voxel_size        float   Side length of each cubic voxel in metres. Default: 0.1
  input_topic       string  PointCloud2 topic to subscribe to. Default: /points
  min_range         float   Minimum point distance from sensor [m]. Default: 0.5
  max_range         float   Maximum point distance from sensor [m]. Default: 3.0
  min_z             float   Minimum z height to keep [m] (ground filter). Default: 0.1
  max_z             float   Maximum z height to keep [m] (ceiling filter). Default: 2.5
  min_voxel_points  int     Min raw points a voxel needs in a single frame to count
                            as observed. Default: 2
  window_size       int     Number of recent frames to accumulate. A voxel is kept
                            in the map if it was observed in at least min_votes of
                            them. Default: 5
  min_votes         int     Minimum number of frames (out of window_size) in which
                            a voxel must appear to be published. Default: 2

How temporal accumulation works
--------------------------------
  Each incoming frame produces a set of voxels that passed the per-frame filters
  (range, height, min_voxel_points). This set is appended to a deque of the last
  window_size frames. The published map is the union of voxels that appear in at
  least min_votes of those frames.

  Effect:
    - A solid wall seen in 2+ of the last 5 frames → published (persistent obstacle)
    - A single noisy pixel that appears once → suppressed (below min_votes)
    - An obstacle that moves out of view → fades out after window_size frames
"""

import collections
import math
import struct

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy

from geometry_msgs.msg import Pose, PoseArray
from nav_msgs.msg import OccupancyGrid
from sensor_msgs.msg import PointCloud2


# ---------------------------------------------------------------------------
# PointCloud2 parsing (same as pointcloud_to_voxelmap.py)
# ---------------------------------------------------------------------------

def _get_field_offset(cloud_msg: PointCloud2, field_name: str) -> int:
    for f in cloud_msg.fields:
        if f.name == field_name:
            return f.offset
    raise KeyError("PointCloud2 has no field '%s'" % field_name)


def _iter_xyz(cloud_msg: PointCloud2, min_range: float, max_range: float,
              min_z: float, max_z: float):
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
        if z < min_z or z > max_z:
            continue
        r2 = x * x + y * y + z * z
        if r2 < min_r2 or r2 > max_r2:
            continue

        yield x, y, z


def _build_frame_voxels(points, voxel_size: float, min_points: int) -> set:
    """
    Bin points into voxels and return only those with >= min_points raw points.
    This is the per-frame noise filter.
    """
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
    Sliding-window temporal voxel map node.

    Keeps the last `window_size` frames of per-frame voxel sets in a deque.
    On each new frame, counts how many recent frames each voxel appeared in
    and only publishes voxels with >= min_votes appearances.
    """

    def __init__(self):
        super().__init__('voxelmap_improved')

        # ------------------------------------------------------------------
        # Parameters
        # ------------------------------------------------------------------
        self.declare_parameter('voxel_size',       0.1)
        self.declare_parameter('input_topic',      '/points')
        self.declare_parameter('min_range',        0.5)
        self.declare_parameter('max_range',        3.0)
        self.declare_parameter('min_z',            0.1)
        self.declare_parameter('max_z',            2.5)
        self.declare_parameter('min_voxel_points', 2)
        self.declare_parameter('window_size',      5)
        self.declare_parameter('min_votes',        2)

        self.voxel_size       = self.get_parameter('voxel_size').value
        input_topic           = self.get_parameter('input_topic').value
        self.min_range        = self.get_parameter('min_range').value
        self.max_range        = self.get_parameter('max_range').value
        self.min_z            = self.get_parameter('min_z').value
        self.max_z            = self.get_parameter('max_z').value
        self.min_voxel_points = self.get_parameter('min_voxel_points').value
        self.window_size      = max(1, self.get_parameter('window_size').value)
        self.min_votes        = self.get_parameter('min_votes').value

        if self.voxel_size <= 0.0:
            self.get_logger().error('voxel_size must be positive; resetting to 0.1.')
            self.voxel_size = 0.1

        # Sliding window: deque of sets, one per frame
        self._window: collections.deque = collections.deque(maxlen=self.window_size)

        # ------------------------------------------------------------------
        # QoS
        # ------------------------------------------------------------------
        qos_sensor = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )

        # ------------------------------------------------------------------
        # Subscriber / Publishers
        # ------------------------------------------------------------------
        self.create_subscription(PointCloud2, input_topic, self._cloud_cb, qos_sensor)
        self.pub_centres = self.create_publisher(PoseArray,     '/voxel_centres', 10)
        self.pub_grid    = self.create_publisher(OccupancyGrid, '/voxel_map',     10)

        self.get_logger().info(
            'VoxelmapImproved ready '
            '(topic=%s, voxel=%.2fm, range=%.1f-%.1fm, z=%.1f-%.1fm, '
            'min_pts=%d, window=%d, min_votes=%d)'
            % (input_topic, self.voxel_size, self.min_range, self.max_range,
               self.min_z, self.max_z, self.min_voxel_points,
               self.window_size, self.min_votes)
        )

    # -----------------------------------------------------------------------
    # Callback
    # -----------------------------------------------------------------------

    def _cloud_cb(self, msg: PointCloud2):
        # 1. Parse and filter points from this frame
        points = list(_iter_xyz(
            msg,
            min_range=self.min_range,
            max_range=self.max_range,
            min_z=self.min_z,
            max_z=self.max_z,
        ))

        # 2. Build per-frame voxel set (with point-count threshold)
        frame_voxels = _build_frame_voxels(points, self.voxel_size, self.min_voxel_points)

        # 3. Push into sliding window
        self._window.append(frame_voxels)

        # 4. Count votes across all frames in the window
        vote_counts: dict = {}
        for frame_set in self._window:
            for voxel in frame_set:
                vote_counts[voxel] = vote_counts.get(voxel, 0) + 1

        # 5. Keep only voxels that meet the vote threshold
        stable_voxels = {v for v, count in vote_counts.items()
                         if count >= self.min_votes}

        self.get_logger().info(
            'Frame: %d pts → %d frame voxels → %d stable voxels '
            '(window=%d/%d frames)'
            % (len(points), len(frame_voxels), len(stable_voxels),
               len(self._window), self.window_size),
            throttle_duration_sec=1.0,
        )

        stamp    = msg.header.stamp
        frame_id = msg.header.frame_id or 'map'

        self._publish_centres(stable_voxels, stamp, frame_id)
        self._publish_grid(stable_voxels, stamp, frame_id)

    # -----------------------------------------------------------------------
    # Publishers
    # -----------------------------------------------------------------------

    def _publish_centres(self, voxel_set: set, stamp, frame_id: str):
        msg = PoseArray()
        msg.header.stamp    = stamp
        msg.header.frame_id = frame_id

        vs   = self.voxel_size
        half = vs * 0.5

        for ix, iy, iz in voxel_set:
            p = Pose()
            p.position.x = ix * vs + half
            p.position.y = iy * vs + half
            p.position.z = iz * vs + half
            p.orientation.w = 1.0
            msg.poses.append(p)

        self.pub_centres.publish(msg)

    def _publish_grid(self, voxel_set: set, stamp, frame_id: str):
        if not voxel_set:
            return

        xs = [v[0] for v in voxel_set]
        ys = [v[1] for v in voxel_set]
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)

        width  = max_x - min_x + 1
        height = max_y - min_y + 1

        grid_data   = [0] * (width * height)
        occupied_xy = {(ix, iy) for ix, iy, iz in voxel_set}
        for ix, iy in occupied_xy:
            grid_data[(iy - min_y) * width + (ix - min_x)] = 100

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
