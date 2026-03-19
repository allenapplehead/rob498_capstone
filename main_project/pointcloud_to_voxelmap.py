#!/usr/bin/env python3
"""
pointcloud_to_voxelmap.py – Main Project
=========================================
ROS2 node that converts an incoming PointCloud2 into a 3-D voxel occupancy map.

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
  voxel_size   float   Side length of each cubic voxel in metres. Default: 0.1
  input_topic  string  PointCloud2 topic to subscribe to.  Default: /points

Standalone helper
-----------------
  build_voxel_map(points, voxel_size) -> set[tuple[int,int,int]]
      Pure-Python function (no ROS2 required) that quantises a list of (x,y,z)
      floats into a set of integer voxel indices.  Useful for unit testing.
"""

import math
import struct

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy

from geometry_msgs.msg import Pose, PoseArray, Point
from nav_msgs.msg import OccupancyGrid, MapMetaData
from sensor_msgs.msg import PointCloud2
from std_msgs.msg import Header


# ---------------------------------------------------------------------------
# Pure-Python helper (importable without ROS2)
# ---------------------------------------------------------------------------

def build_voxel_map(points, voxel_size: float = 0.1) -> set:
    """
    Convert an iterable of (x, y, z) floats into a set of integer voxel indices.

    Each point is mapped to its enclosing voxel using floor division:
        voxel_idx = (floor(x / vs), floor(y / vs), floor(z / vs))

    Duplicate points that fall in the same voxel are collapsed automatically
    because the result is a set.

    Parameters
    ----------
    points      : iterable of (x, y, z) – world-frame coordinates (metres)
    voxel_size  : float – side length of each voxel (metres)

    Returns
    -------
    set of (ix, iy, iz) integer tuples – one entry per occupied voxel
    """
    if voxel_size <= 0.0:
        raise ValueError("voxel_size must be positive, got %r" % voxel_size)

    occupied = set()
    for x, y, z in points:
        ix = int(math.floor(x / voxel_size))
        iy = int(math.floor(y / voxel_size))
        iz = int(math.floor(z / voxel_size))
        occupied.add((ix, iy, iz))
    return occupied


# ---------------------------------------------------------------------------
# PointCloud2 parsing helpers (avoid dependency on sensor_msgs_py if absent)
# ---------------------------------------------------------------------------

def _get_field_offset(cloud_msg: PointCloud2, field_name: str) -> int:
    """Return byte offset of a named field in a PointCloud2 message."""
    for f in cloud_msg.fields:
        if f.name == field_name:
            return f.offset
    raise KeyError("PointCloud2 has no field '%s'" % field_name)


def _iter_xyz(cloud_msg: PointCloud2):
    """
    Yield (x, y, z) float tuples for every point in a PointCloud2 message.

    Supports FLOAT32 (type=7) and FLOAT64 (type=8) for x/y/z.
    Only reads the x, y, z fields – all other fields are ignored.
    """
    data   = bytes(cloud_msg.data)
    step   = cloud_msg.point_step
    n_pts  = cloud_msg.width * cloud_msg.height

    ox = _get_field_offset(cloud_msg, 'x')
    oy = _get_field_offset(cloud_msg, 'y')
    oz = _get_field_offset(cloud_msg, 'z')

    # Determine float format from the field datatype of 'x'
    for f in cloud_msg.fields:
        if f.name == 'x':
            dtype = f.datatype
            break

    if dtype == 7:   # FLOAT32
        fmt, fsz = 'f', 4
    elif dtype == 8: # FLOAT64
        fmt, fsz = 'd', 8
    else:
        raise TypeError("Unsupported PointCloud2 field datatype: %d" % dtype)

    for i in range(n_pts):
        base = i * step
        x = struct.unpack_from(fmt, data, base + ox)[0]
        y = struct.unpack_from(fmt, data, base + oy)[0]
        z = struct.unpack_from(fmt, data, base + oz)[0]
        # Skip NaN / Inf points (common in organised clouds from depth cameras)
        if math.isfinite(x) and math.isfinite(y) and math.isfinite(z):
            yield x, y, z


# ---------------------------------------------------------------------------
# ROS2 Node
# ---------------------------------------------------------------------------

class PointCloudToVoxelMap(Node):
    """
    Subscribes to a PointCloud2 topic, builds a voxel occupancy map on every
    incoming message, and publishes both a 2-D OccupancyGrid and a 3-D
    PoseArray of voxel centres.
    """

    def __init__(self):
        super().__init__('pointcloud_to_voxelmap')

        # ------------------------------------------------------------------
        # Parameters
        # ------------------------------------------------------------------
        self.declare_parameter('voxel_size',  0.1)
        self.declare_parameter('input_topic', '/points')

        self.voxel_size  = self.get_parameter('voxel_size').value
        input_topic      = self.get_parameter('input_topic').value

        if self.voxel_size <= 0.0:
            self.get_logger().error(
                'voxel_size must be positive (got %.4f); resetting to 0.1.' % self.voxel_size
            )
            self.voxel_size = 0.1

        # ------------------------------------------------------------------
        # QoS – best-effort to match most sensor drivers
        # ------------------------------------------------------------------
        qos_sensor = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1
        )

        # ------------------------------------------------------------------
        # Subscriber
        # ------------------------------------------------------------------
        self.sub_cloud = self.create_subscription(
            PointCloud2,
            input_topic,
            self.cloud_callback,
            qos_sensor
        )

        # ------------------------------------------------------------------
        # Publishers
        # ------------------------------------------------------------------
        self.pub_grid    = self.create_publisher(OccupancyGrid, '/voxel_map',     10)
        self.pub_centres = self.create_publisher(PoseArray,     '/voxel_centres', 10)

        self.get_logger().info(
            'PointCloudToVoxelMap ready  '
            '(topic=%s, voxel_size=%.3f m)' % (input_topic, self.voxel_size)
        )

    # -----------------------------------------------------------------------
    # Main callback
    # -----------------------------------------------------------------------

    def cloud_callback(self, msg: PointCloud2):
        """Convert incoming PointCloud2 to a voxel map and publish."""
        points = list(_iter_xyz(msg))

        if not points:
            self.get_logger().warn('Received empty / all-NaN point cloud – skipping.')
            return

        # Build voxel map
        voxel_set = build_voxel_map(points, self.voxel_size)

        self.get_logger().info(
            'Cloud: %d pts → %d occupied voxels (%.3f m grid)'
            % (len(points), len(voxel_set), self.voxel_size),
            throttle_duration_sec=1.0
        )

        stamp      = msg.header.stamp
        frame_id   = msg.header.frame_id or 'map'

        self._publish_voxel_centres(voxel_set, stamp, frame_id)
        self._publish_occupancy_grid(voxel_set, stamp, frame_id)

    # -----------------------------------------------------------------------
    # Publishers
    # -----------------------------------------------------------------------

    def _publish_voxel_centres(self, voxel_set: set, stamp, frame_id: str):
        """Publish the 3-D centre of every occupied voxel as a PoseArray."""
        msg = PoseArray()
        msg.header.stamp    = stamp
        msg.header.frame_id = frame_id

        vs = self.voxel_size
        half = vs * 0.5

        for ix, iy, iz in voxel_set:
            p = Pose()
            p.position.x = ix * vs + half
            p.position.y = iy * vs + half
            p.position.z = iz * vs + half
            p.orientation.w = 1.0   # identity rotation
            msg.poses.append(p)

        self.pub_centres.publish(msg)

    def _publish_occupancy_grid(self, voxel_set: set, stamp, frame_id: str):
        """
        Publish a 2-D top-down OccupancyGrid (XY projection).

        A cell is marked 100 (occupied) if *any* voxel column at that (ix, iy)
        is non-empty; otherwise 0 (free).  Unknown cells are -1 but this
        projection sets them all to 0 for simplicity.
        """
        if not voxel_set:
            return

        # Determine grid bounds from occupied voxel indices
        xs = [v[0] for v in voxel_set]
        ys = [v[1] for v in voxel_set]
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)

        width  = max_x - min_x + 1   # number of columns
        height = max_y - min_y + 1   # number of rows

        # Build flat occupancy array (row-major, y=0 is bottom of grid)
        grid_data = [0] * (width * height)
        occupied_xy = set((ix, iy) for ix, iy, iz in voxel_set)
        for (ix, iy) in occupied_xy:
            col = ix - min_x
            row = iy - min_y
            grid_data[row * width + col] = 100

        vs = self.voxel_size

        grid            = OccupancyGrid()
        grid.header.stamp    = stamp
        grid.header.frame_id = frame_id

        grid.info.resolution    = vs
        grid.info.width         = width
        grid.info.height        = height
        grid.info.origin.position.x = min_x * vs
        grid.info.origin.position.y = min_y * vs
        grid.info.origin.position.z = 0.0
        grid.info.origin.orientation.w = 1.0

        grid.data = grid_data

        self.pub_grid.publish(grid)


# ---------------------------------------------------------------------------

def main(args=None):
    rclpy.init(args=args)
    node = PointCloudToVoxelMap()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
