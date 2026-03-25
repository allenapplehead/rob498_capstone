#!/usr/bin/env python3
"""
voxelmap_improved.py – Main Project
=====================================
ROS2 node that converts an incoming PointCloud2 into a 3-D voxel occupancy map
using octomap-python.
"""

import threading
from collections import deque
import math
import struct
import numpy as np
import octomap

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy

from geometry_msgs.msg import Pose, PoseArray
from nav_msgs.msg import OccupancyGrid, Odometry
from sensor_msgs.msg import PointCloud2

# ---------------------------------------------------------------------------
# PointCloud2 parsing
# ---------------------------------------------------------------------------

def _get_field_offset(cloud_msg: PointCloud2, field_name: str) -> int:
    for f in cloud_msg.fields:
        if f.name == field_name:
            return f.offset
    raise KeyError("PointCloud2 has no field '%s'" % field_name)

def _iter_xyz(cloud_msg: PointCloud2, min_range: float, max_range: float):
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

# ---------------------------------------------------------------------------
# ROS2 Node
# ---------------------------------------------------------------------------

class VoxelmapImproved(Node):
    def __init__(self):
        super().__init__('voxelmap_improved')

        self.declare_parameter('voxel_size',       0.1)
        self.declare_parameter('input_topic',      '/points2')
        self.declare_parameter('min_range',        0.1)
        self.declare_parameter('max_range',        1.0)  # sensor-frame radial cutoff (metres)
        # NOTE: min_z and max_z are in the WORLD frame (metres). A small negative
        # min_z (e.g. -0.1) prevents raycasting from erroneously clearing legitimate
        # floor voxels near z=0 and gives a buffer against odometry Z drift.
        self.declare_parameter('min_z',            -0.1)
        self.declare_parameter('max_z',            2.5)
        
        # Confidence Tuning Parameters
        self.declare_parameter('prob_hit',         0.60) # Default was 0.70; lowered to 0.60 to require more consistent hits
        self.declare_parameter('prob_miss',        0.40) # Default 0.40
        self.declare_parameter('occupancy_thresh', 0.55) # Lowered from 0.70 → 0.55 so peripheral/sparser voxels are not silently dropped

        self.voxel_size       = self.get_parameter('voxel_size').value
        input_topic           = self.get_parameter('input_topic').value
        self.min_range        = self.get_parameter('min_range').value
        self.max_range        = self.get_parameter('max_range').value
        self.min_z            = self.get_parameter('min_z').value
        self.max_z            = self.get_parameter('max_z').value
        self.prob_hit         = self.get_parameter('prob_hit').value
        self.prob_miss        = self.get_parameter('prob_miss').value
        self.occupancy_thresh = self.get_parameter('occupancy_thresh').value

        if self.voxel_size <= 0.0:
            self.get_logger().error('voxel_size must be positive; resetting to 0.1.')
            self.voxel_size = 0.5

        self.octree = octomap.OcTree(self.voxel_size)
        self.octree.setProbHit(self.prob_hit)
        self.octree.setProbMiss(self.prob_miss)

        # Each entry: (stamp_secs: float, points: list[tuple])
        # maxlen caps memory use if the pose topic stalls
        self._cloud_buffer: deque = deque(maxlen=60)
        self._lock = threading.Lock()
        self._max_time_diff = 0.5  # seconds — half the ~0.77 s inter-frame period at 1.3 Hz

        qos_sensor = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )

        self.create_subscription(PointCloud2, input_topic, self._cloud_cb, qos_sensor)
        self.create_subscription(Odometry, '/camera/pose/sample', self._pose_cb, qos_sensor)
        
        self.pub_centres = self.create_publisher(PoseArray,     '/voxel_centres', 10)
        self.pub_grid    = self.create_publisher(OccupancyGrid, '/voxel_map',     10)

        self.get_logger().info(
            f'VoxelmapImproved ready (topic={input_topic}, voxel={self.voxel_size:.2f}m, '
            f'range={self.min_range:.1f}-{self.max_range:.1f}m)'
        )

    @staticmethod
    def _to_secs(stamp, node_clock) -> float:
        """Return header stamp in seconds, falling back to node clock if stamp is unset."""
        if stamp.sec == 0 and stamp.nanosec == 0:
            return node_clock.now().nanoseconds * 1e-9
        return stamp.sec + stamp.nanosec * 1e-9

    def _cloud_cb(self, msg: PointCloud2):
        points = list(_iter_xyz(msg, min_range=self.min_range, max_range=self.max_range))
        stamp = self._to_secs(msg.header.stamp, self.get_clock())
        with self._lock:
            self._cloud_buffer.append((stamp, points))

    def _pose_cb(self, msg: Odometry):
        pose_stamp = self._to_secs(msg.header.stamp, self.get_clock())

        with self._lock:
            if not self._cloud_buffer:
                return

            # Find the cloud batch whose timestamp is closest to this pose
            best_idx = min(
                range(len(self._cloud_buffer)),
                key=lambda i: abs(self._cloud_buffer[i][0] - pose_stamp)
            )
            best_stamp, points_to_process = self._cloud_buffer[best_idx]

            # Discard if the closest match is too far in time
            if abs(best_stamp - pose_stamp) > self._max_time_diff:
                self.get_logger().warn(
                    f'No cloud within {self._max_time_diff:.2f}s of pose stamp '
                    f'(best dt={abs(best_stamp - pose_stamp):.3f}s). Skipping.',
                    throttle_duration_sec=2.0
                )
                return

            # Drop all clouds up to and including the matched one
            for _ in range(best_idx + 1):
                self._cloud_buffer.popleft()

        pos = msg.pose.pose.position
        ori = msg.pose.pose.orientation

        q = np.array([ori.x, ori.y, ori.z, ori.w])
        trans = np.array([pos.x, pos.y, pos.z])

        pts = np.array(points_to_process, dtype=np.float64)
        if len(pts) == 0:
            return
            
        qx, qy, qz, qw = q
        vx, vy, vz = pts[:, 0], pts[:, 1], pts[:, 2]
        
        tx = 2 * (qy * vz - qz * vy)
        ty = 2 * (qz * vx - qx * vz)
        tz = 2 * (qx * vy - qy * vx)
        
        cx = qy * tz - qz * ty
        cy = qz * tx - qx * tz
        cz = qx * ty - qy * tx
        
        pts[:, 0] += qw * tx + cx + trans[0]
        pts[:, 1] += qw * ty + cy + trans[1]
        pts[:, 2] += qw * tz + cz + trans[2]

        valid_z = (pts[:, 2] >= self.min_z) & (pts[:, 2] <= self.max_z)
        global_points = pts[valid_z]
        
        if len(global_points) == 0:
            return

        self.octree.insertPointCloud(global_points, trans, self.max_range, False)
        
        stable_voxels = []
        probs = []
        for leaf in self.octree.begin_leafs():
            occupancy = leaf.getOccupancy()
            if occupancy > self.occupancy_thresh:
                coord = leaf.getCoordinate()
                stable_voxels.append((coord[0], coord[1], coord[2]))
                probs.append(occupancy)

        self.get_logger().info(
            f'Update: Inserted {len(global_points)} points. Tracking {len(stable_voxels)} occupied stable voxels.',
            throttle_duration_sec=1.0,
        )

        stamp    = msg.header.stamp
        frame_id = msg.header.frame_id or 'map'

        if stable_voxels:
            self._publish_centres(stable_voxels, probs, stamp, frame_id)
            self._publish_grid(stable_voxels, probs, stamp, frame_id)

    def _publish_centres(self, stable_voxels, probs, stamp, frame_id: str):
        msg = PoseArray()
        msg.header.stamp    = stamp
        msg.header.frame_id = frame_id

        for v, p_val in zip(stable_voxels, probs):
            p = Pose()
            p.position.x = float(v[0])
            p.position.y = float(v[1])
            p.position.z = float(v[2])
            p.orientation.w = float(p_val)
            msg.poses.append(p)

        self.pub_centres.publish(msg)

    def _publish_grid(self, stable_voxels, probs, stamp, frame_id: str):
        vs = self.voxel_size
        
        xs = [int(math.floor(v[0] / vs + 0.1)) for v in stable_voxels]
        ys = [int(math.floor(v[1] / vs + 0.1)) for v in stable_voxels]
        
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)

        width  = max_x - min_x + 1
        height = max_y - min_y + 1

        grid_data   = [0] * (width * height)
        for i in range(len(stable_voxels)):
            ix = xs[i]
            iy = ys[i]
            p_val = int(probs[i] * 100)
            idx = (iy - min_y) * width + (ix - min_x)
            if grid_data[idx] < p_val:
                grid_data[idx] = p_val

        grid                           = OccupancyGrid()
        grid.header.stamp              = stamp
        grid.header.frame_id           = frame_id
        grid.info.resolution           = vs
        grid.info.width                = width
        grid.info.height               = height
        grid.info.origin.position.x    = float(min_x * vs - vs/2.0)
        grid.info.origin.position.y    = float(min_y * vs - vs/2.0)
        grid.info.origin.position.z    = 0.0
        grid.info.origin.orientation.w = 1.0
        grid.data                      = grid_data

        self.pub_grid.publish(grid)


def main(args=None):
    rclpy.init(args=args)
    node = VoxelmapImproved()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
