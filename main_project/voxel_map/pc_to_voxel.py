#!/usr/bin/env python3
"""
voxelmap_improved.py – Main Project
=====================================
ROS2 node that converts an incoming PointCloud2 into a 3-D voxel occupancy map
using octomap-python.
"""

import math
import struct
import torch
import numpy as np
import octomap
import message_filters

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy

from geometry_msgs.msg import Pose, PoseArray
from nav_msgs.msg import OccupancyGrid, Odometry
from sensor_msgs.msg import PointCloud2

# ---------------------------------------------------------------------------
# Extrinsic calibration: camera sensor frame → drone body frame
# ---------------------------------------------------------------------------
# Physical mounting:
#   cam Z  →  drone −X     (camera looks forward along drone −X)
#   cam X  →  drone +Y     (camera X is drone left)
#   cam Y  →  drone −Z     (right-hand rule)
#
_Q_CAM_TO_BODY = np.array([-0.5, 0.5, -0.5, 0.5])

def _quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Hamilton product of two quaternions stored as [qx, qy, qz, qw]."""
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array([
        aw*bx + ax*bw + ay*bz - az*by,
        aw*by - ax*bz + ay*bw + az*bx,
        aw*bz + ax*by - ay*bx + az*bw,
        aw*bw - ax*bx - ay*by - az*bz,
    ])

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

        self.declare_parameter('voxel_size',       0.20)
        #self.declare_parameter('input_topic',      '/points2')
        self.declare_parameter('input_topic',      '/stereo/points')
        self.declare_parameter('min_range',        0.5)
        self.declare_parameter('max_range',        2)  # sensor-frame radial cutoff (metres)
        # NOTE: min_z and max_z are in the WORLD frame (metres). A small negative
        # min_z (e.g. -0.1) prevents raycasting from erroneously clearing legitimate
        # floor voxels near z=0 and gives a buffer against odometry Z drift.
        self.declare_parameter('min_z',            -10)
        self.declare_parameter('max_z',            10)
        
        # Confidence Tuning Parameters (High Definition & Aggressive Clearing)
        self.declare_parameter('prob_hit',         0.85) # Small voxels see fewer points; hits must be stronger
        self.declare_parameter('prob_miss',        0.45) # Aggressively clear dynamic/noisy points
        self.declare_parameter('occupancy_thresh', 0.60) # Require a solid consensus to publish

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
        self.octree.setOccupancyThres(self.occupancy_thresh)  # Bug 4 fix: sync internal threshold with publisher filter

        qos_sensor = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )

        # Use ApproximateTimeSynchronizer to pair each cloud with its
        # closest-in-time pose — eliminates the arrival-order temporal mismatch
        # that caused the same physical point to be transformed with the wrong pose.
        cloud_sub = message_filters.Subscriber(self, PointCloud2, input_topic,             qos_profile=qos_sensor)
        pose_sub  = message_filters.Subscriber(self, Odometry,    '/camera/pose/sample',   qos_profile=qos_sensor)
        self._sync = message_filters.ApproximateTimeSynchronizer(
            [cloud_sub, pose_sub], queue_size=10, slop=0.1
        )
        self._sync.registerCallback(self._synced_cb)
        
        self.pub_centres = self.create_publisher(PoseArray,     '/voxel_centres', 10)
        self.pub_grid    = self.create_publisher(OccupancyGrid, '/voxel_map',     10)

        self.get_logger().info(
            f'VoxelmapImproved ready (topic={input_topic}, voxel={self.voxel_size:.2f}m, '
            f'range={self.min_range:.1f}-{self.max_range:.1f}m)'
        )

    def _synced_cb(self, cloud_msg: PointCloud2, odom_msg: Odometry):
        try:
            self._process(cloud_msg, odom_msg)
        except Exception as e:
            self.get_logger().error(f'Exception in _synced_cb: {e}', throttle_duration_sec=1.0)

    def _process(self, cloud_msg: PointCloud2, odom_msg: Odometry):
        points_to_process = list(_iter_xyz(cloud_msg, min_range=self.min_range, max_range=self.max_range))
        if not points_to_process:
            return

        pos = odom_msg.pose.pose.position
        ori = odom_msg.pose.pose.orientation

        q = np.array([ori.x, ori.y, ori.z, ori.w])
        trans = np.array([pos.x, pos.y, pos.z])

        # Compose drone quaternion with fixed camera-to-body extrinsic so that
        # the Rodrigues rotation below maps camera-frame points directly to world.
        # q_cam_to_world = q_drone_to_world * q_cam_to_body
        q = _quat_mul(q, _Q_CAM_TO_BODY)

        pts = torch.tensor(points_to_process, dtype=torch.float64, device='cuda')
        if len(pts) == 0:
            return

        qx, qy, qz, qw = float(q[0]), float(q[1]), float(q[2]), float(q[3])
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
        global_points_cuda = pts[valid_z]

        if len(global_points_cuda) == 0:
            self.get_logger().warn(
                f'All {len(pts)} points filtered by Z range [{self.min_z}, {self.max_z}]. '
                f'Drone Z = {trans[2]:.2f}m. Check min_z/max_z params.',
                throttle_duration_sec=2.0,
            )
            return

        # Move back to CPU and ensure C-contiguous memory layout.
        # non-contiguous views can silently fail inside octomap's C extension.
        global_points = np.ascontiguousarray(global_points_cuda.cpu().numpy())
        trans = np.ascontiguousarray(trans)

        # Bug 2 fix: pass max_range=-1 (no limit) because points are already
        # pre-filtered by sensor-frame range in _iter_xyz. Applying max_range again
        # in world-frame coordinates is incorrect — the sphere is centred on the
        # sensor origin but the coordinates are now global, so distances are
        # preserved only if the origin is at (0,0,0). Using -1 disables the
        # octomap-side cutoff and lets the pre-filtered set drive raycasting.
        self.octree.insertPointCloud(global_points, trans, -1.0, False)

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

        stamp    = odom_msg.header.stamp
        frame_id = odom_msg.header.frame_id or 'map'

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
