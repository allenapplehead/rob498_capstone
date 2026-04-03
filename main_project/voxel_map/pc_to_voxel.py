#!/usr/bin/env python3
"""
voxelmap_improved.py – Main Project
=====================================
ROS2 node that converts an incoming PointCloud2 into a 3-D voxel occupancy map
using octomap-python.
"""

import math
import collections
import time
import struct
import threading
import torch
import numpy as np
import octomap

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.executors import MultiThreadedExecutor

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


def _quat_slerp(q0: np.ndarray, q1: np.ndarray, t: float) -> np.ndarray:
    """Spherical linear interpolation between unit quaternions q0 and q1."""
    q0 = q0 / np.linalg.norm(q0)
    q1 = q1 / np.linalg.norm(q1)
    dot = float(np.dot(q0, q1))

    # Enforce shortest interpolation path.
    if dot < 0.0:
        q1 = -q1
        dot = -dot

    dot = max(min(dot, 1.0), -1.0)

    if dot > 0.9995:
        q = q0 + t * (q1 - q0)
        return q / np.linalg.norm(q)

    theta_0 = math.acos(dot)
    sin_theta_0 = math.sin(theta_0)
    theta = theta_0 * t
    s0 = math.sin(theta_0 - theta) / sin_theta_0
    s1 = math.sin(theta) / sin_theta_0
    return s0 * q0 + s1 * q1


def _stamp_to_sec(stamp) -> float:
    return float(stamp.sec) + 1e-9 * float(stamp.nanosec)


def _quat_angle_rad(q0: np.ndarray, q1: np.ndarray) -> float:
    """Smallest relative rotation angle between two unit quaternions."""
    q0 = q0 / np.linalg.norm(q0)
    q1 = q1 / np.linalg.norm(q1)
    dot = float(np.dot(q0, q1))
    dot = max(min(abs(dot), 1.0), -1.0)
    return 2.0 * math.acos(dot)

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

        # self.declare_parameter('voxel_size',       0.25)
        self.declare_parameter('voxel_size',       0.25)
        #self.declare_parameter('input_topic',      '/points2')
        self.declare_parameter('input_topic',      '/stereo/points')
        self.declare_parameter('min_range',        0.25)
        self.declare_parameter('max_range',        2.5)  # sensor-frame radial cutoff (metres)
        # NOTE: min_z and max_z are in the WORLD frame (metres). A small negative
        # min_z (e.g. -0.1) prevents raycasting from erroneously clearing legitimate
        # floor voxels near z=0 and gives a buffer against odometry Z drift.
        self.declare_parameter('min_z',            -10)
        self.declare_parameter('max_z',            10)
        
        # Confidence Tuning Parameters
        self.declare_parameter('prob_hit',         0.55)
        self.declare_parameter('prob_miss',        0.25)
        self.declare_parameter('occupancy_thresh', 0.525)
        self.declare_parameter('voxel_centres_prob_thresh', 0.9)
        self.declare_parameter('min_points_per_voxel', 3)
        self.declare_parameter('pose_buffer_size', 200)
        self.declare_parameter('max_pose_interp_gap', 0.04)
        self.declare_parameter('max_pose_extrapolation', 0.02)
        self.declare_parameter('use_nearest_pose_fallback', False)
        self.declare_parameter('max_pose_nearest_age', 0.02)
        self.declare_parameter('max_fallback_angular_speed_deg', 100.0)

        self.voxel_size       = self.get_parameter('voxel_size').value
        input_topic           = self.get_parameter('input_topic').value
        self.min_range        = self.get_parameter('min_range').value
        self.max_range        = self.get_parameter('max_range').value
        self.min_z            = self.get_parameter('min_z').value
        self.max_z            = self.get_parameter('max_z').value
        self.prob_hit         = self.get_parameter('prob_hit').value
        self.prob_miss        = self.get_parameter('prob_miss').value
        self.occupancy_thresh = self.get_parameter('occupancy_thresh').value
        self.voxel_centres_prob_thresh = float(self.get_parameter('voxel_centres_prob_thresh').value)
        self.min_points_per_voxel = int(self.get_parameter('min_points_per_voxel').value)
        self.pose_buffer_size = int(self.get_parameter('pose_buffer_size').value)
        self.max_pose_interp_gap = float(self.get_parameter('max_pose_interp_gap').value)
        self.max_pose_extrapolation = float(self.get_parameter('max_pose_extrapolation').value)
        self.use_nearest_pose_fallback = bool(self.get_parameter('use_nearest_pose_fallback').value)
        self.max_pose_nearest_age = float(self.get_parameter('max_pose_nearest_age').value)
        self.max_fallback_angular_speed_deg = float(self.get_parameter('max_fallback_angular_speed_deg').value)

        if self.voxel_size <= 0.0:
            self.get_logger().error('voxel_size must be positive; resetting to 0.1.')
            self.voxel_size = 0.1

        if self.min_points_per_voxel < 1:
            self.get_logger().warn('min_points_per_voxel must be >= 1; resetting to 1.')
            self.min_points_per_voxel = 1

        if self.pose_buffer_size < 2:
            self.get_logger().warn('pose_buffer_size must be >= 2; resetting to 1000.')
            self.pose_buffer_size = 1000

        if self.max_pose_interp_gap <= 0.0:
            self.get_logger().warn('max_pose_interp_gap must be > 0; resetting to 0.15s.')
            self.max_pose_interp_gap = 0.15

        if self.max_pose_extrapolation < 0.0:
            self.get_logger().warn('max_pose_extrapolation must be >= 0; resetting to 0.05s.')
            self.max_pose_extrapolation = 0.05

        if self.max_pose_nearest_age < 0.0:
            self.get_logger().warn('max_pose_nearest_age must be >= 0; resetting to 0.10s.')
            self.max_pose_nearest_age = 0.10

        if self.max_fallback_angular_speed_deg <= 0.0:
            self.get_logger().warn('max_fallback_angular_speed_deg must be > 0; resetting to 100.0 deg/s.')
            self.max_fallback_angular_speed_deg = 100.0

        self._pose_buffer = collections.deque(maxlen=self.pose_buffer_size)
        self._pose_lock = threading.Lock()
        
        self.cloud_cbg = MutuallyExclusiveCallbackGroup()
        self.odom_cbg = MutuallyExclusiveCallbackGroup()
        
        self._pose_stats = {
            'clouds': 0,
            'interp': 0,
            'extrap': 0,
            'fallback': 0,
            'dropped': 0,
        }
        self._pose_stats_last_t = time.monotonic()

        self._sanitize_octomap_params()

        self.octree = octomap.OcTree(self.voxel_size)
        self.octree.setProbHit(self.prob_hit)
        self.octree.setProbMiss(self.prob_miss)
        self.octree.setOccupancyThres(self.occupancy_thresh)  # Bug 4 fix: sync internal threshold with publisher filter

        qos_sensor = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )
        
        qos_odom = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=100,
        )

        # Interpolate pose to each cloud timestamp to minimize rotational smearing.
        self.create_subscription(PointCloud2, input_topic, self._cloud_cb, qos_sensor, callback_group=self.cloud_cbg)
        self.create_subscription(Odometry, '/camera/pose/sample', self._odom_cb, qos_odom, callback_group=self.odom_cbg)
        
        self.pub_centres = self.create_publisher(PoseArray,     '/voxel_centres', 10)
        self.pub_grid    = self.create_publisher(OccupancyGrid, '/voxel_map',     10)

        self.get_logger().info(
            f'VoxelmapImproved ready (topic={input_topic}, voxel={self.voxel_size:.2f}m, '
            f'range={self.min_range:.1f}-{self.max_range:.1f}m, '
            f'min_pts_per_voxel={self.min_points_per_voxel}, '
            f'pose_interp_gap={self.max_pose_interp_gap:.3f}s, '
            f'pose_fallback={self.use_nearest_pose_fallback}, '
            f'fallback_max_w={self.max_fallback_angular_speed_deg:.1f}deg/s)'
        )

    def _density_filter_points(self, points: np.ndarray) -> np.ndarray:
        """Keep only points that belong to voxels with enough in-frame support."""
        if len(points) == 0 or self.min_points_per_voxel <= 1:
            return points

        vs = self.voxel_size
        voxel_idx = np.floor(points / vs).astype(np.int32)
        _, inverse, counts = np.unique(voxel_idx, axis=0, return_inverse=True, return_counts=True)
        keep = counts[inverse] >= self.min_points_per_voxel
        return points[keep]

    def _sanitize_octomap_params(self):
        # OctoMap expects hit updates to increase occupancy and miss updates to decrease it.
        # if not (0.5 < self.prob_hit < 1.0):
        #     self.get_logger().warn(
        #         f'Invalid prob_hit={self.prob_hit:.3f}; must be in (0.5, 1.0). Resetting to 0.70.'
        #     )
        #     self.prob_hit = 0.70

        # if not (0.0 < self.prob_miss < 0.5):
        #     self.get_logger().warn(
        #         f'Invalid prob_miss={self.prob_miss:.3f}; must be in (0.0, 0.5). Resetting to 0.40.'
        #     )
        #     self.prob_miss = 0.40

        # if not (0.0 < self.occupancy_thresh < 1.0):
        #     self.get_logger().warn(
        #         f'Invalid occupancy_thresh={self.occupancy_thresh:.3f}; must be in (0.0, 1.0). Resetting to 0.50.'
        #     )
        #     self.occupancy_thresh = 0.50
        pass

    def _odom_cb(self, odom_msg: Odometry):
        pos = odom_msg.pose.pose.position
        ori = odom_msg.pose.pose.orientation

        q = np.array([ori.x, ori.y, ori.z, ori.w], dtype=np.float64)
        q_norm = np.linalg.norm(q)
        if q_norm <= 1e-12:
            return
        q /= q_norm

        # Apply 180-degree rotation about camera's own z-axis
        q_z180 = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float64)
        q = _quat_mul(q, q_z180)

        trans = np.array([pos.x, pos.y, pos.z], dtype=np.float64)
        t = _stamp_to_sec(odom_msg.header.stamp)
        frame_id = odom_msg.header.frame_id or 'map'
        
        with self._pose_lock:
            self._pose_buffer.append((t, trans, q, frame_id))

    def _interpolate_pose(self, cloud_t: float):
        with self._pose_lock:
            if len(self._pose_buffer) == 0:
                return None
            poses = list(self._pose_buffer)

        first_t, first_pos, first_q, first_frame = poses[0]
        last_t, last_pos, last_q, last_frame = poses[-1]

        # Small bounded extrapolation avoids dropping clouds near queue boundaries.
        if cloud_t <= first_t:
            if (first_t - cloud_t) <= self.max_pose_extrapolation:
                return first_pos.copy(), first_q.copy(), first_frame, 'extrap'
            return None

        if cloud_t >= last_t:
            if (cloud_t - last_t) <= self.max_pose_extrapolation:
                return last_pos.copy(), last_q.copy(), last_frame, 'extrap'
            return None

        for i in range(len(poses) - 1):
            t0, p0, q0, f0 = poses[i]
            t1, p1, q1, f1 = poses[i + 1]
            if t0 <= cloud_t <= t1:
                dt = t1 - t0
                if dt <= 0.0 or dt > self.max_pose_interp_gap:
                    break
                if f0 != f1:
                    break

                alpha = (cloud_t - t0) / dt if dt > 1e-12 else 0.0
                pos = (1.0 - alpha) * p0 + alpha * p1
                quat = _quat_slerp(q0, q1, alpha)
                return pos, quat, f0, 'interp'

        if self.use_nearest_pose_fallback:
            return self._nearest_pose(cloud_t)
        return None

    def _nearest_pose(self, cloud_t: float):
        with self._pose_lock:
            if len(self._pose_buffer) == 0:
                return None
            poses = list(self._pose_buffer)

        times = [p[0] for p in poses]
        idx = int(np.argmin(np.abs(np.array(times) - cloud_t)))

        t_best, p_best, q_best, frame_best = poses[idx]
        if abs(t_best - cloud_t) > self.max_pose_nearest_age:
            return None

        # Reject nearest-pose fallback during rapid rotation to avoid smear.
        if len(poses) > 1:
            if idx == 0:
                n_idx = 1
            elif idx == len(poses) - 1:
                n_idx = len(poses) - 2
            else:
                prev_dt = abs(poses[idx - 1][0] - t_best)
                next_dt = abs(poses[idx + 1][0] - t_best)
                n_idx = idx - 1 if prev_dt <= next_dt else idx + 1

            t_n, _, q_n, _ = poses[n_idx]
            dt = abs(t_n - t_best)
            if dt > 1e-6:
                ang_speed_deg = math.degrees(_quat_angle_rad(q_best, q_n) / dt)
                if ang_speed_deg > self.max_fallback_angular_speed_deg:
                    self.get_logger().warn(
                        f'Rejecting nearest-pose fallback at high rotation rate: {ang_speed_deg:.1f} deg/s.',
                        throttle_duration_sec=1.0,
                    )
                    return None

        return p_best.copy(), q_best.copy(), frame_best, 'fallback'

    def _maybe_log_pose_stats(self):
        now = time.monotonic()
        if now - self._pose_stats_last_t < 2.0:
            return

        s = self._pose_stats
        self.get_logger().info(
            'Pose match stats: '
            f"clouds={s['clouds']} interp={s['interp']} extrap={s['extrap']} "
            f"fallback={s['fallback']} dropped={s['dropped']}",
            throttle_duration_sec=1.0,
        )
        self._pose_stats_last_t = now

    def _cloud_cb(self, cloud_msg: PointCloud2):
        try:
            self._pose_stats['clouds'] += 1
            cloud_t = _stamp_to_sec(cloud_msg.header.stamp)
            interp = self._interpolate_pose(cloud_t)
            if interp is None:
                self._pose_stats['dropped'] += 1
                self._maybe_log_pose_stats()
                
                # Diagnostic logging for tracking down the race condition
                with self._pose_lock:
                    has_poses = len(self._pose_buffer) > 0
                    if has_poses:
                        buf_size = len(self._pose_buffer)
                        first_t = self._pose_buffer[0][0]
                        last_t = self._pose_buffer[-1][0]
                
                if has_poses:
                    self.get_logger().warn(
                        f"Pose match failed! cloud_t={cloud_t:.3f}. "
                        f"Buffer size={buf_size}, range=[{first_t:.3f}, {last_t:.3f}]. "
                        f"Diff_to_oldest={cloud_t - first_t:.3f}s. "
                        f"Diff_to_newest={cloud_t - last_t:.3f}s.",
                        throttle_duration_sec=1.0,
                    )
                else:
                    self.get_logger().warn('No valid pose: _pose_buffer is empty.', throttle_duration_sec=1.0)
                    
                return

            trans, q_drone, frame_id, mode = interp
            self._pose_stats[mode] += 1
            self._maybe_log_pose_stats()
            self._process(cloud_msg, trans, q_drone, frame_id)
        except Exception as e:
            self.get_logger().error(f'Exception in _cloud_cb: {e}', throttle_duration_sec=1.0)

    def _process(self, cloud_msg: PointCloud2, trans: np.ndarray, q_drone: np.ndarray, frame_id: str):
        points_to_process = list(_iter_xyz(cloud_msg, min_range=self.min_range, max_range=self.max_range))
        if not points_to_process:
            return

        # Compose drone quaternion with fixed camera-to-body extrinsic so that
        # the Rodrigues rotation below maps camera-frame points directly to world.
        # q_cam_to_world = q_drone_to_world * q_cam_to_body
        q = _quat_mul(q_drone, _Q_CAM_TO_BODY)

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
        leaf_count = 0
        max_occupancy = 0.0
        for leaf in self.octree.begin_leafs():
            leaf_count += 1
            occupancy = leaf.getOccupancy()
            if occupancy > max_occupancy:
                max_occupancy = occupancy
            if occupancy > self.occupancy_thresh:
                coord = leaf.getCoordinate()
                stable_voxels.append((coord[0], coord[1], coord[2]))
                probs.append(occupancy)

        if stable_voxels:
            self.get_logger().info(
                f'Update: Inserted {len(global_points)} points. Tracking {len(stable_voxels)} occupied stable voxels.',
                throttle_duration_sec=1.0,
            )
        else:
            self.get_logger().warn(
                f'Inserted {len(global_points)} points but 0 stable voxels. '
                f'leaf_count={leaf_count}, max_leaf_occ={max_occupancy:.3f}, '
                f'thresh={self.occupancy_thresh:.3f}, '
                f'prob_hit={self.prob_hit:.3f}, prob_miss={self.prob_miss:.3f}',
                throttle_duration_sec=1.0,
            )

        stamp = cloud_msg.header.stamp

        if stable_voxels:
            self._publish_centres(stable_voxels, probs, stamp, frame_id)
            self._publish_grid(stable_voxels, probs, stamp, frame_id)

    def _publish_centres(self, stable_voxels, probs, stamp, frame_id: str):
        msg = PoseArray()
        msg.header.stamp    = stamp
        msg.header.frame_id = frame_id

        for v, p_val in zip(stable_voxels, probs):
            # Only publish voxel centers with probability above threshold
            if p_val >= self.voxel_centres_prob_thresh:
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
    executor = MultiThreadedExecutor(num_threads=2)
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
