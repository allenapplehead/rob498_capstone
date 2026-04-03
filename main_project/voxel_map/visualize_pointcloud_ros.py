#!/usr/bin/env python3
"""
visualize_pointcloud_ros.py
===========================
Subscribes to `/points` (sensor_msgs/PointCloud2) and `/camera/pose/sample` (nav_msgs/Odometry).
Transforms raw points into the global frame and accumulates them.
When stopped (Ctrl+C), generates a 3D fusion plot and interactive Plotly HTML.
"""

import collections
import math
import pathlib
import struct
import threading
import time

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from nav_msgs.msg import Odometry
from sensor_msgs.msg import PointCloud2


# ---------------------------------------------------------------------------
# Transformation Logic
# ---------------------------------------------------------------------------

# Extrinsic calibration: camera sensor frame → drone body frame
# Matches pc_to_voxel.py: cam Z→drone −X, cam X→drone +Y, cam Y→drone −Z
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
    q0 = q0 / np.linalg.norm(q0)
    q1 = q1 / np.linalg.norm(q1)
    dot = float(np.dot(q0, q1))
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
    q0 = q0 / np.linalg.norm(q0)
    q1 = q1 / np.linalg.norm(q1)
    dot = float(np.dot(q0, q1))
    dot = max(min(abs(dot), 1.0), -1.0)
    return 2.0 * math.acos(dot)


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
    pr = q_rotate(rot, p)
    return (pr[0] + trans[0], pr[1] + trans[1], pr[2] + trans[2])


# ---------------------------------------------------------------------------
# PointCloud2 parsing
# ---------------------------------------------------------------------------

from scipy.spatial import cKDTree
def filter_radius_outliers(points, radius=0.3, min_neighbors=5):
    tree = cKDTree(points)
    # Query how many neighbors each point has within 'radius'
    # It returns a list of lists (neighbors for each point)
    neighbors = tree.query_ball_point(points, r=radius)
    
    # Keep points that have at least min_neighbors (including themselves)
    clean_points = [p for p, n in zip(points, neighbors) if len(n) >= min_neighbors]
    return clean_points

def _get_field_offset(cloud_msg: PointCloud2, field_name: str) -> int:
    for f in cloud_msg.fields:
        if f.name == field_name:
            return f.offset
    raise KeyError("PointCloud2 has no field '%s'" % field_name)


def _iter_xyz(
    cloud_msg: PointCloud2,
    stride: int = 1,
    max_range: float = float('inf'),
    center_crop_ratio: float = 1.0,
):
    """Yield filtered (x, y, z) tuples from a PointCloud2 message."""
    data  = bytes(cloud_msg.data)
    step  = int(cloud_msg.point_step)
    row_step = int(cloud_msg.row_step)
    width = int(cloud_msg.width)
    height = int(cloud_msg.height)
    n_pts = width * height

    ox = _get_field_offset(cloud_msg, 'x')
    oy = _get_field_offset(cloud_msg, 'y')
    oz = _get_field_offset(cloud_msg, 'z')

    max_r2 = max_range * max_range

    for f in cloud_msg.fields:
        if f.name == 'x':
            dtype = f.datatype
            break

    if dtype == 7:
        scalar_fmt = 'f'
        scalar_size = 4
    elif dtype == 8:
        scalar_fmt = 'd'
        scalar_size = 8
    else:
        raise TypeError("Unsupported PointCloud2 field datatype: %d" % dtype)

    endian_prefix = '>' if cloud_msg.is_bigendian else '<'
    fmt = endian_prefix + scalar_fmt

    crop = float(center_crop_ratio)
    if not (0.0 < crop <= 1.0):
        crop = 1.0

    keep_w = max(1, int(round(width * crop))) if width > 0 else 1
    keep_h = max(1, int(round(height * crop))) if height > 0 else 1
    x0 = max(0, (width - keep_w) // 2)
    x1 = min(width, x0 + keep_w)
    y0 = max(0, (height - keep_h) // 2)
    y1 = min(height, y0 + keep_h)

    # Use stride to reduce density
    for i in range(0, n_pts, stride):
        if width > 0 and height > 0:
            row = i // width
            col = i % width
            if col < x0 or col >= x1 or row < y0 or row >= y1:
                continue

        # Respect row layout in PointCloud2; row_step can differ from width * point_step.
        base = row * row_step + col * step if width > 0 else i * step
        if base + max(ox, oy, oz) + scalar_size > len(data):
            continue
        x = struct.unpack_from(fmt, data, base + ox)[0]
        y = struct.unpack_from(fmt, data, base + oy)[0]
        z = struct.unpack_from(fmt, data, base + oz)[0]

        if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
            continue
        if x * x + y * y + z * z > max_r2:
            continue
        yield x, y, z


# ---------------------------------------------------------------------------
# ROS2 Node
# ---------------------------------------------------------------------------

class PointCloudFusionVisualizer(Node):
    def __init__(self):
        super().__init__('pointcloud_fusion_visualizer')
        
        self.declare_parameter('output_file', 'pointcloud_fusion.png')
        self.declare_parameter('stride', 40)  # Take 1 in every 20 points
        self.declare_parameter('max_points', 400000)
        self.declare_parameter('max_range', 4.0)  # Sensor-frame radial cutoff (metres)
        self.declare_parameter('pose_buffer_size', 200)
        self.declare_parameter('max_pose_interp_gap', 0.035)
        self.declare_parameter('max_pose_extrapolation', 0.00)
        self.declare_parameter('use_nearest_pose_fallback', False)
        self.declare_parameter('max_pose_nearest_age', 0.00)
        self.declare_parameter('max_fallback_angular_speed_deg', 100.0)
        self.declare_parameter('allow_invalid_cloud_stamp_fallback', False)
        self.declare_parameter('require_interpolated_pose', True)
        self.declare_parameter('center_crop_ratio', 1.0)  # Keep central fraction of cloud in [0,1]
        
        self.output_file = self.get_parameter('output_file').value
        self.stride      = self.get_parameter('stride').value
        self.max_points  = self.get_parameter('max_points').value
        self.max_range   = self.get_parameter('max_range').value
        self.pose_buffer_size = int(self.get_parameter('pose_buffer_size').value)
        self.max_pose_interp_gap = float(self.get_parameter('max_pose_interp_gap').value)
        self.max_pose_extrapolation = float(self.get_parameter('max_pose_extrapolation').value)
        self.use_nearest_pose_fallback = bool(self.get_parameter('use_nearest_pose_fallback').value)
        self.max_pose_nearest_age = float(self.get_parameter('max_pose_nearest_age').value)
        self.max_fallback_angular_speed_deg = float(self.get_parameter('max_fallback_angular_speed_deg').value)
        self.allow_invalid_cloud_stamp_fallback = bool(self.get_parameter('allow_invalid_cloud_stamp_fallback').value)
        self.require_interpolated_pose = bool(self.get_parameter('require_interpolated_pose').value)
        self.center_crop_ratio = float(self.get_parameter('center_crop_ratio').value)

        if self.pose_buffer_size < 2:
            self.pose_buffer_size = 200
        if self.max_pose_interp_gap < 0.0:
            self.max_pose_interp_gap = 0.0
        if self.max_pose_extrapolation < 0.0:
            self.max_pose_extrapolation = 0.05
        if self.max_pose_nearest_age < 0.0:
            self.max_pose_nearest_age = 0.10
        if self.max_fallback_angular_speed_deg <= 0.0:
            self.max_fallback_angular_speed_deg = 100.0
        if not (0.0 < self.center_crop_ratio <= 1.0):
            self.center_crop_ratio = 1.0

        self.get_logger().info(
            'PointCloud Visualizer started '
            f'(stride={self.stride}, max_points={self.max_points}, center_crop_ratio={self.center_crop_ratio:.2f}, '
            f'max_pose_interp_gap={self.max_pose_interp_gap:.4f}, max_pose_extrapolation={self.max_pose_extrapolation:.4f}, '
            f'use_nearest_pose_fallback={self.use_nearest_pose_fallback}, allow_invalid_cloud_stamp_fallback={self.allow_invalid_cloud_stamp_fallback}, '
            f'require_interpolated_pose={self.require_interpolated_pose}).'
        )
        self.get_logger().info('Accumulating fused points... (Press Ctrl+C to save the map!)')

        self._all_points = []
        self.trajectory = []   # list of (x, y, z, qx, qy, qz, qw)
        self._pose_buffer = collections.deque(maxlen=self.pose_buffer_size)
        self._lock = threading.Lock()
        self._pose_stats = {
            'clouds': 0,
            'interp': 0,
            'extrap': 0,
            'fallback': 0,
            'invalid_stamp': 0,
            'non_interp_drop': 0,
            'dropped': 0,
        }
        self._crop_debug_left = 3
        self._pose_stats_last_t = time.monotonic()

        qos_profile = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=10
        )

        self.create_subscription(PointCloud2, '/stereo/points', self._cloud_cb, qos_profile)
        self.create_subscription(Odometry, '/camera/pose/sample', self._odom_cb, qos_profile)

    @staticmethod
    def _quat_rotate(qx, qy, qz, qw, vx, vy, vz):
        """Rotate vector (vx,vy,vz) by quaternion (qx,qy,qz,qw)."""
        tx = 2 * (qy * vz - qz * vy)
        ty = 2 * (qz * vx - qx * vz)
        tz = 2 * (qx * vy - qy * vx)
        return (
            vx + qw * tx + qy * tz - qz * ty,
            vy + qw * ty + qz * tx - qx * tz,
            vz + qw * tz + qx * ty - qy * tx,
        )

    def _cam_to_world_q(self, p):
        """Return the camera-to-world quaternion for trajectory pose p=(x,y,z,qx,qy,qz,qw)."""
        q_drone = np.array([p[3], p[4], p[5], p[6]])
        return _quat_mul(q_drone, _Q_CAM_TO_BODY)

    def _odom_cb(self, msg: Odometry):
        pos = msg.pose.pose.position
        ori = msg.pose.pose.orientation

        q = np.array([ori.x, ori.y, ori.z, ori.w], dtype=np.float64)
        q_norm = np.linalg.norm(q)
        if q_norm <= 1e-12:
            return
        q /= q_norm

        # Apply 180-degree rotation about camera's own z-axis
        q_z180 = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float64)
        q = _quat_mul(q, q_z180)

        p = np.array([pos.x, pos.y, pos.z], dtype=np.float64)
        t = _stamp_to_sec(msg.header.stamp)
        self._pose_buffer.append((t, p, q))
        self.trajectory.append((pos.x, pos.y, pos.z, q[0], q[1], q[2], q[3]))

    def _interpolate_pose(self, cloud_t: float):
        if len(self._pose_buffer) == 0:
            return None

        poses = list(self._pose_buffer)
        first_t, first_pos, first_q = poses[0]
        last_t, last_pos, last_q = poses[-1]

        if cloud_t <= first_t:
            if (first_t - cloud_t) <= self.max_pose_extrapolation:
                return first_pos.copy(), first_q.copy(), 'extrap'
            return None

        if cloud_t >= last_t:
            if (cloud_t - last_t) <= self.max_pose_extrapolation:
                return last_pos.copy(), last_q.copy(), 'extrap'
            return None

        for i in range(len(poses) - 1):
            t0, p0, q0 = poses[i]
            t1, p1, q1 = poses[i + 1]
            if t0 <= cloud_t <= t1:
                dt = t1 - t0
                if dt <= 0.0 or dt > self.max_pose_interp_gap:
                    break
                alpha = (cloud_t - t0) / dt if dt > 1e-12 else 0.0
                pos = (1.0 - alpha) * p0 + alpha * p1
                quat = _quat_slerp(q0, q1, alpha)
                return pos, quat, 'interp'

        if self.use_nearest_pose_fallback:
            return self._nearest_pose(cloud_t)
        return None

    def _nearest_pose(self, cloud_t: float):
        if len(self._pose_buffer) == 0:
            return None

        poses = list(self._pose_buffer)
        times = [p[0] for p in poses]
        idx = int(np.argmin(np.abs(np.array(times) - cloud_t)))

        t_best, p_best, q_best = poses[idx]
        if abs(t_best - cloud_t) > self.max_pose_nearest_age:
            return None

        if len(poses) > 1:
            if idx == 0:
                n_idx = 1
            elif idx == len(poses) - 1:
                n_idx = len(poses) - 2
            else:
                prev_dt = abs(poses[idx - 1][0] - t_best)
                next_dt = abs(poses[idx + 1][0] - t_best)
                n_idx = idx - 1 if prev_dt <= next_dt else idx + 1

            t_n, _, q_n = poses[n_idx]
            dt = abs(t_n - t_best)
            if dt > 1e-6:
                ang_speed_deg = math.degrees(_quat_angle_rad(q_best, q_n) / dt)
                if ang_speed_deg > self.max_fallback_angular_speed_deg:
                    return None

        return p_best.copy(), q_best.copy(), 'fallback'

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
        self._pose_stats['clouds'] += 1
        cloud_t = _stamp_to_sec(cloud_msg.header.stamp)
        if cloud_t <= 0.0 and len(self._pose_buffer) > 0:
            if not self.allow_invalid_cloud_stamp_fallback:
                self._pose_stats['invalid_stamp'] += 1
                self._pose_stats['dropped'] += 1
                self.get_logger().warn(
                    'Cloud has invalid timestamp; dropped (allow_invalid_cloud_stamp_fallback=False).',
                    throttle_duration_sec=1.0,
                )
                self._maybe_log_pose_stats()
                return
            # Some pipelines publish clouds with zero/invalid header stamps.
            # Optionally fall back to latest pose.
            p = self._pose_buffer[-1]
            interp = (p[1].copy(), p[2].copy(), 'fallback')
            self.get_logger().warn(
                'Cloud has invalid timestamp; using latest pose fallback.',
                throttle_duration_sec=1.0,
            )
        else:
            interp = self._interpolate_pose(cloud_t)
        if interp is None:
            self._pose_stats['dropped'] += 1
            self._maybe_log_pose_stats()
            return

        trans_arr, q_drone, mode = interp
        if self.require_interpolated_pose and mode != 'interp':
            self._pose_stats['non_interp_drop'] += 1
            self._pose_stats['dropped'] += 1
            self._maybe_log_pose_stats()
            return

        self._pose_stats[mode] += 1
        self._maybe_log_pose_stats()

        with self._lock:
            if len(self._all_points) >= self.max_points:
                return

        points = list(
            _iter_xyz(
                cloud_msg,
                stride=self.stride,
                max_range=self.max_range,
                center_crop_ratio=self.center_crop_ratio,
            )
        )

        if self._crop_debug_left > 0:
            total_raw = int(cloud_msg.width) * int(cloud_msg.height)
            crop_pct = 100.0 * float(self.center_crop_ratio)
            self.get_logger().info(
                'Crop debug: '
                f'cloud={int(cloud_msg.width)}x{int(cloud_msg.height)} '
                f'crop_ratio={self.center_crop_ratio:.3f} (~{crop_pct:.1f}% per axis), '
                f'stride={self.stride}, kept_after_filters={len(points)}/{total_raw}'
            )
            self._crop_debug_left -= 1

        if not points:
            return

        # Transform to global frame
        pts = np.array(points, dtype=np.float64)
        q = _quat_mul(q_drone, _Q_CAM_TO_BODY)

        qx, qy, qz, qw = float(q[0]), float(q[1]), float(q[2]), float(q[3])
        vx, vy, vz = pts[:, 0], pts[:, 1], pts[:, 2]

        tx = 2 * (qy * vz - qz * vy)
        ty = 2 * (qz * vx - qx * vz)
        tz = 2 * (qx * vy - qy * vx)

        cx = qy * tz - qz * ty
        cy = qz * tx - qx * tz
        cz = qx * ty - qy * tx

        pts[:, 0] += qw * tx + cx + trans_arr[0]
        pts[:, 1] += qw * ty + cy + trans_arr[1]
        pts[:, 2] += qw * tz + cz + trans_arr[2]

        global_batch = [tuple(row) for row in pts]

        with self._lock:
            remaining_cap = self.max_points - len(self._all_points)
            self._all_points.extend(global_batch[:remaining_cap])

        self.get_logger().info(
            f'Fusion: {len(self._all_points)} pts, {len(self.trajectory)} poses.',
            throttle_duration_sec=2.0
        )

    def save_plot(self):
        if not self._all_points:
            self.get_logger().warn('No points received. Skipping plot.')
            return

        self.get_logger().info(f'Filtering {len(self._all_points)} fused points using Radius Outlier Removal...')
        clean_points = filter_radius_outliers(self._all_points, radius=0.3, min_neighbors=5)
        self.get_logger().info(f'Generating final plots with {len(clean_points)} clean points (removed {len(self._all_points) - len(clean_points)} outliers)...')
        
        px = [p[0] for p in clean_points]
        py = [p[1] for p in clean_points]
        pz = [p[2] for p in clean_points]

        # ---------------------------------------------------------
        # 1. Plotly interactive HTML
        # ---------------------------------------------------------
        out_html = self.output_file.replace('.png', '.html')
        out_path_html = pathlib.Path(__file__).parent / out_html

        try:
            import plotly.graph_objects as go
            traces = []

            # Point cloud
            traces.append(go.Scatter3d(
                x=px, y=py, z=pz,
                mode='markers',
                marker=dict(size=1.5, color=pz, colorscale='Viridis', opacity=0.5),
                name='Raw Pointcloud'
            ))

            # Camera trajectory + orientation cones
            if self.trajectory:
                tx = [p[0] for p in self.trajectory]
                ty = [p[1] for p in self.trajectory]
                tz = [p[2] for p in self.trajectory]
                traces.append(go.Scatter3d(
                    x=tx, y=ty, z=tz,
                    mode='lines+markers',
                    line=dict(color='white', width=3),
                    marker=dict(
                        size=3,
                        color=list(range(len(self.trajectory))),
                        colorscale='Plasma',
                        showscale=False,
                    ),
                    name='Camera trajectory',
                ))

                # Orientation mini-axes — subsample to avoid clutter
                ax_step = max(1, len(self.trajectory) // 40)
                sub = self.trajectory[::ax_step]
                pos_x = [p[0] for p in sub]
                pos_y = [p[1] for p in sub]
                pos_z = [p[2] for p in sub]

                for local_axis, color, axis_name in [
                    ((-1, 0, 0), 'Reds',   '-X-axis (forward)'),
                    ((0,  1, 0), 'Greens', 'Y-axis (left)'),
                    ((0,  0, 1), 'Blues',  'Z-axis (up)'),
                ]:
                    rotated = [self._quat_rotate(*self._cam_to_world_q(p), *local_axis) for p in sub]
                    traces.append(go.Cone(
                        x=pos_x, y=pos_y, z=pos_z,
                        u=[r[0] for r in rotated],
                        v=[r[1] for r in rotated],
                        w=[r[2] for r in rotated],
                        colorscale=color,
                        sizemode='absolute',
                        sizeref=0.12,
                        showscale=False,
                        name=axis_name,
                    ))

            pfig = go.Figure(data=traces)
            pfig.update_layout(
                title=f"Fused Pointcloud Map ({len(clean_points)} pts)",
                scene=dict(xaxis_title='X (m)', yaxis_title='Y (m)', zaxis_title='Z (m)', aspectmode='data'),
                margin=dict(l=0, r=0, b=0, t=50)
            )
            pfig.write_html(str(out_path_html))
            self.get_logger().info(f'[OK] Saved interactive HTML to {out_path_html.name}')
        except ImportError:
            self.get_logger().warn('Plotly not installed, skipping HTML export.')

        # ---------------------------------------------------------
        # 2. Matplotlib static PNG
        # ---------------------------------------------------------
        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection='3d')

        sc = ax.scatter(px, py, pz, c=pz, cmap='viridis', s=0.5, alpha=0.4)
        plt.colorbar(sc, ax=ax, label='Z (m)')

        if self.trajectory:
            tx = [p[0] for p in self.trajectory]
            ty = [p[1] for p in self.trajectory]
            tz = [p[2] for p in self.trajectory]
            n = len(self.trajectory)
            colours = plt.cm.plasma([i / max(n - 1, 1) for i in range(n)])
            for i in range(n - 1):
                ax.plot(
                    [tx[i], tx[i + 1]], [ty[i], ty[i + 1]], [tz[i], tz[i + 1]],
                    color=colours[i], linewidth=1.5, alpha=0.9,
                )
            ax.scatter(tx[0],  ty[0],  tz[0],  color='lime', s=60, zorder=5, label='Start')
            ax.scatter(tx[-1], ty[-1], tz[-1], color='red',  s=60, zorder=5, label='End')

            qstep = max(1, n // 30)
            sub = self.trajectory[::qstep]
            fwd = [self._quat_rotate(*self._cam_to_world_q(p), -1, 0, 0) for p in sub]
            ax.quiver(
                [p[0] for p in sub], [p[1] for p in sub], [p[2] for p in sub],
                [f[0] for f in fwd],  [f[1] for f in fwd],  [f[2] for f in fwd],
                length=0.15, normalize=True, color='cyan', alpha=0.7, label='Orientation'
            )
            ax.legend(loc='upper left', fontsize=8)

        ax.set_title('Fused Pointcloud + Camera Trajectory')
        ax.set_xlabel('X (m)')
        ax.set_ylabel('Y (m)')
        ax.set_zlabel('Z (m)')

        if px and py and pz:
            pad = 0.5
            ax.set_xlim([min(px) - pad, max(px) + pad])
            ax.set_ylim([min(py) - pad, max(py) + pad])
            ax.set_zlim([min(pz) - pad, max(pz) + pad])

        out_path = pathlib.Path(__file__).parent / self.output_file
        plt.savefig(str(out_path), dpi=300)
        self.get_logger().info(f'[OK] Saved static PNG to {out_path.name}')


def main(args=None):
    rclpy.init(args=args)
    node = PointCloudFusionVisualizer()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info('Stopping pointcloud fusion...')
    finally:
        node.save_plot()
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
