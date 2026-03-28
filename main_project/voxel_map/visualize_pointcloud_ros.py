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

import torch
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

import message_filters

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

def _get_field_offset(cloud_msg: PointCloud2, field_name: str) -> int:
    for f in cloud_msg.fields:
        if f.name == field_name:
            return f.offset
    raise KeyError("PointCloud2 has no field '%s'" % field_name)


def _iter_xyz(cloud_msg: PointCloud2, stride: int = 1, max_range: float = float('inf')):
    """Yield filtered (x, y, z) tuples from a PointCloud2 message."""
    data  = bytes(cloud_msg.data)
    step  = cloud_msg.point_step
    n_pts = cloud_msg.width * cloud_msg.height

    ox = _get_field_offset(cloud_msg, 'x')
    oy = _get_field_offset(cloud_msg, 'y')
    oz = _get_field_offset(cloud_msg, 'z')

    max_r2 = max_range * max_range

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

    # Use stride to reduce density
    for i in range(0, n_pts, stride):
        base = i * step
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
        self.declare_parameter('max_range', 2.0)  # Sensor-frame radial cutoff (metres)
        
        self.output_file = self.get_parameter('output_file').value
        self.stride      = self.get_parameter('stride').value
        self.max_points  = self.get_parameter('max_points').value
        self.max_range   = self.get_parameter('max_range').value

        self.get_logger().info(f'PointCloud Visualizer started (stride={self.stride}, max_points={self.max_points}).')
        self.get_logger().info('Accumulating fused points... (Press Ctrl+C to save the map!)')

        self._all_points = []
        self.trajectory = []   # list of (x, y, z, qx, qy, qz, qw)
        self._lock = threading.Lock()

        qos_profile = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=10
        )

        # Use ApproximateTimeSynchronizer to pair each cloud with its closest
        # pose by header.stamp, eliminating the ghost-copy temporal mismatch.
        cloud_sub = message_filters.Subscriber(self, PointCloud2, '/stereo/points', qos_profile=qos_profile)
        pose_sub  = message_filters.Subscriber(self, Odometry,    '/camera/pose/sample', qos_profile=qos_profile)
        self._sync = message_filters.ApproximateTimeSynchronizer(
            [cloud_sub, pose_sub], queue_size=10, slop=0.1
        )
        self._sync.registerCallback(self._synced_cb)

        # Separate subscription for trajectory — always recorded, independent of sync.
        self.create_subscription(Odometry, '/camera/pose/sample', self._traj_cb, qos_profile)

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

    def _traj_cb(self, msg: Odometry):
        """Always records every pose for the trajectory overlay."""
        pos = msg.pose.pose.position
        ori = msg.pose.pose.orientation
        self.trajectory.append((pos.x, pos.y, pos.z, ori.x, ori.y, ori.z, ori.w))

    def _synced_cb(self, cloud_msg: PointCloud2, odom_msg: Odometry):
        """Called only when a cloud and pose are matched by timestamp (within slop)."""
        pos = odom_msg.pose.pose.position
        ori = odom_msg.pose.pose.orientation

        with self._lock:
            if len(self._all_points) >= self.max_points:
                return

        points = list(_iter_xyz(cloud_msg, stride=self.stride, max_range=self.max_range))
        if not points:
            return

        # Transform to global frame using PyTorch on CUDA
        pts = torch.tensor(points, dtype=torch.float64, device='cuda')
        q = _quat_mul(np.array([ori.x, ori.y, ori.z, ori.w]), _Q_CAM_TO_BODY)
        trans_arr = np.array([pos.x, pos.y, pos.z])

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

        # Sync back to host
        pts_cpu = pts.cpu().numpy()
        global_batch = [tuple(row) for row in pts_cpu]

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

        self.get_logger().info(f'Generating final plots with {len(self._all_points)} fused points...')
        
        px = [p[0] for p in self._all_points]
        py = [p[1] for p in self._all_points]
        pz = [p[2] for p in self._all_points]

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
                title=f"Fused Pointcloud Map ({len(self._all_points)} pts)",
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
