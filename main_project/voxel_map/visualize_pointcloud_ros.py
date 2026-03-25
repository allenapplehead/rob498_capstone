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


def _iter_xyz(cloud_msg: PointCloud2, stride: int = 1):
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

    # Use stride to reduce density
    for i in range(0, n_pts, stride):
        base = i * step
        x = struct.unpack_from(fmt, data, base + ox)[0]
        y = struct.unpack_from(fmt, data, base + oy)[0]
        z = struct.unpack_from(fmt, data, base + oz)[0]

        if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
            continue
        yield x, y, z


# ---------------------------------------------------------------------------
# ROS2 Node
# ---------------------------------------------------------------------------

class PointCloudFusionVisualizer(Node):
    def __init__(self):
        super().__init__('pointcloud_fusion_visualizer')
        
        self.declare_parameter('output_file', 'pointcloud_fusion.png')
        self.declare_parameter('stride', 10)  # Take 1 in every 10 points
        self.declare_parameter('max_points', 200000)
        
        self.output_file = self.get_parameter('output_file').value
        self.stride      = self.get_parameter('stride').value
        self.max_points  = self.get_parameter('max_points').value

        self.get_logger().info(f'PointCloud Visualizer started (stride={self.stride}, max_points={self.max_points}).')
        self.get_logger().info('Accumulating fused points... (Press Ctrl+C to save the map!)')

        self._pending_points = []
        self._all_points = []
        self._lock = threading.Lock()

        qos_profile = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=10
        )

        self.create_subscription(PointCloud2, '/points2', self._cloud_cb, qos_profile)
        self.create_subscription(Odometry, '/camera/pose/sample', self._pose_cb, qos_profile)

    def _cloud_cb(self, msg: PointCloud2):
        points = list(_iter_xyz(msg, stride=self.stride))
        with self._lock:
            self._pending_points.extend(points)

    def _pose_cb(self, msg: Odometry):
        with self._lock:
            if not self._pending_points:
                return
            points_to_transform = list(self._pending_points)
            self._pending_points = []

            # Check capacity
            current_total = len(self._all_points)
            if current_total >= self.max_points:
                return

        # Extract transform
        pos = msg.pose.pose.position
        ori = msg.pose.pose.orientation
        trans = (pos.x, pos.y, pos.z)
        rot = (ori.x, ori.y, ori.z, ori.w)

        # Transform to global frame using fast numpy vectorization
        import numpy as np
        
        pts = np.array(points_to_transform, dtype=np.float64)
        q = np.array([ori.x, ori.y, ori.z, ori.w])
        trans_arr = np.array([pos.x, pos.y, pos.z])
        
        qx, qy, qz, qw = q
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
        
        # Convert back to list of tuples to match self._all_points format
        global_batch = [tuple(row) for row in pts]

        with self._lock:
            # Append but don't exceed max_points
            remaining_cap = self.max_points - len(self._all_points)
            self._all_points.extend(global_batch[:remaining_cap])

        self.get_logger().info(
            f'Fusion status: {len(self._all_points)} total points stored.',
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

        # 1. Interactive Plotly HTML
        out_html = self.output_file.replace('.png', '.html')
        out_path_html = pathlib.Path(__file__).parent / out_html

        try:
            import plotly.graph_objects as go
            pfig = go.Figure(data=[go.Scatter3d(
                x=px, y=py, z=pz,
                mode='markers',
                marker=dict(size=1.5, color=pz, colorscale='Viridis', opacity=0.5),
                name='Raw Pointcloud'
            )])
            pfig.update_layout(
                title=f"Fused Pointcloud Map ({len(self._all_points)} pts)",
                scene=dict(xaxis_title='X', yaxis_title='Y', zaxis_title='Z', aspectmode='data'),
                margin=dict(l=0, r=0, b=0, t=50)
            )
            pfig.write_html(str(out_path_html))
            self.get_logger().info(f'[OK] Saved interactive HTML to {out_path_html.name}')
        except ImportError:
            self.get_logger().warn('Plotly not installed, skipping HTML export.')

        # 2. Static Matplotlib PNG
        fig = plt.figure(figsize=(12, 10))
        ax = fig.add_subplot(111, projection='3d')
        ax.scatter(px, py, pz, c=pz, cmap='viridis', s=1, alpha=0.5)
        ax.set_title("Fused Raw Pointcloud Map")
        ax.set_xlabel("X (m)")
        ax.set_ylabel("Y (m)")
        ax.set_zlabel("Z (m)")

        if px and py and pz:
            max_range = max(max(px)-min(px), max(py)-min(py), max(pz)-min(pz)) / 2.0
            mid_x = (max(px) + min(px)) * 0.5
            mid_y = (max(py) + min(py)) * 0.5
            mid_z = (max(pz) + min(pz)) * 0.5
            ax.set_xlim([mid_x - max_range, mid_x + max_range])
            ax.set_ylim([mid_y - max_range, mid_y + max_range])
            ax.set_zlim([mid_z - max_range, mid_z + max_range])

        out_path = pathlib.Path(__file__).parent / self.output_file
        plt.savefig(str(out_path), dpi=200)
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
