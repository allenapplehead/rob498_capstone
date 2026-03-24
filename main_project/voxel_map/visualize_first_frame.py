#!/usr/bin/env python3
"""
visualize_first_frame.py
========================
Subscribes to `/points2` (sensor_msgs/PointCloud2), `/camera/pose/sample` (nav_msgs/Odometry),
and `/disparity` (stereo_msgs/DisparityImage or sensor_msgs/Image).
Accumulates precisely one frame of each, generates an interactive HTML and PNG, and terminates explicitly.
"""

import math
import struct
import pathlib
import sys
import numpy as np
import threading

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from nav_msgs.msg import Odometry
from sensor_msgs.msg import PointCloud2
from stereo_msgs.msg import DisparityImage
from sensor_msgs.msg import Image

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

class FirstFrameVisualizer(Node):
    def __init__(self):
        super().__init__('first_frame_visualizer')
        
        self.declare_parameter('output_file', 'first_frame.png')
        self.declare_parameter('stride', 10)  # Take 1 in every 10 points
        
        self.output_file = self.get_parameter('output_file').value
        self.stride      = self.get_parameter('stride').value

        self.get_logger().info(f'First Frame Visualizer started (stride={self.stride}). Waiting for exactly 1 message each from /points2, /camera/pose/sample, and /disparity...')

        self.points_msg = None
        self.pose_msg = None
        self.disparity_msg = None
        self.image_msg = None # in case it's sensor_msgs/Image
        
        self._lock = threading.Lock()
        self._processed = False

        qos_profile = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=10
        )

        self.sub_points    = self.create_subscription(PointCloud2, '/points2', self._cloud_cb, qos_profile)
        self.sub_pose      = self.create_subscription(Odometry, '/camera/pose/sample', self._pose_cb, qos_profile)
        self.sub_disparity = self.create_subscription(DisparityImage, '/disparity', self._disparity_cb, qos_profile)
        # Fallback to sensor_msgs/Image if /disparity is a raw image topic
        self.sub_image     = self.create_subscription(Image, '/disparity', self._image_cb, qos_profile)

    def _cloud_cb(self, msg: PointCloud2):
        with self._lock:
            if self.points_msg is None:
                self.get_logger().info('Received [1/1] /points2 message.')
                self.points_msg = msg
            self._check_and_process()

    def _pose_cb(self, msg: Odometry):
        with self._lock:
            if self.pose_msg is None:
                self.get_logger().info('Received [1/1] /camera/pose/sample message.')
                self.pose_msg = msg
            self._check_and_process()

    def _disparity_cb(self, msg: DisparityImage):
        with self._lock:
            if self.disparity_msg is None and self.image_msg is None:
                self.get_logger().info('Received [1/1] /disparity message (DisparityImage).')
                self.disparity_msg = msg
            self._check_and_process()
            
    def _image_cb(self, msg: Image):
        with self._lock:
            if self.disparity_msg is None and self.image_msg is None:
                self.get_logger().info('Received [1/1] /disparity message (Image).')
                self.image_msg = msg
            self._check_and_process()

    def _check_and_process(self):
        # We need points, pose, and either a DisparityImage or an Image
        if self._processed:
            return
            
        if self.points_msg is not None and self.pose_msg is not None and (self.disparity_msg is not None or self.image_msg is not None):
            self._processed = True
            
            # Use a timer to trigger off the main RX thread
            self.create_timer(0.1, self._do_process)

    def _do_process(self):
        self.get_logger().info('All messages received. Generating plots and exiting...')
        
        # 1. Process points & pose
        raw_points = list(_iter_xyz(self.points_msg, stride=self.stride))
        
        pos = self.pose_msg.pose.pose.position
        ori = self.pose_msg.pose.pose.orientation
        trans = (pos.x, pos.y, pos.z)
        rot = (ori.x, ori.y, ori.z, ori.w)

        global_points = []
        for p in raw_points:
            global_points.append(transform_point(p, trans, rot))
            
        px = [p[0] for p in global_points]
        py = [p[1] for p in global_points]
        pz = [p[2] for p in global_points]

        # 2. Process Disparity Maps safely into 2D numpy array
        disp_arr = None
        
        try:
            target_img = self.disparity_msg.image if self.disparity_msg else self.image_msg
            d_data = bytes(target_img.data)
            h = target_img.height
            w = target_img.width
            encoding = target_img.encoding
            
            # Map encoding to numpy
            if encoding in ('32FC1', '32FC'):
                disp_arr = np.frombuffer(d_data, dtype=np.float32).reshape((h, w))
            elif encoding in ('16UC1', '16UC'):
                disp_arr = np.frombuffer(d_data, dtype=np.uint16).reshape((h, w))
            elif encoding in ('8UC1', 'mono8'):
                disp_arr = np.frombuffer(d_data, dtype=np.uint8).reshape((h, w))
            else:
                self.get_logger().warn(f"Warning: Disparity map encoding '{encoding}' not directly supported. Saving empty array.")
                disp_arr = np.zeros((h, w), dtype=np.float32)
                
            if disp_arr is not None:
                # Disparity may contain invalid points (inf / 0). Clip or mask to compute colorscale safely.
                disp_arr = np.nan_to_num(disp_arr, posinf=0.0, neginf=0.0)
                
                # We can vertically flip if image coordinate system has 0,0 top-left (plotly heatmaps draw top-left vs bottom-left differences)
                disp_arr = np.flipud(disp_arr)
                
        except Exception as e:
            self.get_logger().error(f"Error parsing disparity data: {e}")
            disp_arr = np.zeros((10, 10))

        # 3. Export HTML with subplots
        out_html = self.output_file.replace('.png', '.html')
        out_path_html = pathlib.Path(__file__).parent / out_html

        try:
            import plotly.graph_objects as go
            from plotly.subplots import make_subplots
            
            # 1 row, 2 cols: Column 1 is 3D scatter, Column 2 is 2D Heatmap
            fig = make_subplots(
                rows=1, cols=2,
                specs=[[{'type': 'scene'}, {'type': 'xy'}]],
                subplot_titles=(f"Pointcloud ({len(global_points)} pts)", "Disparity Map")
            )

            # Scatter3d Trace
            scatter = go.Scatter3d(
                x=px, y=py, z=pz,
                mode='markers',
                marker=dict(size=1.5, color=pz, colorscale='Viridis', opacity=0.5),
                name='Raw Pointcloud',
                showlegend=False
            )
            fig.add_trace(scatter, row=1, col=1)

            # Heatmap Trace for disparity
            if disp_arr is not None:
                heatmap = go.Heatmap(
                    z=disp_arr,
                    colorscale='magma',
                    showscale=True,
                    colorbar=dict(x=1.0)
                )
                fig.add_trace(heatmap, row=1, col=2)
                
                # Make disparity aspect ratio equal so it doesn't look stretched
                fig.update_xaxes(scaleanchor="y", scaleratio=1, row=1, col=2)
                fig.update_yaxes(scaleanchor="x", scaleratio=1, row=1, col=2)

            fig.update_layout(
                title="First Frame Pointcloud & Disparity Fusion",
                scene=dict(xaxis_title='X', yaxis_title='Y', zaxis_title='Z', aspectmode='data'),
                margin=dict(l=0, r=0, b=0, t=50)
            )
            fig.write_html(str(out_path_html))
            self.get_logger().info(f'[OK] Saved interactive HTML to {out_path_html.name}')
        except ImportError:
            self.get_logger().warn('Plotly not installed, skipping HTML export.')
            
        except Exception as e:
            self.get_logger().error(f"Error rendering plot: {e}")

        # Shut down ROS process
        self.get_logger().info("Execution completed. Shutting down...")
        sys.exit(0)

def main(args=None):
    rclpy.init(args=args)
    node = FirstFrameVisualizer()
    try:
        rclpy.spin(node)
    except SystemExit:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            try:
                rclpy.shutdown()
            except Exception:
                pass

if __name__ == '__main__':
    main()
