#!/usr/bin/env python3
"""
visualize_voxelmap_ros.py
=========================
Subscribes to `/voxel_centres` (geometry_msgs/PoseArray) continuously.
Accumulates all voxels generated from an entire rosbag over time.
When the user stops the script (Ctrl+C) it plots the massive combined 3D map.
Also generates an interactive standalone HTML file if 'plotly' is installed.
"""
import matplotlib
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # Required for matplotlib to register '3d' in older versions

import pathlib
import sys

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseArray


class VoxelMapVisualizer(Node):
    def __init__(self):
        super().__init__('voxel_map_visualizer')
        self.declare_parameter('output_file', 'rosbag_voxelmap.png')
        self.output_file = self.get_parameter('output_file').value

        self.get_logger().info('Waiting for /voxel_centres messages... (Press Ctrl+C when the rosbag finishes to generate the plot!)')
        
        # We will accumulate all unique voxel coordinates here
        self.all_voxels = set()

        # Subscribe to the output of pointcloud_to_voxelmap
        self.subscription = self.create_subscription(
            PoseArray,
            '/voxel_centres',
            self.listener_callback,
            10
        )

    def listener_callback(self, msg: PoseArray):
        # Add new voxels to the global set to fuse them across time
        for p in msg.poses:
            self.all_voxels.add((p.position.x, p.position.y, p.position.z))

        # Log occasionally so we know it's working but don't spam the console
        self.get_logger().info(
            f'Reading rosbag... Accumulated {len(self.all_voxels)} unique voxels so far.',
            throttle_duration_sec=1.5
        )

    def save_plot(self):
        if not self.all_voxels:
            self.get_logger().warn('\nNo voxels were received. Skipping plot generation.')
            return

        self.get_logger().info(f'\nGenerating final 3D plot with {len(self.all_voxels)} points. This might take a moment...')

        vx = [v[0] for v in self.all_voxels]
        vy = [v[1] for v in self.all_voxels]
        vz = [v[2] for v in self.all_voxels]

        # ---------------------------------------------------------
        # 1. Plotly rendering (saves a STANDALONE INTERACTIVE HTML)
        # ---------------------------------------------------------
        out_html = self.output_file.replace('.png', '.html')
        out_path_html = pathlib.Path(__file__).parent / out_html
        
        try:
            import plotly.graph_objects as go
            self.get_logger().info('Plotly detected! Generating standalone interactive HTML...')
            
            pfig = go.Figure(data=[go.Scatter3d(
                x=vx, y=vy, z=vz,
                mode='markers',
                marker=dict(size=4, color='blue', symbol='square', opacity=0.4),
                name='Occupied Voxels'
            )])
            
            pfig.update_layout(
                title=f"Combined Voxel Map ({len(self.all_voxels)} voxels)",
                scene=dict(
                    xaxis_title='X (m)',
                    yaxis_title='Y (m)',
                    zaxis_title='Z (m)',
                    aspectmode='data'
                ),
                margin=dict(l=0, r=0, b=0, t=50)
            )
            
            pfig.write_html(str(out_path_html))
            self.get_logger().info(f'[OK] Saved totally interactive 3D map to {out_path_html.name}')
            self.get_logger().info('(You can copy this HTML file to any computer and double click it!)')
            
        except ImportError:
            self.get_logger().warn('Plotly not installed. Skipping interactive HTML export.')
            self.get_logger().warn('(Tip: run "pip install plotly" if you want interactive standalone files you can open anywhere!)')

        # ---------------------------------------------------------
        # 2. Matplotlib render (Static PNG + Pop-up interaction)
        # ---------------------------------------------------------
        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection='3d')

        ax.scatter(vx, vy, vz, c='blue', marker='s', s=40, alpha=0.4, label='Occupied Voxels')

        ax.set_title("Combined Voxel Map (Entire Rosbag)")
        ax.set_xlabel("X (m)")
        ax.set_ylabel("Y (m)")
        ax.set_zlabel("Z (m)")
        ax.legend()

        if vx and vy and vz:
            max_range = max(max(vx)-min(vx), max(vy)-min(vy), max(vz)-min(vz)) / 2.0
            mid_x = (max(vx) + min(vx)) * 0.5
            mid_y = (max(vy) + min(vy)) * 0.5
            mid_z = (max(vz) + min(vz)) * 0.5

            ax.set_xlim([mid_x - max_range, mid_x + max_range])
            ax.set_ylim([mid_y - max_range, mid_y + max_range])
            ax.set_zlim([mid_z - max_range, mid_z + max_range])

        out_path = pathlib.Path(__file__).parent / self.output_file
        plt.savefig(str(out_path), dpi=300)
        self.get_logger().info(f'[OK] Saved static PNG to {out_path.name}')
        
        self.get_logger().info('Opening interactive 3D pyplot window! You can pan and rotate...')
        plt.show()


def main(args=None):
    rclpy.init(args=args)
    node = VoxelMapVisualizer()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info('\nCtrl+C detected! Stopping data collection.')
    except SystemExit:
        pass
    finally:
        # Generate the single combined plot RIGHT BEFORE shutting down
        node.save_plot()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

if __name__ == '__main__':
    main()
