#!/usr/bin/env python3
"""
visualize_voxelmap_ros.py
=========================
Subscribes to `/voxel_centres` (geometry_msgs/PoseArray) continuously.
Accumulates all voxels generated from an entire rosbag over time.
When the user stops the script (Ctrl+C) it plots the massive combined 3D map
using matplotlib and saves it to a PNG.
"""
import matplotlib
matplotlib.use('Agg')  # use non-interactive backend for saving files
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

        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection='3d')

        # Voxel centres are typically uniform grids. 
        # A scatter plot with squares represents them well.
        ax.scatter(vx, vy, vz, c='blue', marker='s', s=40, alpha=0.4, label='Occupied Voxels')

        ax.set_title("Combined Voxel Map (Entire Rosbag)")
        ax.set_xlabel("X (m)")
        ax.set_ylabel("Y (m)")
        ax.set_zlabel("Z (m)")
        ax.legend()

        # Try to make axes equal visually by finding the bounds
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
        self.get_logger().info(f'[OK] Saved massive 3D visualization to {out_path.name}')
        plt.close(fig)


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
