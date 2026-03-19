#!/usr/bin/env python3
"""
visualize_voxelmap_ros.py
=========================
Subscribes to `/voxel_centres` (geometry_msgs/PoseArray),
plots the 3D map using matplotlib, saves exactly ONE frame to a PNG,
and then gracefully exits.
"""
import matplotlib
matplotlib.use('Agg')  # use non-interactive backend for saving files
import matplotlib.pyplot as plt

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

        self.get_logger().info('Waiting for /voxel_centres messages...')
        
        # Subscribe to the output of pointcloud_to_voxelmap
        self.subscription = self.create_subscription(
            PoseArray,
            '/voxel_centres',
            self.listener_callback,
            10
        )

    def listener_callback(self, msg: PoseArray):
        # We only want to plot the first message and then exit 
        # (otherwise it creates an image for every single rosbag frame!)
        self.get_logger().info(f'Received {len(msg.poses)} voxels! Generating plot...')

        vx = [p.position.x for p in msg.poses]
        vy = [p.position.y for p in msg.poses]
        vz = [p.position.z for p in msg.poses]

        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection='3d')

        # Voxel centres are typically uniform grids. 
        # A scatter plot with squares represents them well.
        ax.scatter(vx, vy, vz, c='blue', marker='s', s=40, alpha=0.6, label='Occupied Voxels')

        ax.set_title("Voxel Map Visualization (from ROS 2 Data)")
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
        self.get_logger().info(f'[OK] Saved 3D visualization to {out_path.name}')
        plt.close(fig)

        self.get_logger().info('Plotting complete. Shutting down.')
        
        # We captured one frame and saved it to an image, no need to keep running!
        # Shut down ROS 2 gracefully
        raise SystemExit

def main(args=None):
    rclpy.init(args=args)
    node = VoxelMapVisualizer()
    try:
        rclpy.spin(node)
    except SystemExit:
        pass
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

if __name__ == '__main__':
    main()
