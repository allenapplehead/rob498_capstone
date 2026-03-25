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
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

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
        
        # We will accumulate all unique voxel coordinates here, mapped to their latest probability
        self.voxels_dict = {}

        # Subscribe to the output of improved_voxelmap
        self.subscription = self.create_subscription(
            PoseArray,
            '/voxel_centres',
            self.listener_callback,
            10
        )

    def listener_callback(self, msg: PoseArray):
        # Add new voxels to the global dict to fuse them across time
        for p in msg.poses:
            # Round to 3 decimal places to ensure floating point stability for exact dictionary matching
            coords = (
                round(p.position.x, 3),
                round(p.position.y, 3),
                round(p.position.z, 3)
            )
            # Save the probability which is packed into orientation.w
            self.voxels_dict[coords] = p.orientation.w
            
        self.all_voxels = [(x, y, z, w) for (x, y, z), w in self.voxels_dict.items()]

        # Log occasionally so we know it's working but don't spam the console
        self.get_logger().info(
            f'Reading rosbag... Accumulated {len(self.all_voxels)} unique voxels so far.',
            throttle_duration_sec=1.5
        )

    def save_plot(self):
        if not hasattr(self, 'all_voxels') or not self.all_voxels:
            self.get_logger().warn('\nNo voxels were received. Skipping plot generation.')
            return

        self.get_logger().info(f'\nGenerating final 3D plot with {len(self.all_voxels)} points. This might take a moment...')

        vx = [v[0] for v in self.all_voxels]
        vy = [v[1] for v in self.all_voxels]
        vz = [v[2] for v in self.all_voxels]
        vc = [v[3] for v in self.all_voxels]

        # ---------------------------------------------------------
        # 1. Plotly rendering (saves a STANDALONE INTERACTIVE HTML)
        # ---------------------------------------------------------
        out_html = self.output_file.replace('.png', '.html')
        out_path_html = pathlib.Path(__file__).parent / out_html
        
        try:
            import plotly.graph_objects as go
            self.get_logger().info('Plotly detected! Generating standalone interactive HTML...')
            
            traces = []
            thresholds = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
            
            for t in thresholds:
                fx = [v[0] for v in self.all_voxels if v[3] >= t]
                fy = [v[1] for v in self.all_voxels if v[3] >= t]
                fz = [v[2] for v in self.all_voxels if v[3] >= t]
                fc = [v[3] for v in self.all_voxels if v[3] >= t]
                
                t_trace = go.Scatter3d(
                    x=fx, y=fy, z=fz,
                    mode='markers',
                    marker=dict(
                        size=4, 
                        color=fc, 
                        colorscale='Jet',
                        cmin=0.0, cmax=1.0,
                        symbol='square', 
                        opacity=0.6,
                        colorbar=dict(title='Probability')
                    ),
                    name=f'P >= {t:.1f}',
                    visible=(t == 0.0)
                )
                traces.append(t_trace)
            
            pfig = go.Figure(data=traces)
            
            steps = []
            for i, t in enumerate(thresholds):
                step = dict(
                    method="update",
                    args=[{"visible": [False] * len(thresholds)}],
                    label=f"{t:.1f}"
                )
                step["args"][0]["visible"][i] = True
                steps.append(step)

            sliders = [dict(
                active=0,
                currentvalue={"prefix": "Min Probability: "},
                pad={"t": 50},
                steps=steps
            )]
            
            pfig.update_layout(
                title=f"Combined Probabilistic Voxel Map",
                sliders=sliders,
                scene=dict(
                    xaxis_title='X (m)',
                    yaxis_title='Y (m)',
                    zaxis_title='Z (m)',
                    aspectmode='data'
                ),
                margin=dict(l=0, r=0, b=0, t=50)
            )
            
            pfig.write_html(str(out_path_html))
            self.get_logger().info(f'[OK] Saved interactive probability map to {out_path_html.name}')
            self.get_logger().info('(You can copy this HTML file to any computer and double click it!)')
            
        except ImportError:
            self.get_logger().warn('Plotly not installed. Skipping interactive HTML export.')
            self.get_logger().warn('(Tip: run "pip install plotly" if you want interactive standalone files you can open anywhere!)')

        # ---------------------------------------------------------
        # 2. Matplotlib render (Static PNG + Pop-up interaction)
        # ---------------------------------------------------------
        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection='3d')

        sc = ax.scatter(vx, vy, vz, c=vc, cmap='jet', vmin=0.0, vmax=1.0, marker='s', s=40, alpha=0.6)
        plt.colorbar(sc, ax=ax, label='Occupancy Probability')

        ax.set_title("Combined Voxel Map (Entire Rosbag)")
        ax.set_xlabel("X (m)")
        ax.set_ylabel("Y (m)")
        ax.set_zlabel("Z (m)")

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
        #plt.show()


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
