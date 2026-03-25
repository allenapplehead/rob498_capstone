#!/usr/bin/env python3
"""
visualize_voxelmap_ros.py
=========================
One-shot visualizer for the voxel map produced by pc_to_voxel.py.

pc_to_voxel.py publishes the FULL accumulated map on every /voxel_centres
message, so there is no need to accumulate here. This script subscribes,
receives the first message, generates the plots, and exits.

Also generates an interactive standalone HTML file if 'plotly' is installed.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

import pathlib

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseArray


class VoxelMapVisualizer(Node):
    def __init__(self):
        super().__init__('voxel_map_visualizer')
        self.declare_parameter('output_file', 'rosbag_voxelmap.png')
        self.output_file = self.get_parameter('output_file').value
        self._done = False

        self.get_logger().info('Waiting for first /voxel_centres message...')

        self.subscription = self.create_subscription(
            PoseArray,
            '/voxel_centres',
            self._listener_callback,
            10
        )

    def _listener_callback(self, msg: PoseArray):
        if self._done:
            return
        self._done = True

        all_voxels = [
            (round(p.position.x, 3),
             round(p.position.y, 3),
             round(p.position.z, 3),
             p.orientation.w)
            for p in msg.poses
        ]

        self.get_logger().info(f'Received {len(all_voxels)} voxels. Generating plots...')
        self.save_plot(all_voxels)

        # Shut down after the first message — the full map is already in it.
        raise SystemExit

    def save_plot(self, all_voxels):
        if not all_voxels:
            self.get_logger().warn('No voxels were received. Skipping plot generation.')
            return

        self.get_logger().info(f'Generating 3D plot with {len(all_voxels)} voxels...')

        vx = [v[0] for v in all_voxels]
        vy = [v[1] for v in all_voxels]
        vz = [v[2] for v in all_voxels]
        vc = [v[3] for v in all_voxels]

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
                fx = [v[0] for v in all_voxels if v[3] >= t]
                fy = [v[1] for v in all_voxels if v[3] >= t]
                fz = [v[2] for v in all_voxels if v[3] >= t]
                fc = [v[3] for v in all_voxels if v[3] >= t]
                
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
            # Use per-axis limits with fixed padding instead of forcing a cube,
            # which previously crushed the Z dimension in flat environments.
            pad = 0.5  # metres of padding on each side
            ax.set_xlim([min(vx) - pad, max(vx) + pad])
            ax.set_ylim([min(vy) - pad, max(vy) + pad])
            ax.set_zlim([min(vz) - pad, max(vz) + pad])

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
    except (KeyboardInterrupt, SystemExit):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

if __name__ == '__main__':
    main()
