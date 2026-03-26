#!/usr/bin/env python3
"""
visualize_voxelmap_ros.py
=========================
Subscribes to `/voxel_centres` (geometry_msgs/PoseArray) continuously.
Accumulates all voxels generated from an entire rosbag over time.
When the user stops the script (Ctrl+C) it plots the massive combined 3D map
together with the camera trajectory from /camera/pose/sample.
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
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from geometry_msgs.msg import PoseArray
from nav_msgs.msg import Odometry


class VoxelMapVisualizer(Node):
    def __init__(self):
        super().__init__('voxel_map_visualizer')
        self.declare_parameter('output_file', 'rosbag_voxelmap.png')
        self.output_file = self.get_parameter('output_file').value

        self.get_logger().info(
            'Waiting for /voxel_centres and /camera/pose/sample messages... '
            '(Press Ctrl+C when the rosbag finishes to generate the plot!)'
        )

        # Accumulated unique voxel coordinates → latest occupancy probability
        self.voxels_dict = {}

        # Ordered list of camera positions [(x, y, z), ...] for trajectory overlay
        self.trajectory = []

        # Use BEST_EFFORT to match the publisher's QoS profile
        qos_sensor = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )

        # Subscribe to the output of improved_voxelmap
        self.subscription = self.create_subscription(
            PoseArray,
            '/voxel_centres',
            self.listener_callback,
            10
        )

        # Subscribe to camera odometry to record the flight trajectory
        self.create_subscription(
            Odometry,
            '/camera/pose/sample',
            self._pose_cb,
            qos_sensor,
        )

    def listener_callback(self, msg: PoseArray):
        # Each message from pc_to_voxel is a complete map snapshot — just
        # replace the dict wholesale. Merging across messages was redundant
        # and caused a stale-voxel bug: voxels whose occupancy dropped below
        # the threshold (removed from the OcTree) would linger here forever.
        self.voxels_dict = {}
        for p in msg.poses:
            # Round to 3 decimal places for floating-point-stable dict keys
            coords = (
                round(p.position.x, 3),
                round(p.position.y, 3),
                round(p.position.z, 3)
            )
            # Probability is packed into orientation.w by pc_to_voxel
            self.voxels_dict[coords] = p.orientation.w

        self.all_voxels = [(x, y, z, w) for (x, y, z), w in self.voxels_dict.items()]

        # Log occasionally so we know it's working but don't spam the console
        self.get_logger().info(
            f'Reading rosbag... Accumulated {len(self.all_voxels)} unique voxels, '
            f'{len(self.trajectory)} trajectory poses so far.',
            throttle_duration_sec=1.5
        )

    def _pose_cb(self, msg: Odometry):
        pos = msg.pose.pose.position
        self.trajectory.append((pos.x, pos.y, pos.z))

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

            # Camera trajectory trace — always visible regardless of slider
            if self.trajectory:
                tx = [p[0] for p in self.trajectory]
                ty = [p[1] for p in self.trajectory]
                tz = [p[2] for p in self.trajectory]
                traj_trace = go.Scatter3d(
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
                    # Keep visible across all slider positions by appending
                    # after the threshold traces so slider args only touch
                    # the first len(thresholds) entries.
                    visible=True,
                )
                traces.append(traj_trace)
            
            pfig = go.Figure(data=traces)
            
            has_traj = bool(self.trajectory)
            steps = []
            for i, t in enumerate(thresholds):
                # Visibility list: one entry per threshold trace + one for trajectory
                vis = [False] * len(thresholds)
                vis[i] = True
                if has_traj:
                    vis.append(True)  # trajectory always visible
                step = dict(
                    method="update",
                    args=[{"visible": vis}],
                    label=f"{t:.1f}"
                )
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

        # Overlay camera trajectory
        if self.trajectory:
            tx = [p[0] for p in self.trajectory]
            ty = [p[1] for p in self.trajectory]
            tz = [p[2] for p in self.trajectory]
            n = len(self.trajectory)
            # Colour the trajectory from blue (start) → red (end)
            colours = plt.cm.plasma([i / max(n - 1, 1) for i in range(n)])
            for i in range(n - 1):
                ax.plot(
                    [tx[i], tx[i + 1]],
                    [ty[i], ty[i + 1]],
                    [tz[i], tz[i + 1]],
                    color=colours[i],
                    linewidth=1.5,
                    alpha=0.9,
                )
            ax.scatter(tx[0], ty[0], tz[0], color='lime',   s=60, zorder=5, label='Start')
            ax.scatter(tx[-1], ty[-1], tz[-1], color='red', s=60, zorder=5, label='End')
            ax.legend(loc='upper left', fontsize=8)

        ax.set_title("Combined Voxel Map + Camera Trajectory (Entire Rosbag)")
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
