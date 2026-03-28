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

import torch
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
        self.declare_parameter('voxel_size', 0.25)
        self.voxel_size = self.get_parameter('voxel_size').value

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
        ori = msg.pose.pose.orientation
        # Store full pose: (x, y, z, qx, qy, qz, qw)
        self.trajectory.append((pos.x, pos.y, pos.z, ori.x, ori.y, ori.z, ori.w))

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

    # Extrinsic: camera sensor frame → drone body frame.
    # cam Z → drone −X, cam X → drone +Y, cam Y → drone −Z (right-hand)
    # q = Rx(−90°) then Rz(−90°), stored as (qx, qy, qz, qw)
    _Q_CAM_TO_BODY = (-0.5, 0.5, -0.5, 0.5)

    @staticmethod
    def _quat_mul(a, b):
        """Hamilton product of two quaternions (qx,qy,qz,qw)."""
        ax, ay, az, aw = a
        bx, by, bz, bw = b
        return (
            aw*bx + ax*bw + ay*bz - az*by,
            aw*by - ax*bz + ay*bw + az*bx,
            aw*bz + ax*by - ay*bx + az*bw,
            aw*bw - ax*bx - ay*by - az*bz,
        )

    def _cam_to_world_q(self, p):
        """Return the camera-to-world quaternion for trajectory pose p=(x,y,z,qx,qy,qz,qw)."""
        q_drone = (p[3], p[4], p[5], p[6])
        return self._quat_mul(q_drone, self._Q_CAM_TO_BODY)

    @staticmethod
    def _build_voxel_mesh(voxels, vs):
        """
        Build a single Mesh3d geometry from a list of voxel tuples (x,y,z,prob).
        Each voxel is rendered as an axis-aligned cube of side length `vs`.
        Returns (x, y, z, i, j, k, intensity) lists for go.Mesh3d.
        """
        if not voxels:
            return [], [], [], [], [], [], []
            
        # Convert voxels to GPU tensor
        v_tensor = torch.tensor(voxels, dtype=torch.float32, device='cuda') # (N, 4)
        N = v_tensor.shape[0]

        h = vs / 2.0
        # 8 corners
        offsets = torch.tensor([
            [-h, -h, -h], [h, -h, -h], [h, h, -h], [-h, h, -h],
            [-h, -h, h], [h, -h, h], [h, h, h], [-h, h, h]
        ], dtype=torch.float32, device='cuda') # (8, 3)

        # 12 triangles
        local_tri = torch.tensor([
            [0, 1, 2], [0, 2, 3],
            [4, 7, 6], [4, 6, 5],
            [0, 5, 1], [0, 4, 5],
            [2, 6, 7], [2, 7, 3],
            [0, 3, 7], [0, 7, 4],
            [1, 5, 6], [1, 6, 2]
        ], dtype=torch.int32, device='cuda') # (12, 3)

        cx = v_tensor[:, 0]
        cy = v_tensor[:, 1]
        cz = v_tensor[:, 2]
        prob = v_tensor[:, 3]

        # Interleave centers (each center repeated 8 times consecutively)
        cx_exp = cx.repeat_interleave(8)
        cy_exp = cy.repeat_interleave(8)
        cz_exp = cz.repeat_interleave(8)
        aint_exp = prob.repeat_interleave(8)

        # Tile offsets (entire offset array repeated N times)
        ox_exp = offsets[:, 0].repeat(N)
        oy_exp = offsets[:, 1].repeat(N)
        oz_exp = offsets[:, 2].repeat(N)

        ax = cx_exp + ox_exp
        ay = cy_exp + oy_exp
        az = cz_exp + oz_exp

        # Indices
        bases = torch.arange(N, dtype=torch.int32, device='cuda') * 8
        bases_exp = bases.repeat_interleave(12)

        fi_exp = local_tri[:, 0].repeat(N)
        fj_exp = local_tri[:, 1].repeat(N)
        fk_exp = local_tri[:, 2].repeat(N)

        ai = bases_exp + fi_exp
        aj = bases_exp + fj_exp
        ak = bases_exp + fk_exp

        return (ax.cpu().tolist(), ay.cpu().tolist(), az.cpu().tolist(),
                ai.cpu().tolist(), aj.cpu().tolist(), ak.cpu().tolist(),
                aint_exp.cpu().tolist())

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
                filtered = [v for v in self.all_voxels if v[3] >= t]
                if filtered:
                    mx, my, mz, mi, mj, mk, mint = self._build_voxel_mesh(filtered, self.voxel_size)
                else:
                    mx, my, mz, mi, mj, mk, mint = [], [], [], [], [], [], []

                t_trace = go.Mesh3d(
                    x=mx, y=my, z=mz,
                    i=mi, j=mj, k=mk,
                    intensity=mint,
                    colorscale='Jet',
                    cmin=0.0, cmax=1.0,
                    showscale=(t == 0.0),
                    colorbar=dict(title='Probability') if t == 0.0 else None,
                    name=f'P >= {t:.1f}',
                    visible=(t == 0.0),
                    opacity=1.0,
                    flatshading=True,
                    lighting=dict(ambient=0.5, diffuse=0.8, specular=0.1),
                )
                traces.append(t_trace)

            # Camera trajectory + orientation — always visible regardless of slider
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
                    visible=True,
                )
                traces.append(traj_trace)

                # Orientation mini-axes — subsample to avoid clutter
                # Each pose gets 3 cones: X=red, Y=green, Z=blue
                ax_step = max(1, len(self.trajectory) // 40)
                sub = self.trajectory[::ax_step]
                pos_x = [p[0] for p in sub]
                pos_y = [p[1] for p in sub]
                pos_z = [p[2] for p in sub]

                for local_axis, color, axis_name in [
                    ((-1, 0, 0), 'Reds',   '-X-axis (forward)'),
                    ((0, 1, 0),  'Greens', 'Y-axis (left)'),
                    ((0, 0, 1),  'Blues',  'Z-axis (up)'),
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
                        visible=True,
                    ))

            pfig = go.Figure(data=traces)

            has_traj = bool(self.trajectory)
            # Number of always-visible traces: 1 (trajectory line) + 3 (X/Y/Z axes) = 4
            n_fixed = 4 if has_traj else 0
            steps = []
            for i, t in enumerate(thresholds):
                vis = [False] * len(thresholds) + [True] * n_fixed
                vis[i] = True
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
                    yaxis_titggVle='Y (m)',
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

        # Overlay camera trajectory + orientation arrows
        if self.trajectory:
            tx = [p[0] for p in self.trajectory]
            ty = [p[1] for p in self.trajectory]
            tz = [p[2] for p in self.trajectory]
            n = len(self.trajectory)
            # Colour the trajectory from start (dark) → end (bright)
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
            ax.scatter(tx[0], ty[0], tz[0], color='lime', s=60, zorder=5, label='Start')
            ax.scatter(tx[-1], ty[-1], tz[-1], color='red', s=60, zorder=5, label='End')

            # Forward-direction quivers, subsampled to avoid clutter
            qstep = max(1, n // 30)
            sub = self.trajectory[::qstep]
            fwd = [self._quat_rotate(*self._cam_to_world_q(p), -1, 0, 0) for p in sub]
            ax.quiver(
                [p[0] for p in sub], [p[1] for p in sub], [p[2] for p in sub],
                [f[0] for f in fwd], [f[1] for f in fwd], [f[2] for f in fwd],
                length=0.15, normalize=True, color='cyan', alpha=0.7, label='Orientation'
            )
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
