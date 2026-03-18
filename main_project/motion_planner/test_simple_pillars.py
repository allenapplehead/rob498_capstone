#!/usr/bin/env python3
"""
test_simple_pillars.py
======================
Simple visual test for PRMPlanner: a handful of pillars in a room,
drone navigates from one corner to the other.

Usage
-----
  python3 test_simple_pillars.py

No ROS2 installation required.
"""

import os
import sys
import types as _types

# ---------------------------------------------------------------------------
# Stub out ROS2 so PRMPlanner can be imported without a ROS2 installation
# ---------------------------------------------------------------------------
def _make_dummy(name):
    mod = _types.ModuleType(name)
    mod.__getattr__ = lambda n: (lambda *a, **kw: None)
    return mod

for _pkg in [
    'rclpy', 'rclpy.node', 'rclpy.qos',
    'geometry_msgs', 'geometry_msgs.msg',
    'nav_msgs',      'nav_msgs.msg',
    'std_msgs',      'std_msgs.msg',
]:
    if _pkg not in sys.modules:
        sys.modules[_pkg] = _make_dummy(_pkg)

_geo = sys.modules['geometry_msgs.msg']
_geo.PoseArray   = type('PoseArray',   (), {'__init__': lambda s, *a, **k: None})
_geo.PoseStamped = type('PoseStamped', (), {'__init__': lambda s, *a, **k: None})
_geo.Quaternion  = type('Quaternion',  (), {
    '__init__': lambda s: [setattr(s, f, 0.0) for f in ('x','y','z')] or setattr(s, 'w', 1.0)
})
sys.modules['nav_msgs.msg'].Path   = type('Path',   (), {'__init__': lambda s, *a, **k: None})
sys.modules['std_msgs.msg'].String = type('String', (), {'__init__': lambda s, *a, **k: None})
_qos = sys.modules['rclpy.qos']
_qos.QoSProfile        = type('QoSProfile',        (), {'__init__': lambda s, **k: None})
_qos.ReliabilityPolicy = type('ReliabilityPolicy', (), {'RELIABLE': 1, 'BEST_EFFORT': 2})()
_qos.HistoryPolicy     = type('HistoryPolicy',      (), {'KEEP_LAST': 1})()
sys.modules['rclpy.node'].Node = type('Node', (), {'__init__': lambda s, *a, **k: None})
for _fn in ('init', 'spin', 'shutdown'):
    setattr(sys.modules['rclpy'], _fn, lambda *a, **k: None)

_here = os.path.dirname(os.path.abspath(__file__))
if _here not in sys.path:
    sys.path.insert(0, _here)

from motion_planner import PRMPlanner  # noqa: E402

import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D          # noqa: F401
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np

# ---------------------------------------------------------------------------
# Scene
# ---------------------------------------------------------------------------
VOXEL  = 0.2   # voxel side length [m]
BOUNDS = (-0.5, 5.5, -0.5, 5.5, 0.0, 3.0)   # xmin xmax ymin ymax zmin zmax

START = (0.2, 0.2, 1.0)
GOAL  = (4.8, 4.8, 1.0)

# Pillars defined as (cx, cy, radius, height) — all in metres
PILLARS = [
    (1.5, 1.0, 0.4, 2.5),
    (1.0, 3.0, 0.4, 2.5),
    (2.5, 2.0, 0.4, 2.5),
    (3.5, 1.0, 0.4, 2.5),
    (2.5, 3.5, 0.4, 2.5),
    (4.0, 3.0, 0.4, 2.5),
    (3.5, 4.5, 0.4, 2.5),
]


def build_obstacles():
    """Return a set of voxel-centre tuples representing the pillars."""
    voxels = set()
    xs = np.arange(BOUNDS[0], BOUNDS[1], VOXEL)
    ys = np.arange(BOUNDS[2], BOUNDS[3], VOXEL)
    zs = np.arange(BOUNDS[4], BOUNDS[5], VOXEL)
    for cx, cy, r, h in PILLARS:
        for x in xs:
            for y in ys:
                if (x - cx) ** 2 + (y - cy) ** 2 <= r ** 2:
                    for z in zs:
                        if z <= h:
                            voxels.add((
                                round(x, 4),
                                round(y, 4),
                                round(z, 4),
                            ))
    return voxels


# ---------------------------------------------------------------------------
# Plan
# ---------------------------------------------------------------------------
obstacles = build_obstacles()
print(f'Obstacle voxels : {len(obstacles)}')

planner = PRMPlanner(safety_margin=0.35, num_samples=600, k_neighbors=10)
planner.update_obstacles(list(obstacles))
print('Building roadmap ...')
planner.build_roadmap(BOUNDS)
print(f'Roadmap: {len(planner._nodes)} nodes')

print('Running A* ...')
path = planner.query(START, GOAL)

if path is None:
    print('FAILED – no path found. Try increasing num_samples or reducing safety_margin.')
    sys.exit(1)

xs_path = [p[0] for p in path]
ys_path = [p[1] for p in path]
zs_path = [p[2] for p in path]  # query() returns (x, y, z) tuples
print(f'Path found: {len(path)} waypoints')

# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------
fig = plt.figure(figsize=(10, 8))
ax  = fig.add_subplot(111, projection='3d')

# Draw pillars as semi-transparent cylinders
theta = np.linspace(0, 2 * np.pi, 32)
for cx, cy, r, h in PILLARS:
    # Side surface
    z_bot = np.zeros_like(theta)
    z_top = np.full_like(theta, h)
    px = cx + r * np.cos(theta)
    py = cy + r * np.sin(theta)
    ax.plot_surface(
        np.array([px, px]),
        np.array([py, py]),
        np.array([z_bot, z_top]),
        alpha=0.25, color='saddlebrown', linewidth=0,
    )
    # Top cap
    cap_r = np.linspace(0, r, 8)
    Th, R_ = np.meshgrid(theta, cap_r)
    ax.plot_surface(
        cx + R_ * np.cos(Th),
        cy + R_ * np.sin(Th),
        np.full_like(R_, h),
        alpha=0.35, color='saddlebrown', linewidth=0,
    )

# Obstacle voxels (small dots for reference)
if len(obstacles) < 5000:
    ox, oy, oz = zip(*obstacles)
    ax.scatter(ox, oy, oz, s=1, c='peru', alpha=0.08)

# Planned path
ax.plot(xs_path, ys_path, zs_path, '-o', color='royalblue',
        linewidth=2, markersize=4, label='planned path')

# Start / goal markers
ax.scatter(*START, s=120, c='lime',   marker='*', zorder=5, label='start')
ax.scatter(*GOAL,  s=120, c='red',    marker='*', zorder=5, label='goal')

ax.set_xlabel('X (m)')
ax.set_ylabel('Y (m)')
ax.set_zlabel('Z (m)')
ax.set_title(f'PRM path — {len(path)} waypoints')
ax.set_xlim(BOUNDS[0], BOUNDS[1])
ax.set_ylim(BOUNDS[2], BOUNDS[3])
ax.set_zlim(BOUNDS[4], BOUNDS[5])
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(_here, 'test_simple_pillars_output.png'), dpi=140, bbox_inches='tight')
print('Saved test_simple_pillars_output.png')
plt.show()
