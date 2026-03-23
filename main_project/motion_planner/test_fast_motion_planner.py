#!/usr/bin/env python3
"""
test_fast_motion_planner.py
===========================
Standalone test for VoxelAStarPlanner (no ROS2 required).

Runs the same three obstacle environments used by test_motion_planner.py so
you can compare correctness and speed directly:

  1. Slab Slalom    – three vertical slabs each with one window.
  2. Layered Plates – three horizontal plates each with a hole at a
                      different (x, y) position.
  3. Dense Forest   – 35 random-height pillars.

For each scenario the test prints:
  * path found / failed
  * wall-clock planning time
  * number of waypoints (raw grid path and after shortcutting)

And optionally saves a 3-D matplotlib figure per suite.

Usage
-----
  python3 test_fast_motion_planner.py            # text results + plots
  python3 test_fast_motion_planner.py --no-plot  # text only

Optional dependencies
---------------------
  matplotlib  – required for the plots
"""

import argparse
import math
import os
import random
import sys
import time

# ---------------------------------------------------------------------------
# Stub out ROS2 so the planner can be imported without a ROS2 installation
# ---------------------------------------------------------------------------
import types as _types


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
    '__init__': lambda s: [setattr(s, f, 0.0) for f in ('x', 'y', 'z')]
                          or setattr(s, 'w', 1.0)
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

from fast_motion_planner import VoxelAStarPlanner  # noqa: E402

# ---------------------------------------------------------------------------
# Matplotlib (optional)
# ---------------------------------------------------------------------------
try:
    import matplotlib
    matplotlib.use('TkAgg')
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D              # noqa: F401
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    _HAS_MPL = True
except ImportError:
    _HAS_MPL = False
    print('[WARN] matplotlib not found – text results only.')

import numpy as np  # noqa: E402


# ===========================================================================
# Shared voxel geometry helpers  (identical to test_motion_planner.py)
# ===========================================================================

VS = 0.2  # voxel side [m]


def _v(ix, iy, iz):
    return (ix * VS, iy * VS, iz * VS)


def pillar_voxels(ix, iy, iz_range):
    return [_v(ix, iy, iz) for iz in range(*iz_range)]


def slab_with_window(ix_range, iy_range, iz_range, win_iy, win_iz):
    return [
        _v(ix, iy, iz)
        for ix in range(*ix_range)
        for iy in range(*iy_range)
        for iz in range(*iz_range)
        if not (win_iy[0] <= iy < win_iy[1] and win_iz[0] <= iz < win_iz[1])
    ]


def plate_with_hole(ix_range, iy_range, iz_range, hole_ix, hole_iy):
    return [
        _v(ix, iy, iz)
        for ix in range(*ix_range)
        for iy in range(*iy_range)
        for iz in range(*iz_range)
        if not (hole_ix[0] <= ix < hole_ix[1] and hole_iy[0] <= iy < hole_iy[1])
    ]


# ===========================================================================
# Map 1: Slab Slalom
# ===========================================================================

SLAB_BOUNDS = (0.0, 5.0, 0.0, 5.0, 0.2, 2.2)


def build_slab_slalom():
    obs = []
    obs += slab_with_window(
        ix_range=(5, 8), iy_range=(0, 25), iz_range=(1, 11),
        win_iy=(18, 23), win_iz=(3, 8),
    )
    obs += slab_with_window(
        ix_range=(11, 14), iy_range=(0, 25), iz_range=(1, 11),
        win_iy=(0, 7), win_iz=(3, 8),
    )
    obs += slab_with_window(
        ix_range=(17, 20), iy_range=(0, 25), iz_range=(1, 11),
        win_iy=(10, 17), win_iz=(5, 10),
    )
    return list(set(obs))


SLAB_SCENARIOS = [
    {'name': 'Centre slalom',   'start': (0.3, 2.5, 1.2), 'goal': (4.7, 2.5, 1.2)},
    {'name': 'Diagonal slalom', 'start': (0.3, 4.7, 1.2), 'goal': (4.7, 0.3, 1.2)},
]

# ===========================================================================
# Map 2: Layered Plates
# ===========================================================================

PLATE_BOUNDS = (0.0, 4.0, 0.0, 4.0, 0.0, 3.0)


def build_layered_plates():
    obs = []
    obs += plate_with_hole(
        ix_range=(3, 18), iy_range=(3, 18), iz_range=(4, 6),
        hole_ix=(3, 9), hole_iy=(3, 9),
    )
    obs += plate_with_hole(
        ix_range=(3, 18), iy_range=(3, 18), iz_range=(7, 9),
        hole_ix=(11, 17), hole_iy=(3, 9),
    )
    obs += plate_with_hole(
        ix_range=(3, 18), iy_range=(3, 18), iz_range=(10, 12),
        hole_ix=(6, 13), hole_iy=(11, 17),
    )
    return list(set(obs))


PLATE_SCENARIOS = [
    {'name': 'Ascending: low-left to high-right', 'start': (0.2, 0.2, 0.4), 'goal': (3.8, 3.8, 2.6)},
    {'name': 'Descending: high-right to low-left', 'start': (3.8, 3.8, 2.6), 'goal': (0.2, 0.2, 0.4)},
]

# ===========================================================================
# Map 3: Dense Pillar Forest
# ===========================================================================

FOREST_BOUNDS = (0.0, 5.0, 0.0, 5.0, 0.2, 2.5)
_FOREST_SEED  = 1337


def build_forest():
    rng = random.Random(_FOREST_SEED)
    obs = []
    n_pillars    = 35
    clear_radius = 0.9
    min_sep      = 0.55
    corners = [(0.3, 0.3), (4.7, 0.3), (0.3, 4.7), (4.7, 4.7)]
    placed = []
    attempts = 0
    while len(placed) < n_pillars and attempts < n_pillars * 50:
        attempts += 1
        px = rng.uniform(0.6, 4.4)
        py = rng.uniform(0.6, 4.4)
        if any(math.hypot(px - cx, py - cy) < clear_radius for cx, cy in corners):
            continue
        if any(math.hypot(px - ox, py - oy) < min_sep for ox, oy in placed):
            continue
        placed.append((px, py))
        height = rng.uniform(0.6, 2.4)
        radius = rng.choice([0, 0, 0, 1])
        iz_max = max(2, int(math.ceil(height / VS)))
        ix0 = int(px / VS)
        iy0 = int(py / VS)
        for dix in range(-radius, radius + 1):
            for diy in range(-radius, radius + 1):
                obs += pillar_voxels(ix0 + dix, iy0 + diy, (1, iz_max + 1))
    return list(set(obs))


FOREST_SCENARIOS = [
    {'name': 'Ground level weave (z=0.7)',       'start': (0.3, 0.3, 0.7), 'goal': (4.7, 4.7, 0.7)},
    {'name': 'Canopy cross-diagonal (z=1.8)',    'start': (0.3, 4.7, 1.8), 'goal': (4.7, 0.3, 1.8)},
]

# ===========================================================================
# Suite registry
# ===========================================================================

SUITES = [
    {
        'name':      'Slab Slalom',
        'build_fn':  build_slab_slalom,
        'bounds':    SLAB_BOUNDS,
        'scenarios': SLAB_SCENARIOS,
        'planner':   dict(safety_margin=0.20, voxel_size=VS, bounds=SLAB_BOUNDS),
    },
    {
        'name':      'Layered Plates',
        'build_fn':  build_layered_plates,
        'bounds':    PLATE_BOUNDS,
        'scenarios': PLATE_SCENARIOS,
        'planner':   dict(safety_margin=0.20, voxel_size=VS, bounds=PLATE_BOUNDS),
    },
    {
        'name':      'Dense Pillar Forest',
        'build_fn':  build_forest,
        'bounds':    FOREST_BOUNDS,
        'scenarios': FOREST_SCENARIOS,
        'planner':   dict(safety_margin=0.20, voxel_size=VS, bounds=FOREST_BOUNDS),
    },
]


# ===========================================================================
# Run one suite
# ===========================================================================

def run_suite(suite, verbose=True):
    if verbose:
        print(f'\n--- {suite["name"]} ---')

    obstacles = suite['build_fn']()
    cfg       = suite['planner']

    if verbose:
        print(f'Obstacle voxels : {len(obstacles)}')

    planner = VoxelAStarPlanner(
        safety_margin=cfg['safety_margin'],
        voxel_size=cfg['voxel_size'],
        bounds=cfg.get('bounds'),
    )

    t0 = time.perf_counter()
    planner.update_obstacles(obstacles)
    inflate_ms = (time.perf_counter() - t0) * 1000

    if verbose:
        print(f'Inflation built : {len(planner._blocked)} blocked cells '
              f'in {inflate_ms:.0f} ms  '
              f'(inflate_cells={planner._inflate_cells})')

    results = []
    for sc in suite['scenarios']:
        start, goal = sc['start'], sc['goal']

        t0   = time.perf_counter()
        path = planner.query(start, goal)
        query_ms = (time.perf_counter() - t0) * 1000

        if path is not None:
            t0 = time.perf_counter()
            short = planner.shortcut(path)
            cut_ms = (time.perf_counter() - t0) * 1000
        else:
            short  = None
            cut_ms = 0.0

        ok = path is not None
        results.append(dict(
            name=sc['name'], ok=ok,
            raw_wpts=len(path) if ok else 0,
            cut_wpts=len(short) if ok else 0,
            query_ms=query_ms,
            cut_ms=cut_ms,
        ))

        if verbose:
            tag = 'OK  ' if ok else 'FAIL'
            if ok:
                detail = (f'{len(path)} wpts → {len(short)} after shortcut  '
                          f'({query_ms:.1f} ms query + {cut_ms:.1f} ms cut)')
            else:
                detail = 'no path found'
            print(f'  [{tag}] {sc["name"]:42s}  {detail}')

    return planner, obstacles, results


# ===========================================================================
# Plotting helpers
# ===========================================================================

def _voxel_faces(cx, cy, cz, h):
    """Return the 6 quad faces of a cube centred at (cx, cy, cz) with half-size h."""
    d = h
    v = [
        [cx-d, cy-d, cz-d], [cx+d, cy-d, cz-d],
        [cx+d, cy+d, cz-d], [cx-d, cy+d, cz-d],
        [cx-d, cy-d, cz+d], [cx+d, cy-d, cz+d],
        [cx+d, cy+d, cz+d], [cx-d, cy+d, cz+d],
    ]
    return [
        [v[0], v[1], v[2], v[3]],
        [v[4], v[5], v[6], v[7]],
        [v[0], v[1], v[5], v[4]],
        [v[2], v[3], v[7], v[6]],
        [v[0], v[3], v[7], v[4]],
        [v[1], v[2], v[6], v[5]],
    ]


def _draw_voxels(ax, pts, half, color, alpha, max_cubes=4000):
    """
    Draw voxels as solid 3-D cubes using Poly3DCollection.
    Falls back to a scatter plot if there are more than max_cubes voxels
    (to keep render time reasonable).
    """
    if not pts:
        return
    if len(pts) <= max_cubes:
        faces = []
        for cx, cy, cz in pts:
            faces.extend(_voxel_faces(cx, cy, cz, half))
        ax.add_collection3d(
            Poly3DCollection(faces, alpha=alpha, facecolor=color, edgecolor='none')
        )
    else:
        # Too many voxels for solid cubes — fall back to scatter
        ox, oy, oz = zip(*pts)
        ax.scatter(ox, oy, oz, c=color, s=2, alpha=alpha * 0.5)


def plot_suite(suite, planner, obstacles):
    scenarios = suite['scenarios']
    bounds    = suite['bounds']
    n         = len(scenarios)

    fig = plt.figure(figsize=(8 * n, 7))
    fig.suptitle(
        f'VoxelAStarPlanner — {suite["name"]}\n'
        'blue = path, red = obstacles, green★ = start, orange★ = goal',
        fontsize=11,
    )

    for col, sc in enumerate(scenarios):
        ax = fig.add_subplot(1, n, col + 1, projection='3d')
        start, goal = sc['start'], sc['goal']

        half = planner.voxel_size * 0.5

        # Raw obstacle voxels — solid red cubes
        _draw_voxels(ax, obstacles, half, color='firebrick', alpha=0.6)

        # Path
        t0   = time.perf_counter()
        path = planner.query(start, goal)
        ms   = (time.perf_counter() - t0) * 1000

        if path is not None:
            short = planner.shortcut(path)
            # Raw grid path (faint)
            rpx, rpy, rpz = zip(*path)
            ax.plot(rpx, rpy, rpz, color='#aaaaff', linewidth=1.0,
                    alpha=0.4, label=f'Raw ({len(path)} wpts)')
            # Shortcut path (solid)
            spx, spy, spz = zip(*short)
            ax.plot(spx, spy, spz, 'b-o', linewidth=2.5, markersize=5,
                    zorder=5, label=f'Shortcut ({len(short)} wpts)')
            status = f'Found in {ms:.1f} ms'
        else:
            status = 'NO PATH FOUND'
            ax.text2D(0.5, 0.5, 'NO PATH FOUND', transform=ax.transAxes,
                      color='red', fontsize=13, ha='center', va='center',
                      fontweight='bold')

        ax.scatter(*start, color='limegreen',  s=140, zorder=6, marker='*', label='Start')
        ax.scatter(*goal,  color='darkorange', s=140, zorder=6, marker='*', label='Goal')

        xmin, xmax, ymin, ymax, zmin, zmax = bounds
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)
        ax.set_zlim(zmin, zmax)
        ax.set_xlabel('X [m]', fontsize=7)
        ax.set_ylabel('Y [m]', fontsize=7)
        ax.set_zlabel('Z [m]', fontsize=7)
        ax.tick_params(labelsize=6)
        ax.set_title(f'{sc["name"]}\n{status}', fontsize=9)
        ax.legend(loc='upper left', fontsize=6)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    return fig


# ===========================================================================
# Main
# ===========================================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--no-plot', action='store_true',
                        help='Skip matplotlib visualisation')
    args = parser.parse_args()
    show_plot = not args.no_plot and _HAS_MPL

    print('=' * 60)
    print('VoxelAStarPlanner — obstacle map test')
    print('=' * 60)

    suite_outputs = []
    for suite in SUITES:
        planner, obstacles, results = run_suite(suite, verbose=True)
        suite_outputs.append((suite, planner, obstacles, results))

    all_ok = all(r['ok'] for _, _, _, res in suite_outputs for r in res)
    print(f'\nOverall result: {"ALL PASSED" if all_ok else "SOME FAILED"}')

    if not show_plot:
        if not _HAS_MPL:
            print('(install matplotlib to see plots)')
        return

    for suite, planner, obstacles, _ in suite_outputs:
        fig = plot_suite(suite, planner, obstacles)
        safe_name = suite['name'].lower().replace(' ', '_')
        out = os.path.join(_here, f'test_fast_{safe_name}_output.png')
        fig.savefig(out, dpi=140, bbox_inches='tight')
        print(f'Plot saved: {out}')

    plt.show()


if __name__ == '__main__':
    main()
