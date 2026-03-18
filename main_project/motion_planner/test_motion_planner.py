#!/usr/bin/env python3
"""
test_motion_planner.py
======================
Standalone stress-test for PRMPlanner (no ROS2 required).

Three progressively harder obstacle environments:

  1. Slab Slalom   – three full-room vertical slabs each with a single window;
                     the drone must thread through each window like ski gates.
  2. Layered Plates – three horizontal floor plates stacked at different altitudes,
                     each with a hole at a different (x, y) position; tests true
                     3-D altitude-changing navigation.
  3. Dense Forest  – 35 pillars of random heights; tests mid-air weaving at
                     both ground level and canopy level.

Usage
-----
  python3 test_motion_planner.py

Optional dependencies
---------------------
  scipy      – faster KD-tree neighbour lookups
  matplotlib – required for the plot
"""

import math
import random
import sys
import time
import os

# ---------------------------------------------------------------------------
# Stub out ROS2 so PRMPlanner can be imported without a ROS2 installation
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

# ---------------------------------------------------------------------------
# Matplotlib
# ---------------------------------------------------------------------------
try:
    import matplotlib
    matplotlib.use('TkAgg')
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D               # noqa: F401
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    _HAS_MPL = True
except ImportError:
    _HAS_MPL = False
    print('[WARN] matplotlib not found – running checks only.')

import numpy as np


# ===========================================================================
# Voxel geometry helpers
# ===========================================================================

VS = 0.2  # voxel side [m]


def _v(ix, iy, iz):
    return (ix * VS, iy * VS, iz * VS)


def pillar_voxels(ix, iy, iz_range):
    return [_v(ix, iy, iz) for iz in range(*iz_range)]


def box_voxels(ix_range, iy_range, iz_range):
    return [
        _v(ix, iy, iz)
        for ix in range(*ix_range)
        for iy in range(*iy_range)
        for iz in range(*iz_range)
    ]


def slab_with_window(ix_range, iy_range, iz_range, win_iy, win_iz):
    """Full slab minus a rectangular window (iy and iz are Python ranges)."""
    return [
        _v(ix, iy, iz)
        for ix in range(*ix_range)
        for iy in range(*iy_range)
        for iz in range(*iz_range)
        if not (win_iy[0] <= iy < win_iy[1] and win_iz[0] <= iz < win_iz[1])
    ]


def plate_with_hole(ix_range, iy_range, iz_range, hole_ix, hole_iy):
    """Horizontal plate minus a rectangular hole (hole_ix, hole_iy are Python ranges)."""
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
#
#  Three vertical slabs span the FULL room height and width (y and z).
#  Each slab has exactly one window. The drone must thread through
#  all three windows in a slalom pattern to cross the room.
#
#  Planning volume: [0, 5] × [0, 5] × [0.2, 2.2]   (x × y × z)
#
#       Y (m)
#       5  ─────────────────────────────────────────
#       4  ──────┤W1├────────────────────────────────
#                ↑ window 1 (y=3.6-4.6, z=0.6-1.6)
#       3  ─────────────────────────────────────────
#       2  ──────────────────────┤W3├───────────────
#                                ↑ window 3 (y=2.0-3.4, z=1.0-2.0)
#       1  ─────────────────────────────────────────
#       0  ───────────┤W2├──────────────────────────
#                     ↑ window 2 (y=0.0-1.4, z=0.6-1.6)
#          0  1  2  3  4  5   (x, m)
#             ↑slab1  ↑slab2  ↑slab3

SLAB_BOUNDS = (0.0, 5.0, 0.0, 5.0, 0.2, 2.2)


def build_slab_slalom():
    obs = []
    # Slab 1: x=1.0-1.6  window at y=3.6-4.6, z=0.6-1.6
    obs += slab_with_window(
        ix_range=(5,  8),
        iy_range=(0, 25),
        iz_range=(1, 11),
        win_iy=(18, 23),
        win_iz=(3,  8),
    )
    # Slab 2: x=2.2-2.8  window at y=0.0-1.4, z=0.6-1.6
    obs += slab_with_window(
        ix_range=(11, 14),
        iy_range=(0,  25),
        iz_range=(1,  11),
        win_iy=(0,  7),
        win_iz=(3,  8),
    )
    # Slab 3: x=3.4-4.0  window at y=2.0-3.4, z=1.0-2.0
    obs += slab_with_window(
        ix_range=(17, 20),
        iy_range=(0,  25),
        iz_range=(1,  11),
        win_iy=(10, 17),
        win_iz=(5,  10),
    )
    return list(set(obs))


SLAB_SCENARIOS = [
    {
        'name': 'Centre slalom',
        # Both endpoints at y=2.5 (mid-room). Path must swing to y≈4.1,
        # then y≈0.7, then y≈2.7 to thread through the three windows.
        'start': (0.3, 2.5, 1.2),
        'goal':  (4.7, 2.5, 1.2),
    },
    {
        'name': 'Diagonal slalom',
        # Start near top, goal near bottom – asymmetric detour sequence.
        'start': (0.3, 4.7, 1.2),
        'goal':  (4.7, 0.3, 1.2),
    },
]


# ===========================================================================
# Map 2: Layered Plates
# ===========================================================================
#
#  Three horizontal ceiling plates stacked at increasing heights.
#  Each plate has a 1.2 × 1.2 m hole at a DIFFERENT (x, y) corner.
#  The drone must ascend through each hole in turn, forcing it to
#  relocate horizontally between each vertical climb.
#
#  Planning volume: [0, 4] × [0, 4] × [0, 3]
#
#  Plate 1 (z = 0.8-1.0)  hole: LOWER-LEFT   (x=0.6-1.8, y=0.6-1.8)
#  Plate 2 (z = 1.4-1.6)  hole: LOWER-RIGHT  (x=2.2-3.4, y=0.6-1.8)
#  Plate 3 (z = 2.0-2.2)  hole: UPPER-MIDDLE (x=1.2-2.6, y=2.2-3.4)
#
#  Start: (0.2, 0.2, 0.4)  →  Goal: (3.8, 3.8, 2.6)

PLATE_BOUNDS = (0.0, 4.0, 0.0, 4.0, 0.0, 3.0)


def build_layered_plates():
    obs = []
    # Plate 1 – hole at lower-left corner
    obs += plate_with_hole(
        ix_range=(3, 18), iy_range=(3, 18), iz_range=(4, 6),
        hole_ix=(3, 9),   hole_iy=(3, 9),
    )
    # Plate 2 – hole at lower-right corner
    obs += plate_with_hole(
        ix_range=(3, 18), iy_range=(3, 18), iz_range=(7, 9),
        hole_ix=(11, 17), hole_iy=(3, 9),
    )
    # Plate 3 – hole at upper-middle
    obs += plate_with_hole(
        ix_range=(3, 18), iy_range=(3, 18), iz_range=(10, 12),
        hole_ix=(6, 13),  hole_iy=(11, 17),
    )
    return list(set(obs))


PLATE_SCENARIOS = [
    {
        'name': 'Ascending: low-left to high-right',
        # Must ascend through all 3 plates, relocating between each one.
        'start': (0.2, 0.2, 0.4),
        'goal':  (3.8, 3.8, 2.6),
    },
    {
        'name': 'Descending: high-right to low-left',
        # Reverse of the above – proves path is symmetric.
        'start': (3.8, 3.8, 2.6),
        'goal':  (0.2, 0.2, 0.4),
    },
]


# ===========================================================================
# Map 3: Dense Pillar Forest
# ===========================================================================
#
#  35 pillars of random heights scattered across a 5 × 5 m space.
#  Some pillars are thin (1 voxel), some fat (2 × 2 voxels).
#  Two scenarios test navigation at different altitudes:
#    - Ground level (z=0.7): all pillars present → dense weaving required.
#    - Canopy level (z=1.8): only tall pillars remain → different topology.
#
#  Planning volume: [0, 5] × [0, 5] × [0.2, 2.5]

FOREST_BOUNDS = (0.0, 5.0, 0.0, 5.0, 0.2, 2.5)
_FOREST_SEED  = 1337


def build_forest():
    rng = random.Random(_FOREST_SEED)
    obs = []

    n_pillars   = 35
    clear_radius = 0.9   # keep corners clear for start/goal
    min_sep      = 0.55  # minimum centre–centre distance between pillars

    corners = [(0.3, 0.3), (4.7, 0.3), (0.3, 4.7), (4.7, 4.7)]

    placed = []
    attempts = 0
    while len(placed) < n_pillars and attempts < n_pillars * 50:
        attempts += 1
        px = rng.uniform(0.6, 4.4)
        py = rng.uniform(0.6, 4.4)

        # Stay clear of start/goal corners
        if any(math.hypot(px - cx, py - cy) < clear_radius for cx, cy in corners):
            continue
        # Minimum separation from existing pillars
        if any(math.hypot(px - ox, py - oy) < min_sep for ox, oy in placed):
            continue

        placed.append((px, py))
        height = rng.uniform(0.6, 2.4)       # random height [m]
        radius = rng.choice([0, 0, 0, 1])    # 0 → 1×1, 1 → 2×2 (thin mostly)
        iz_max = max(2, int(math.ceil(height / VS)))

        ix0 = int(px / VS)
        iy0 = int(py / VS)
        for dix in range(-radius, radius + 1):
            for diy in range(-radius, radius + 1):
                obs += pillar_voxels(ix0 + dix, iy0 + diy, (1, iz_max + 1))

    return list(set(obs))


FOREST_SCENARIOS = [
    {
        'name': 'Ground level weave (z=0.7)',
        # All pillars present at this altitude.
        'start': (0.3, 0.3, 0.7),
        'goal':  (4.7, 4.7, 0.7),
    },
    {
        'name': 'Canopy cross-diagonal (z=1.8)',
        # Short pillars (<1.8 m) no longer block.  Different topology.
        'start': (0.3, 4.7, 1.8),
        'goal':  (4.7, 0.3, 1.8),
    },
]


# ===========================================================================
# Test suite registry
# ===========================================================================

SUITES = [
    {
        'name':      'Slab Slalom',
        'build_fn':  build_slab_slalom,
        'bounds':    SLAB_BOUNDS,
        'scenarios': SLAB_SCENARIOS,
        'planner':   dict(safety_margin=0.20, num_samples=1500, k_neighbors=14),
        'seed':      42,
    },
    {
        'name':      'Layered Plates',
        'build_fn':  build_layered_plates,
        'bounds':    PLATE_BOUNDS,
        'scenarios': PLATE_SCENARIOS,
        'planner':   dict(safety_margin=0.20, num_samples=1200, k_neighbors=14),
        'seed':      42,
    },
    {
        'name':      'Dense Pillar Forest',
        'build_fn':  build_forest,
        'bounds':    FOREST_BOUNDS,
        'scenarios': FOREST_SCENARIOS,
        'planner':   dict(safety_margin=0.20, num_samples=1000, k_neighbors=14),
        'seed':      42,
    },
]


# ===========================================================================
# Plotting helpers
# ===========================================================================

def _cube_faces(cx, cy, cz, half):
    d = half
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


def plot_scenario(ax, obstacles, planner, scenario, bounds):
    start = scenario['start']
    goal  = scenario['goal']
    name  = scenario['name']

    # Obstacles
    half = VS * 0.45
    if len(obstacles) <= 4000:
        faces = []
        for cx, cy, cz in obstacles:
            faces.extend(_cube_faces(cx + half, cy + half, cz + half, half))
        ax.add_collection3d(
            Poly3DCollection(faces, alpha=0.12, facecolor='red', edgecolor='none')
        )
    else:
        ox, oy, oz = zip(*obstacles)
        ax.scatter(ox, oy, oz, c='red', s=1, alpha=0.08)

    # Roadmap edges (sub-sampled for speed if large)
    nodes = planner._nodes
    adj   = planner._adj
    drawn = set()
    max_edges = 4000
    count = 0
    for i, nbrs in adj.items():
        if count >= max_edges:
            break
        for j, _ in nbrs:
            key = (min(i, j), max(i, j))
            if key in drawn:
                continue
            drawn.add(key)
            ax.plot(
                [nodes[i][0], nodes[j][0]],
                [nodes[i][1], nodes[j][1]],
                [nodes[i][2], nodes[j][2]],
                color='#cccccc', linewidth=0.25, alpha=0.45,
            )
            count += 1

    # Roadmap nodes
    if nodes:
        nx_, ny_, nz_ = zip(*nodes)
        ax.scatter(nx_, ny_, nz_, c='grey', s=3, alpha=0.35, zorder=2)

    # Planned path
    t0   = time.perf_counter()
    path = planner.query(start, goal)
    ms   = (time.perf_counter() - t0) * 1000

    if path is not None:
        px, py, pz = zip(*path)
        ax.plot(px, py, pz, 'b-o', linewidth=2.5, markersize=5,
                zorder=5, label=f'Path ({len(path)} wpts)')
        status = f'Found in {ms:.0f} ms'
    else:
        status = 'NO PATH FOUND'
        ax.text2D(0.5, 0.5, 'NO PATH FOUND', transform=ax.transAxes,
                  color='red', fontsize=13, ha='center', va='center',
                  fontweight='bold')

    # Start / goal markers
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
    ax.set_title(f'{name}\n{status}', fontsize=9)
    ax.legend(loc='upper left', fontsize=6)


# ===========================================================================
# Run one suite
# ===========================================================================

def run_suite(suite, verbose=True):
    random.seed(suite.get('seed', 42))

    if verbose:
        print(f'\n--- {suite["name"]} ---')

    obstacles = suite['build_fn']()
    bounds    = suite['bounds']
    cfg       = suite['planner']

    if verbose:
        print(f'Obstacle voxels : {len(obstacles)}')

    planner = PRMPlanner(
        safety_margin=cfg['safety_margin'],
        num_samples=cfg['num_samples'],
        k_neighbors=cfg['k_neighbors'],
        collision_step=VS / 2.0,
    )
    planner.update_obstacles(obstacles)

    t0 = time.perf_counter()
    planner.build_roadmap(bounds)
    build_ms = (time.perf_counter() - t0) * 1000
    n_edges  = sum(len(v) for v in planner._adj.values()) // 2

    if verbose:
        print(f'Roadmap built   : {len(planner._nodes)} nodes, '
              f'{n_edges} edges in {build_ms:.0f} ms')

    # Collision-check start/goal for every scenario
    for sc in suite['scenarios']:
        for label, pt in [('start', sc['start']), ('goal', sc['goal'])]:
            if not planner._point_free(pt):
                print(f'  [WARN] {sc["name"]} – {label} {pt} is IN COLLISION '
                      f'(margin={cfg["safety_margin"]} m)')

    results = []
    for sc in suite['scenarios']:
        t0   = time.perf_counter()
        path = planner.query(sc['start'], sc['goal'])
        ms   = (time.perf_counter() - t0) * 1000
        ok   = path is not None
        results.append(dict(name=sc['name'], ok=ok,
                            waypoints=len(path) if ok else 0, ms=ms))
        if verbose:
            tag  = 'OK  ' if ok else 'FAIL'
            wpts = f'{len(path)} waypoints' if ok else 'no path'
            print(f'  [{tag}] {sc["name"]:40s}  {wpts}  ({ms:.0f} ms)')

    return planner, obstacles, results


# ===========================================================================
# Main
# ===========================================================================

def main():
    print('=' * 60)
    print('PRMPlanner – harder obstacle map stress test')
    print('=' * 60)

    suite_outputs = []
    for suite in SUITES:
        planner, obstacles, results = run_suite(suite, verbose=True)
        suite_outputs.append((suite, planner, obstacles, results))

    all_ok = all(r['ok'] for _, _, _, res in suite_outputs for r in res)
    print(f'\nOverall result: {"ALL PASSED" if all_ok else "SOME FAILED"}')

    if not _HAS_MPL:
        return

    n_suites = len(SUITES)
    n_sc     = max(len(s['scenarios']) for s in SUITES)

    fig = plt.figure(figsize=(7 * n_sc, 6.5 * n_suites))
    fig.suptitle(
        'PRMPlanner stress test  –  grey = roadmap, blue = path, red = obstacles',
        fontsize=11,
    )

    for row, (suite, planner, obstacles, _) in enumerate(suite_outputs):
        for col, sc in enumerate(suite['scenarios']):
            ax = fig.add_subplot(
                n_suites, n_sc, row * n_sc + col + 1,
                projection='3d',
            )
            # Row label on the leftmost subplot
            if col == 0:
                ax.set_title(f'[{suite["name"]}]\n{sc["name"]}', fontsize=9)
            else:
                ax.set_title(sc['name'], fontsize=9)
            plot_scenario(ax, obstacles, planner, sc, suite['bounds'])

    plt.tight_layout(rect=[0, 0, 1, 0.97])

    out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       'test_motion_planner_output.png')
    plt.savefig(out, dpi=140, bbox_inches='tight')
    print(f'\nPlot saved: {out}')
    plt.show()


if __name__ == '__main__':
    main()
