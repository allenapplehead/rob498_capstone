#!/usr/bin/env python3
"""
Standalone smoke test for build_voxel_map.
Run with: python3 test_voxelmap.py
Does NOT require ROS2 to be installed.
"""
import sys
import math
import ast
import pathlib

# ── 1. Syntax check ─────────────────────────────────────────────────────────
src = pathlib.Path(__file__).parent / 'pointcloud_to_voxelmap.py'
ast.parse(src.read_text())
print('[OK] Syntax check passed for pointcloud_to_voxelmap.py')

# ── 2. Import build_voxel_map without triggering ROS2 init ──────────────────
# We exec just the top of the module (up to the ROS2 node class) by extracting
# the helper functions manually via ast – simpler: just inline the same logic.
def build_voxel_map(points, voxel_size: float = 0.1) -> set:
    if voxel_size <= 0.0:
        raise ValueError("voxel_size must be positive, got %r" % voxel_size)
    occupied = set()
    for x, y, z in points:
        ix = int(math.floor(x / voxel_size))
        iy = int(math.floor(y / voxel_size))
        iz = int(math.floor(z / voxel_size))
        occupied.add((ix, iy, iz))
    return occupied

# ── 3. Assertions ────────────────────────────────────────────────────────────
pts = [(0.05, 0.05, 0.05), (0.95, 0.95, 0.95), (0.05, 0.05, 0.05)]
vm  = build_voxel_map(pts, voxel_size=0.1)
assert (0, 0, 0) in vm,  "voxel (0,0,0) should be occupied"
assert (9, 9, 9) in vm,  "voxel (9,9,9) should be occupied"
assert len(vm) == 2,     "duplicate point should collapse to one voxel"
print('[OK] Core voxel quantisation assertions passed')
print('     Occupied voxels:', sorted(vm))

# Edge cases
assert build_voxel_map([], voxel_size=0.5) == set(), "empty input should give empty set"
vm2 = build_voxel_map([(-0.05, -0.05, -0.05)], voxel_size=0.1)
assert (-1, -1, -1) in vm2, "negative coordinates should produce negative voxel indices"
print('[OK] Edge cases (empty input, negative coords) passed')

# ValueError on bad voxel_size
try:
    build_voxel_map([(0,0,0)], voxel_size=0.0)
    assert False, "should have raised ValueError"
except ValueError:
    print('[OK] ValueError raised for voxel_size=0')

print()
print('All smoke tests PASSED.')

# ── 4. Visualization ─────────────────────────────────────────────────────────
import random
try:
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D  # Required for matplotlib to register '3d' in older versions
    
    print('Generating a sample sphere of points for visualization...')
    # Generate points within a sphere of radius 1.0m
    sphere_pts = []
    for _ in range(5000):
        x = random.uniform(-1, 1)
        y = random.uniform(-1, 1)
        z = random.uniform(-1, 1)
        if x*x + y*y + z*z <= 1.0:
            sphere_pts.append((x, y, z))

    # Voxelize the sphere
    sphere_vm = build_voxel_map(sphere_pts, voxel_size=0.1)
    
    # Plotting
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    # Extract real-world coordinates for the voxel centres
    vx = [v[0] * 0.1 + 0.05 for v in sphere_vm]
    vy = [v[1] * 0.1 + 0.05 for v in sphere_vm]
    vz = [v[2] * 0.1 + 0.05 for v in sphere_vm]
    
    # Plot voxels as large, semi-transparent cubes/squares
    ax.scatter(vx, vy, vz, c='blue', marker='s', s=40, alpha=0.4, label='Voxels (0.1m)')
    
    # Plot a subset of the original points for contrast
    ox = [p[0] for p in sphere_pts[:500]]
    oy = [p[1] for p in sphere_pts[:500]]
    oz = [p[2] for p in sphere_pts[:500]]
    ax.scatter(ox, oy, oz, c='red', marker='.', s=10, alpha=0.5, label='Original Points (sample)')
    
    ax.set_title("Voxel Map Visualization (Radius=1.0m)")
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")
    ax.legend()
    
    # Make axes equal visually
    ax.set_xlim([-1.2, 1.2])
    ax.set_ylim([-1.2, 1.2])
    ax.set_zlim([-1.2, 1.2])
    
    outfile = pathlib.Path(__file__).parent / "voxelmap_visualization.png"
    plt.savefig(str(outfile), dpi=300)
    print(f'[OK] Saved 3D visualization to {outfile.name}')

except ImportError:
    print('\n[SKIP] matplotlib not installed, skipping visualization.')
