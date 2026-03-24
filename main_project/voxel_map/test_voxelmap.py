#!/usr/bin/env python3
"""
Standalone smoke test for octomap-python voxel logic.
Run with: python3 test_voxelmap.py
Does NOT require ROS2 to be installed.
"""
import sys
import numpy as np
import pathlib

try:
    import octomap
except ImportError:
    print("[SKIP] octomap-python not installed. Run 'pip install octomap-python' to test.")
    sys.exit(0)

# ── 1. Assertions ────────────────────────────────────────────────────────────
pts = np.array([
    [0.05, 0.05, 0.05], 
    [0.95, 0.95, 0.95], 
    [0.05, 0.05, 0.05]
], dtype=np.float64)

origin = np.array([0.0, 0.0, 0.0], dtype=np.float64)

tree = octomap.OcTree(0.1)
tree.insertPointCloud(pts, origin, -1.0, False)

# Extract points
vm = []
for leaf in tree.begin_leafs():
    if leaf.getOccupancy() > 0.5:
        coord = leaf.getCoordinate()
        # Round to avoid float precision issues in assert
        vm.append((round(coord[0], 2), round(coord[1], 2), round(coord[2], 2)))

vm = set(vm)

assert (0.05, 0.05, 0.05) in vm,  "voxel center (0.05,0.05,0.05) should be occupied"
assert (0.95, 0.95, 0.95) in vm,  "voxel center (0.95,0.95,0.95) should be occupied"
assert len(vm) == 2,     "duplicate point should collapse to one voxel"
print('[OK] Core octomap insertion passed')
print('     Occupied voxels (centers):', sorted(vm))

print('\nAll smoke tests PASSED.')

# ── 2. Visualization ─────────────────────────────────────────────────────────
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
            sphere_pts.append([x, y, z])

    # Voxelize the sphere using OctoMap
    sphere_tree = octomap.OcTree(0.1)
    pt_arr = np.array(sphere_pts, dtype=np.float64)
    sphere_tree.insertPointCloud(pt_arr, origin, -1.0, False)
    
    sphere_vm = []
    for leaf in sphere_tree.begin_leafs():
        if leaf.getOccupancy() > 0.5:
            coord = leaf.getCoordinate()
            sphere_vm.append(coord)
    
    # Plotting
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    # Extract real-world coordinates for the voxel centres
    vx = [v[0] for v in sphere_vm]
    vy = [v[1] for v in sphere_vm]
    vz = [v[2] for v in sphere_vm]
    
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
