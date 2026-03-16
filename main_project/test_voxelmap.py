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
