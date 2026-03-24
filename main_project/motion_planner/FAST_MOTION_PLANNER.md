# Fast Motion Planner

Collision-free 3-D path planning for the drone using **voxel-grid A\***.

---

## Why not PRM?

The original `motion_planner.py` uses a Probabilistic Roadmap (PRM). Every time a new goal arrives it:

1. Randomly samples ~500 free-space nodes
2. Checks collision for every edge between k-nearest neighbours (~100 k KDTree queries)
3. Then runs A\* on the resulting graph

This build phase dominates planning time and is wasteful because the obstacle map is already a voxel grid — the connectivity information is implicit.

`fast_motion_planner.py` skips the build phase entirely by running A\* directly on the voxel grid.

| | PRM | Voxel A\* |
|---|---|---|
| Build phase per query | ~500–2000 ms | None |
| Collision check | KDTree query per edge sample | O(1) hash-set lookup |
| Completeness | Probabilistic (may miss paths) | Deterministic |
| Path quality | Varies per random seed | Grid-optimal |

---

## How it works

### 1. Obstacle inflation (`update_obstacles`)

When a new voxel map arrives on `/voxel_centres`, each raw obstacle voxel centre is expanded by `inflate_cells` grid cells in every direction (a cube dilation):

```
inflate_cells = ceil(safety_margin / voxel_size)
```

For example, with `safety_margin = 0.3 m` and `voxel_size = 0.1 m`, each obstacle grows by 3 cells in all directions. The result is stored in a Python `set` of `(ix, iy, iz)` grid coordinates. Collision checks during search are then a single `O(1)` hash-set lookup.

```
raw voxel          inflated (inflate_cells=1)
    X                X X X
                     X X X
                     X X X
```

### 2. Planning bounds

The planner is given a bounding box `[xmin, xmax, ymin, ymax, zmin, zmax]`. Any grid cell outside this volume is treated as blocked, preventing the drone from routing around the outside of the scene.

Bounds are set via the `planning_bounds` ROS parameter and default to `[-5, 5, -5, 5, 0, 3]` metres.

### 3. A\* on the 26-connected voxel grid (`query`)

The search expands over the 26-connected neighbourhood (face, edge, and corner neighbours). Move costs are:

| Move type | Axes changed | Cost |
|---|---|---|
| Axis-aligned | 1 | 1.000 |
| Face-diagonal | 2 | 1.414 (√2) |
| Body-diagonal | 3 | 1.732 (√3) |

The heuristic is the **octile distance** to the goal — admissible for 26-connectivity, so A\* is guaranteed to find the shortest path.

```
h(n) = √3·min + (√2−√3)·mid + (1−√2)·max
     where min ≤ mid ≤ max are the sorted axis-deltas
```

The raw output is a list of voxel-snapped world coordinates, with the exact start and goal positions substituted at the endpoints.

### 4. Path shortcutting (`shortcut`)

The raw A\* path follows voxel grid steps so it looks like a staircase. A greedy pass removes redundant waypoints:

```
i = 0
while i < end:
    find the furthest j such that the straight line i → j is collision-free
    keep waypoint j, skip everything between i and j
    i = j
```

Collision checking along each candidate segment samples at `step = 0.05 m` intervals and uses the same inflated grid, so the safety margin is still respected. This typically reduces the waypoint count by 5–10×.

### 5. Yaw attachment & execution

Yaw is interpolated simply: all intermediate waypoints hold the drone's heading at the moment planning began; only the final waypoint rotates to the goal orientation. Setpoints are published to `mavros/setpoint_position/local` at `control_rate` Hz (default 20 Hz).

---

## ROS interface

### Subscriptions

| Topic | Type | Description |
|---|---|---|
| `/voxel_centres` | `geometry_msgs/PoseArray` | Occupied voxel centres from `pointcloud_to_voxelmap.py` |
| `mavros/local_position/pose` | `geometry_msgs/PoseStamped` | EKF-fused drone pose |
| `/motion_planner/goal` | `geometry_msgs/PoseStamped` | Desired goal — triggers replanning |

### Publications

| Topic | Type | Description |
|---|---|---|
| `mavros/setpoint_position/local` | `geometry_msgs/PoseStamped` | Waypoint setpoints to PX4 |
| `/motion_planner/path` | `nav_msgs/Path` | Full planned path for RViz |
| `/motion_planner/status` | `std_msgs/String` | Prefix-based: `PLANNING: ...`, `EXECUTING: N waypoints`, `EXECUTING: Waypoint reached, N remaining.`, `DONE: Goal reached.`, `ERROR: ...` |

### Parameters

| Parameter | Type | Default | Description |
|---|---|---|---|
| `safety_margin` | float | 0.3 | Minimum clearance from obstacles [m] |
| `voxel_size` | float | 0.1 | Must match `pointcloud_to_voxelmap` [m] |
| `planning_bounds` | float[] | [-5,5,-5,5,0,3] | Search volume [m] |
| `waypoint_thresh` | float | 0.15 | Arrival radius to advance to next waypoint [m] |
| `control_rate` | float | 20.0 | Setpoint publish rate [Hz] |
| `shortcut_path` | bool | true | Enable greedy path shortcutting |
| `replan_on_update` | bool | false | Replan automatically on each map update |

---

## Usage

```bash
# Default parameters
ros2 run jinglers fast_motion_planner.py

# Custom parameters
ros2 run jinglers fast_motion_planner.py --ros-args \
    -p safety_margin:=0.4 \
    -p voxel_size:=0.1 \
    -p planning_bounds:="[-4.0, 4.0, -4.0, 4.0, 0.1, 2.5]"

# Send a goal
ros2 topic pub /motion_planner/goal geometry_msgs/PoseStamped \
    '{header: {frame_id: map}, pose: {position: {x: 2.0, y: 1.0, z: 1.2}, orientation: {w: 1.0}}}'
```

---

## Testing (no ROS2 required)

```bash
cd main_project/motion_planner

# Run all three test environments with plots
python3 test_fast_motion_planner.py

# Text results only (faster)
python3 test_fast_motion_planner.py --no-plot
```

Three environments are tested: **Slab Slalom** (vertical walls with windows), **Layered Plates** (horizontal plates with offset holes), and **Dense Pillar Forest** (35 random-height pillars). Each prints planning time, raw waypoint count, and post-shortcut waypoint count.

---

## Tuning tips

- **Path not found**: reduce `safety_margin` or expand `planning_bounds`
- **Path clips obstacles**: increase `safety_margin` or decrease `voxel_size`
- **Too many waypoints**: enable `shortcut_path` (default on) or increase `waypoint_thresh`
- **Slow inflation on map update**: reduce `planning_bounds` or increase `voxel_size`
