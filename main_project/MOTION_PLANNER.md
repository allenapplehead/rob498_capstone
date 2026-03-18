# Motion Planner — `motion_planner.py`

3-D collision-free path planner for the ROB498 drone, using a
**Probabilistic Roadmap (PRM)** over the live voxel obstacle map.

---

## Table of Contents

1. [Overview](#overview)
2. [Algorithm](#algorithm)
3. [Node interface](#node-interface)
   - [Subscribed topics](#subscribed-topics)
   - [Published topics](#published-topics)
   - [Parameters](#parameters)
4. [How to run](#how-to-run)
5. [Sending a goal](#sending-a-goal)
6. [Monitoring status](#monitoring-status)
7. [Integration with other nodes](#integration-with-other-nodes)
8. [Tuning guide](#tuning-guide)
9. [Testing without ROS2](#testing-without-ros2)
10. [Known limitations](#known-limitations)

---

## Overview

`motion_planner.py` is a ROS2 node that:

1. Listens for the current voxel obstacle map from `pointcloud_to_voxelmap.py`.
2. Listens for the drone's current pose from MAVROS.
3. When a **goal pose** is published, plans a collision-free 3-D path from the
   drone's current position to the goal using PRM + A\*.
4. Executes the planned path by publishing successive position setpoints to the
   PX4 autopilot via MAVROS.

Planning runs in a **background thread** so the 20 Hz control loop is never
blocked.

---

## Algorithm

### Probabilistic Roadmap (PRM)

```
Phase 1 — Build roadmap (once per goal request)
  1. Sample N random points in the planning volume.
  2. Discard any point within safety_margin of an obstacle voxel.
  3. For each free-space node, find its k nearest neighbours.
  4. Connect each pair with an edge if the straight-line segment
     between them is collision-free (checked at collision_step intervals).

Phase 2 — Query (per goal)
  1. Connect the current pose (start) to the roadmap.
  2. Connect the goal pose to the roadmap.
  3. Run A* (with Euclidean distance heuristic) to find the
     shortest collision-free path through the graph.
  4. Attach yaw angles with rate limiting (see Yaw control below).
```

### Obstacle inflation

Every obstacle voxel centre is treated as a sphere of radius
`safety_margin`. A sampled point or edge segment is considered
in collision if it comes within this radius of any voxel centre.
This provides a tunable clearance buffer around all obstacles.

### Waypoint execution

Execution mirrors the pattern used in `comm_node.py`'s TEST mode:

- The control loop runs at `control_rate` Hz (default 20 Hz).
- Every tick it publishes the **current waypoint** as a position setpoint to MAVROS.
- It measures the 3-D Euclidean distance from the drone to the waypoint.
- When the drone is within `waypoint_thresh` of the current waypoint it advances to
  the next one.
- The drone is always commanded to hold at the current waypoint until it physically
  arrives — it never skips ahead.

### Yaw control

All intermediate waypoints hold the drone's heading at the moment planning began
(`initial_yaw`), identical to the behaviour in `comm_node.py`. The drone flies
nose-fixed through the entire path and only rotates to the goal's orientation yaw
(`final_yaw`) at the very last waypoint. This keeps yaw stable throughout navigation
and avoids any competing spin commands while the autopilot is also chasing position
setpoints.

**Roll and pitch are never touched by this node.** The setpoint quaternion is always
a pure Z-axis rotation (`q.x = q.y = 0`). PX4 fully controls roll and pitch
internally to reach each position setpoint; the drone's propellers remain pointing
upward throughout.

### Scipy acceleration

If `scipy` is installed, a KD-tree is built over the obstacle voxels
and used for O(log N) nearest-obstacle queries. Without scipy the
planner falls back to brute-force numpy, which is correct but slower
for large maps.

---

## Node interface

### Subscribed topics

| Topic | Type | QoS | Description |
|---|---|---|---|
| `/voxel_centres` | `geometry_msgs/PoseArray` | Reliable | 3-D centres of all occupied voxels, published by `pointcloud_to_voxelmap.py`. Each `Pose.position` is the centre of one obstacle voxel. |
| `mavros/local_position/pose` | `geometry_msgs/PoseStamped` | Best-effort | EKF-fused drone position and orientation from MAVROS. Used as the planning start point and for waypoint arrival checking. |
| `/motion_planner/goal` | `geometry_msgs/PoseStamped` | Reliable | **Trigger input.** Publishing here starts a new plan. `pose.position` is the 3-D target location; `pose.orientation` sets the final yaw at the goal. |

### Published topics

| Topic | Type | Rate | Description |
|---|---|---|---|
| `mavros/setpoint_position/local` | `geometry_msgs/PoseStamped` | `control_rate` Hz | Current waypoint setpoint sent to the PX4 autopilot. Only published while executing a path. `frame_id = "map"`. |
| `/motion_planner/path` | `nav_msgs/Path` | On plan | Full planned path as a list of poses. Useful for visualisation in RViz. Published once after each successful plan. |
| `/motion_planner/status` | `std_msgs/String` | On change | Human-readable status string. Possible values: |
| | | | `PLANNING: Building roadmap…` |
| | | | `PLANNING: Running A*…` |
| | | | `EXECUTING: N waypoints planned.` |
| | | | `EXECUTING: Waypoint reached, N remaining.` |
| | | | `DONE: Goal reached.` |
| | | | `FAILED: No collision-free path found. …` |
| | | | `ERROR: No pose available — cannot plan.` |

### Parameters

| Parameter | Type | Default | Description |
|---|---|---|---|
| `safety_margin` | `float` | `0.3` | Minimum clearance from any obstacle voxel centre [m]. Larger values make the drone fly further from walls at the cost of narrower passable gaps. |
| `num_samples` | `int` | `500` | Number of free-space nodes sampled during roadmap construction. More samples improve path quality and reliability at the cost of build time. |
| `k_neighbors` | `int` | `10` | Number of nearest neighbours each node attempts to connect to. Higher values create a denser graph. |
| `waypoint_thresh` | `float` | `0.15` | 3-D arrival radius to consider a waypoint reached and advance to the next [m]. |
| `voxel_size` | `float` | `0.1` | Voxel side length [m]. **Must match the `voxel_size` parameter of `pointcloud_to_voxelmap.py`.** Used to set the collision check step (`voxel_size / 2`). |
| `planning_bounds` | `double[]` | `[-5, 5, -5, 5, 0, 3]` | Bounding volume for roadmap sampling as `[xmin, xmax, ymin, ymax, zmin, zmax]` in the `map` frame [m]. Should cover the entire navigable area. |
| `control_rate` | `float` | `20.0` | Rate [Hz] at which position setpoints are published to MAVROS. |
| `replan_on_update` | `bool` | `false` | If `true`, automatically rebuilds the roadmap and replans whenever the voxel map is updated while a path is executing. Useful for dynamic environments but CPU-intensive. |

---

## How to run

### Minimal (default parameters)

```bash
ros2 run jinglers motion_planner.py
```

### With custom parameters

```bash
ros2 run jinglers motion_planner.py --ros-args \
    -p safety_margin:=0.4 \
    -p num_samples:=800 \
    -p k_neighbors:=12 \
    -p planning_bounds:="[-4.0, 4.0, -4.0, 4.0, 0.1, 2.5]"
```

### Prerequisites

The following nodes must be running before sending a goal:

```
pointcloud_to_voxelmap.py   → publishes /voxel_centres
mavros (or mavros.launch.py) → publishes mavros/local_position/pose
```

The drone must also be **armed and in OFFBOARD mode** to act on the
setpoints. The `comm_node.py` handles arming and mode switching.

---

## Sending a goal

### From the command line

```bash
# Navigate to (x=2.0, y=1.5, z=1.2), facing east (yaw=0)
ros2 topic pub --once /motion_planner/goal geometry_msgs/msg/PoseStamped \
  '{
    header: {frame_id: map},
    pose: {
      position: {x: 2.0, y: 1.5, z: 1.2},
      orientation: {x: 0.0, y: 0.0, z: 0.0, w: 1.0}
    }
  }'

# Navigate to (x=3.0, y=0.0, z=1.0), facing north (yaw=90 deg → z=0.707, w=0.707)
ros2 topic pub --once /motion_planner/goal geometry_msgs/msg/PoseStamped \
  '{
    header: {frame_id: map},
    pose: {
      position: {x: 3.0, y: 0.0, z: 1.0},
      orientation: {x: 0.0, y: 0.0, z: 0.707, w: 0.707}
    }
  }'
```

### From Python (another ROS2 node)

```python
from geometry_msgs.msg import PoseStamped
import rclpy

goal_pub = node.create_publisher(PoseStamped, '/motion_planner/goal', 10)

msg = PoseStamped()
msg.header.frame_id = 'map'
msg.header.stamp = node.get_clock().now().to_msg()
msg.pose.position.x = 2.0
msg.pose.position.y = 1.5
msg.pose.position.z = 1.2
msg.pose.orientation.w = 1.0   # face east

goal_pub.publish(msg)
```

> **Note:** Publishing a new goal while a path is already executing
> immediately cancels the current path and triggers replanning from
> the drone's current position.

---

## Monitoring status

```bash
# Watch the status string
ros2 topic echo /motion_planner/status

# Visualise the planned path in RViz
# Add a Path display, set topic to /motion_planner/path, frame to map

# Check the current setpoint being sent to the autopilot
ros2 topic echo mavros/setpoint_position/local
```

---

## Integration with other nodes

```
pointcloud_to_voxelmap.py
        │  /voxel_centres (PoseArray)
        ▼
  motion_planner.py  ◄── /motion_planner/goal (PoseStamped)  ◄── comm_node / operator
        │
        │  mavros/setpoint_position/local (PoseStamped)
        ▼
     MAVROS ── PX4 autopilot ── drone motors

  redirect_pose.py
        │  mavros/local_position/pose (PoseStamped)
        └─────────────────────────────────────────►  motion_planner.py
```

The motion planner sits between the perception stack and the autopilot.
It is **not** responsible for arming, takeoff, or mode switching — those
are handled by `comm_node.py`.

---

## Tuning guide

### Path not found

| Symptom | Likely cause | Fix |
|---|---|---|
| `FAILED: No collision-free path found` | Too few samples to cover the space | Increase `num_samples` (try 800–1500) |
| | Safety margin too large for the available gap | Reduce `safety_margin` (minimum ~0.2 m for safe flight) |
| | Start or goal inside an obstacle | Check that `safety_margin` is not larger than the clearance at start/goal |
| | Planning bounds too small | Expand `planning_bounds` to cover the full navigable area |

### Path is jerky / too many waypoints

| Symptom | Fix |
|---|---|
| Drone oscillates around waypoints | Increase `waypoint_thresh` (try 0.20–0.30 m) |
| Path takes large unnecessary detours | Increase `num_samples` and `k_neighbors` |

### Planning is too slow

| Symptom | Fix |
|---|---|
| Build takes > 2 s | Reduce `num_samples`, or install `scipy` for KD-tree acceleration |
| | Reduce `planning_bounds` to the minimum necessary volume |

### Drone hits obstacles

| Symptom | Fix |
|---|---|
| Clips obstacle corners | Increase `safety_margin` |
| | Ensure `voxel_size` matches `pointcloud_to_voxelmap.py` |

### Recommended starting values by environment

| Environment | `safety_margin` | `num_samples` | `planning_bounds` |
|---|---|---|---|
| Indoor lab (4 × 4 × 2 m) | 0.25 | 600 | `[-4,4,-4,4,0.2,2.2]` |
| Indoor lab with tight gaps | 0.18 | 1000 | `[-4,4,-4,4,0.2,2.2]` |
| Outdoor open area | 0.40 | 400 | `[-10,10,-10,10,0,5]` |
| Dynamic replanning | 0.25 | 300 | *(same as above)* + `replan_on_update:=true` |

---

## Testing without ROS2

A standalone test script is provided that imports `PRMPlanner` directly
(no ROS2 installation required) and runs it against three progressively
harder synthetic obstacle maps.

```bash
# Requires: numpy, matplotlib  (scipy optional but recommended)
python3 main_project/test_motion_planner.py
```

The script runs 6 scenarios across three map types and saves a
multi-panel 3-D plot to `test_motion_planner_output.png`:

| Map | Difficulty | Description |
|---|---|---|
| Slab Slalom | Hard | Three full-room vertical slabs, each with one window; drone must thread through all three like ski gates |
| Layered Plates | Hard | Three horizontal ceiling plates with holes at different corners; requires 3-D altitude-changing navigation |
| Dense Pillar Forest | Medium | 35 random-height pillars; two scenarios at different altitudes |

---

## Known limitations

- **Replanning cost:** The roadmap is fully rebuilt on every new goal request. For high-frequency goal updates, consider caching the roadmap and only rebuilding when `replan_on_update` fires.
- **No dynamic obstacles:** The planner does not account for moving obstacles between planning time and execution time. If the environment changes significantly mid-flight, publish a new goal to trigger replanning.
- **Fixed yaw during navigation:** The drone holds its heading from the start of the plan and only rotates to the goal yaw at the final waypoint. If the goal orientation matters mid-flight (e.g. a camera must face a specific direction), a more sophisticated yaw interpolation strategy would be needed.
- **No path smoothing:** The raw A\* path consists of straight-line segments between roadmap nodes. A post-processing shortcutting step would reduce waypoint count and produce smoother flight.
- **Probabilistic completeness:** PRM is probabilistically complete — with enough samples it will almost certainly find a path if one exists, but a single run is not guaranteed to succeed in heavily cluttered environments. If planning fails, re-sending the same goal triggers a fresh random roadmap.
