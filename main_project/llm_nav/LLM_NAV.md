# LLM Navigation System

Natural-language drone control. Type "fly to the apple" or "go to (2.0, 1.5, 1.0)" — the LLM interprets the command, looks up the object in the semantic map, plans a collision-free path using the voxel A* planner, and sends waypoints to the drone via MAVROS.

---

## Architecture

```
┌─────────────────────── SENSOR LAYER ────────────────────────────────┐
│  Camera (RGB + Depth) ──► yolo_detector.py ──► /semantic_map        │
│  LiDAR / Depth cam ──────► voxelmap node ──────► /voxel_centres     │
│  MAVROS ──────────────────────────────────────► /mavros/local_...   │
└─────────────────────────────────────────────────────────────────────┘
             │                   │                    │
             ▼                   ▼                    ▼
      ┌─────────────────────────────────────────────────┐
      │              llm_agent_node.py                  │
      │                                                 │
      │  User: "go to the apple then return home"       │
      │    ↓  system prompt (map + pose + bounds)       │
      │  LLM ──► navigate_to("apple")                  │
      │       ──► navigate_to_position(0, 0, 1)        │
      │    ↓  goal queue                               │
      └───────────────────┬─────────────────────────────┘
                          │ /motion_planner/goal
                          ▼
             ┌────────────────────────┐
             │  fast_motion_planner   │◄── /voxel_centres
             │  (voxel A*)            │◄── /mavros/local_position/pose
             └────────┬───────────────┘
                      │ /motion_planner/status ("DONE: Goal reached.")
                      │     ↑ consumed by llm_agent_node to dispatch next queued goal
                      │ mavros/setpoint_position/local
                      ▼
                   MAVROS ──► Drone
```

---

## Files

### `agent_utils.py`
LLM API client and tool definitions. Not a ROS2 node — imported by `llm_agent_node.py` and `test_llm_pipeline.py`.

**Key class: `LLMClient`**

| Method | Description |
|---|---|
| `chat_with_tools(messages, tools)` | Calls LLM with tool definitions. Returns raw completion. |
| `extract_tool_calls(completion)` | Returns `[{name, arguments, id}]`. Empty list if model replied with text only. |
| `get_text_reply(completion)` | Returns plain-text reply string (may be `None` on tool-only responses). |
| `chat(messages)` | Plain text call with no tools. Returns string. |

Default model: `nvidia/nemotron-3-super-120b-a12b:free` (free on OpenRouter, supports tool calling).

**`DRONE_TOOLS` — tool definitions sent to the LLM**

| Tool | Arguments | What it does |
|---|---|---|
| `navigate_to` | `label: str` | Fly to a named object in the semantic map |
| `navigate_to_position` | `x, y, z: float` | Fly to an explicit world coordinate |
| `list_objects` | _(none)_ | List everything currently in the semantic map with positions |
| `add_detection_class` | `label: str` | Tell YOLO to start detecting a new object class |

---

### `llm_agent_node.py`
ROS2 node (`llm_agent`). Provides a Tkinter chat GUI for natural-language drone control.

**Subscriptions**

| Topic | Type | Description |
|---|---|---|
| `/semantic_map` | `std_msgs/String` | JSON object map from YOLO detector |
| `mavros/local_position/pose` | `geometry_msgs/PoseStamped` | Drone pose (injected into system prompt) |
| `/motion_planner/status` | `std_msgs/String` | Monitors `"DONE: ..."` to advance the goal queue |

**Publications**

| Topic | Type | Description |
|---|---|---|
| `/motion_planner/goal` | `geometry_msgs/PoseStamped` | Goal sent when a `navigate_to*` tool fires |
| `/yolo_detector/set_classes` | `std_msgs/String` | Updated class list when `add_detection_class` fires |
| `/llm_agent/status` | `std_msgs/String` | Status text (calling LLM, navigating, errors) |

**Parameters**

| Parameter | Default | Description |
|---|---|---|
| `goal_z_offset` | `0.0` | Added to detected object Z before publishing goal [m] |
| `planning_bounds` | `[-5,5,-5,5,0,3]` | Injected into LLM system prompt so it can reject out-of-bounds requests. Should match the motion planner. |

**How it works**

1. The Tkinter GUI runs in a daemon thread; ROS2 spins on the main thread. A `queue.Queue` connects them.
2. On each user message, a background thread runs an **agentic loop**:
   - Calls `LLMClient.chat_with_tools()` with a system prompt containing the current semantic map, drone position, and planning bounds.
   - If the LLM returns tool calls, each is executed and the result is fed back to the LLM in the same loop.
   - The loop continues until the LLM returns a plain-text reply (no tool calls), up to a maximum of 12 rounds.
   - This allows a single message like "go to the apple, then the bottle, then home" to queue all three destinations correctly.
3. **Goal queue**: `navigate_to` and `navigate_to_position` append to an internal queue rather than publishing directly. Goals are dispatched one at a time. When `/motion_planner/status` publishes `"DONE: ..."`, the next goal is popped from the queue and published.
4. **Bounds / obstacle rejection**: Out-of-bounds coordinates are refused by the LLM before any tool is called (bounds are in the system prompt). If a goal cell is inside an inflated obstacle zone, the planner returns no path and the tool returns a descriptive error which the LLM relays to the user.

---

### `yolo_detector.py`
ROS2 node (`yolo_detector`). Runs YOLO World zero-shot object detection and publishes a semantic map.

**Subscriptions**

| Topic | Type | Description |
|---|---|---|
| `<image_topic>` | `sensor_msgs/Image` | RGB camera frames |
| `<depth_topic>` | `sensor_msgs/Image` | Depth frames in metres |
| `<camera_info_topic>` | `sensor_msgs/CameraInfo` | Camera intrinsics (fx, fy, cx, cy) |
| `mavros/local_position/pose` | `geometry_msgs/PoseStamped` | Drone world pose for 3-D projection |
| `/yolo_detector/set_classes` | `std_msgs/String` | JSON list — replaces current detection classes |

**Publications**

| Topic | Type | Description |
|---|---|---|
| `/semantic_map` | `std_msgs/String` | JSON: `{"apple": [x,y,z], "bottle": null}`. `null` = detected but no depth. |
| `/yolo_detector/status` | `std_msgs/String` | Human-readable status |

**Parameters**

| Parameter | Default | Description |
|---|---|---|
| `image_topic` | `/camera/color/image_raw` | RGB image topic |
| `depth_topic` | `/camera/aligned_depth_to_color/image_raw` | Depth image topic |
| `camera_info_topic` | `/camera/color/camera_info` | Camera intrinsics topic |
| `detection_rate` | `2.0` | Inference rate [Hz] |
| `detection_classes` | `'["person","bottle","cup","apple","chair"]'` | Initial classes |
| `confidence` | `0.003` | YOLO confidence threshold |
| `nms_threshold` | `0.1` | Non-max suppression threshold |
| `camera_z_offset` | `0.0` | Vertical offset from drone body to camera [m] |

**3-D projection**
```
X_cam = (u - cx) * depth / fx
Y_cam = (v - cy) * depth / fy
Z_cam = depth
world = rotate_by_drone_yaw(X_cam, Y_cam, Z_cam) + drone_position
```

**Dependencies**
```bash
pip install "inference-gpu[yolo-world]==0.9.12rc1" supervision==0.19.0rc3
```

---

### `fake_environment.py`
ROS2 node (`fake_environment`). Replaces all three sensor nodes for testing without a camera or flying drone. Publishes a configurable fake semantic map, a static drone position, and fake obstacle voxels.

**Publications**

| Topic | Type | Rate | Description |
|---|---|---|---|
| `/semantic_map` | `std_msgs/String` | 1 Hz | JSON fake object map |
| `mavros/local_position/pose` | `geometry_msgs/PoseStamped` | 20 Hz | Static fake drone pose |
| `/voxel_centres` | `geometry_msgs/PoseArray` | 1 Hz | Fake obstacle pillars |

**Parameters**

| Parameter | Default | Description |
|---|---|---|
| `semantic_map` | apple, bottle, chair, person | JSON dict of fake objects |
| `drone_x/y/z` | `0.0, 0.0, 1.0` | Fake drone position [m] |
| `obstacles_enabled` | `true` | Publish pillar obstacles |
| `voxel_size` | `0.1` | Must match motion planner [m] |

**Default obstacle layout** — two walls of pillars at x≈1.0 m and x≈2.0 m, scattered pillars in the back half, and a low horizontal shelf at x≈1.4 m that forces altitude changes.

---

### `test_llm_pipeline.py`
**Standalone** end-to-end test — no ROS2 installation required. Imports `LLMClient` and `VoxelAStarPlanner` directly, runs the full LLM → planner → visualisation pipeline in a single script.

**Edit the constants at the top of the file to change the scenario:**
```python
FAKE_SEMANTIC_MAP = {
    "apple":  [1.0, 1.5, 1.0],
    "bottle": [2.5, 0.5, 1.0],
    "chair":  [3.0, 3.0, 0.5],
    "person": None,              # detected but no depth
}
FAKE_DRONE_POS   = (0.0, 0.0, 1.0)
PLANNING_BOUNDS  = (-0.5, 4.0, -0.5, 4.0, 0.0, 2.5)
VOXEL_SIZE       = 0.1
SAFETY_MARGIN    = 0.2
```

**Usage**
```bash
# Interactive REPL — type commands, close each plot window to continue
python3 main_project/llm_nav/test_llm_pipeline.py

# Single query, non-interactive
python3 main_project/llm_nav/test_llm_pipeline.py --query "navigate to the apple"

# Multiple destinations in one query
python3 main_project/llm_nav/test_llm_pipeline.py \
    --query "go to the apple, then the bottle, then return home"

# Specific coordinate
python3 main_project/llm_nav/test_llm_pipeline.py \
    --query "fly to position 2.0, 1.0, 1.5"

# Empty obstacle map (straight-line paths)
python3 main_project/llm_nav/test_llm_pipeline.py --no-obstacles \
    --query "navigate to the chair"

# Save PNGs to a specific directory
python3 main_project/llm_nav/test_llm_pipeline.py \
    --output ~/results --query "navigate to the apple"
```

Each `navigate_to` call saves a 3-D matplotlib figure (`llm_nav_<label>_<timestamp>.png`) and opens an interactive window you can rotate before closing.

---

## Running in Testing Mode (ROS2, no drone)

Uses `fake_environment.py` instead of real sensors. All other nodes are real.

**Terminal 1 — fake sensors**
```bash
ros2 run jinglers fake_environment.py
```

Custom objects or drone position:
```bash
ros2 run jinglers fake_environment.py --ros-args \
    -p semantic_map:='{"mug":[1.5,1.0,1.0],"laptop":[2.5,2.0,0.8]}' \
    -p drone_x:=0.0 -p drone_y:=0.0 -p drone_z:=1.0
```

No obstacles (open space):
```bash
ros2 run jinglers fake_environment.py --ros-args -p obstacles_enabled:=false
```

**Terminal 2 — LLM agent (Tkinter GUI opens)**
```bash
ros2 run jinglers llm_agent_node.py --ros-args \
    -p planning_bounds:="[-0.5, 4.0, -0.5, 4.0, 0.0, 2.5]"
```

**Terminal 3 — motion planner**
```bash
ros2 run jinglers fast_motion_planner.py --ros-args \
    -p voxel_size:=0.1 \
    -p safety_margin:=0.2 \
    -p planning_bounds:="[-0.5, 4.0, -0.5, 4.0, 0.0, 2.5]"
```

**Terminal 4 — visualisation (saves `~/motion_plan_result.png` on each new path)**
```bash
ros2 run jinglers visualize_plan.py
```

Type commands in the LLM agent GUI, e.g.:
- `"navigate to the apple"`
- `"go to the bottle then return home"`
- `"fly to position 2.5, 1.0, 1.5"`
- `"what objects can you see?"`

> **Note:** `planning_bounds` must be identical between `llm_agent_node` and `fast_motion_planner` so the LLM's bounds check and the planner's search volume agree.

---

## Running on the Real Drone

Replace `fake_environment.py` with the real sensor pipeline.

### Prerequisites
- MAVROS running and connected to PX4 (publishing `mavros/local_position/pose`)
- RealSense or equivalent RGB-D camera running
- LiDAR or depth camera for obstacle mapping
- `OPENROUTER_API_KEY` set in `~/.bashrc` or `.env`

### Launch order

**Terminal 1 — MAVROS**
```bash
ros2 launch jinglers mavros.launch.py
```

**Terminal 2 — Voxel map from depth/LiDAR**

Using the probabilistic voxel mapper (recommended):
```bash
ros2 run jinglers improved_voxelmap.py --ros-args \
    -p input_topic:=/points2 \
    -p voxel_size:=0.1 \
    -p window_size:=5 \
    -p min_votes:=2
```

Or the simpler single-frame mapper:
```bash
ros2 run jinglers pointcloud_to_voxelmap.py --ros-args \
    -p input_topic:=/points2 \
    -p voxel_size:=0.1
```

**Terminal 3 — YOLO object detector**
```bash
ros2 run jinglers yolo_detector.py --ros-args \
    -p detection_classes:='["apple","bottle","person","chair","mug"]' \
    -p detection_rate:=2.0 \
    -p camera_z_offset:=0.05
```

**Terminal 4 — Motion planner**

Set `planning_bounds` to match your physical space:
```bash
ros2 run jinglers fast_motion_planner.py --ros-args \
    -p voxel_size:=0.1 \
    -p safety_margin:=0.3 \
    -p planning_bounds:="[-5.0, 5.0, -5.0, 5.0, 0.0, 3.0]" \
    -p waypoint_thresh:=0.2 \
    -p replan_on_update:=false
```

**Terminal 5 — LLM agent**
```bash
ros2 run jinglers llm_agent_node.py --ros-args \
    -p planning_bounds:="[-5.0, 5.0, -5.0, 5.0, 0.0, 3.0]" \
    -p goal_z_offset:=0.0
```

**Terminal 6 (optional) — Visualisation**
```bash
ros2 run jinglers visualize_plan.py
```

### Differences from testing mode

| | Testing mode | Real drone |
|---|---|---|
| Semantic map | `fake_environment.py` | `yolo_detector.py` |
| Drone pose | `fake_environment.py` | MAVROS |
| Obstacle map | `fake_environment.py` | `improved_voxelmap.py` |
| Path execution | Simulated (visualised only) | MAVROS setpoints → PX4 → motors |
| Drone must be armed | No | Yes (offboard mode) |

---

## Environment Setup

**API key** — create a `.env` file in your working directory (or export to shell):
```
OPENROUTER_API_KEY=sk-or-v1-xxxxxxxxxxxxxxxxxxxx
```

Or add to `~/.bashrc` on the Jetson:
```bash
export OPENROUTER_API_KEY=sk-or-v1-xxxxxxxxxxxxxxxxxxxx
```

**Python dependencies**
```bash
# Core (required for llm_agent_node and test_llm_pipeline)
pip install openai python-dotenv

# For test_llm_pipeline visualisation
pip install matplotlib numpy

# For YOLO detector (Jetson only — requires GPU)
pip install "inference-gpu[yolo-world]==0.9.12rc1" supervision==0.19.0rc3
```

**Build and source**
```bash
cd ~/ros2_ws
colcon build --packages-select jinglers --symlink-install
source install/setup.bash
```

---

## Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `OPENROUTER_API_KEY not set` | Missing `.env` | Add key to `.env` or export to shell |
| `404 No endpoints found` | Model doesn't support tool calling | Check `agent_utils.py` model; run `find_free_models.py` to find working models |
| LLM only navigates to first destination | Old single-call behaviour | Ensure agentic loop in `_handle_message` is present |
| `No collision-free path` for a reachable point | Safety margin too large, or object inside inflated obstacle | Reduce `safety_margin`, or move object/obstacle in fake map |
| Goal queue never advances | `fast_motion_planner` not publishing `DONE:` | Confirm motion planner is running; check `/motion_planner/status` with `ros2 topic echo` |
| `/semantic_map` empty | Camera not publishing / YOLO not loaded | Echo `/yolo_detector/status`; in testing mode confirm `fake_environment.py` is running |
| Object detected but `position unknown` | Depth topic not arriving | Check `depth_topic` param; verify depth camera is running |
| `No executable found` after build | CMake not rebuilt | `colcon build --packages-select jinglers` |
| Drone does not move in real mode | Not in OFFBOARD mode / not armed | Arm drone, engage OFFBOARD before sending setpoints |
