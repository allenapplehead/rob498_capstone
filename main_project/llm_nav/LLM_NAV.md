# LLM Navigation System

Natural-language drone control. Type "fly to the apple" — the system finds the apple with YOLO World, maps it to a 3-D world coordinate, and sends the goal to the motion planner.

---

## Architecture Overview

```
Camera (RGB) ──────────────────────────────────────────────────────────┐
Camera (Depth) ─────────────────────────────────────────────────────── yolo_detector.py
Drone pose (MAVROS) ────────────────────────────────────────────────── │
                                                                        │
                                                          /semantic_map │ (JSON: label → [x,y,z])
                                                                        ▼
User types "fly to the apple" ──────────────────────── llm_agent_node.py
                                                          │  OpenRouter LLM (tool calling)
                                                          │  navigate_to("apple")
                                                          ▼
                                              /motion_planner/goal (PoseStamped)
                                                          │
                                                          ▼
                                              fast_motion_planner.py ──► MAVROS ──► Drone
```

---

## Files

### `agent_utils.py`
LLM API client and tool definitions. Not a ROS2 node — imported by `llm_agent_node.py`.

**Classes:**

| Class / Function | Description |
|---|---|
| `LLMClient` | Wraps OpenRouter API (OpenAI-compatible). Loads `OPENROUTER_API_KEY` from `.env`. Model: `google/gemma-3-27b-it:free` |
| `LLMClient.chat_with_tools(messages, tools)` | Calls LLM with tool definitions. Returns raw completion. |
| `LLMClient.extract_tool_calls(completion)` | Extracts `[{name, arguments, id}]` from a completion. Returns `[]` if model replied with text. |
| `LLMClient.chat(messages)` | Plain text call, returns string. |
| `make_tool(name, description, parameters)` | Helper to build OpenAI-format tool dicts. |
| `DRONE_TOOLS` | Pre-built list of the three drone tool definitions (see below). |

**Tool definitions in `DRONE_TOOLS`:**

| Tool | Arguments | What it does |
|---|---|---|
| `navigate_to` | `label: str` | Fly to the named object |
| `list_objects` | _(none)_ | Show everything currently in the semantic map |
| `add_detection_class` | `label: str` | Tell YOLO to start looking for a new object class |

---

### `yolo_detector.py`
ROS2 node (`yolo_detector`). Runs YOLO World zero-shot object detection continuously and publishes a semantic object map.

**Subscriptions:**

| Topic | Type | Description |
|---|---|---|
| `<image_topic>` | `sensor_msgs/Image` | RGB camera frames |
| `<depth_topic>` | `sensor_msgs/Image` | Depth frames in metres (optional — 3-D coords skipped if absent) |
| `<camera_info_topic>` | `sensor_msgs/CameraInfo` | Camera intrinsics (fx, fy, cx, cy) |
| `mavros/local_position/pose` | `geometry_msgs/PoseStamped` | Drone world pose for 3-D projection |
| `/yolo_detector/set_classes` | `std_msgs/String` | JSON list — replaces current detection classes e.g. `["apple","person"]` |

**Publications:**

| Topic | Type | Description |
|---|---|---|
| `/semantic_map` | `std_msgs/String` | JSON dict: `{"apple": [x,y,z], "bottle": [x,y,z]}`. Value is `null` if depth unavailable. |
| `/yolo_detector/status` | `std_msgs/String` | Human-readable status (what was detected, errors) |

**Parameters:**

| Parameter | Default | Description |
|---|---|---|
| `image_topic` | `/camera/color/image_raw` | RGB image topic |
| `depth_topic` | `/camera/aligned_depth_to_color/image_raw` | Depth image topic |
| `camera_info_topic` | `/camera/color/camera_info` | Camera intrinsics topic |
| `detection_rate` | `2.0` | Inference rate [Hz] |
| `detection_classes` | `'["person","bottle","cup","apple","chair"]'` | JSON list of initial classes to detect |
| `confidence` | `0.003` | YOLO confidence threshold (low = more detections) |
| `nms_threshold` | `0.1` | Non-max suppression overlap threshold |
| `camera_z_offset` | `0.0` | Vertical offset from drone body to camera [m] |

**How it works:**
1. Loads `YOLOWorld("yolo_world/l")` on startup (large model, ~52 FPS on GPU).
2. Sets detection classes via `model.set_classes(classes)` — zero-shot, no training needed.
3. At `detection_rate` Hz: grabs latest RGB frame, runs inference, applies NMS and area filter (drops detections > 10% of frame area).
4. For each detection: finds bounding box centre pixel `(u, v)`, reads depth at that pixel, back-projects to world frame using camera intrinsics + drone pose.
5. Updates and publishes `/semantic_map`.

**3-D projection math:**
```
X_cam = (u - cx) * depth / fx
Y_cam = (v - cy) * depth / fy
Z_cam = depth
world = rotate_by_drone_yaw(X_cam, Y_cam, Z_cam) + drone_position
```

**Dependencies:**
```
pip install "inference-gpu[yolo-world]==0.9.12rc1" supervision==0.19.0rc3
```
Also requires `cv_bridge` (ships with ROS2 desktop).

---

### `llm_agent_node.py`
ROS2 node (`llm_agent`). Provides a Tkinter chat GUI — the user types natural-language commands, the LLM decides which tool to call, and the node executes the tool.

**Subscriptions:**

| Topic | Type | Description |
|---|---|---|
| `/semantic_map` | `std_msgs/String` | Latest object map from `yolo_detector` |
| `mavros/local_position/pose` | `geometry_msgs/PoseStamped` | Drone position (injected into LLM system prompt) |

**Publications:**

| Topic | Type | Description |
|---|---|---|
| `/motion_planner/goal` | `geometry_msgs/PoseStamped` | Navigation goal sent when `navigate_to` tool fires |
| `/yolo_detector/set_classes` | `std_msgs/String` | JSON class list sent when `add_detection_class` tool fires |
| `/llm_agent/status` | `std_msgs/String` | Status text (calling LLM, navigating, errors) |

**Parameters:**

| Parameter | Default | Description |
|---|---|---|
| `goal_z_offset` | `0.0` | Added to detected object Z before publishing goal [m] |

**How it works:**
1. Tkinter GUI runs in a daemon thread; ROS2 spins on the main thread. A `queue.Queue` bridges the two.
2. When the user submits a message, a background thread calls `LLMClient.chat_with_tools()` with the current semantic map and drone position injected into the system prompt.
3. If the LLM returns tool calls, each is executed immediately:
   - `navigate_to(label)` → look up label in semantic map → publish `PoseStamped` to `/motion_planner/goal`
   - `list_objects()` → format semantic map as text → display in chat log
   - `add_detection_class(label)` → publish updated class list to `/yolo_detector/set_classes`
4. Tool results and assistant replies are both shown in the chat log.

**GUI layout:**
```
┌──────────────────────────────────────┐
│  LLM Drone Agent                     │
├──────────────────────────────────────┤
│                                      │
│  You: fly to the apple               │
│  [tool] navigate_to({'label':        │
│         'apple'}) → Navigating to    │
│         'apple' at (1.2, 0.5, 1.0)  │
│  Agent: Navigating to apple at ...   │
│                                      │
├──────────────────────────────────────┤
│  > [text entry]               [Send] │
└──────────────────────────────────────┘
```
Text colours: blue = user, black = agent, purple = tool call, red = error.

---

## Running the Stack

```bash
# Terminal 1 — YOLO detector
ros2 run jinglers yolo_detector.py

# Terminal 2 — LLM agent GUI
ros2 run jinglers llm_agent_node.py

# Terminal 3 — Motion planner (pick one)
ros2 run jinglers fast_motion_planner.py
```

**Custom detection classes:**
```bash
ros2 run jinglers yolo_detector.py --ros-args \
    -p detection_classes:='["apple","mug","person"]' \
    -p detection_rate:=1.0
```

**Test the LLM agent without a camera** (mock the semantic map):
```bash
ros2 topic pub --once /semantic_map std_msgs/String \
    "data: '{\"apple\": [1.2, 0.5, 1.0]}'"
```
Then type "fly to the apple" in the GUI — `/motion_planner/goal` should be published.

---

## Environment Setup

Create a `.env` file in the package root (or your working directory):
```
OPENROUTER_API_KEY=sk-or-...
```

Install Python dependencies:
```bash
pip install openai python-dotenv
pip install "inference-gpu[yolo-world]==0.9.12rc1" supervision==0.19.0rc3
```

---

## Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `OPENROUTER_API_KEY not set` | Missing `.env` | Add key to `.env` in working directory |
| `inference / supervision not installed` | Missing pip packages | `pip install "inference-gpu[yolo-world]==0.9.12rc1"` |
| `/semantic_map` empty | No camera image arriving | Check `image_topic` param matches your camera driver |
| Object detected but `position unknown` | Depth topic not publishing | Check `depth_topic` param; verify depth camera is running |
| LLM calls wrong tool or refuses | Context mismatch | Check `/semantic_map` with `ros2 topic echo /semantic_map` — confirm objects are there |
| `No executable found` after build | CMake not rebuilt | `cd ~/ros2_ws && colcon build --symlink-install && source install/setup.bash` |
