# jinglers / networking

Scripts for streaming stereo images from the drone and running YOLO World 3-D object detection on a laptop.

---

## Architecture

```
[DRONE  – ROS2 environment]                [LAPTOP – no ROS2 needed]
─────────────────────────────              ──────────────────────────────────────
stream_synced_images.py  ──PUSH(5555)───►  yolo_3d_semantic_node.py
                                               │  YOLO World + 3-D pose
semantic_map_bridge.py  ◄──PUSH(5556)────  SemanticMapSender
     │
     ▼ /semantic_map (ROS2 topic)
```

---

## Files

| File | Runs on | Purpose |
|------|---------|---------|
| `stream_synced_images.py` | **Drone** | Syncs left/right/disparity + pose → ZMQ stream |
| `semantic_map_bridge.py`  | **Drone** | Receives semantic map over ZMQ → publishes `/semantic_map` |
| `save_synced_images.py`   | **Drone** | Debug: saves N synced image triplets to disk |
| `yolo_3d_semantic_node.py` | **Laptop** | Main pipeline: ROS stereo/depth + pose → YOLO 3-D → semantic map |
| `yolo_3d_core.py`         | **Laptop** | Shared library: camera constants, 3-D geometry, YOLO helpers |
| `yolo_3d_standalone.py`   | **Laptop** | Standalone test: YOLO 3-D from local image + disparity files |
| `stereo_stream_receiver.py` | **Laptop** | Diagnostic: receive + display/save raw ZMQ frames |
| `semantic_map_sender.py`  | **Laptop** | Library + CLI: push a semantic map to the drone manually |

---

## Drone Setup

Build and source the workspace first:
```bash
colcon build --packages-select jinglers
source install/setup.bash
```

### 0 - YOLO Demo
```bash
python3 yolo_3d_standalone.py --image archive/bottle/test_left.png --disparity archive/bottle/test_disparity.png --classes "person bottle" --conf 0.01
```

### 1 · Stream images to laptop
```bash
ros2 run jinglers stream_synced_images.py \
    --host 0.0.0.0 --port 5555 \
    --left  /camera/fisheye1/image_raw/rectified \
    --right /camera/fisheye2/image_raw/rectified \
    --disparity /disparity \
    --pose /camera/odom/sample \
    --jpeg-quality 80 \
    --subsample 1       # send every Nth frame (1=all, 2=every other, …)
```

### 2 · Receive semantic map results (return channel)
```bash
ros2 run jinglers semantic_map_bridge.py \
    --host 0.0.0.0 --port 5556
# Publishes to /semantic_map as std_msgs/String JSON
```

### 3 · Debug: save synced frames to disk
```bash
ros2 run jinglers save_synced_images.py \
    --n 20 --out /tmp/synced_debug
```

---

## Laptop Setup

No ROS2 required. Dependencies:
```bash
pip install ultralytics zmq msgpack opencv-python numpy
```

### 1 · Main detection pipeline  *(connect to drone, detect, send semantic map back)*
```bash
python3 networking/yolo_3d_semantic_node.py \
    --host <DRONE_IP> \
    --classes "person bottle fire extinguisher" \
    --conf 0.1 \
    --show          # optional live display
```

Key options:
```
--host          Drone IP address
--port          ZMQ image stream port (default 5555)
--return-host   Host to send semantic maps to (default: same as --host)
--return-port   Semantic map return port  (default 5556)
--model         YOLO World weights file  (default: yolov8s-worldv2.pt)
--camera        left or right  (default: left)
--classes       Space-separated object classes to detect
--conf          YOLO confidence threshold  (default: 0.1)
--no-send       Disable sending semantic map back (test mode)
--n             Stop after N frames (0 = run forever)
--show          Live annotated display
```

### 2 · Standalone 3-D test  *(no drone, uses local image files)*
```bash
cd networking/
python3 yolo_3d_standalone.py \
    --image test_left.png \
    --disparity test_disparity.png \
    --classes "hand person bottle" \
    --conf 0.01
```

### 3 · Diagnostic receiver  *(view/save raw ZMQ frames)*
```bash
python3 networking/stereo_stream_receiver.py \
    --host <DRONE_IP> --port 5555 \
    --show              # live display
    --out ./frames      # save to disk
    --n 50             # capture 50 frames then stop
```

### 4 · Send a test semantic map manually
```bash
python3 networking/semantic_map_sender.py \
    --host <DRONE_IP> --port 5556 \
    --map '{"person": [0.5, 0.0, 2.1]}' \
    --n 1
```

---

## 3-D Pose Convention

Positions are in the **left camera frame**:

| Axis | Direction |
|------|-----------|
| **X** | Right (+) / Left (−) |
| **Y** | Down (+) / Up (−) |
| **Z** | Forward (depth) |

Camera constants (T265 half-res 424×400 rectified):

| Parameter | Value |
|-----------|-------|
| Focal length | 142.86 px |
| Principal point cx | 207.35 px |
| Principal point cy | 202.84 px |
| Baseline | 0.064378 m |

---

## Ports Summary

| Port | Direction | Protocol | Content |
|------|-----------|----------|---------|
| 5555 | Drone → Laptop | ZMQ PUSH/PULL | Image frames (msgpack) |
| 5556 | Laptop → Drone | ZMQ PUSH/PULL | Semantic map (msgpack) |
