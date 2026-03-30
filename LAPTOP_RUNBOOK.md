# Laptop Runbook (Capstone Networking Pipeline)

This is the exact laptop-side command sequence.

## 1) One-time build (from workspace root)

```bash
cd /home/kqu/capstone
colcon build --symlink-install
```

## 2) Every new terminal: source ROS workspace

```bash
cd /home/kqu/capstone
source install/setup.bash
```

## 3) Set drone IP once (in each terminal)

Replace the IP with your drone sender IP.

```bash
export DRONE_IP=192.168.1.100
```

## 4) Start the laptop nodes (one command per terminal)

### Terminal A: bridge drone stream to ROS topics (left image + pose)

```bash
cd /home/kqu/capstone
source install/setup.bash
export DRONE_IP=192.168.1.100
ros2 run jinglers stereo_stream_ros_bridge.py --host "$DRONE_IP" --port 5555
```

### Terminal B: depth inference from incoming stereo stream

```bash
cd /home/kqu/capstone
source install/setup.bash
export DRONE_IP=192.168.1.100
ros2 run foundation_stereo_ros stereo_depth_node.py --ros-args \
  -p backend:=tensorrt \
  -p input_source:=zmq \
  -p zmq_host:="$DRONE_IP" \
  -p zmq_port:=5555 \
  -p model_name:=23-36-37 \
  -p models_root:=/home/kqu/capstone/foundation_stereo_ros/models \
  -p intrinsic_file:=/home/kqu/capstone/foundation_stereo_ros/K.txt
```

### Terminal C: YOLO 3-D semantic map publisher

```bash
cd /home/kqu/capstone
source install/setup.bash
ros2 run jinglers yolo_3d_semantic_node.py --classes "person bottle" --show
```

### Terminal D: voxel publisher (pick one)

Option 1 (test):

```bash
cd /home/kqu/capstone
source install/setup.bash
ros2 run jinglers fake_voxel_map.py
```

Option 2 (real voxel map from point cloud):

```bash
cd /home/kqu/capstone
source install/setup.bash
ros2 run jinglers pc_to_voxel.py
```

### Terminal E: send synced voxel + semantic map back to drone (port 5556)

```bash
cd /home/kqu/capstone
source install/setup.bash
ros2 run jinglers voxel_yolo_zmq_sync.py --host 0.0.0.0 --port 5556
```

## 5) Quick checks on laptop

```bash
source /home/kqu/capstone/install/setup.bash
ros2 topic echo /stereo/depth --once
ros2 topic echo /semantic_map --once
```

## Notes

- This file only lists commands you run on the laptop.
- Your drone sender should stream to laptop port `5555`, and your drone receiver should pull from laptop port `5556`.
