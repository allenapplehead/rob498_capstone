#!/bin/bash

# ─── SESSION 1: darrian1 ───────────────────────────────────────────────────────
tmux new-session -d -s darrian1

# Split into 6 panes (2 columns x 3 rows)
tmux split-window -h -t darrian1          # pane 1 (right col)
tmux split-window -v -t darrian1:0.0      # pane 2 (left col, mid)
tmux split-window -v -t darrian1:0.2      # pane 3 (left col, bot)
tmux split-window -v -t darrian1:0.1      # pane 4 (right col, mid)
tmux split-window -v -t darrian1:0.4      # pane 5 (right col, bot)

# Send commands to each pane
tmux send-keys -t darrian1:0.0 "ros2 run jinglers redirect_pose.py" Enter
tmux send-keys -t darrian1:0.1 "ros2 launch realsense2_camera rs_launch.py" Enter
tmux send-keys -t darrian1:0.2 "ros2 launch t265_depth t265_depth.launch.py param_file_path:=\$(ros2 pkg prefix t265_depth)/share/t265_depth/cfg/half_res.yaml" Enter
tmux send-keys -t darrian1:0.3 "ros2 launch jinglers mavros.launch.py gcs_url:=udp://@10.42.0.108:1455" Enter
tmux send-keys -t darrian1:0.4 "ros2 run jinglers simple_square_mission_node.py" Enter
tmux send-keys -t darrian1:0.5 "ros2 run jinglers stream_synced_images.py --pose /mavros/vision_pose/pose" Enter

# Even out pane sizes
tmux select-layout -t darrian1 tiled


# ─── SESSION 2: darrian2 ───────────────────────────────────────────────────────
tmux new-session -d -s darrian2

# Split into 2 panes
tmux split-window -v -t darrian2

# Send commands
tmux send-keys -t darrian2:0.0 "ros2 run jinglers fast_motion_planner.py --ros-args -p safety_margin:=0.2 -p voxel_size:=0.25 -p planning_bounds:=\"[-10.0, 10.0, -10.0, 10.0, 0.0, 4.0]\"" Enter
tmux send-keys -t darrian2:0.1 "ros2 run jinglers semantic_map_bridge.py" Enter

tmux select-layout -t darrian2 even-vertical


# ─── Attach to darrian1 by default ────────────────────────────────────────────
tmux attach-session -t darrian1