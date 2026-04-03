cmake_minimum_required(VERSION 3.8)
project(jinglers)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# find dependencies
find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rclpy REQUIRED)
find_package(std_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
#find_package(mavros REQUIRED)
#find_package(mavros_extras REQUIRED)

# Generate message files
rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/Detection.msg"
  "msg/SemanticDetections.msg"
  DEPENDENCIES std_msgs geometry_msgs
)

# rosidl_get_typesupport_target(cpp_typesupport_target ${PROJECT_NAME} rosidl_typesupport_cpp)

install(PROGRAMS
  exercise2/redirect_pose.py
  exercise2/comm_node.py
  exercise2/drone_controller.py
  recovery/detect_target.py
  recovery/recovery.py
  recovery/visual_servo.py
  recovery/pub_img.py
  recovery/display_image.py
  DESTINATION lib/${PROJECT_NAME}/
)
install(PROGRAMS
  exercise3/redirect_pose.py
  exercise3/comm_node.py
  exercise3/comm_node_3.py
  exercise3/drone_controller.py
  recovery/detect_target.py
  recovery/recovery.py
  recovery/visual_servo.py
  recovery/pub_img.py
  recovery/display_image.py
  DESTINATION lib/${PROJECT_NAME}/
)

install(PROGRAMS
  # Core nodes
  main_project/comm_node.py
  main_project/nav_comm_node.py
  main_project/square_mission_node.py
  main_project/simple_square_mission_node.py
  main_project/drone_controller.py
  main_project/redirect_pose.py
  main_project/mavros.launch.py
  # Voxel map
  main_project/voxel_map/pc_to_voxel.py
  # Motion planner
  main_project/motion_planner/motion_planner.py
  main_project/motion_planner/fast_motion_planner.py
  main_project/motion_planner/visualize_plan.py
  # LLM navigation
  main_project/llm_nav/yolo_detector.py
  main_project/llm_nav/llm_agent_node.py
  main_project/llm_nav/fake_environment.py
  main_project/llm_nav/live_visualizer.py
  main_project/fake_voxel_map.py
  DESTINATION lib/${PROJECT_NAME}/
)

install(PROGRAMS
  networking/save_synced_images.py
  networking/stream_synced_images.py
  networking/semantic_map_bridge.py
  networking/semantic_map_sender.py
  networking/stereo_stream_receiver.py
  networking/yolo_3d_semantic_node.py
  networking/yolo_3d_standalone.py
  networking/stereo_stream_ros_bridge.py
  networking/extract_stereo_from_rosbag.py
  networking/dummy_zmq_stereo_publisher.py
  networking/voxel_yolo_zmq_sync.py
  networking/voxel_yolo_zmq_receiver.py
  networking/save_republisher/map_snapshot_saver.py
  networking/save_republisher/map_snapshot_loader.py
  DESTINATION lib/${PROJECT_NAME}/
)

install(PROGRAMS
  main_project/voxel_map/visualize_voxelmap_ros.py
  main_project/voxel_map/visualize_pointcloud_ros.py
  main_project/voxel_map/visualize_first_frame.py
  DESTINATION lib/${PROJECT_NAME}/
)

install(
  DIRECTORY launch
  DESTINATION share/${PROJECT_NAME}
)

if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  # the following line skips the linter which checks for copyrights
  # comment the line when a copyright and license is added to all source files
  set(ament_cmake_copyright_FOUND TRUE)
  # the following line skips cpplint (only works in a git repo)
  # comment the line when this package is in a git repo and when
  # a copyright and license is added to all source files
  set(ament_cmake_cpplint_FOUND TRUE)
  ament_lint_auto_find_test_dependencies()
endif()

ament_package()
