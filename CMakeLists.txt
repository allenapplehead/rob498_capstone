cmake_minimum_required(VERSION 3.8)
project(jinglers)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# find dependencies
find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rclpy REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(mavros REQUIRED)
find_package(mavros_extras REQUIRED)

 install(
   PROGRAMS exercise2/redirect_pose.py
   PROGRAMS exercise2/comm_node.py
   PROGRAMS exercise2/drone_controller.py
   PROGRAMS recovery/detect_target.py
   PROGRAMS recovery/recovery.py
   PROGRAMS recovery/visual_servo.py
   PROGRAMS recovery/pub_img.py
   PROGRAMS recovery/display_image.py
   DESTINATION lib/${PROJECT_NAME}/
 )

 install(
   PROGRAMS main_project/comm_node.py
   PROGRAMS main_project/drone_controller.py
   PROGRAMS main_project/redirect_pose.py
   PROGRAMS main_project/mavros.launch.py
   PROGRAMS main_project/pointcloud_to_voxelmap.py
   PROGRAMS main_project/motion_planner/motion_planner.py
   PROGRAMS main_project/motion_planner/fast_motion_planner.py
   PROGRAMS main_project/motion_planner/visualize_plan.py
   PROGRAMS main_project/improved_voxelmap.py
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
