from launch_ros.actions import Node
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from ament_index_python import get_package_share_directory

def generate_launch_description():
    return LaunchDescription([
        #
        DeclareLaunchArgument(
            name="fcu_url",
            default_value="/dev/ttyUSB0:921600?autoreconnect=true"
        ),
        #
        DeclareLaunchArgument(
            name="gcs_url",
            #default_value="udp://@192.168.191.78:14550"
        ),
        #
        DeclareLaunchArgument(
            name="tgt_system",
            default_value='1'
        ),
        #
        DeclareLaunchArgument(
            name="tgt_component",
            default_value='1'
        ),
        #
        DeclareLaunchArgument(
            name="pluginlists_yaml",
            default_value=get_package_share_directory("jinglers") + "/launch/px4_pluginlists.yaml"
        ),
        #
        DeclareLaunchArgument(
            name="config_yaml",
            default_value=get_package_share_directory("jinglers") + "/launch/px4_config.yaml"
        ),
        #
        DeclareLaunchArgument(
            name="log_output",
            default_value="screen"
        ),
        #
        DeclareLaunchArgument(
            name="fcu_protocol",
            default_value="v2.0"
        ),
        #
        DeclareLaunchArgument(
            name="respawn_mavros",
            default_value="false"
        ),
        #
        DeclareLaunchArgument(
            name="namespace",
            default_value="mavros"
        ),
        #
        Node(
            package="mavros",
            executable="mavros_node",
            namespace=LaunchConfiguration("namespace"),
            # output=LaunchConfiguration("log_output"),
            parameters=[
                {"fcu_url" : LaunchConfiguration("fcu_url")},
                {"gcs_url" : LaunchConfiguration("gcs_url")},
                {"tgt_system" : LaunchConfiguration("tgt_system")},
                {"tgt_component" : LaunchConfiguration("tgt_component") },
                {"fcu_protocol" : LaunchConfiguration("fcu_protocol")},
                {'STALE_LINK_TIMEOUT': 60.0},
                # Map the distance sensor manually
                {'distance_sensor': {
                    'lidarlite': {
                        'id': 0,  # Adjust if needed (check MAVProxy)
                        'orientation': 25,  # Orientation of your sensor
                        'frame_id': "rangefinder",
                        'type': 1,  # Type 1 = Laser (LIDAR), change if needed
                        'min_range': 50,
                        'max_range': 600,
                        'pub_rangefinder': True  # Enable publishing
                    }
                }}
                LaunchConfiguration("pluginlists_yaml"),
                LaunchConfiguration("config_yaml")
            ],
            
        )
    ])
