#!/usr/bin/env python3
"""
fake_voxel_map.py
=================
Publishes an empty PoseArray to /voxel_centres so the motion planner
can run without a real voxel map (straight-line paths, no obstacle avoidance).

Usage:
  ros2 run jinglers fake_voxel_map.py
"""
import rclpy
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from geometry_msgs.msg import PoseArray


class FakeVoxelMapNode(Node):
    def __init__(self):
        super().__init__('fake_voxel_map')
        reliable = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )
        self._pub = self.create_publisher(PoseArray, '/voxel_centres', reliable)
        self.create_timer(1.0, self._publish)
        self.get_logger().info('FakeVoxelMapNode ready — publishing empty /voxel_centres at 1 Hz')

    def _publish(self):
        msg = PoseArray()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'map'
        # No poses = no obstacles; motion planner plans straight-line paths
        self._pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = FakeVoxelMapNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
