import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped


class VisionPoseRelay(Node):
    def __init__(self):
        super().__init__('vision_pose_relay')

        # Subscribe to Vicon pose
        self.sub = self.create_subscription(
            PoseStamped,
            '/vicon/ROB498_Drone/ROB498_Drone',
            self.pose_callback,
            10
        )

        # Publish to MAVROS vision pose
        self.pub = self.create_publisher(
            PoseStamped,
            '/mavros/vision_pose/pose',
            10
        )

        self.get_logger().info('Vision pose relay node started')

    def pose_callback(self, msg):
        msg.header.frame_id = 'map'
        self.pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = VisionPoseRelay()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()