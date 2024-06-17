import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry
from geometry_msgs.msg import PoseStamped

class T265ToVisionPose(Node):
    def __init__(self):
        super().__init__('t265_to_vision_pose')
        
        # 1. Subscribe to T265 Odometry (Position + Orientation)
        self.subscription = self.create_subscription(
            Odometry,
            '/camera/pose/sample',  # Common T265 pose topic
            self.odom_callback,
            10)
        
        # 2. Publish to MAVROS Vision Pose
        self.publisher = self.create_publisher(
            PoseStamped, 
            '/mavros/vision_pose/pose', 
            10)

        self.get_logger().info('Bridge: T265 -> /mavros/vision_pose/pose initialized.')

    def odom_callback(self, msg):
        # Create PoseStamped message
        vision_msg = PoseStamped()
        
        # Use the timestamp from the T265 for sync
        vision_msg.header.stamp = msg.header.stamp
        vision_msg.header.frame_id = "base_link"

        # Transfer Position (X, Y, Z)
        # Note: T265 usually outputs ENU. If your drone flies 
        # erratically, you may need to swap Y and Z or negate axes.
        vision_msg.pose.position.x = -1 * msg.pose.pose.position.x
        vision_msg.pose.position.y = -1 * msg.pose.pose.position.y
        vision_msg.pose.position.z = msg.pose.pose.position.z

        # Transfer Orientation (Quaternion)
        vision_msg.pose.orientation = msg.pose.pose.orientation

        # Publish to the Orange Cube
        self.publisher.publish(vision_msg)

def main(args=None):
    rclpy.init(args=args)
    node = T265ToVisionPose()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
