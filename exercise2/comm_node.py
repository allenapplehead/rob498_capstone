#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from geometry_msgs.msg import Pose, PoseStamped
from mavros_msgs.msg import State
from mavros_msgs.srv import CommandBool, SetMode
from std_srvs.srv import Trigger

HOVER_HEIGHT = 0.38

class CommNode(Node):
    def __init__(self):
        super().__init__('rob498_jinglers')
        
        # State variables
        self.mode = "NONE"
        self.local_pose = Pose()
        self.curr_state = State()
        self.current_setpoint = PoseStamped()
        self.last_req = self.get_clock().now()
        
        # QoS profile for MAVROS compatibility
        qos_profile = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=10
        )
        
        # Subscribers
        self.state_sub = self.create_subscription(
            State,
            'mavros/state',
            self.state_callback,
            qos_profile
        )
        
        self.local_pos_sub = self.create_subscription(
            PoseStamped,
            'mavros/local_position/pose',  # current pose
            self.pose_callback,
            qos_profile
        )
        
        # Publisher
        self.local_pos_pub = self.create_publisher(
            PoseStamped,
            'mavros/setpoint_position/local',  # target pose
            10
        )
        
        # Services
        self.srv_launch = self.create_service(
            Trigger,
            'rob498_drone_9/comm/launch',
            self.callback_launch
        )
        
        self.srv_test = self.create_service(
            Trigger,
            'rob498_drone_9/comm/test',
            self.callback_test
        )
        
        self.srv_land = self.create_service(
            Trigger,
            'rob498_drone_9/comm/land',
            self.callback_land
        )
        
        self.srv_abort = self.create_service(
            Trigger,
            'rob498_drone_9/comm/abort',
            self.callback_abort
        )
        
        # Service client for arming
        self.arming_client = self.create_client(CommandBool, 'mavros/cmd/arming')
        
        # Timer for publishing setpoints at 20Hz
        self.timer = self.create_timer(0.05, self.timer_callback)
        
        self.get_logger().info('CommNode initialized')

        
        self.hover = None
        self.landing = None


    def state_callback(self, msg):
        self.curr_state = msg
    
    def pose_callback(self, msg):
        self.local_pose = msg.pose
    
    def callback_launch(self, request, response):
        self.mode = "LAUNCH"
        # self.landing_z = 0.5
        self.get_logger().info('Launch Requested. Your drone should take off.')
        response.success = True
        response.message = ''
        return response
    
    def callback_test(self, request, response):
        self.mode = "TEST"
        self.get_logger().info('Test Requested. Your drone should perform the required tasks. Recording starts now.')
        response.success = True
        response.message = ''
        return response
    
    def callback_land(self, request, response):
        self.mode = "LAND"
        self.get_logger().info('Land Requested. Your drone should land.')
        response.success = True
        response.message = ''
        return response
    
    def callback_abort(self, request, response):
        self.mode = "ABORT"
        self.get_logger().info('Abort Requested. Your drone should land immediately due to safety considerations')
        response.success = True
        response.message = ''
        return response
    
    def timer_callback(self):
        """Main control loop running at 20Hz"""
        
        if self.mode == "NONE":
            # Do nothing, wait for a command
            return
        
        elif self.mode in ["LAUNCH", "TEST"]:
            # Check if local pose is initialized
            if self.local_pose.position.x == 0 and self.local_pose.position.y == 0 and self.local_pose.position.z == 0:
                if self.local_pose.orientation.w == 0:  # Uninitialized quaternion
                    self.get_logger().warn("ERROR: current_local_pose not initialized.", throttle_duration_sec=1.0)
                    return
            
            # Set target position
            pose = PoseStamped()
            pose.header.stamp = self.get_clock().now().to_msg()
            pose.header.frame_id = "map"
            #pose.pose.position.x = 0.0
            #pose.pose.position.y = 0.0
            if self.hover is None:
                self.hover = (self.local_pose.position.z + HOVER_HEIGHT, 
                        self.local_pose.position.y, 
                        self.local_pose.position.x,
                        self.local_pose.orientation.z, 
                        self.local_pose.orientation.y, 
                        self.local_pose.orientation.x, 
                        self.local_pose.orientation.w
                    )
            
            pose.pose.position.z, pose.pose.position.y, pose.pose.position.x, pose.pose.orientation.z, pose.pose.orientation.y, pose.pose.orientation.x, pose.pose.orientation.w = self.hover

            self.local_pos_pub.publish(pose)
        
        elif self.mode == "LAND":
            # Gradually decrease altitude
            pose = PoseStamped()
            pose.header.stamp = self.get_clock().now().to_msg()
            pose.header.frame_id = "map"
            
            if self.hover is not None:
                landz, pose.pose.position.y, pose.pose.position.x, pose.pose.orientation.z, pose.pose.orientation.y, pose.pose.orientation.x, pose.pose.orientation.w = self.hover
            
                if not hasattr(self, "landing_z"): # Only on first iteration
                    self.landing_z = landz

                self.landing_z = max(self.landing_z - 0.025, landz - HOVER_HEIGHT - 0.05)

                pose.pose.position.z = self.landing_z
            
            else:
                pass
            

            self.local_pos_pub.publish(pose)
        
        elif self.mode == "ABORT":
            # Emergency landing
            pose = PoseStamped()
            pose.header.stamp = self.get_clock().now().to_msg()
            pose.header.frame_id = "map"
            pose.pose.position.x = 0.0
            pose.pose.position.y = 0.0
            pose.pose.position.z = 0.0
            
            pose.pose.orientation.x = self.local_pose.orientation.x
            pose.pose.orientation.y = self.local_pose.orientation.y
            pose.pose.orientation.z = self.local_pose.orientation.z
            pose.pose.orientation.w = self.local_pose.orientation.w
            
            self.local_pos_pub.publish(pose)
            
            # Send disarm command every 5 seconds
            current_time = self.get_clock().now()
            if self.curr_state.armed and (current_time - self.last_req).nanoseconds > 5e9:
                if self.arming_client.service_is_ready():
                    request = CommandBool.Request()
                    request.value = False
                    future = self.arming_client.call_async(request)
                    future.add_done_callback(self.disarm_callback)
                    self.last_req = current_time
    
    def disarm_callback(self, future):
        try:
            response = future.result()
            if response.success:
                self.get_logger().info("Vehicle disarmed")
        except Exception as e:
            self.get_logger().error(f"Disarm service call failed: {e}")


def main(args=None):
    rclpy.init(args=args)
    node = CommNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
