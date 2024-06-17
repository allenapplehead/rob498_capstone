#!/usr/bin/env python3
"""
test_gcs_node.py
Simulates the Ground Control Server and TA for ROB498 Exercise 3.
Interactively sends LAUNCH, waypoints + TEST, and LAND commands.
"""

import rclpy
from rclpy.node import Node
from std_srvs.srv import Trigger
from geometry_msgs.msg import PoseArray, Pose
import time

class GCSTestNode(Node):
    def __init__(self):
        super().__init__('gcs_test_node')
        
        # ------------------------------------------------------------------
        # Publisher for Waypoints
        # ------------------------------------------------------------------
        self.pub_waypoints = self.create_publisher(
            PoseArray, 
            'rob498_drone_9/comm/waypoints', 
            10
        )
        
        # ------------------------------------------------------------------
        # Service Clients
        # ------------------------------------------------------------------
        self.cli_launch = self.create_client(Trigger, 'rob498_drone_9/comm/launch')
        self.cli_test = self.create_client(Trigger, 'rob498_drone_9/comm/test')
        self.cli_land = self.create_client(Trigger, 'rob498_drone_9/comm/land')
        self.cli_abort = self.create_client(Trigger, 'rob498_drone_9/comm/abort')
        
        # Wait for the launch service to ensure comm_node is up
        while not self.cli_launch.wait_for_service(timeout_sec=1.0):
            self.get_logger().info('Waiting for comm_node services to become available...')
            
    def send_trigger(self, client, command_name):
        """Sends a Trigger request synchronously."""
        req = Trigger.Request()
        future = client.call_async(req)
        rclpy.spin_until_future_complete(self, future)
        
        try:
            response = future.result()
            self.get_logger().info(f"{command_name} response: success={response.success}")
        except Exception as e:
            self.get_logger().error(f"Service call failed: {e}")

    def publish_test_waypoints(self):
        """Publishes 4 waypoints forming a 1x1m square at 0.5m altitude."""
        msg = PoseArray()
        msg.header.frame_id = "map"
        msg.header.stamp = self.get_clock().now().to_msg()
        
        # Define a 1x1 meter area, staying at the 0.5m hover altitude
        #points = [
        #    (1, 0.0, 0.3),  # WP 1
        #    (1, 1, 0.5),  # WP 2
        #    (0, 1.2, 0.3),  # WP 3
        #    (1, 1.2, 0.5)   # WP 4
        #]
        points = [
            (-2.3, 2.3, 0.5),
            (0, 2.3, 0.5),
            (2.8, 2.3, 0.5), 
            (1.5, 0.1, 0.5),
            (2, -2.3, 0.5),
            (1, -2.8, 0.5),
            (-2.5, -2.5, 0.5)
        ]
        
        for x, y, z in points:
            p = Pose()
            p.position.x = float(x)
            p.position.y = float(y)
            p.position.z = float(z)
            # Orientation is ignored by your comm_node, so we leave it as default
            msg.poses.append(p)
            
        self.pub_waypoints.publish(msg)
        self.get_logger().info(f"Published 4 waypoints: {points}")


def main(args=None):
    rclpy.init(args=args)
    node = GCSTestNode()
    
    print("\n" + "="*50)
    print(" ROB498 Exercise 3 - Ground Control Simulator")
    print("="*50 + "\n")
    
    try:
        # --- 1. LAUNCH ---
        input("[PRESS ENTER] to send LAUNCH command (Drone will ascend to ~50cm)...")
        node.send_trigger(node.cli_launch, "LAUNCH")
        print("\n>>> Drone should now be ascending and hovering.")
        print(">>> Please switch to autonomous control if flying manually.")
        print(">>> Signal to the TA that you are stable.\n")
        
        # --- 2. TEST ---
        input("[PRESS ENTER] to send WAYPOINTS and TEST command (Simulate TA starting the clock)...")
        node.publish_test_waypoints()
        time.sleep(0.5) # Brief pause to ensure the comm_node registers the waypoints
        node.send_trigger(node.cli_test, "TEST")
        print("\n>>> TEST started! Clock is ticking (90s max).")
        print(">>> Drone should be navigating through the 4 waypoints in sequence.\n")
        
        # --- 3. LAND ---
        input("[PRESS ENTER] to send LAND command (Do this after course completion or 90s)...")
        node.send_trigger(node.cli_land, "LAND")
        print("\n>>> LAND sent. Drone should be descending softly.\n")
        
    except KeyboardInterrupt:
        # Emergency Abort catch
        print("\n\n[!] Keyboard Interrupt detected. Sending ABORT command!")
        node.send_trigger(node.cli_abort, "ABORT")
        print(">>> Emergency disarm sent.\n")
        
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
