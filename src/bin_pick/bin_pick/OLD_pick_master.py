#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from std_msgs.msg import String
import subprocess
import threading
from sensor_msgs.msg import Image
from message_filters import Subscriber, ApproximateTimeSynchronizer
from rclpy.qos import QoSProfile, HistoryPolicy, ReliabilityPolicy, DurabilityPolicy
import numpy as np
from numpy.typing import NDArray
from typing import Any, Tuple, List

class PickMaster(Node):

    def __init__(self):
        super().__init__('pick_master')
        # flag toggled when pick command is recieved and when
        # pick action completes
        self.pick = False 

        # QoS configuration
        qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE
        )

        # subscribe to rgb and depth topics
        self.rgb_sub = Subscriber(self, Image, '/camera/rgb/image_raw', qos_profile=qos)
        self.depth_sub = Subscriber(self, Image, '/camera/depth_raw/image', qos_profile=qos)

        # Syncronize rbg and depth image reception based on timestamp
        self.image_sync = ApproximateTimeSynchronizer(
            [self.rgb_sub, self.depth_sub], queue_size=5,
            slop=0.030 # Maximum timestamp difference in seconds
        )
        self.image_sync.registerCallback(self.image_callback)
        self.get_logger().info('RGB/Depth synchronizer started.')

        # publisher for modified images
        self.rbg_pub = self.create_publisher(Image, 'pick_master/rgb/modified_image', 10)

        # subscribe to pick commands
        self.subscription = self.create_subscription(
            String,
            '/pick_command',
            self.pick_callback,
            10
        )
        self.get_logger().info('Pick listener started.')

         # Start xterm in a separate thread
        self.terminal_thread = threading.Thread(target=self.start_terminal,
            daemon=True)
        self.terminal_thread.start()

    def image_callback(self, rgb_msg: Image, depth_msg: Image):
        # self.get_logger().info('Received synchronized RGB and depth images!')

        rgb_time = (rgb_msg.header.stamp.sec + rgb_msg.header.stamp.nanosec * 1e-9)
        depth_time = (depth_msg.header.stamp.sec + depth_msg.header.stamp.nanosec * 1e-9)
        # self.get_logger().info(f'RGB timestamp: {rgb_time:.6f}')
        # self.get_logger().info(f'Depth timestamp: {depth_time:.6f}')

        rgb_image = np.array(rgb_msg.data, dtype=np.uint8)
        depth_image = np.array(depth_msg.data, dtype=np.uint8)
        # self.get_logger().info(f'rgb_image.dtype: {rgb_image.dtype}')
        # self.get_logger().info(f'depth_image.dtype: {depth_image.dtype}')
        cube_loc, rgb_mod = self.process_images(rgb_image, depth_image)
        self.publish_images(rgb_mod)
        if self.pick:
            self.get_logger().info('self.pick is set. Executing pick based on current image.')
            self.execute_pick(cube_loc) # unsets self.pick

    def process_images(self, 
    rgb_msg: NDArray[np.uint8], depth_msg: NDArray[np.uint8]
    ) -> Tuple[ List[float], NDArray[np.uint8] ]:
        # TODO return the calculated location of the cube and a modified
        # rgb_msg, like maybe highlighting the cube or smth
        # self.get_logger().info('Processing RGB and depth images!')
        return ([0.0, 0.0, 0.0], rgb_msg)

    def publish_images(self, rgb_mod: NDArray[np.uint8]):
        # msg = Image()
        pass

    def execute_pick(self, cube_loc: List[float]):
        """
        cube_loc: [x,y,z] location of the cube. No orientation for now
        Sends message that makes the robot move. Should prob call like an action/service from another node.
        """
        # TODO
        pass
        self.pick = False # next image callback will result in a pick action.

    def pick_callback(self, msg):
        """Called whenever 'pick' is received from the xterm terminal."""
        if msg.data == 'pick':
            self.get_logger().info('PICK COMMAND RECEIVED!')
            self.pick = True # next image callback will result in a pick action.

    def start_terminal(self):

        terminal_script = """
import rclpy
from std_msgs.msg import String

rclpy.init()

node = rclpy.create_node('pick_terminal')
publisher = node.create_publisher(String, '/pick_command', 10)

print("\\n================================")
print("       PICK COMMAND TERMINAL")
print("================================")
print("Enter 'pick' to send a command.")
print("Press Ctrl+C to close this terminal.")
print("================================\\n")

try:
    while True:

        user_input = input("Command: ").strip().lower()

        if user_input == 'pick':

            msg = String()
            msg.data = 'pick'

            publisher.publish(msg)

            # Allow the message to be transmitted
            rclpy.spin_once(node, timeout_sec=0.1)

            print("Pick command published!\\n")

        else:
            print("Unknown command. Enter 'pick'.\\n")

except KeyboardInterrupt:
    print("\\nClosing terminal...")

finally:
    node.destroy_node()
    rclpy.shutdown()
"""

        try:
            process = subprocess.Popen([
                'xterm',
                '-title', 'Pick Command Terminal',
                '-e',
                'python3',
                '-c',
                terminal_script
            ])

            process.wait()

            self.get_logger().info('Pick terminal closed.')

        except Exception as e:
            self.get_logger().error(
                f'Failed to launch xterm: {e}'
            )


def main(args=None):

    rclpy.init(args=args)

    node = PickMaster()

    try:
        rclpy.spin(node)

    except KeyboardInterrupt:
        pass

    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()