#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from std_msgs.msg import String
import subprocess
import threading
from typing import Tuple
from visualization_msgs.msg import Marker
from rclpy.qos import QoSDurabilityPolicy, QoSProfile, QoSReliabilityPolicy
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from pymoveit2 import MoveIt2, GripperInterface
import numpy as np
from transforms3d.euler import euler2quat, quat2euler
from std_srvs.srv import Trigger
from builtin_interfaces.msg import Duration
from visualization_msgs.msg import Marker
import copy

PICK_COMMAND_TERMINAL_CODE_FILE = "/home/magtonius/Desktop/umn/csci5551" + \
    "/ros2_kortex_ws/src/bin_pick/bin_pick/pick_command_terminal.py"


class PickMaster(Node):
    """Recieves cube position and user command, then sends actions for the arm
    to perform."""

    # Robot Configuration
    ARM_JOINTS = ["joint_1", "joint_2", "joint_3", "joint_4", "joint_5", "joint_6"]
    GRIPPER_JOINTS = ["right_finger_bottom_joint"]
    BASE_LINK = "base_link"
    END_EFFECTOR = "tool_frame"
    # ARM_GROUP = "manipulator"
    ARM_GROUP = "arm"
    GRIPPER_GROUP = "gripper"
    
    # Gripper positions
    # TODO tune these?
    GRIPPER_OPEN = [0.1]
    GRIPPER_CLOSED = [0.67]

    # Height to move above object before moving down to grasp
    HOVER_HEIGHT = 0.2000
    
    # Predefined poses (joint positions in radians)
    POSES = {
        "home": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        "ready": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0], # to be set
        "drop": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0], # to be set
    }

    def __init__(self):
        super().__init__('pick_master')

        ##### Enable Automatic Arm Movement #####
        # Callback group for async operations
        self.callback_group = ReentrantCallbackGroup()
        
        # Initialize MoveIt2 arm interface
        self.arm = MoveIt2(
            node=self,
            joint_names=self.ARM_JOINTS,
            base_link_name=self.BASE_LINK,
            end_effector_name=self.END_EFFECTOR,
            group_name=self.ARM_GROUP,
            callback_group=self.callback_group,
            ignore_new_calls_while_executing=True,
        )
        
        # Initialize gripper interface
        self.gripper = GripperInterface(
            node=self,
            gripper_joint_names=self.GRIPPER_JOINTS,
            open_gripper_joint_positions=self.GRIPPER_OPEN,
            closed_gripper_joint_positions=self.GRIPPER_CLOSED,
            gripper_group_name=self.GRIPPER_GROUP,
            callback_group=self.callback_group,
            gripper_command_action_name="/gen3_lite_2f_gripper_controller/gripper_cmd",
        )
        
        # Configure motion parameters
        self._configure_motion_parameters()
        self.get_logger().info("Gen3 Lite MoveIt2 initialized")

        ##### Enable Bin Picking Logic #####
        # flag toggled True when pick command is recieved and False when pick
        # action completes. Prevents a second pick command overriding the initial
        # command. Use lock to eliminate race conditions.
        self.picking_lock = threading.Lock()
        self.picking = False

        # Record the last marker recieved. Use lock to eliminate race conditions.
        self.marker_lock = threading.Lock()
        self.last_marker: Marker|None = None

        # subscribe to cube marker
        marker_qos = QoSProfile(
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.VOLATILE,
            depth=10,
        )
        self.marker_sub = self.create_subscription(
            Marker,
            'cube_marker',
            self.marker_callback,
            marker_qos
        )

        # publish hover position
        self.hover_pub = self.create_publisher(
            Marker,
            'hover_marker',
            10
        )

        # subscribe to control terminal commands
        control_qos = QoSProfile(
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.VOLATILE,
            depth=10,
        )
        self.subscription = self.create_subscription(
            String,
            '/pick_terminal_command',
            self.pick_terminal_callback,
            control_qos,
            callback_group=self.callback_group
        )
        self.get_logger().info('Control terminal listener started.')

         # Start xterm in a separate thread
        self.terminal_thread = threading.Thread(
            target=self.start_command_terminal,
            daemon=True
        )
        self.terminal_thread.start()

        self.set_bin_client = self.create_client(Trigger, "set_bin_from_tool_flipped")

    ############################################################################
    # Arm Speed Configuration
    ############################################################################
    def _configure_motion_parameters(self):
        """Configure default motion parameters."""
        self.arm.max_velocity = 0.3          # 0.0 to 1.0
        self.arm.max_acceleration = 0.3      # 0.0 to 1.0
        self.arm.num_planning_attempts = 25  # Planning attempts
        self.arm.allowed_planning_time = 3.0 # Planning timeout (seconds)

    ############################################################################
    # Locked Private Functions
    ############################################################################
    def _get_marker(self) -> Marker|None:
        with self.marker_lock:
            return copy.deepcopy(self.last_marker)
    def _set_marker(self, msg: Marker):
        with self.marker_lock:
            self.last_marker = msg
    def _get_picking(self) -> bool:
        with self.picking_lock:
            return self.picking
    def _set_picking(self, picking: bool):
        with self.picking_lock:
            self.picking = picking

    ############################################################################
    # Arm and Gripper Control and Utility
    ############################################################################
    def move_to_named_pose(self, pose_name: str) -> bool:
        """Move to a predefined named pose."""
        if pose_name not in self.POSES:
            self.get_logger().error(f"Unknown pose: {pose_name}")
            return False
        
        self.get_logger().info(f"Moving to pose: {pose_name}")
        self.arm.move_to_configuration(joint_positions=self.POSES[pose_name])
        return self.arm.wait_until_executed()

    def move_to_cartesian(
        self,
        x: float, y: float, z: float,
        qx: float = 0.0, qy: float = 0.707, qz: float = 0.0, qw: float = 0.707,
        cartesian: bool = False,
    ) -> bool:
        """Move end effector to Cartesian pose."""
        self.get_logger().info(f"Moving to position: ({x}, {y}, {z})")
        self.arm.move_to_pose(
            position=(x, y, z),
            quat_xyzw=(qx, qy, qz, qw),
            cartesian=cartesian,
            cartesian_max_step=0.01 if cartesian else 0.0025,
        )
        return self.arm.wait_until_executed()

    def move_linear(self, x: float, y: float, z: float) -> bool:
        """Move linearly in Cartesian space (maintains orientation)."""
        current_pose = self.arm.compute_fk()
        if current_pose is None:
            self.get_logger().error("Failed to get current pose")
            return False
        
        # Keep current orientation
        quat = current_pose.pose.orientation
        
        self.arm.move_to_pose(
            position=(x, y, z),
            quat_xyzw=(quat.x, quat.y, quat.z, quat.w),
            cartesian=True,
            cartesian_max_step=0.005,
            cartesian_fraction_threshold=0.9,
        )
        return self.arm.wait_until_executed()

    def move_custom(self, command:str) -> bool:
        parts = command.split()
        values = [float(x) for x in parts[1:]]
        x, y, z, roll, pitch, yaw = map(float, parts[1:])

        # get current pose
        pose = self.arm.compute_fk().pose
        cur_x, cur_y, cur_z = pose.position.x, pose.position.y, pose.position.z
        cur_ox = pose.orientation.x
        cur_oy = pose.orientation.y
        cur_oz = pose.orientation.z
        cur_ow = pose.orientation.w
        cur_roll, cur_pitch, cur_yaw = quat2euler(
            [cur_ow, cur_ox, cur_oy, cur_oz], "szyx")

        # calculate new pose
        new_x = cur_x + x
        new_y = cur_y + y
        new_z = cur_z + z
        new_roll = cur_roll + roll
        new_pitch = cur_pitch + pitch
        new_yaw = cur_yaw + yaw
        q_wxyz = euler2quat(new_roll, new_pitch, new_yaw, "szyx")
        new_ox = q_wxyz[1]
        new_oy = q_wxyz[2]
        new_oz = q_wxyz[3]
        new_ow = q_wxyz[0]

        return self.move_to_cartesian(new_x, new_y, new_z,
            new_ox, new_oy, new_oz, new_ow)


    def get_joint_positions(self) -> list:
        """Get current joint positions."""
        joint_state = self.arm.joint_state
        if joint_state is None:
            return None
        
        # Extract positions for arm joints only
        positions = []
        for joint_name in self.ARM_JOINTS:
            if joint_name in joint_state.name:
                idx = joint_state.name.index(joint_name)
                positions.append(joint_state.position[idx])
        return positions

    def open_gripper(self) -> bool:
        """Open the gripper."""
        self.get_logger().info("Opening gripper")
        self.gripper.open()
        return self.gripper.wait_until_executed()
    
    def close_gripper(self) -> bool:
        """Close the gripper."""
        self.get_logger().info("Closing gripper")
        self.gripper.close()
        return self.gripper.wait_until_executed()

    def add_table(self, height: float = 0.0):
        """Add a table collision object."""
        self.arm.add_collision_box(
            id="table",
            size=(1.0, 1.0, 0.02),
            position=(0.0, 0.0, height - 0.01),
            quat_xyzw=(0.0, 0.0, 0.0, 1.0),
        )
        self.get_logger().info(f"Added table at height {height}")

    ############################################################################
    # Pick Master Logic
    ############################################################################
    def marker_callback(self, msg: Marker):
        self._set_marker(msg)

    def test_position(self) -> bool:
        x,y,z = 0.490, -0.033, 0.2315
        qx, qy, qz, qw = -0.3502, -0.9367, -0.0061, 0.0023
        self.get_logger().info('Moving to test position.')
        self.get_logger().info(
            f"TEST: pose: x={x:.3f}, y={y:.3f}, z={z:.3f}, "
            f"qx={qx:.4f}, qy={qy:.4f}, qz={qz:.4f}, qw={qw:.4f}"
        )
        if not self.move_to_cartesian(x, y, z, qx, qy, qz, qw):
            self.get_logger().info('Cancel recieved while moving to test position, stopping robot.')
            return False
        return True

    def publish_hover(self, x, y, z_hover, qx, qy, qz, qw):
        marker = Marker()
        marker.header.frame_id = "base_link"  # Update to your target frame (e.g., "base_link" or "odom")
        marker.header.stamp = self.get_clock().now().to_msg()

        marker.ns = "hover"
        marker.id = 0
        marker.type = Marker.SPHERE  # Change to CUBE, ARROW, etc. as needed
        marker.action = Marker.ADD

        # Pose
        marker.pose.position.x = float(x)
        marker.pose.position.y = float(y)
        marker.pose.position.z = float(z_hover)
        marker.pose.orientation.x = float(qx)
        marker.pose.orientation.y = float(qy)
        marker.pose.orientation.z = float(qz)
        marker.pose.orientation.w = float(qw)

        # Size (in meters)
        marker.scale.x = 0.05
        marker.scale.y = 0.05
        marker.scale.z = 0.05

        # Blue color (RGBA)
        marker.color.r = 0.0
        marker.color.g = 0.0
        marker.color.b = 1.0
        marker.color.a = 1.0

        # 10-second lifetime
        marker.lifetime = Duration(sec=10, nanosec=0)

        self.hover_pub.publish(marker)

    def execute_pick(self) -> bool:
        """TODO"""
        marker = self._get_marker()

        if marker is None:
            self.get_logger().warn('No marker found for pick execution. Skipping pick.')
            return 
        
        x = marker.pose.position.x
        y = marker.pose.position.y
        z = marker.pose.position.z
        z_hover = z + self.HOVER_HEIGHT
        qx = marker.pose.orientation.x
        qy = marker.pose.orientation.y
        qz = marker.pose.orientation.z
        qw = marker.pose.orientation.w
        # hover_xyz, hover_quat = (x,y, z + self.HOVER_HEIGHT), (ox,oy,oz,ow)

        self.publish_hover(x, y, z_hover, qx, qy, qz, qw)

        self.get_logger().info(f'Executing pick at (X:{x:.4f}, Y:{y:.4f}, Z:{z:.4f}).')


        self.get_logger().info('Moving to ready position.')
        if not self.move_to_named_pose('ready'):
            self.get_logger().info('Cancel recieved while moving to ready, stopping robot.')
            return False

        self.get_logger().info('Moving to hover position.')
        self.get_logger().info(
            f"HOVER: pose: x={x:.3f}, y={y:.3f}, z_hover={z_hover:.3f}, "
            f"qx={qx:.4f}, qy={qy:.4f}, qz={qz:.4f}, qw={qw:.4f}"
        )
        if not self.move_to_cartesian(x, y, z_hover, qx, qy, qz, qw):
            self.get_logger().info('Cancel recieved while moving to hover, stopping robot.')
            return False

        self.get_logger().info('Openning gripper.')
        if not self.open_gripper():
            self.get_logger().info('Cancel recieved during pick, stopping robot.')
            return False

        self.get_logger().info('Moving to grip position.')
        if not self.move_to_cartesian(x, y, z, qx, qy, qz, qw, cartesian=True):
            self.get_logger().info('Cancel recieved during pick or grip position' \
            ' was unattainable with cartesian path. stopping robot.')
            return False

        self.get_logger().info('Gripping cube.')
        if not self.close_gripper():
            self.get_logger().info('Cancel recieved during pick, stopping robot.')
            return False

        self.get_logger().info('Moving to hover position with cube.')
        if not self.move_to_cartesian(x, y, z_hover, qx, qy, qz, qw, cartesian=True):
            self.get_logger().info('Cancel recieved during pick or hover ' \
            'position was unattainable with cartesian path, stopping robot.')
            return False

        self.get_logger().info('Moving to drop position.')
        if not self.move_to_named_pose('drop'):
            self.get_logger().info('Cancel recieved during pick, stopping robot.')
            return False

        self.get_logger().info('Dropping cube.')
        if not self.open_gripper():
            self.get_logger().info('Cancel recieved during pick, stopping robot.')
            return False

        self.get_logger().info('Moving to ready position.')
        if not self.move_to_named_pose('ready'):
            self.get_logger().info('Cancel recieved during pick, stopping robot.')
            return False

        self.get_logger().info(f"Pick completed!")
        return True

    def pick_terminal_callback(self, msg: String):
        """Handles the command received from the xterm pick command terminal."""
        if (msg.data == 'stop' or msg.data == 's'):
            if self.arm.cancel_execution():
                self.get_logger().info('Stopped Execution.')
                self._set_picking(False)
            else:
                self.get_logger().error('FAILED TO STOP EXECUTION.')

        elif self._get_picking():
            self.get_logger().info('Pick already in progress. Please wait ' \
            'until the current pick is complete.')

        elif msg.data == 'pick':
            self.get_logger().info('PICK COMMAND RECEIVED!')
            self._set_picking(True)
            if not self.execute_pick():
                self.get_logger().warn('pick_terminal_callback: pick failed.')
            self._set_picking(False)

        elif msg.data == 'set_ready':
            self.POSES['ready'] = self.get_joint_positions()
            self.POSES['drop'] = self.get_joint_positions()
            pose = self.arm.compute_fk().pose
            x, y, z = pose.position.x, pose.position.y, pose.position.z
            self.get_logger().info('Setting ready and drop positions at '
                f'(X:{x:.4f}, Y:{y:.4f}, Z:{z:.4f})')
            
        elif msg.data == 'ready':
            self.get_logger().info('Moving to ready position.')
            self.move_to_named_pose('ready')

        elif msg.data == 'set_drop':
            self.POSES['drop'] = self.get_joint_positions()
            pose = self.arm.compute_fk().pose
            x, y, z = pose.position.x, pose.position.y, pose.position.z
            self.get_logger().info('Setting drop position at '
                f'(X:{x:.4f}, Y:{y:.4f}, Z:{z:.4f})')
            
        elif msg.data == 'drop':
            self.get_logger().info('Moving to drop position.')
            self.move_to_named_pose('drop')

        elif msg.data == 'open':
            self.get_logger().info('Opening gripper.')
            self.open_gripper()

        elif msg.data == 'close':
            self.get_logger().info('Closing gripper.')
            self.close_gripper()

        elif msg.data == 'vertical':
            pose = self.arm.compute_fk().pose
            x, y, z = pose.position.x, pose.position.y, pose.position.z
            if not self.move_to_cartesian(x, y, z, 1, 0, 0, 0):
                self.get_logger().error('Could not achieve vertical orientation '
                'in this position or cancel was recieved')
        elif msg.data[:4] == 'move':
            try:
                if not self.move_custom(msg.data):
                    self.get_logger().error('Could not achieve new configuration'
                    'based on move or cancel was recieved')
            except Exception as e:
                print("Soemthing went wong when using the move command.")
        elif msg.data == 'set_bin':
            self.get_logger().info('Recieved "set_bin" command.')
            if not self.set_bin_client.wait_for_service(timeout_sec=2.0):
                self.get_logger().error("Service /set_bin_from_tool_flipped not available")   

            future = self.set_bin_client.call_async(Trigger.Request())
            rclpy.spin_until_future_complete(self, future)
            response = future.result()
            if not response.success:
                self.get_logger().error(f'"set_bin" command failed: {response.message}')
        elif msg.data == 'test':
            self.get_logger().info('Recieved "test" command.')
            if not self.test_position():
                self.get_logger().error(f'failed to reach test position')

        else:
            self.get_logger().error(f"Unknown command '{msg.data}' recieved.")

    def start_command_terminal(self):
        # read in the source code pick_command_terminal.py
        with open(PICK_COMMAND_TERMINAL_CODE_FILE, "r", encoding="utf-8") as file:
            terminal_script = file.read()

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

    # Create executor
    executor = MultiThreadedExecutor()
    executor.add_node(node)

    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        executor.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

if __name__ == '__main__':
    main()