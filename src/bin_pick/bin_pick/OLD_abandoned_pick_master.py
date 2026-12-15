#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from std_msgs.msg import String
import subprocess
import threading
from rclpy.qos import QoSProfile, HistoryPolicy, ReliabilityPolicy, DurabilityPolicy
import numpy as np
from numpy.typing import NDArray
from typing import Any, Tuple, List
from visualization_msgs.msg import Marker
from rclpy.qos import QoSDurabilityPolicy, QoSProfile, QoSReliabilityPolicy
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from pymoveit2 import MoveIt2, MoveIt2State, GripperInterface
import time
from pymoveit2 import MoveIt2Servo
from sensor_msgs.msg import Joy
from trajectory_msgs.msg import JointTrajectory
from rclpy.time import Time
from rclpy.duration import Duration


PICK_COMMAND_TERMINAL_CODE_FILE = "/home/magtonius/Desktop/umn/csci5551" + \
    "/ros2_kortex_ws/src/bin_pick/bin_pick/pick_command_terminal.py"

TELEOP_MODE_TERMINAL_CODE_FILE = "/home/magtonius/Desktop/umn/csci5551" + \
    "/ros2_kortex_ws/src/bin_pick/bin_pick/teleop_mode_terminal.py"

# teleop operation modes
OFF_MODE = 'OFF'
LINEAR_MODE = 'LINEAR'
ANGULAR_MODE = 'ANGULAR'
XY_CALIBRATION_MODE = 'XY_CALIBRATION'
Z_CALIBRATION_MODE = 'Z_CALIBRATION'
MODES = [LINEAR_MODE, ANGULAR_MODE, XY_CALIBRATION_MODE, Z_CALIBRATION_MODE]

COMMAND_COOLDOWN = 0.25 # seconds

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
    # TODO tune these
    GRIPPER_OPEN = [0.0]
    GRIPPER_CLOSED = [0.8]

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

        ##### Enable Gamepad Teleop Movement #####
        # Initialize servo interface
        self.servo = MoveIt2Servo(
            node=self,
            frame_id="base_link",
            linear_speed=0.1,   # m/s scaling
            angular_speed=0.5,  # rad/s scaling
            callback_group=self.callback_group,
            enable_at_init=False
        )

        self.servo_lock = threading.Lock() # protects 5 attributes below
        self.mode = LINEAR_MODE             # use private getter / setter below
        self.linear_speed = 0.1             # use private getter / setter below
        self.angular_speed = 0.3            # use private getter / setter below
        self.last_command_time = time.time()# use private getter / setter below
        self.servo_enabled = False          # use private getter / setter below

        # Start xterm in a separate thread
        self.terminal_thread = threading.Thread(
            target=self.start_mode_terminal,
            daemon=True
        )
        self.terminal_thread.start()

        self.joy_sub = self.create_subscription(Joy, "joy", self.joy_callback, 10)
        self.mode_pub = self.create_publisher(String, 'mode', 10)
        self.mode_pub.publish(String(data=LINEAR_MODE))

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
            return self.last_marker
    def _set_marker(self, msg: Marker):
        with self.marker_lock:
            self.last_marker = msg
    def _get_picking(self) -> bool:
        with self.picking_lock:
            return self.picking
    def _set_picking(self, picking: bool):
        with self.picking_lock:
            self.picking = picking
    def _get_servo(self) -> bool:
        with self.servo_lock:
            return self.servo_enabled
    def _set_servo(self, enabled: bool):
        with self.servo_lock:                                                   
            if enabled:
                self.servo.enable(sync=True)
                self.servo_enabled = True
            else:
                self.servo.disable(sync=True)
                self.servo_enabled = False
    def _get_speed(self) -> Tuple[float, float]:
        with self.servo_lock:
            return (self.linear_speed, self.angular_speed)
    def _set_speed(self, linear, angular):
        with self.servo_lock:
            self.linear_speed = linear
            self.angular_speed = angular
    def _get_mode(self) -> str:
        with self.servo_lock:
            return self.mode
    def _set_mode(self, mode: str) -> bool:
        if not mode in MODES:
            self.get_logger().error(f'_set_mode: "{mode}" is not a recognized mode.')
            return False
        with self.servo_lock:
            self.mode = mode
            return True
    def _get_command_time(self) -> float:
        with self.servo_lock:
            return self.last_command_time
    def _set_command_time(self, time: float):
        with self.servo_lock:
            self.last_command_time = time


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
    # Gamepad Teleop Controls
    ############################################################################
    def joy_callback(self, msg: Joy):

        # check for servo toggle button 
        xbox = msg.buttons[8] # use to toggle teleop on / off.
        now = time.time()
        if xbox == 1:
            if (now - self._get_command_time()) > COMMAND_COOLDOWN:
                self._set_command_time(now)
                if self._get_servo():
                    self._set_servo(False)
                    self.mode_pub.publish(String(data=OFF_MODE))
                else:
                    self._set_servo(True)
                    self._set_mode(LINEAR_MODE)
                    self.mode_pub.publish(String(data=LINEAR_MODE))

        if not self._get_servo():
            return

        # Check for timeout based mode / button commands
        ls_u, ls_v = msg.axes[0], msg.axes[1]
        rs_u, rs_v = msg.axes[3], msg.axes[4]
        dpad_v = msg.axes[7]
        ltrigger, rtrigger = msg.axes[2], msg.axes[5]
        xb, yb = msg.buttons[2], msg.buttons[3]
        bb, ab = msg.buttons[1], msg.buttons[0]

        xbox = msg.buttons[8] # use to toggle teleop on / off.

        # use XYAB burrons to set the mode
        if (xb == 1):
            if (now - self._get_command_time()) > COMMAND_COOLDOWN:
                self._set_command_time(now)
                self._set_mode(LINEAR_MODE)
                self.mode_pub.publish(String(data=LINEAR_MODE))
        if (yb == 1):
            if (now - self._get_command_time()) > COMMAND_COOLDOWN:
                self._set_command_time(now)
                self._set_mode(XY_CALIBRATION_MODE)
                self.mode_pub.publish(String(data=XY_CALIBRATION_MODE))
        if (bb == 1):
            if (now - self._get_command_time()) > COMMAND_COOLDOWN:
                self._set_command_time(now)
                self._set_mode(Z_CALIBRATION_MODE)
                self.mode_pub.publish(String(data=Z_CALIBRATION_MODE))
        if (ab == 1):
            if (now - self._get_command_time()) > COMMAND_COOLDOWN:
                self._set_command_time(now)
                self._set_mode(ANGULAR_MODE)
                self.mode_pub.publish(String(data=ANGULAR_MODE))

        # gripper
        if (ltrigger == -1.0):
            if (now - self._get_command_time()) > COMMAND_COOLDOWN:
                self._set_command_time(now)
                self.close_gripper()

        if (rtrigger == -1.0):
            if (now - self._get_command_time()) > COMMAND_COOLDOWN:
                self._set_command_time(now)
                self.open_gripper()

        #  make servo commands based on mode
        mode = self._get_mode()
        if mode == LINEAR_MODE:
            pass
        elif mode == XY_CALIBRATION_MODE:
            pass
        elif mode == Z_CALIBRATION_MODE:
            pass
        elif mode == ANGULAR_MODE:
            pass
        else:
            self.get_logger().error('joy_callback: teleop in unknown mode'\
            f': {mode}', throttle_duration_sec = 2)


        # lspd, aspd = self._get_speed()
        # if self._get_linear_mode():
        #     self.servo(
        #         linear=(ls_u * lspd, ls_v * lspd, rs_v * lspd),
        #         angular=(0.0, 0.0, 0.0)
        #     )
        # else:
        #     self.servo(
        #         linear=(0.0, 0.0, 0.0),
        #         angular=(ls_v * aspd, ls_u * aspd, rs_u * aspd)
        #     )

    ############################################################################
    # Pick Master Logic
    ############################################################################
    def marker_callback(self, msg: Marker):
        self._set_marker(msg)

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
        self.get_logger().info(f'Executing pick at (X:{x:.4f}, Y:{y:.4f}, Z:{z:.4f}).')


        self.get_logger().info('Moving to ready position.')
        if not self.move_to_named_pose('ready'):
            self.get_logger().info('Cancel recieved during pick, stopping robot.')
            return False

        self.get_logger().info('Moving to hover position.')
        if not self.move_to_cartesian(x, y, z_hover, qx, qy, qz, qw):
            self.get_logger().info('Cancel recieved during pick, stopping robot.')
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

        else:
            self.get_logger().error(f"Unknown command '{msg.data}' recieved.")

    
    def start_mode_terminal(self):
        # read in the source code teleop_mode_terminal.py
        with open(TELEOP_MODE_TERMINAL_CODE_FILE, "r", encoding="utf-8") as file:
            terminal_script = file.read()

        try:
            process = subprocess.Popen([
                'xterm',
                '-title', 'Teleop Mode Terminal',
                '-e',
                'python3',
                '-c',
                terminal_script
            ])

            process.wait()

            self.get_logger().info('Teleop Mode Terminal closed.')

        except Exception as e:
            self.get_logger().error(
                f'Failed to launch xterm: {e}'
            )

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