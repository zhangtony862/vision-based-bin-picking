#!/usr/bin/env python3
"""
Gen3 Lite MoveIt2 Python API Example Node

Launch the robot first:

Real robot:
    ros2 launch kinova_gen3_lite_moveit_config robot.launch.py robot_ip:=192.168.1.10

Rviz robot:
    ros2 launch kinova_gen3_lite_moveit_config robot.launch.py \
    robot_ip:=xxx.xxx.xxx.xxx \
    use_fake_hardware:=true


Then run this script:
    ros2 run bin_pick movement
"""

import rclpy
from rclpy.node import Node
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
import threading
import math

from pymoveit2 import MoveIt2, MoveIt2State, GripperInterface


class Gen3LiteMoveIt2Node(Node):
    """ROS2 Node for controlling Gen3 Lite with MoveIt2 Python API."""
    
    # Robot Configuration
    ARM_JOINTS = ["joint_1", "joint_2", "joint_3", "joint_4", "joint_5", "joint_6"]
    GRIPPER_JOINTS = ["right_finger_bottom_joint"]
    BASE_LINK = "base_link"
    END_EFFECTOR = "tool_frame"
    # ARM_GROUP = "manipulator"
    ARM_GROUP = "arm"
    GRIPPER_GROUP = "gripper"
    
    # Gripper positions
    GRIPPER_OPEN = [0.0]
    GRIPPER_CLOSED = [0.8]
    
    # Predefined poses (joint positions in radians)
    POSES = {
        "home": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        "ready": [0.0, -0.35, 1.57, 0.0, -1.22, 0.0],
        "vertical": [0.0, 0.0, 3.14, 0.0, 0.0, 0.0],
        "retracted": [0.0, -0.26, 0.96, 0.0, -0.70, 0.0],
    }
    
    def __init__(self):
        super().__init__("gen3_lite_moveit2_node")
        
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
        
        self.get_logger().info("Gen3 Lite MoveIt2 node initialized")
    
    def _configure_motion_parameters(self):
        """Configure default motion parameters."""
        self.arm.max_velocity = 0.5          # 50% of max velocity
        self.arm.max_acceleration = 0.5      # 50% of max acceleration
        self.arm.num_planning_attempts = 10  # Planning attempts
        self.arm.allowed_planning_time = 2.0 # Planning timeout (seconds)
    
    # ==================== Arm Control ====================
    
    def move_to_named_pose(self, pose_name: str) -> bool:
        """Move to a predefined named pose."""
        if pose_name not in self.POSES:
            self.get_logger().error(f"Unknown pose: {pose_name}")
            return False
        
        self.get_logger().info(f"Moving to pose: {pose_name}")
        self.arm.move_to_configuration(joint_positions=self.POSES[pose_name])
        return self.arm.wait_until_executed()
    
    def move_to_joints(self, positions: list) -> bool:
        """Move to specified joint positions (radians)."""
        if len(positions) != 6:
            self.get_logger().error("Expected 6 joint positions")
            return False
        
        self.arm.move_to_configuration(joint_positions=positions)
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
    
    def get_end_effector_pose(self):
        """Get current end effector pose."""
        return self.arm.compute_fk()
    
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
    
    # ==================== Gripper Control ====================
    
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
    
    def set_gripper_position(self, position: float) -> bool:
        """Set gripper to specific position (0.0=open, 0.8=closed)."""
        self.gripper.move_to_position(position)
        return self.gripper.wait_until_executed()
    
    def is_gripper_open(self) -> bool:
        """Check if gripper is open."""
        return self.gripper.is_open
    
    # ==================== Collision Objects ====================
    
    def add_table(self, height: float = 0.0):
        """Add a table collision object."""
        self.arm.add_collision_box(
            id="table",
            size=(1.0, 1.0, 0.02),
            position=(0.0, 0.0, height - 0.01),
            quat_xyzw=(0.0, 0.0, 0.0, 1.0),
        )
        self.get_logger().info(f"Added table at height {height}")
    
    def add_box_obstacle(self, name: str, size: tuple, position: tuple):
        """Add a box obstacle to the planning scene."""
        self.arm.add_collision_box(
            id=name,
            size=size,
            position=position,
            quat_xyzw=(0.0, 0.0, 0.0, 1.0),
        )
        self.get_logger().info(f"Added obstacle: {name}")
    
    def remove_obstacle(self, name: str):
        """Remove a collision object."""
        self.arm.remove_collision_object(name)
        self.get_logger().info(f"Removed obstacle: {name}")
    
    def attach_object(self, object_id: str):
        """Attach object to end effector."""
        self.arm.attach_collision_object(
            id=object_id,
            link_name=self.END_EFFECTOR,
            touch_links=["right_finger_prox_link", "right_finger_dist_link",
                        "left_finger_prox_link", "left_finger_dist_link"],
        )
    
    def detach_object(self, object_id: str):
        """Detach object from end effector."""
        self.arm.detach_collision_object(object_id)
    
    # ==================== Utility ====================
    
    def is_executing(self) -> bool:
        """Check if robot is currently executing a motion."""
        return self.arm.query_state() != MoveIt2State.IDLE
    
    def cancel_motion(self):
        """Cancel current motion."""
        self.arm.cancel_execution()
    
    def compute_ik(self, position: tuple, orientation: tuple):
        """Compute inverse kinematics for a pose."""
        return self.arm.compute_ik(position=position, quat_xyzw=orientation)


def main():
    rclpy.init()
    
    node = Gen3LiteMoveIt2Node()
    
    # Create executor
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    
    # Spin in background
    spin_thread = threading.Thread(target=executor.spin, daemon=True)
    spin_thread.start()
    
    try:
        # Wait for robot to be ready
        node.get_logger().info("Waiting for robot...")
        import time
        time.sleep(2.0)
        
        # Demo sequence
        node.get_logger().info("Starting demo sequence")
        
        # 1. Move to home position
        node.move_to_named_pose("home")
        
        # 2. Open gripper
        node.open_gripper()
        
        # 3. Move to ready position
        node.move_to_named_pose("ready")
        
        # 4. Move to a Cartesian pose
        node.move_to_cartesian(0.4, 0.0, 0.2)
        node.move_to_cartesian(-0.4, 0.2, 0.05, qx=1, qy=0, qz=0, qw=0)
        
        # 5. Close gripper
        node.close_gripper()
        
        # 6. Move back to home
        node.move_to_named_pose("home")
        
        node.get_logger().info("Demo complete!")
        
    except KeyboardInterrupt:
        pass
    finally:
        executor.shutdown()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()