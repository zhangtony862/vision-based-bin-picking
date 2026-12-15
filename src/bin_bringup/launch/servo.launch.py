import os

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from moveit_configs_utils import MoveItConfigsBuilder


def launch_setup(context, *args, **kwargs):
    robot_ip = LaunchConfiguration("robot_ip")
    use_fake_hardware = LaunchConfiguration("use_fake_hardware")
    use_sim_time = LaunchConfiguration("use_sim_time")

    moveit_config = (
        MoveItConfigsBuilder(
            "gen3_lite_gen3_lite_2f", package_name="kinova_gen3_lite_moveit_config"
        )
        .robot_description(
            mappings={
                "robot_ip": robot_ip,
                "use_fake_hardware": use_fake_hardware,
                "gripper": "gen3_lite_2f",
                "gripper_joint_name": "right_finger_bottom_joint",
                "dof": "6",
                "gripper_max_velocity": "100.0",
                "gripper_max_force": "100.0",
            }
        )
        .trajectory_execution(file_path="config/moveit_controllers.yaml")
        .planning_scene_monitor(
            publish_robot_description=True, publish_robot_description_semantic=True
        )
        .planning_pipelines(pipelines=["ompl"])
        .to_moveit_configs()
    )

    servo_config_path = os.path.join(
        get_package_share_directory("bin_bringup"), "config", "servo.yaml"
    )
    with open(servo_config_path, encoding="utf-8") as servo_config_file:
        servo_config = yaml.safe_load(servo_config_file)

    servo_node = Node(
        package="moveit_servo",
        executable="servo_node",
        name="servo_node",
        output="screen",
        parameters=[
            moveit_config.to_dict(),
            servo_config,
            {"use_sim_time": use_sim_time.perform(context) == "true"},
        ],
    )

    return [servo_node]


def generate_launch_description():
    return LaunchDescription(
        [
            DeclareLaunchArgument("robot_ip"),
            DeclareLaunchArgument("use_fake_hardware", default_value="false"),
            DeclareLaunchArgument("use_sim_time", default_value="false"),
            OpaqueFunction(function=launch_setup),
        ]
    )
