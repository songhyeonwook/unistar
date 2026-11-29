from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition, UnlessCondition
from launch.substitutions import Command, LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    pkg = FindPackageShare('unistar_v2_description')
    gui = LaunchConfiguration('gui')
    adapter = LaunchConfiguration('with_arm_adapter')
    xacro_file = PathJoinSubstitution([pkg, 'urdf', 'unistar_v2.urdf.xacro'])
    robot_description = ParameterValue(
        Command(['xacro ', xacro_file, ' with_arm_adapter:=', adapter]), value_type=str)

    return LaunchDescription([
        DeclareLaunchArgument('gui', default_value='true',
                              description='Joint sliders (joint_state_publisher_gui)'),
        DeclareLaunchArgument('with_arm_adapter', default_value='false',
                              description='Show the arm-side dock adapter on top'),
        Node(package='robot_state_publisher', executable='robot_state_publisher',
             parameters=[{'robot_description': robot_description}]),
        Node(package='joint_state_publisher_gui', executable='joint_state_publisher_gui',
             condition=IfCondition(gui)),
        Node(package='joint_state_publisher', executable='joint_state_publisher',
             condition=UnlessCondition(gui)),
        Node(package='rviz2', executable='rviz2',
             arguments=['-d', PathJoinSubstitution([pkg, 'rviz', 'display.rviz'])]),
    ])
