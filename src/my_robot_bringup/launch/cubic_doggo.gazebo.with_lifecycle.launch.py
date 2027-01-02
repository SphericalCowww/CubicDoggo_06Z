from ament_index_python.packages import get_package_share_path, get_package_share_directory
from launch import LaunchDescription
from launch_ros.parameter_descriptions import ParameterValue
from launch.substitutions import Command, LaunchConfiguration
from launch_ros.actions import Node, SetParameter
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, SetEnvironmentVariable
from launch.launch_description_sources import PythonLaunchDescriptionSource
from moveit_configs_utils import MoveItConfigsBuilder
import sys, os

######################################################################################################################
def generate_launch_description():
    pkg_share_path           = get_package_share_directory('my_robot_description')
    robot_description_path   = get_package_share_path('my_robot_description')
    robot_bringup_path       = get_package_share_path('my_robot_bringup')
    robot_moveit_config_path = get_package_share_path('cubic_doggo_moveit_config')   
    robot_commander_py_path  = get_package_share_path('my_robot_commander_py')

    urdf_path          = os.path.join(robot_description_path,   'urdf',   'cubic_doggo.gazebo.xacro')
    gazebo_config_path = os.path.join(robot_bringup_path,       'config', 'gazebo_bridge.yaml')
    world_file_path    = os.path.join(pkg_share_path,           'world',  'slope.sdf')
    moveit_config_path = os.path.join(robot_moveit_config_path, 'launch', 'move_group.launch.py')
    rviz_config_path   = os.path.join(robot_description_path,   'rviz',   'cubic_doggo.urdf_config.rviz')
    model_policy_path  = pkg_share_path.split('/install')[0] + '_policy'
    #policy_model_name = 'policy0_stand'
    #policy_model_name = 'policy10_force_observedReward'
    #policy_model_name = 'policy11_force_privilegedReward'
    #policy_model_name = 'policy20_slopeFixed'
    #policy_model_name = 'policy21_slopeVaried_100M'
    policy_model_name = 'policy21_slopeVaried_160M'
    policy_vecNorm_file_path = os.path.join(model_policy_path, policy_model_name+'_vecNorm.json')
    policy_model_file_path   = os.path.join(model_policy_path, policy_model_name+'_model.onnx')

    set_gz_resource_path = SetEnvironmentVariable(
        name='GZ_SIM_RESOURCE_PATH', 
        value=[os.path.join(pkg_share_path, '..'), ':', os.path.join(pkg_share_path, 'world')],
    )
    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(
                get_package_share_path("ros_gz_sim"),
                "launch",
                "gz_sim.launch.py"
            ),
        ),
        #launch_arguments=[("gz_args", [" -r -v 0 empty.sdf"]),],
        launch_arguments=[("gz_args", [" -r -v 4 ", world_file_path]),],
    )
    gz_spawn_entity = Node(
        package="ros_gz_sim",
        executable="create",
        output="screen",
        arguments=[
            "-topic", "robot_description",
            "-x", "0",
            "-y", "0",
            "-z", "0.25",       # meters
            "-R", "3.14159",    # roll
            "-P", "0",          # pitch
            "-Y", "0",          # yaw
        ]
    )
    gz_ros2_bridge = Node(
        package="ros_gz_bridge",
        executable="parameter_bridge",
        output="screen",
        parameters=[{"config_file": gazebo_config_path}],
    )
 
     
    robot_description = ParameterValue(
        Command([
            'xacro ', 
            urdf_path]), 
        value_type=str) 
    robot_state_publisher_node = Node(
        package="robot_state_publisher",
        executable="robot_state_publisher",
        parameters=[
            {'robot_description': robot_description},
        ],
    )
    
    moveit_config = (
        MoveItConfigsBuilder("cubic_doggo", package_name="cubic_doggo_moveit_config")
        .robot_description(file_path=urdf_path)
        .to_moveit_configs()
    )
    # check src/my_robot_bringup/config/my_robot_controllers.yaml 
    joint_state_broadcaster_spawner = Node(
        package="controller_manager",
        executable="spawner",
        arguments=[
            "joint_state_broadcaster",
        ],
    )
    all_legs_controller_spawner = Node(
        package="controller_manager",
        executable="spawner",
        arguments=["all_legs_controller"],
    )
    moveit_launcher = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(moveit_config_path),
        launch_arguments={}.items(),
    )
    lifecycle_node = Node(
        package="my_robot_commander",
        #executable="cubic_doggo_lifecycle",
        #executable="cubic_doggo_lifecycle_imu",
        executable="cubic_doggo_lifecycle_onnx",
        parameters=[
            moveit_config.robot_description,           # the URDF math
            moveit_config.robot_description_semantic,  # the SRDF 
            moveit_config.robot_description_kinematics,# the kinematics.yaml
            moveit_config.joint_limits,                # the joint_limits.yaml 
            {"policy_vec_norm_path": policy_vecNorm_file_path,
             "policy_model_path":    policy_model_file_path},
        ],
    )  
 
    rviz_node = Node(
        package="rviz2",
        executable="rviz2",
        name="rviz2",
        arguments=["-d", rviz_config_path],
        parameters=[
            moveit_config.robot_description,
            moveit_config.robot_description_semantic,
            moveit_config.robot_description_kinematics,
        ],
    )   

    joy_driver_node = Node(
        package="joy",
        executable="joy_node",
        parameters=[{
            "deadzone": 0.05,
            "autorepeat_rate": 20.0,
            # "device_id": 0            # force a specific controller if needed
        }]
    )
    joy_controller_node = Node(
        package="my_robot_controller",
        executable="cubic_doggo_joy_control",
        remappings=[("joy", "/joy")]
    )
    teleop_key_node = Node(
        package="my_robot_controller", 
        executable="cubic_doggo_teleop_key",
        output="screen",
        prefix="xterm -e", 
    )

    imu_broadcaster_spawner = Node(
        package="controller_manager",
        executable="spawner",
        arguments=["imu_broadcaster"],
    )
 
    launch_entities = [
        SetParameter(name='use_sim_time', value=True),
        set_gz_resource_path,
        gazebo,
        gz_spawn_entity,
        gz_ros2_bridge,
        robot_state_publisher_node,
        joint_state_broadcaster_spawner,
        all_legs_controller_spawner,
        moveit_launcher,
        lifecycle_node,
        #rviz_node,
        joy_driver_node,
        joy_controller_node,
        teleop_key_node, 
        imu_broadcaster_spawner,    
    ]
    return LaunchDescription(launch_entities)

######################################################################################################################
