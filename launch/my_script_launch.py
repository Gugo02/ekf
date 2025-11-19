import launch
from launch import LaunchDescription
import launch_ros.actions
from launch_ros.actions import Node
from launch.actions import IncludeLaunchDescription, TimerAction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from ament_index_python.packages import get_package_share_directory
import os
from launch.actions import ExecuteProcess
from launch.actions import RegisterEventHandler
from launch.event_handlers import OnProcessStart

def generate_launch_description():

    simulation_path=os.path.join(
            get_package_share_directory('turtlebot3_gazebo'),
            'launch',
            'lab04.launch.py'
        )

    layout_file=os.path.join(
        get_package_share_directory('ekf_pkg'),
        'plot_layout_folder',
        'plot_layout.xml'
    )

    gazebo=IncludeLaunchDescription(
            PythonLaunchDescriptionSource(simulation_path),
        )

    ekf=Node(
            package='ekf_pkg',
            executable='ekf', #nome in setup.py
            name='ekf_node'
        )
    
    controller=Node(
            package='lab2_pkg',
            executable='controller',
            name='controller'
        )
    
    start_ekf = TimerAction(
        period=5.0,  # Attendi 5 secondi (regola il valore se necessario)
        actions=[ekf]
    )

    start_controller = RegisterEventHandler(
        event_handler=OnProcessStart(
            target_action=ekf,
            on_start=[controller]
        )
    )

    # start_plotjuggler = TimerAction(
    #     period=10.0,
    #     actions=[
    #         ExecuteProcess(
    #         cmd=['ros2', 'run', 'plotjuggler', 'plotjuggler'],   #'--layout', layout_file
    #         output='screen',
    #         shell=True
    #     )
    #     ]
    # )

    return LaunchDescription([

        gazebo,
        start_ekf,
        start_controller
        #start_plotjuggler
        
        
    ])