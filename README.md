# CubicDoggo 06Z: Homemade 12-DOF 4-Legged Robot Recipe with Simulation and Reinforcement Learning

Cubic Doggo 06Z Doggo Neucommu is an upgrade from [Cubic Doggo 06R High Mobility](https://github.com/SphericalCowww/CubicDoggo_06R). The goal is to integrate simulation (Gazebo/MuJoCo) and reinforcement learning (Gymnasium with Proximal Policy Optimization (PPO) from Stable Baselines3 (SB3)) to control the standing/walking gait using closed-loop observations, including joint position, joint velocities, and IMU gyro/pitch/roll values.

Trained models can be found on [Hugging Face](https://huggingface.co/SphericalCowww/CubicDoggo_06Z) and [GitHub](https://github.com/SphericalCowww/CubicDoggo_06Z/tree/main/src/my_robot_commander_py/deploy_model).

Demos: Gazebo with Plotjuggler ([Reddit](https://www.reddit.com/r/ROS/comments/1vomb40/cubic_doggo_update_on_gazebo/)), Gazebo sim vs real ([Reddit](https://www.reddit.com/r/robotics/comments/1vpu2sd/cubic_doggo_found_a_nice_spot_on_the_ramp/)), MuJoCo sim ([Reddit](https://www.reddit.com/r/ROS/comments/1w8vm74/cubic_doggo_update_ros2_bridge_to_mujoco/), Pinocchio walk ([Reddit](https://www.reddit.com/r/robotics/comments/1wgilv9/cubic_doggo_ik_walking_with_pinocchio/)), Gym SB3 PPO RL for standing ([Reddit](https://www.reddit.com/r/reinforcementlearning/comments/1xbg89q/cubic_doggo_update_training_with_horizontal_pushes/))

## Moment of inertia from FreeCAD

To get the moment of inertia for a FreeCAD piece, run,

    # open FreeCAD > View > Panels > Python console
    obj = App.ActiveDocument.getObject("Body")
    shape = obj.Shape
    print(shape.Mass)
    print(shape.CenterOfMass)
    print(shape.MatrixOfInertia)

Then use this formula to convert to URDF value for each matrix element (I: moment of inertia, M: mass):

    I_urdf = I_freeCAD*(M_physical/M_freeCAD)*1.0E-6

The convex mesh can also be included for collision geometry; check out ``batteryHolder`` under ``CubicDoggo_06Z/src/my_robot_description/urdf/cubic_doggo.gazebo.xacro``.

Don't forget to check the basic geometry in RViz first:

    cd CubicDoggo_06Z
    colcon build
    source install/setup.bash
    ros2 launch my_robot_description cubic_doggo.rviz.launch.xacro.py

NOTE: if colcon build does NOT work because of the later packages that have NOT yet been installed, comment them out under the corresponding ''CMakeLists.txt''.

## Gazebo

To have a window for keyboard control:

    sudo apt install xterm

Reminder that ``~/.gz/sim/8/gui.config``contains GUI display options, such as camera location. Then run:

    cd CubicDoggo_06Z
    # select the following in ``CubicDoggo_06Z/src/my_robot_bringup/launch/cubic_doggo.gazebo.with_lifecycle.launch.py``:
    ## executable="cubic_doggo_lifecycle_imu",
    colcon build
    source install/setup.bash
    ros2 launch my_robot_bringup cubic_doggo.gazebo.with_lifecycle.launch.py
    ros2 run plotjuggler plotjuggler      # on another terminal

<img src="https://github.com/SphericalCowww/CubicDoggo_06Z/blob/main/fig_Gazebo.png" height="500">

In the figure, the robot walks up the ramp, stands, turns on the IMU, walks with IMU, and then just stands with IMU on:

  * top-left: Gazebo graphics
  * top-right: plotjuggler
    * left: all 12 servo positions, velocities, and loads set to 1.5N limit
    * right: IMU values (PID control to make roll (tilt left-sideways) and pitch (tilt backward) to 0) and their velocities
  * bottom-left: launch terminal outputs
  * bottom-center: xterm control command window

Adding the following line of 20 ms delay in IMU does cause oscillatory behavior in Gazebo sometimes (turn off for real robot!):

    vim CubicDoggo_06Z/src/my_robot_commander/src/cubic_doggo_lifecycle_imu.cpp 
    # std::this_thread::sleep_for(std::chrono::milliseconds(20)); // WARNING: deliberate delay for simulation!!!

<img src="https://github.com/SphericalCowww/CubicDoggo_06Z/blob/main/fig_Gazebo.webp" height="300">


## PyBullet

    cd CubicDoggo_06Z/
    cd ..                                                              # do NOT make the CubicDoggo_06Z_env/ inside CubicDoggo_06Z/, it will mess up colcon build
    python3 -m venv CubicDoggo_06Z_env/
    source CubicDoggo_06Z_env/bin/activate
    pip install --upgrade pip
    pip install numpy==1.26.4
    pip install setuptools jinja2 pyyaml typeguard
    pip install pybullet 
    pip install pin                                                     # for pinocchio
    pip install torch gymnasium stable-baselines3
    python3 -c "import torch; import pinocchio; import pybullet; import stable_baselines3; print('Installation Successful')"
    cd CubicDoggo_06Z/
    colcon build
    source install/setup.bash

Halfway through, realized MuJoCo is the modern way for robot simulation in python with CPU.

## MuJoCo

MuJoCo is a physics simulator like Gazebo,

    cd CubicDoggo_06Z/
    cd ..                                                                # do NOT create the CubicDoggo_06Z_env/ inside CubicDoggo_06Z/, it will mess up colcon build
    python3 -m venv CubicDoggo_06Z_env/
    source CubicDoggo_06Z_env/bin/activate
    export PYTHONPATH=$PYTHONPATH:.../CubicDoggo_06Z_env/lib/python3.12/site-packages     # put it in .bashrc
    export PYTHONPATH=$PYTHONPATH:.../CubicDoggo_06Z_env/lib/python3.12/site-packages/cmeel.prefix/lib/python3.12/site-packages
    pip install --upgrade pip 
    pip install catkin_pkg empy lark
    pip install jinja2 pyyaml typeguard setuptools wheel
    pip install mujoco pin gymnasium torch stable-baselines3 tensorboard            # pin for pinocchio
    pip install onnx onnxscript onnxruntime
    pip install pygame
    pip install --upgrade opencv-python
    python3 -c "import mujoco; import pinocchio; import gymnasium; import torch; import stable_baselines3; print('Installation Successful')"
    cd CubicDoggo_06Z/
    rm -r install/ build/ log/
    colcon build
    source install/setup.bash

### Launch MuJoCo with ROS2

To have 1 leg for the MuJoCo test, run:

    cd CubicDoggo_06Z/
    source ../CubicDoggo_06Z_env/bin/activate
    # select the following in ``CubicDoggo_06Z/src/my_robot_bringup/launch/cubic_doggo.mujoco.with_lifecycle.launch.py``:
    ## executable="cubic_doggo_lifecycle_imu",
    colcon build --cmake-clean-first
    source install/setup.bash
    ros2 run my_robot_commander_py cubic_leg1_mujoco_init
    # toggle 1 for visual, and toggle 0 for collision
    # expand control on the right-hand side to change joint values

To have the full robot with IMU as output, run:

    ros2 run my_robot_commander_py cubic_doggo_mujoco_init

To launch with commander/controller:
    
    ros2 launch my_robot_bringup cubic_doggo.mujoco.with_lifecycle.launch.py
    ros2 run plotjuggler plotjuggler      # on another terminal

Note that this ROS2 to MuJoCo bridge does not use ``mujoco_ros2_control``, but ``action server`` and ``joint state publisher`` instead. The reaction should rightfully be slower and less deterministic, but MuJoCo is plenty fast that its speed actually needs to be tuned by actuator PID under ``CubicDoggo_06Z/src/my_robot_description/urdf/cubic_doggo.mujoco.xml``.

<img src="https://github.com/SphericalCowww/CubicDoggo_06Z/blob/main/fig_MuJoCo.png" height="500">

Using the same ROS2 commander as for Gazebo.

### Launch MuJoCo with Pinocchio

Pinocchio is used as an IK solver to generate a predefined walk gait for later imitation learning,

    cd CubicDoggo_06Z/
    source ../CubicDoggo_06Z_env/bin/activate
    colcon build --cmake-clean-first
    source install/setup.bash
    ros2 run my_robot_commander_py cubic_doggo_mujoco_pin_stand_test
    ros2 run my_robot_commander_py cubic_doggo_mujoco_pin_walk
    ros2 run my_robot_commander_py cubic_doggo_mujoco_pin_stand

### Reinforcement learning with Gymnasium and stable-baselines3

Gymnasium sets up the environment for reinforcement learning, while stable-baselines3 provides the PPO optimization method for the reward/penalty terms from Gymnasium. To train on standing on flat ground,

    cd CubicDoggo_06Z/
    source ../CubicDoggo_06Z_env/bin/activate
    colcon build --cmake-clean-first
    source install/setup.bash
    vim CubicDoggo_06Z/src/my_robot_commander_py/my_robot_commander_py/cubic_doggo_mujoco_pin_stand_test.py
    # Update mjcf_path
    ros2 run my_robot_commander_py cubic_doggo_mujoco_pin_stand_test
    # Test out the robot's vertical distance, because any geometry overlap results in an extreme repulsive force
    vim CubicDoggo_06Z/src/my_robot_commander_py/my_robot_commander_py/cubic_doggo_mujoco_ppo_stand_train.py
    # Test out with visualization, but only 1 CPU core, by setting "render_mode" to "human" in the configuration file
    # Check all other configuration file parameters, including using kinematic versus privileged height and/or toggle to apply horizontal push force or not
    ros2 run my_robot_commander_py cubic_doggo_mujoco_ppo_stand_train 
    tensorboard --logdir=ppo_tensorboards
    # open in browser: http://localhost:6006

To train on standing on a slope (check configuration file for fixed vs varying slope),

    ros2 run my_robot_commander_py cubic_doggo_mujoco_ppo_slope_train 

<img src="https://github.com/SphericalCowww/CubicDoggo_06Z/blob/main/fig_MuJoCo.webp" height="300">

### Deploying model to MuJoCo

    cd CubicDoggo_06Z/
    source ../CubicDoggo_06Z_env/bin/activate
    colcon build --cmake-clean-first
    source install/setup.bash
    ros2 run my_robot_commander_py cubic_doggo_mujoco_ppo_stand_deploy

Note that this command produces the vector normalization file in the .json format for the ROS2 deployment, so don't skip this for a new policy.

### Deploying model to ROS2 commander

Install the JSON reader ``nlohmann`` for loading vector normalization and ONNX reader ``onnxruntime`` for the model policy file.

Either on Desktop,

    sudo apt install nlohmann-json3-dev
    wget https://github.com/microsoft/onnxruntime/releases/download/v1.31.0/onnxruntime-linux-x64-1.31.0.tgz
    tar -xzf onnxruntime-linux-x64-1.31.0.tgz
    sudo mv onnxruntime-linux-x64-1.31.0 /opt/onnxruntime

Or on Raspberry Pi,

    sudo apt install nlohmann-json3-dev
    wget https://github.com/microsoft/onnxruntime/releases/download/v1.31.0/onnxruntime-linux-aarch64-1.31.0.tgz
    tar -xzf onnxruntime-linux-aarch64-1.31.0.tgz
    sudo mv onnxruntime-linux-aarch64-1.31.0 /opt/onnxruntime

Then,

    export LD_LIBRARY_PATH=/opt/onnxruntime/lib:$LD_LIBRARY_PATH                     # put it in .bashrc
    sudo ln -s /opt/onnxruntime/lib /opt/onnxruntime/lib64                           # known onnxruntime bug
    # reboot the computer
    cd CubicDoggo_06Z/
    source ../CubicDoggo_06Z_env/bin/activate
    colcon build --cmake-clean-first
    source install/setup.bash

To use the stored policies,

    cd ../
    git clone https://huggingface.co/SphericalCowww/CubicDoggo_06Z_policy

To launch on MuJoCo,

    # vim CubicDoggo_06Z/src/my_robot_bringup/launch/cubic_doggo.mujoco.with_lifecycle.launch.py
    ## choose: executable="cubic_doggo_lifecycle_onnx",
    ros2 launch my_robot_bringup cubic_doggo.mujoco.with_lifecycle.launch.py

To launch on Gazebo,

    # vim CubicDoggo_06Z/src/my_robot_bringup/launch/cubic_doggo.gazebo.with_lifecycle.launch.py
    ## echoose: xecutable="cubic_doggo_lifecycle_onnx",
    ros2 launch my_robot_bringup cubic_doggo.gazebo.with_lifecycle.launch.py

To launch on the real robot,

    # vim CubicDoggo_06Z/src/my_robot_bringup/launch/cubic_doggo.with_lifecycle.launch.py
    ## choose: executable="cubic_doggo_lifecycle_onnx",
    ros2 launch my_robot_bringup cubic_doggo.with_lifecycle.launch.py

## References:

- CFD Intech, FreeCAD Tutorial | Exercise 6: How to Calculate Moment of Inertia of Model and Paste to Spreadsheet (<a href="https://www.youtube.com/watch?v=h6S0lKXxD3s">YouTube</a>)
- Edan Meyer | Proximal Policy Optimization (PPO) Explained ([YouTube](https://www.youtube.com/watch?v=HrapVFNBN64))

## Acknowledgements

- Some utility programs are adapted from the ROBOTIS DYNAMIXEL [Workbench examples](https://github.com/ROBOTIS-GIT/dynamixel-workbench/tree/main/dynamixel_workbench_toolbox/examples/sr) and [U2D2 Controller CAD](https://en.robotis.com/service/downloadpage.php?ca_id=70f0#). These files remain licensed under the Apache License 2.0. Modifications are documented in the source files.
- Raspberry Pi 5 CAD model sourced from [Printables](https://www.printables.com/model/607854-raspberry-pi-5).
- RPLIDAR A1M8 CAD model provided by [SLAMTEC](https://www.slamtec.com/en/support#rplidar-a-series).
- Forest background used in MuJoCo, "Free Pixel Art Forest" by edermuniz14 from [GameDev Market](https://www.gamedevmarket.net/asset/free-pixel-art-forest). Used under the GameDev Market Pro Licence.
- 8-bit AI-generated music by Retro-BGM-Chan from [Pixabay](https://pixabay.com/users/retro-bgm-chan-55246343/). Used under the [Pixabay License](https://pixabay.com/service/license-summary/)
- 8-bit AI-generated music by Brutaldesign from [Pixabay](https://pixabay.com/users/brutaldesign-52522998). Used under the [Pixabay License](https://pixabay.com/service/license-summary/)
- 8-bit AI-generated music by Psychronic from [Pixabay](https://pixabay.com/users/psychronic-13092015). Used under the [Pixabay License](https://pixabay.com/service/license-summary/)

