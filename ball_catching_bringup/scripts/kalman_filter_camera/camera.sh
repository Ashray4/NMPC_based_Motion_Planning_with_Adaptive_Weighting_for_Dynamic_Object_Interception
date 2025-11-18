#!/bin/bash

LOAD_CAMERA_BRINGUP="${1:-true}"
tmux new-session -d -s camera

#launch camera 
tmux split-window -v -t camera
tmux send-keys -t camera "source /opt/ros/humble/setup.bash ; source ~/ros2_ws/install/setup.bash; ros2 launch realsense2_camera rs_launch.py align_depth:=true depth_module.enable_color:=true debug:=true" C-m
sleep 2

#launch detection
tmux split-window -v -t camera
tmux send-keys -t camera "source /opt/ros/humble/setup.bash ; source ~/ros2_ws/install/setup.bash;ros2 param set /camera/camera align_depth.enable true; ros2 run red_object_detector red_object_detector" C-m
sleep 2

if [[ "$LOAD_CAMERA_BRINGUP" == "true" ]]; then
    tmux attach -t camera
fi