#!/bin/bash
#add the launching things for the camera later

tmux new-session -d -s live_kalman_filter_prediction

tmux split-window -h -t live_kalman_filter_prediction
tmux send-keys -t live_kalman_filter_prediction "ce dual_franka_ws; cdcol; cd src/dual_mpc_planner/kalman_filter/kalman_filter_bringup ; source /opt/ros/humble/setup.bash ;python3 live_kalman_prediction_2.py" C-m

