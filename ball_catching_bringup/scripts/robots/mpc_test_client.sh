#!/bin/bash
#add the general purpose changes of files

tmux new-session -d -s dual_mpc_robot_client

#launch action client
tmux split-window -h -t dual_mpc_robot_client
tmux send-keys -t dual_mpc_robot_client "ce dual_franka_ws; cdcol; cd src/dual_mpc_planner/dual_arm_mpc_formulation ; source /opt/ros/humble/setup.bash ;python3 plot_param.py" C-m

tmux attach -t dual_mpc_robot_client