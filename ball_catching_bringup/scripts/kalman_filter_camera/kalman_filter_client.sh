#!/bin/bash
SIMULATION="${1:-false}"
tmux new-session -d -s kalman_filter_client

#launch action client
tmux split-window -h -t kalman_filter_client
if [[ "$SIMULATION" == "true" ]]; then
    tmux send-keys -t kalman_filter_client "ce dual_franka_ws; cdcol; cd src/dual_mpc_planner/kalman_filter/kalman_filter_bringup ; source /opt/ros/humble/setup.bash ;python3 kalman_filter_action_client_3_time_based.py --ros-args -p m_arm_id_l:=mj_left -p m_arm_id_r:=mj_right " C-m
else
    tmux send-keys -t kalman_filter_client "ce dual_franka_ws; cdcol; cd src/dual_mpc_planner/kalman_filter/kalman_filter_bringup ; source /opt/ros/humble/setup.bash ;python3 kalman_filter_action_client_3_time_based.py --ros-args -p m_arm_id_l:=left -p m_arm_id_r:=right " C-m
fi



tmux attach -t kalman_filter_client