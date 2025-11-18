#!/bin/bash
set -euo pipefail

SESSION=ball_catching_dual_robot_simulation

tmux new-session -d -s "$SESSION"

# 1) Launch sim
tmux send-keys -t "$SESSION" 'ce franka_simul_ws' C-m
tmux send-keys -t "$SESSION" 'ros2 launch franka_bringup dual_franka_sim.launch.py' C-m
sleep 2

# 2) MPC action
tmux split-window -v -t "$SESSION"
tmux send-keys -t "$SESSION" 'ce dual_franka_ws; cdcol; cd src/dual_mpc_planner/dual_arm_mpc_formulation; source /opt/ros/humble/setup.bash; python3 dual_mpc_action.py' C-m
sleep 2

# 3) Live node
tmux split-window -v -t "$SESSION"
tmux send-keys -t "$SESSION" 'ce dual_franka_ws; cdcol; cd src/dual_mpc_planner/dual_arm_mpc_formulation; source /opt/ros/humble/setup.bash; python3 mpc_live_node.py True' C-m
sleep 2


tmux attach -t "$SESSION"
