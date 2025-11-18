#!/bin/bash
#add the general purpose changes of files

tmux new-session -d -s dual_mpc_simulation

tmux split-window -v -t dual_mpc_simulation
tmux send-keys -t dual_mpc_simulation "ce mas_ws; cdcol; cd src/dual_mpc_planner/dual_arm_mpc_formulation" C-m
tmux send-keys -t dual_mpc_simulation "python3 plot_param.py" C-m
sleep 2

tmux attach -t dual_mpc_simulation
