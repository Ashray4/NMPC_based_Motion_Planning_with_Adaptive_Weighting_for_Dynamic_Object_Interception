#!/bin/bash
#add the general purpose changes of files

tmux new-session -d -s ball_catching_dual_robot

#launch and connect to robot
tmux send-keys -t ball_catching_dual_robot "ce franka_simul_ws" C-m
tmux send-keys -t ball_catching_dual_robot "ros2 launch franka_bringup dual_franka.launch.py robot_ip_1:=172.16.0.2 robot_ip_2:=172.16.1.2 arm_id_1:=right arm_id_2:=left" C-m
sleep 2

# 2) MPC action and service for collision behavior
tmux split-window -v -t ball_catching_dual_robot
tmux send-keys -t ball_catching_dual_robot "ce franka_simul_ws; ros2 service call /right_param_service_server/set_full_collision_behavior franka_msgs/srv/SetFullCollisionBehavior \"{lower_torque_thresholds_acceleration: [100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0], upper_torque_thresholds_acceleration: [100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0], lower_torque_thresholds_nominal: [100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0], upper_torque_thresholds_nominal: [100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0], lower_force_thresholds_acceleration: [100.0, 100.0, 100.0, 100.0, 100.0, 100.0], upper_force_thresholds_acceleration: [100.0, 100.0, 100.0, 100.0, 100.0, 100.0], lower_force_thresholds_nominal: [100.0, 100.0, 100.0, 100.0, 100.0, 100.0], upper_force_thresholds_nominal: [100.0, 100.0, 100.0, 100.0, 100.0, 100.0]}\"" C-m
tmux send-keys -t ball_catching_dual_robot "ce franka_simul_ws; ros2 service call /left_param_service_server/set_full_collision_behavior franka_msgs/srv/SetFullCollisionBehavior \"{lower_torque_thresholds_acceleration: [100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0], upper_torque_thresholds_acceleration: [100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0], lower_torque_thresholds_nominal: [100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0], upper_torque_thresholds_nominal: [100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0], lower_force_thresholds_acceleration: [100.0, 100.0, 100.0, 100.0, 100.0, 100.0], upper_force_thresholds_acceleration: [100.0, 100.0, 100.0, 100.0, 100.0, 100.0], lower_force_thresholds_nominal: [100.0, 100.0, 100.0, 100.0, 100.0, 100.0], upper_force_thresholds_nominal: [100.0, 100.0, 100.0, 100.0, 100.0, 100.0]}\"" C-m
tmux send-keys -t ball_catching_dual_robot "ce dual_franka_ws; cdcol; cd src/dual_mpc_planner/dual_arm_mpc_formulation ; source /opt/ros/humble/setup.bash ; python3 dual_mpc_action.py " C-m
sleep 2

# 3) Live node 
tmux split-window -v -t ball_catching_dual_robot
tmux send-keys -t ball_catching_dual_robot "ce dual_franka_ws; cdcol; cd src/dual_mpc_planner/dual_arm_mpc_formulation ; source /opt/ros/humble/setup.bash ; python3 mpc_live_node.py --ros-args -p m_arm_id_l:=left -p m_arm_id_r:=right" C-m
sleep 2


tmux attach -t ball_catching_dual_robot
