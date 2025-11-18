#!/bin/bash

#Script to return to home pose for the robots

cd ~/checkout/franka_simul_ws/misc_ws/generate_motion/build
echo "Press Enter to move right robot to home pose" 
./generate_motion_start_position_Right 172.16.0.2
echo "Press Enter to move left robot to home pose" 
./generate_motion_start_position_Right 172.16.1.2
