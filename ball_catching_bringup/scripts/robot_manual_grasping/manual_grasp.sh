#!/bin/bash

#Script to grasp the object
if [ -z "$1" ]
  then
    echo "No grasping width given"
    exit 1
fi
echo "Grasping width: $1"
cd ~/checkout/franka_simul_ws/misc_ws/generate_motion/build
read -p "Press Enter to grasp object with right robot" 
./grasp_object 172.16.0.2 0 $1
read -p "Press Enter to grasp object with left robot" 
./grasp_object 172.16.1.2 0 $1
