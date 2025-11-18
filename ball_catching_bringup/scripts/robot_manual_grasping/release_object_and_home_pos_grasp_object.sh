#!/bin/bash

#Script to release the object,then move the robots to home pose and grasp the object again
read -p "Make sure robots are not in any soft limits and press enter"

bash manual_grasp.sh 0.059
bash generate_home_pose.sh
bash manual_grasp.sh 0.049
