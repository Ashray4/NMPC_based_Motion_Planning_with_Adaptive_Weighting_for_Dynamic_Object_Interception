#!/bin/bash

LOAD_CAMERA_BRINGUP="${1:-false}"
SIMULATION="${2:-false}"
tmux new-session -d -s visual_system

bash camera.sh "$LOAD_CAMERA_BRINGUP"

read -r -p "Launch client (y) or live_predition(N)? [y/N] " response
if [[ "$response" =~ ^([yY][eE][sS]|[yY])$ ]]
then
    
    bash kalman_filter_client.sh $2
else
    bash live_kalman_filter_prediction.sh
fi