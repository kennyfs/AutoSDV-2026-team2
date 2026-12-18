#!/bin/bash
# Final project: practise the corridor mission in the RC planning simulator on final/map.
# Extra KEY:=VALUE arguments are forwarded to play_launch (e.g. `final/psim.sh rviz:=false`).
set -e
cd "$(git rev-parse --show-toplevel)"
play_launch launch autosdv_lab3 lab3_planning_sim.launch.xml \
    map_path:=$PWD/final/map \
    "$@"
