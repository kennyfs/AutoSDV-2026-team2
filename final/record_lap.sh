#!/bin/bash
# Final project: record a run for grading into final/bags/rosbag2_<date>-<time>:
# the sensors, the speed, the control output, NDT's pose and scores (NVTL), the car's
# path, the plan and the operation mode. Start it after final/run.sh is up and 2D Pose
# Estimate is set, before final/mission_sequencer.py; once the car has stopped, Ctrl-C
# here first, then final/run.sh (stopping the stack first cuts the bag's end).
cd "$(git rev-parse --show-toplevel)" && mkdir -p final/bags && cd final/bags
ros2 bag record $(cat ../../src/lab/autosdv_lab3/config/record/run_topics.txt)
