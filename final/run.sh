#!/bin/bash
# Final project: launch Autoware on final/map for Team 2 (car_b).
# Mirrors lab3/run.sh with map_path pointed at final/map. Extra KEY:=VALUE
# arguments are forwarded to play_launch (e.g. `final/run.sh use_speed_limit:=false`).
# speed_limit.yaml defaults to 10.8 km/h (3.0 m/s) for Challenge 4 while Segments 1-3
# and the speed bump remain capped at 3.6 km/h (1.0 m/s) by their lanelet speed_limit tags.
set -e
cd "$(git rev-parse --show-toplevel)"
cfg=$PWD/src/lab/autosdv_lab3/config
if [ -n "$DISPLAY" ]; then rviz=true; else rviz=false; fi
play_launch launch autosdv_launch autosdv.launch.yaml \
    vehicle_id:=car_b \
    sensor_calibration_dir:=$PWD/final/sensor_kit_car_b \
    map_path:=$PWD/final/map \
    use_gnss:=false \
    use_ntrip:=false \
    pose_source:=cuda_ndt \
    ndt_param_file:=$cfg/ndt_indoor_builtin.param.yaml \
    cuda_ndt_param_file:=$cfg/ndt_indoor_builtin.param.yaml \
    ndt_voxel_grid_param_file:=$cfg/localization/voxel_grid_robin_w.param.yaml \
    ndt_random_downsample_param_file:=$cfg/localization/random_downsample_robin_w.param.yaml \
    pointcloud_map_filter_param_path:=$cfg/pointcloud_map_filter_indoor.param.yaml \
    planning_profile:=rc \
    use_speed_limit:=true \
    speed_limit_config:=$PWD/src/planning/autosdv_speed_limit/config/speed_limit.yaml \
    rviz:=$rviz \
    rviz_respawn:=true \
    "$@"
