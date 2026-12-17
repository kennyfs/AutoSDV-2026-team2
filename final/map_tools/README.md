# Map tools (final project)

The scripts that made `final/map/pointcloud_map.pcd` from two GLIM dumps. `run_all.sh WORK_DIR`
runs them in order with the parameters that were used; WORK_DIR must hold `v1/glim_dump` (the
whole floor) and `lobby1/glim_dump` (the lobby re-recording). They need numpy, scipy and
matplotlib (`uv run --with numpy --with scipy --with matplotlib python ...` is the default).
A run takes about 3 minutes on a laptop and reproduces the committed PCD byte for byte.

## The GLIM runs

Both dumps come from `glim_rosbag` with the configuration `lab3_map` writes (the shipped
`robin_w_ready` with the car's `T_lidar_imu`), kept with `--keep-dump`:

- whole floor: `rosbag2_2026_12_17-12_15_39`, the whole bag;
- lobby: `rosbag2_2026_12_17-13_02_31` with `-p playback_duration:=150.0`, because the car was
  carried away by hand from 161 s.

## Steps

| step | script | result |
|------|--------|--------|
| level | `floorfit.py`, `level_export.py` | both maps tilt 2.7° the same way (dir 135°): a LiDAR-IMU extrinsic pitch error, not drift. Correcting the extrinsic warped the map, so each map is rotated rigidly so its floor plane is level (residual ±5 cm main, ±2 cm lobby). |
| align | `merge_lobby.py`, `refine_align.py` | the lobby re-recording onto the main map: coarse grid search + ICP, then point-to-line ICP on the corner walls. Its submap 0 (start to corner) drifted ~1.5 m and submaps 4-5 bend ~3.5° at the corner, so only submaps 1-3 are used. Result: yaw 0.67°, t (-18.167, 2.713), dz 0.018 m, 93% of wall points within 5 cm. |
| merge | `people.py` | main map outside x < -21.9 & y < -1.0, re-recording inside. |
| people | `people.py`, `people_cluster.py` | ray casting: an object the rays of other submaps went through is transient. 33 clusters, 38 127 raw points (0.8%) removed; rules in `people_cluster.py`'s docstring. |
| write | `people_export.py`, `voxel_pcd.py` | raw merged clouds with and without people; 0.1 m voxel centroids (like `pcl_voxel_grid`), binary PCD. |
| review | `final_views.py`, `people_sheet.py`, `mapviz.py` | overview, before/after crops, one panel per removed cluster; `mapviz.py` also renders a dump's top, side and floor views. |

`mapviz.py` holds the shared readers (`read_submaps`, `level_rotation`).

## Known limits

- The corridor from the corner to the lobby is 8.20 m in the main recording and 7.93 m in the
  re-recording; the map uses 7.93 m. The difference cannot be fixed by a rigid transform.
- The boxes in `level_export.py` and the keep region in `run_all.sh` are for this map only.
- The lobby was recorded once, so its people cannot be found by time; none were seen there.
