# MTK 5F corridor map (final project)

| file | what |
|------|------|
| `pointcloud_map.pcd` | GLIM map, people removed, 0.1 m voxel centroids, binary `x y z intensity`, 367 134 points |
| `map_projector_info.yaml` | `projector_type: Local` |

Built by `final/map_tools/run_all.sh` (see its README) from two recordings of 2026-12-17:
the whole floor (`rosbag2_2026_12_17-12_15_39`) and a re-recording of the elevator lobby
(`rosbag2_2026_12_17-13_02_31`), which replaces the main map south of x = -21.9, y = -1.0.

## Frame

The main recording's GLIM frame, leveled: origin at the start (the IMU at rest), z up, the
floor at z = -0.096 m (±5 cm over the whole floor, ±2 cm in the lobby). A lanelet map for
this point cloud has to be drawn in this frame; the Lab 3 lanelet (`lab3/map/`) is in another.

## Things to know when drawing the lanelet map

- **Floor bump** (a threshold strip, probably of the fire door) in the top corridor at
  **x = -12.35 m** (±5 cm), straight across the corridor from the south wall (y ≈ 24.8) to the
  north wall (y ≈ 27.15), 0.25 m west of where both walls step back (x ≈ -12.1). The car hits
  it hard (42-46 m/s² spikes in the IMU on both passes). It is hard to see in this voxel map
  (+1 cm); the raw points show it as a 5 cm wide, 1-2 cm high, low-intensity line.
- **Corridor length to the lobby is uncertain by 0.3 m.** From the corner pillar's south face
  to the lobby's north wall the main recording measured 8.20 m and the re-recording 7.93 m;
  this map uses the re-recording's 7.93 m, anchored at the corner. A tape measurement would
  settle it.
- Objects seen only through doors and glass (rooms east and north of the loop) were left in
  the map; only objects within 2 m of the driven path were judged and removed.
