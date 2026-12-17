#!/bin/bash
# Rebuild final/map/pointcloud_map.pcd from the two GLIM dumps, step by step, exactly as it was made.
# Usage: final/map_tools/run_all.sh WORK_DIR
#   WORK_DIR/v1/glim_dump      GLIM dump of the whole-floor recording (rosbag2_2026_12_17-12_15_39)
#   WORK_DIR/lobby1/glim_dump  GLIM dump of the lobby re-recording (rosbag2_2026_12_17-13_02_31, first 150 s)
# Everything else is written into WORK_DIR. Needs numpy, scipy, matplotlib (PY overrides the interpreter).
set -euo pipefail
T=$(cd "$(dirname "$0")" && pwd)
W=$1
PY=${PY:-"uv run -q --with numpy --with scipy --with matplotlib python"}
FLOOR=-0.096   # floor z of the leveled main map (its floorfit.json plane_c, rounded)
cd "$W"

# 1. level both maps: floor plane under the driven path -> normal -> rotation onto +z
$PY "$T/floorfit.py" v1 v1
$PY "$T/floorfit.py" lobby1 lobby1/viz
$PY "$T/level_export.py" v1 v1/floorfit.json v1 $FLOOR

# 2. place the lobby re-recording on the main map (coarse search + ICP, then point-to-line ICP).
#    Submap 0 of the re-recording (start -> corner) drifted ~1.5 m, submaps 4-5 bend ~3.5 deg at
#    the corner, so they are left out step by step; the overlap box narrows to the corner.
$PY "$T/merge_lobby.py" v1/raw_level_clean.pcd $FLOOR lobby1 lobby1/viz/floorfit.json merge1
$PY "$T/merge_lobby.py" v1/raw_level_clean.pcd $FLOOR lobby1 lobby1/viz/floorfit.json merge2 0 merge1/merge.json
OV="-24.6,-20.9,-6.0,3.6" $PY "$T/merge_lobby.py" v1/raw_level_clean.pcd $FLOOR lobby1 lobby1/viz/floorfit.json merge4 0,4,5 merge2/merge.json
mkdir -p merge5 merge6
$PY "$T/refine_align.py" v1/raw_level.pcd $FLOOR lobby1 lobby1/viz/floorfit.json merge4/merge.json 0,4,5 -24.6,-20.6,-6.0,3.6 merge5/align.json
$PY "$T/refine_align.py" v1/raw_level.pcd $FLOOR lobby1 lobby1/viz/floorfit.json merge5/align.json 0,4,5 -24.6,-20.6,-4.5,3.6 merge6/align.json

# 3. merge (main map outside x < -21.9 & y < -1.0, the re-recording inside) and count, per voxel,
#    which submaps saw it occupied and which saw through it
$PY - <<EOF
import json
a = json.load(open('merge6/align.json'))
cfg = {"floor_z": $FLOOR, "R": [-21.9, -1.0], "box": [-33, 12.5, -13, 35],
       "sources": [
         {"name": "main", "dump": "v1/glim_dump", "level_normal_json": "v1/floorfit.json", "keep": "not_R"},
         {"name": "lobby", "dump": "lobby1/glim_dump", "level_normal_json": "lobby1/viz/floorfit.json",
          "yaw_deg": a['yaw_deg'], "t_xy": a['t_xy'], "dz": a['dz'], "keep": "R", "exclude_submaps": [0, 4, 5]}]}
json.dump(cfg, open('people_all.json', 'w'), indent=1)
EOF
$PY "$T/people.py" people_all.json people_all

# 4. decide what is a person, remove it, write 0.1 m voxel maps with and without the people.
#    The keep region is a glass wall at the top-right U-turn.
$PY "$T/people_cluster.py" people_all people_final --keep-region=2.5,9.0,25.8,27.8
mkdir -p final
$PY "$T/people_export.py" people_all people_final final
$PY "$T/voxel_pcd.py" final/raw_cleaned.pcd final/pointcloud_map.pcd 0.1
$PY "$T/voxel_pcd.py" final/raw_uncleaned.pcd final/pointcloud_map.uncleaned.pcd 0.1

# 5. pictures to review: overview, before/after crops, one panel per removed cluster
$PY "$T/final_views.py" final/pointcloud_map.uncleaned.pcd final/pointcloud_map.pcd final
$PY "$T/people_sheet.py" people_all people_final people_final/sheet.png 1
echo "done: $W/final/pointcloud_map.pcd"
