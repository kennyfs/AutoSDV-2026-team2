#!/usr/bin/env python3
"""Level a GLIM dump (floorfit normal) and write raw x y z intensity PCDs, with and without
two hand-picked person ghosts removed.  usage: level_export.py TRIAL FLOORFIT_JSON OUT_DIR FLOOR_Z

Only the alignment uses these files (merge_lobby.py takes raw_level_clean.pcd, refine_align.py
raw_level.pcd); the boxes are for this map only. The final map's people are removed by people*.py."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import json
from mapviz import read_submaps, level_rotation

trial, ff, out, floor = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4])
os.makedirs(out, exist_ok=True)
P, I, S, _ = read_submaps(os.path.join(trial, 'glim_dump'))
R = level_rotation(json.load(open(ff))['normal'])
P = P @ R.T
# person ghosts seen in the leveled renders (x0, x1, y0, y1), above the floor, below 2 m;
# the boxes stop short of the corridor walls (y = -1.05 at the start, -0.9 at the corner)
BOXES = {'start_people': (-3.6, -1.3, -0.92, 1.2), 'corner_person': (-19.9, -18.4, -0.75, 0.95)}
zb = (P[:, 2] > floor + 0.05) & (P[:, 2] < floor + 2.0)
ghost = np.zeros(len(P), bool)
for name, (x0, x1, y0, y1) in BOXES.items():
    m = zb & (P[:, 0] > x0) & (P[:, 0] < x1) & (P[:, 1] > y0) & (P[:, 1] < y1)
    print(f'{name}: {m.sum()} points removed')
    ghost |= m


def write(path, pts, inten):
    a = np.empty(len(pts), dtype=[('x', '<f4'), ('y', '<f4'), ('z', '<f4'), ('intensity', '<f4')])
    a['x'], a['y'], a['z'], a['intensity'] = pts[:, 0], pts[:, 1], pts[:, 2], inten
    with open(path, 'wb') as f:
        f.write((f'# .PCD v0.7 - Point Cloud Data file format\nVERSION 0.7\nFIELDS x y z intensity\n'
                 f'SIZE 4 4 4 4\nTYPE F F F F\nCOUNT 1 1 1 1\nWIDTH {len(a)}\nHEIGHT 1\n'
                 f'VIEWPOINT 0 0 0 1 0 0 0\nPOINTS {len(a)}\nDATA binary\n').encode())
        f.write(a.tobytes())


write(os.path.join(out, 'raw_level.pcd'), P, I)
write(os.path.join(out, 'raw_level_clean.pcd'), P[~ghost], I[~ghost])
np.savetxt(os.path.join(out, 'level_rotation.txt'), R, fmt='%.9f', header='R applied to GLIM world points: p_level = R p_glim (about the origin)')
print('points', len(P), 'kept clean', int((~ghost).sum()))
