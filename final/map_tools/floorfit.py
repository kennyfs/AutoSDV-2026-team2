#!/usr/bin/env python3
"""Local floor under each trajectory pose -> plane fit, non-planarity, sensor height.

usage: floorfit.py TRIAL_DIR OUT_DIR
"""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mapviz import read_submaps, read_traj

trial, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
P, I, S, origins = read_submaps(os.path.join(trial, 'glim_dump'))
_, tr = read_traj(os.path.join(trial, 'glim_dump'))
tt = tr[:, 0] - tr[0, 0]
seg = np.r_[0, np.cumsum(np.linalg.norm(np.diff(tr[:, 1:4], axis=0), axis=1))]
tree = cKDTree(P[:, :2])
rows = []
nxt = 0
for j in range(len(tr)):
    if seg[j] < nxt:
        continue
    nxt = seg[j] + 0.5
    x, y, z = tr[j, 1:4]
    idx = np.array(tree.query_ball_point([x, y], 1.0))
    if len(idx) < 50:
        continue
    zz = P[idx, 2]
    zz = zz[(zz > z - 1.0) & (zz < z - 0.1)]
    if len(zz) < 50:
        continue
    h, e = np.histogram(zz, bins=np.arange(z - 1.0, z - 0.1, 0.01))
    k = int(np.argmax(h))
    band = zz[np.abs(zz - (e[k] + 0.005)) < 0.04]
    fz = float(np.median(band))
    rows.append((seg[j], tt[j], x, y, z, fz, len(band)))
R = np.array(rows)
A = np.c_[R[:, 2], R[:, 3], np.ones(len(R))]
coef, *_ = np.linalg.lstsq(A, R[:, 5], rcond=None)
res = R[:, 5] - A @ coef
# robust refit
m = np.abs(res) < 3 * np.median(np.abs(res)) + 0.02
coef, *_ = np.linalg.lstsq(A[m], R[m, 5], rcond=None)
res = R[:, 5] - A @ coef
n = np.array([-coef[0], -coef[1], 1.0]); n /= np.linalg.norm(n)
tilt = float(np.degrees(np.arccos(n[2])))
hgt = R[:, 4] - R[:, 5]
rep = {'samples': len(R), 'plane_dz_dx': float(coef[0]), 'plane_dz_dy': float(coef[1]), 'plane_c': float(coef[2]),
       'normal': n.tolist(), 'tilt_deg': tilt,
       'tilt_dir_deg': float(np.degrees(np.arctan2(coef[1], coef[0]))),
       'raw_floor_range_m': float(R[:, 5].max() - R[:, 5].min()),
       'resid_std_m': float(res.std()), 'resid_p95_abs_m': float(np.percentile(np.abs(res), 95)),
       'resid_max_abs_m': float(np.abs(res).max()),
       'sensor_height': {'median': float(np.median(hgt)), 'p5': float(np.percentile(hgt, 5)), 'p95': float(np.percentile(hgt, 95))}}
print(json.dumps(rep, indent=1))
json.dump(rep, open(os.path.join(out, 'floorfit.json'), 'w'), indent=1)
np.save(os.path.join(out, 'floor_samples.npy'), R)
fig, axs = plt.subplots(3, 1, figsize=(14, 10), dpi=100)
axs[0].plot(R[:, 0], R[:, 5], 'b.-', ms=2, label='local floor z (raw map)')
axs[0].plot(R[:, 0], A @ coef, 'k--', lw=0.8, label=f'plane fit, tilt {tilt:.2f} deg')
axs[0].set_ylabel('z [m]'); axs[0].legend(); axs[0].grid(True)
axs[0].set_title('floor under the car along the drive (raw GLIM map)')
axs[1].plot(R[:, 0], res * 100, 'r.-', ms=2)
axs[1].set_ylabel('floor - plane [cm]'); axs[1].grid(True)
axs[1].set_title(f'non-planarity after removing the tilt: std {res.std()*100:.1f} cm, |p95| {np.percentile(np.abs(res),95)*100:.1f} cm')
axs[2].plot(R[:, 0], hgt, 'g.-', ms=2)
axs[2].set_ylabel('sensor - floor [m]'); axs[2].set_xlabel('distance driven [m]'); axs[2].grid(True)
axs[2].set_title('LiDAR height above the local floor (should be constant)')
for ax in axs:
    for t_ in (0,):
        pass
fig.tight_layout(); fig.savefig(os.path.join(out, 'floor_profile.png')); plt.close(fig)
