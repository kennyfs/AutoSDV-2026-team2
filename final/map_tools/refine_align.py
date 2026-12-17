#!/usr/bin/env python3
"""Refine a 2D alignment (yaw, tx, ty) of the re-recording to the main map by point-to-line ICP.

usage: refine_align.py MAIN_PCD FLOOR_Z TRIAL FLOORFIT_JSON INIT_JSON EXCLUDE OV OUT_JSON
  MAIN_PCD    leveled main map, raw points (level_export.py: raw_level.pcd)
  FLOOR_Z     its floor height (plane_c of its floorfit.json)
  TRIAL       the re-recording's GLIM trial directory (holds glim_dump/)
  FLOORFIT_JSON  the re-recording's floorfit.json (levels it)
  INIT_JSON   start values (yaw_deg, t_xy, dz): merge.json of merge_lobby.py or an earlier align.json
  EXCLUDE     re-recording submaps to leave out, e.g. "0,4,5"
  OV          x0,x1,y0,y1: the overlap used

Main-map wall points (slab floor+0.15..2.0, 3 cm voxels) get a normal from their 0.15 m
neighbourhood; only points on line-like structure (PCA ratio) are used as targets. The
residual is the distance along that normal, so sliding along a wall costs nothing and the
along-corridor position comes only from the structures that constrain it (pillar faces, the
corner, the notch). Huber weights, 0.4 m correspondence gate.
"""
import json, os, sys
import numpy as np
from scipy.spatial import cKDTree
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mapviz import read_submaps, level_rotation

main_pcd, FLOOR, trial, lff, mj, ex, ov, outj = sys.argv[1:9]
FLOOR = float(FLOOR)
OV = [float(v) for v in ov.split(',')]
fin = json.load(open(mj))
exc = [int(v) for v in ex.split(',') if v]


def read_pcd(path):
    with open(path, 'rb') as f:
        n = 0
        while True:
            line = f.readline().decode()
            if line.startswith('POINTS'):
                n = int(line.split()[1])
            if line.startswith('DATA'):
                break
        return np.frombuffer(f.read(n * 16), dtype='<f4').reshape(n, 4)[:, :3].astype(float)


def slab_xy(P, box):
    m = (P[:, 2] > FLOOR + 0.15) & (P[:, 2] < FLOOR + 2.0)
    m &= (P[:, 0] > box[0]) & (P[:, 0] < box[1]) & (P[:, 1] > box[2]) & (P[:, 1] < box[3])
    xy = P[m, :2]
    k = np.unique(np.floor(xy / 0.03).astype(np.int64), axis=0)
    return (k + 0.5) * 0.03


def rot(th):
    c, s = np.cos(th), np.sin(th)
    return np.array([[c, -s], [s, c]])


pad = [OV[0] - 0.5, OV[1] + 0.5, OV[2] - 0.5, OV[3] + 0.5]
M = slab_xy(read_pcd(main_pcd), pad)
tm = cKDTree(M)
# normals and line-likeness
nbr = tm.query_ball_point(M, 0.30)
N = np.zeros_like(M); lin = np.zeros(len(M))
for i, idx in enumerate(nbr):
    if len(idx) < 6:
        continue
    Q = M[idx] - M[idx].mean(0)
    w, v = np.linalg.eigh(Q.T @ Q)
    N[i] = v[:, 0]; lin[i] = 1 - w[0] / max(w[1], 1e-12)
good_t = lin > 0.75

P0, _, S0, _ = read_submaps(os.path.join(trial, 'glim_dump'))
Rl = level_rotation(json.load(open(lff))['normal'])
P0 = (P0 @ Rl.T)[~np.isin(S0, exc)]
P0[:, 2] += fin['dz']
L = slab_xy(P0, [-60, 60, -60, 60])   # in the re-recording's leveled frame (before yaw/t)

th = np.radians(fin['yaw_deg']); t = np.array(fin['t_xy'], float)
print(f'main targets {len(M)}, line-like {good_t.sum()}, re-recording pts {len(L)}', flush=True)
hist = []
for it in range(60):
    X = L @ rot(th).T + t
    m = (X[:, 0] > OV[0]) & (X[:, 0] < OV[1]) & (X[:, 1] > OV[2]) & (X[:, 1] < OV[3])
    d, j = tm.query(X[m], distance_upper_bound=0.4)
    ok = np.isfinite(d)
    j = j[ok]; ok2 = good_t[j]
    src = L[m][ok][ok2]; dst = M[j[ok2]]; n = N[j[ok2]]
    Xs = X[m][ok][ok2]
    if it == 0:
        print(f'in box {m.sum()}, gated {ok.sum()}, line-like pairs {ok2.sum()}', flush=True)
    r = np.sum((Xs - dst) * n, axis=1)
    # Huber
    k = 0.05
    w = np.where(np.abs(r) <= k, 1.0, k / np.abs(r))
    # linearise: X = R(th) src + t ; dX/dth = R(th) [-y, x]
    dXdth = (rot(th) @ np.stack([-src[:, 1], src[:, 0]])).T
    J = np.stack([np.sum(dXdth * n, 1), n[:, 0], n[:, 1]], 1)
    H = (J * w[:, None]).T @ J; g = (J * w[:, None]).T @ r
    dx = -np.linalg.solve(H + 1e-9 * np.eye(3), g)
    th += dx[0]; t += dx[1:]
    hist.append((it, float(np.sqrt(np.average(r ** 2, weights=w))), len(r)))
    if np.abs(dx).max() < 1e-6:
        break
# report per-direction information: how well x, y, yaw are constrained
ev = np.linalg.eigvalsh(H)
X = L @ rot(th).T + t
m = (X[:, 0] > OV[0]) & (X[:, 0] < OV[1]) & (X[:, 1] > OV[2]) & (X[:, 1] < OV[3])
d, j = tm.query(X[m], distance_upper_bound=0.5)
res = dict(fin)
res.update({'yaw_deg': float(np.degrees(th)), 't_xy': t.tolist(), 'refine': 'point-to-line ICP',
            'refine_iters': it + 1, 'refine_wrms_m': hist[-1][1], 'refine_pairs': hist[-1][2],
            'H_diag(yaw,x,y)': np.diag(H).round(1).tolist(), 'H_eig': ev.round(1).tolist(),
            'inlier_3cm': float(np.mean(d < 0.03)), 'inlier_5cm': float(np.mean(d < 0.05)),
            'inlier_10cm': float(np.mean(d < 0.10)), 'median_dist_m': float(np.median(d[np.isfinite(d)])),
            'exclude_submaps': exc, 'overlap_box': OV})
json.dump(res, open(outj, 'w'), indent=1)
print(json.dumps({k: res[k] for k in ('yaw_deg', 't_xy', 'refine_iters', 'refine_wrms_m', 'refine_pairs',
                                       'H_diag(yaw,x,y)', 'inlier_3cm', 'inlier_5cm', 'inlier_10cm', 'median_dist_m')}, indent=1))
