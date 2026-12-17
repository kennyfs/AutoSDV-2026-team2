"""Contact sheet: for each transient cluster, top view (4x4 m) and side view, kept points grey, removed red.
usage: people_sheet.py STATS_DIR CLUSTER_DIR OUT_PNG [min_points]"""
import json, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
st, cd, out = sys.argv[1:4]; minp = int(sys.argv[4]) if len(sys.argv) > 4 else 30
P = np.load(f'{st}/P_all.npy'); K = np.load(f'{st}/KEEP_all.npy'); rm = np.load(f'{cd}/remove.npy')
F = -0.096   # floor z of this map (floorfit.json plane_c of the main map)
cl = sorted([c for c in json.load(open(f'{cd}/clusters.json')) if c['transient'] and c.get('points', 0) >= minp], key=lambda c: -c['points'])
n = len(cl); cols = 4; rows = (n + cols - 1) // cols
fig, axs = plt.subplots(rows * 2, cols, figsize=(cols * 4.2, rows * 6.4), dpi=80, gridspec_kw={'height_ratios': [4, 2.2] * rows})
axs = np.atleast_2d(axs)
rng = np.random.default_rng(0)
for i, c in enumerate(cl):
    r, k = divmod(i, cols)
    cx, cy = c['center'][:2]
    m = K & (np.abs(P[:, 0] - cx) < 2.2) & (np.abs(P[:, 1] - cy) < 2.2)
    keep = m & ~rm; red = m & rm
    ks = keep & (P[:, 2] > F + 0.06) & (P[:, 2] < F + 2.0)
    sub = ks & (rng.random(len(P)) < min(1, 40000 / max(ks.sum(), 1)))
    a = axs[2 * r, k]
    a.scatter(P[sub, 0], P[sub, 1], s=0.3, c='0.45', lw=0)
    a.scatter(P[red, 0], P[red, 1], s=0.5, c='red', lw=0)
    a.set_xlim(cx - 2, cx + 2); a.set_ylim(cy - 2, cy + 2); a.set_aspect('equal')
    a.set_title(f"#{c['id']} ({cx:.1f},{cy:.1f}) {c['points']} pts\nseen {c.get('seen_s')} s, ff {c['free_frac']}", fontsize=8)
    a.tick_params(labelsize=6)
    # side view along the cluster's longer horizontal axis, within +-0.6 m across
    ax_ = 0 if c['extent'][0] >= c['extent'][1] else 1
    other = 1 - ax_
    sm = m & (np.abs(P[:, other] - c['center'][other]) < max(0.6, c['extent'][other] / 2 + 0.2))
    b = axs[2 * r + 1, k]
    ss = sm & ~rm & (rng.random(len(P)) < 0.5)
    b.scatter(P[ss, ax_], P[ss, 2] - F, s=0.3, c='0.45', lw=0)
    b.scatter(P[sm & rm, ax_], P[sm & rm, 2] - F, s=0.5, c='red', lw=0)
    b.set_xlim(c['center'][ax_] - 2, c['center'][ax_] + 2); b.set_ylim(-0.2, 3.3); b.set_aspect('equal')
    b.set_xlabel('xy'[ax_] + ' (m)', fontsize=7); b.set_ylabel('z above floor', fontsize=7); b.tick_params(labelsize=6)
for j in range(n, rows * cols):
    r, k = divmod(j, cols); axs[2 * r, k].axis('off'); axs[2 * r + 1, k].axis('off')
fig.tight_layout(); fig.savefig(out)
print(n, 'clusters drawn')
