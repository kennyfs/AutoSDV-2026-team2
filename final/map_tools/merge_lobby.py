#!/usr/bin/env python3
"""Align a lobby re-recording (GLIM dump) to the leveled main map and replace the lobby.

usage: merge_lobby.py MAIN_RAW_PCD MAIN_FLOOR_Z LOBBY_TRIAL LOBBY_FLOORFIT_JSON OUT_DIR

Both maps leveled. x, y, yaw from 2D wall alignment in the overlap (corridor north of
the lobby + the corner + the first segment), z from the floor there. The main map's
region R (south of the corner: x < RX, y < RY) is replaced by the re-recording's.
"""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from scipy.spatial import cKDTree
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mapviz import read_submaps, read_traj, level_rotation

main_pcd, main_floor, trial, ff, out = sys.argv[1], float(sys.argv[2]), sys.argv[3], sys.argv[4], sys.argv[5]
EXCLUDE = [int(v) for v in sys.argv[6].split(',')] if len(sys.argv) > 6 and sys.argv[6] else []   # submaps to drop
INIT = json.load(open(sys.argv[7])) if len(sys.argv) > 7 else None   # earlier merge.json: search around it
os.makedirs(out, exist_ok=True)
RX, RY = -21.9, -1.0                      # replaced region: x < RX and y < RY
OV = (-26.0, -14.0, -6.0, 4.0)            # overlap used for alignment (x0, x1, y0, y1)
if os.environ.get('OV'):
    OV = tuple(float(v) for v in os.environ['OV'].split(','))
S_GUESS = np.array([-18.0, 1.15])         # where the re-recording started, main frame


def read_pcd(path):
    with open(path, 'rb') as f:
        n = 0
        while True:
            line = f.readline().decode()
            if line.startswith('POINTS'):
                n = int(line.split()[1])
            if line.startswith('DATA'):
                assert 'binary' in line
                break
        a = np.frombuffer(f.read(n * 16), dtype='<f4').reshape(n, 4).astype(float)
    return a[:, :3], a[:, 3]


def write_pcd(path, pts, inten):
    a = np.empty(len(pts), dtype=[('x', '<f4'), ('y', '<f4'), ('z', '<f4'), ('intensity', '<f4')])
    a['x'], a['y'], a['z'], a['intensity'] = pts[:, 0], pts[:, 1], pts[:, 2], inten
    with open(path, 'wb') as f:
        f.write((f'# .PCD v0.7 - Point Cloud Data file format\nVERSION 0.7\nFIELDS x y z intensity\n'
                 f'SIZE 4 4 4 4\nTYPE F F F F\nCOUNT 1 1 1 1\nWIDTH {len(a)}\nHEIGHT 1\n'
                 f'VIEWPOINT 0 0 0 1 0 0 0\nPOINTS {len(a)}\nDATA binary\n').encode())
        f.write(a.tobytes())


def inbox(p, b):
    return (p[:, 0] > b[0]) & (p[:, 0] < b[1]) & (p[:, 1] > b[2]) & (p[:, 1] < b[3])


def floor_mode(z, lo, hi):
    h, e = np.histogram(z[(z > lo) & (z < hi)], bins=np.arange(lo, hi, 0.01))
    k = int(np.argmax(h)); zz = z[np.abs(z - (e[k] + 0.005)) < 0.03]
    return float(np.median(zz))


def vox2d(xy, c=0.05):
    k = np.unique(np.floor(xy / c).astype(np.int64), axis=0)
    return (k + 0.5) * c


Pm, Im = read_pcd(main_pcd)
Pl, Il, Sl, _ = read_submaps(os.path.join(trial, 'glim_dump'))
keep_sub = ~np.isin(Sl, EXCLUDE)
print(f'dropping submaps {EXCLUDE}: {int((~keep_sub).sum())} of {len(Pl)} points')
Pl, Il, Sl = Pl[keep_sub], Il[keep_sub], Sl[keep_sub]
_, trl = read_traj(os.path.join(trial, 'glim_dump'))
R = level_rotation(json.load(open(ff))['normal'])
Pl = Pl @ R.T
trl = trl.copy(); trl[:, 1:4] = trl[:, 1:4] @ R.T
# lobby floor near its own start
jref = len(trl) // 2   # mid-drive pose: inside the kept submaps
near0 = np.hypot(Pl[:, 0] - trl[jref, 1], Pl[:, 1] - trl[jref, 2]) < 2.0
fl_l = floor_mode(Pl[near0, 2], trl[jref, 3] - 1.0, trl[jref, 3] - 0.1)

# 2D wall points (0.15 .. 2.0 m above each map's floor)
wm = (Pm[:, 2] > main_floor + 0.15) & (Pm[:, 2] < main_floor + 2.0) & inbox(Pm, OV)
Wm = vox2d(Pm[wm, :2])
tm = cKDTree(Wm)
wl = (Pl[:, 2] > fl_l + 0.15) & (Pl[:, 2] < fl_l + 2.0)
Wl_all = vox2d(Pl[wl, :2])


def tf2(xy, th, t):
    c, s = np.cos(th), np.sin(th)
    return xy @ np.array([[c, -s], [s, c]]).T + t


def score(th, t, W, d=0.08):
    q = tf2(W, th, t)
    q = q[inbox(q, OV)]
    if len(q) < 200:
        return 0.0, len(q)
    dd, _ = tm.query(q, distance_upper_bound=d)
    return float(np.mean(dd < d)), len(q)


# coarse search: yaw +-12 deg, translation +-1.5 m around the guessed start
t0 = S_GUESS - trl[0, 1:3]
rng = np.random.default_rng(0)
Wl_s = Wl_all[rng.choice(len(Wl_all), min(6000, len(Wl_all)), replace=False)]
best = (-1, None)
land = []
if INIT:
    yaws = np.radians(INIT['yaw_deg'] + np.arange(-6, 6.01, 0.5)); span = np.arange(-1.0, 1.01, 0.05)
    piv = trl[jref, 1:3]; piv_main0 = tf2(piv[None], np.radians(INIT['yaw_deg']), np.array(INIT['t_xy']))[0]
else:
    yaws = np.radians(np.arange(-12, 12.1, 1.0)); span = np.arange(-3.0, 3.01, 0.1)
    piv = trl[0, 1:3]; piv_main0 = S_GUESS
for th in yaws:
    for dx in span:
        for dy in span:
            # rotate about the pivot pose, then translate
            t = piv_main0 + np.array([dx, dy]) - tf2(piv[None], th, 0)[0]
            sc, n = score(th, t, Wl_s, d=0.12)
            land.append((np.degrees(th), dx, dy, sc))
            if sc > best[0]:
                best = (sc, (th, t))
th, t = best[1]
land = np.array(land); np.save(os.path.join(out, 'coarse_landscape.npy'), land)
for k in np.argsort(-land[:, 3])[:8]:
    print('  candidate yaw %.0f dx %.1f dy %.1f score %.3f' % tuple(land[k]))
print(f'coarse: yaw {np.degrees(th):.1f} deg, t {t.round(3)}, inlier {best[0]:.3f}')

# ICP refine (point-to-point 2D, trimmed)
Wl_o = Wl_all
for it in range(40):
    q = tf2(Wl_o, th, t)
    m = inbox(q, OV)
    d, j = tm.query(q[m], distance_upper_bound=0.3)
    ok = np.isfinite(d)
    A, B = Wl_o[m][ok], Wm[j[ok]]
    w = d[ok] < max(0.05, np.percentile(d[ok], 80))
    A, B = A[w], B[w]
    ca, cb = A.mean(0), B.mean(0)
    H = (A - ca).T @ (B - cb)
    U, _, Vt = np.linalg.svd(H)
    Rr = Vt.T @ U.T
    if np.linalg.det(Rr) < 0:
        Vt[1] *= -1; Rr = Vt.T @ U.T
    th_new = np.arctan2(Rr[1, 0], Rr[0, 0]); t_new = cb - Rr @ ca
    conv = abs(th_new - th) < 1e-5 and np.linalg.norm(t_new - t) < 1e-4
    th, t = th_new, t_new
    if conv:
        break
q = tf2(Wl_o, th, t); m = inbox(q, OV)
d, _ = tm.query(q[m], distance_upper_bound=0.5)
fin = {'yaw_deg': float(np.degrees(th)), 't_xy': t.tolist(), 'icp_iters': it + 1,
       'overlap_pts': int(m.sum()), 'inlier_5cm': float(np.mean(d < 0.05)), 'inlier_10cm': float(np.mean(d < 0.10)),
       'median_dist_m': float(np.median(d[np.isfinite(d)]))}

# z: floors in the overlap, both maps
Pl2 = Pl.copy()
Pl2[:, :2] = tf2(Pl[:, :2], th, t)
ovf = (-23.9, -16.0, -1.0, 1.8)   # corridor floor: corner + first segment
zm = floor_mode(Pm[inbox(Pm, ovf), 2], main_floor - 0.3, main_floor + 0.3)
zl = floor_mode(Pl2[inbox(Pl2, ovf), 2], fl_l - 0.3, fl_l + 0.3)
dz = zm - zl
Pl2[:, 2] += dz
fin.update({'floor_main_overlap': zm, 'floor_lobby_overlap_before': zl, 'dz': dz})
print(json.dumps(fin, indent=1))

# lobby floor flatness in the new map: floor under its own trajectory, by region
trx = trl[:, 1:4].copy(); trx[:, :2] = tf2(trx[:, :2], th, t); trx[:, 2] += dz
tree = cKDTree(Pl2[:, :2])
rows = []
for j in range(0, len(trx), 5):
    idx = tree.query_ball_point(trx[j, :2], 0.8)
    if len(idx) < 50:
        continue
    zz = Pl2[idx, 2]
    try:
        rows.append((trx[j, 0], trx[j, 1], floor_mode(zz, trx[j, 2] - 1.0, trx[j, 2] - 0.1)))
    except ValueError:
        pass
rows = np.array(rows)
inl = (rows[:, 0] < -22.3) & (rows[:, 1] < -6.2)
fin['lobby_floor'] = {'n': int(inl.sum()), 'median_minus_main_floor': float(np.median(rows[inl, 2]) - main_floor),
                      'p5': float(np.percentile(rows[inl, 2], 5) - main_floor), 'p95': float(np.percentile(rows[inl, 2], 95) - main_floor)}
fin['corridor_floor'] = {'median_minus_main_floor': float(np.median(rows[~inl, 2]) - main_floor),
                         'p5': float(np.percentile(rows[~inl, 2], 5) - main_floor), 'p95': float(np.percentile(rows[~inl, 2], 95) - main_floor)}
print('lobby floor', fin['lobby_floor'], 'corridor floor', fin['corridor_floor'])

# merge
regm = (Pm[:, 0] < RX) & (Pm[:, 1] < RY)
regl = (Pl2[:, 0] < RX) & (Pl2[:, 1] < RY)
Pout = np.vstack([Pm[~regm], Pl2[regl]]); Iout = np.r_[Im[~regm], Il[regl]]
write_pcd(os.path.join(out, 'raw_merged.pcd'), Pout, Iout)
write_pcd(os.path.join(out, 'raw_lobby_aligned.pcd'), Pl2, Il)
fin.update({'main_removed': int(regm.sum()), 'lobby_added': int(regl.sum()), 'merged_points': int(len(Pout))})
json.dump(fin, open(os.path.join(out, 'merge.json'), 'w'), indent=1)

# pictures: overlay of both maps (wall slice), and the merged lobby
def wall2d(P, fz):
    return P[(P[:, 2] > fz + 0.15) & (P[:, 2] < fz + 2.0), :2]


box = (-28.0, -14.0, -12.5, 4.0)
fig, axs = plt.subplots(1, 2, figsize=(20, 12), dpi=110)
A = wall2d(Pm, main_floor); B = wall2d(Pl2, main_floor)
for ax, title in zip(axs, ('overlay: main map (black) vs aligned re-recording (red)', 'merged map (walls 0.15-2.0 m)')):
    ax.set_xlim(box[0], box[1]); ax.set_ylim(box[2], box[3]); ax.set_aspect('equal'); ax.grid(True, lw=0.3)
    ax.set_title(title)
a = A[inbox(A, box)]; b = B[inbox(B, box)]
axs[0].scatter(a[:, 0], a[:, 1], s=0.2, c='k', lw=0, rasterized=True)
axs[0].scatter(b[:, 0], b[:, 1], s=0.2, c='r', lw=0, alpha=0.5, rasterized=True)
axs[0].plot(trx[:, 0], trx[:, 1], 'b-', lw=0.8)
axs[0].add_patch(plt.Rectangle((box[0], box[2]), RX - box[0], RY - box[2], fill=False, ec='g', lw=1.5, ls='--'))
C = wall2d(Pout, main_floor); c = C[inbox(C, box)]
cell = 0.03
nx, ny = int((box[1] - box[0]) / cell), int((box[3] - box[2]) / cell)
Hh = np.zeros((ny, nx)); np.add.at(Hh, (np.clip(((c[:, 1] - box[2]) / cell).astype(int), 0, ny - 1), np.clip(((c[:, 0] - box[0]) / cell).astype(int), 0, nx - 1)), 1)
axs[1].imshow(np.ma.masked_equal(Hh, 0), origin='lower', extent=[box[0], box[1], box[2], box[3]], cmap='magma_r',
              norm=LogNorm(vmin=1, vmax=max(2, np.percentile(Hh[Hh > 0], 99))), interpolation='nearest')
axs[1].plot(trx[:, 0], trx[:, 1], 'g-', lw=0.6)
fig.tight_layout(); fig.savefig(os.path.join(out, 'merge_overlay.png')); plt.close(fig)

# side view of the lobby region: new vs old
fig, ax = plt.subplots(figsize=(14, 5), dpi=100)
mo = (Pm[:, 0] < -22.3) & (Pm[:, 1] < -6.2) & (Pm[:, 1] > -10.6) & (Pm[:, 0] > -26.3)
mn = (Pl2[:, 0] < -22.3) & (Pl2[:, 1] < -6.2) & (Pl2[:, 1] > -10.6) & (Pl2[:, 0] > -26.3)
ax.scatter(Pm[mo, 0], Pm[mo, 2] - main_floor, s=0.2, c='k', lw=0, alpha=0.4, label='old lobby', rasterized=True)
ax.scatter(Pl2[mn, 0], Pl2[mn, 2] - main_floor, s=0.2, c='r', lw=0, alpha=0.4, label='new lobby', rasterized=True)
ax.set_ylim(-0.4, 1.0); ax.set_xlabel('x [m]'); ax.set_ylabel('z - floor [m]'); ax.grid(True)
ax.set_title('lobby side view (all y in the lobby): floor should be a flat line at 0'); ax.legend(markerscale=20)
fig.tight_layout(); fig.savefig(os.path.join(out, 'lobby_side.png')); plt.close(fig)
print('done')
