#!/usr/bin/env python3
"""Decide which objects in the merged map are transient (people), from people.py's statistics.

usage: people_cluster.py STATS_DIR OUT_DIR [--keep-region x0,x1,y0,y1 ...] [options]

Writes OUT_DIR/remove.npy (a mask over STATS_DIR/P_all.npy), clusters.json and transient_all.png.

Candidates are occupied voxels above floor+0.25 m whose column (dilated by one voxel) holds no
map points at floor+2.1..2.6 m: walls and pillars reach there, people do not (the ceiling at
~3 m is left out on purpose). 26-connected clusters of candidates are transient when all hold:
  - footprint at most --max-extent (4 m) on a side and at least 0.2 m across;
  - their 2-voxel outer ring is mostly free of wall columns (<= --ring-max, 0.25), relaxed to
    0.5 when the driven path passes within 0.3 m of the cluster's centre;
  - summed over the cluster, rays saw through it >= --free-frac (0.4) of the time and at
    least --min-free (3) times;
  - a driven path passes within --max-path-dist (2 m): far away, seen through doors and glass,
    the ray counts are unreliable, so those objects stay;
  - not elongated (aspect >= 3.5) when more than 1 m from the path (glass, rails, doors), and
    not inside a --keep-region unless within --path-override (0.8 m) of the path.
A cluster larger than --max-extent is usually people chained to a wall through its fringe. It
is split in space and time: its voxels that are seen through on their own (>= half the time,
>= 2 rays) and occupied within 30 s are linked to neighbours occupied within 30 s of them, and
each piece (>= 10 voxels) is transient when it was occupied within 60 s, at least half of it
was seen through on another pass (> 60 s away), its ring is <= 0.4, rays saw through it at
least half the time and the path passes within 1 m.
Transient clusters then grow (--grow steps of 0.1 m) into neighbouring voxels that are seen
through on their own, are occupied within 30 s of the voxel they grow from and are not in a
wall column. Every map point in a transient voxel's column at floor+0.06..2.0 m is removed.
"""
import argparse, json, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import ndimage

VOX = 0.1


def unkey(k):
    return np.stack([(k >> 42) - 2 ** 20, ((k >> 21) & (2 ** 21 - 1)) - 2 ** 20, (k & (2 ** 21 - 1)) - 2 ** 20], -1)


def vkey(ijk):
    return ((ijk[..., 0] + 2 ** 20) << 42) | ((ijk[..., 1] + 2 ** 20) << 21) | (ijk[..., 2] + 2 ** 20)


ap = argparse.ArgumentParser()
ap.add_argument('stats'); ap.add_argument('out')
ap.add_argument('--free-frac', type=float, default=0.4)
ap.add_argument('--min-free', type=int, default=3)
ap.add_argument('--ring-max', type=float, default=0.25)
ap.add_argument('--box', default='-33,12.5,-13,35')
ap.add_argument('--keep-region', action='append', default=[],
                help='x0,x1,y0,y1 where nothing is removed (e.g. glass partitions)')
ap.add_argument('--max-path-dist', type=float, default=2.0,
                help='only clusters this close to a driven path are removed')
ap.add_argument('--path-override', type=float, default=0.8,
                help='clusters this close to a driven path are removed even in a keep region')
ap.add_argument('--grow', type=int, default=6, help='growth steps (0.1 m each) into wall-adjacent voxels')
ap.add_argument('--max-extent', type=float, default=4.0)
ap.add_argument('--max-aspect', type=float, default=3.5,
                help='clusters longer than this ratio are kept (doors, glass, rails)')
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
st = np.load(os.path.join(a.stats, 'vox_stats.npz'))
ok, n_occ, n_free = st['ok_keys'], st['n_occ'], st['n_free']
P = np.load(os.path.join(a.stats, 'P_all.npy')); KEEP = np.load(os.path.join(a.stats, 'KEEP_all.npy'))
SUB = np.load(os.path.join(a.stats, 'SUB_all.npy'))
span = np.load(os.path.join(a.stats, 'sub_span.npy'))
cfg = json.load(open(os.path.join(a.stats, 'config.json')))
FLOOR = cfg['floor_z']; RX, RY = cfg['R']
Pk = P[KEEP]
V = unkey(ok)

# tall columns: kept points at floor+2.1..2.6, dilated by one voxel
hi = Pk[(Pk[:, 2] > FLOOR + 2.1) & (Pk[:, 2] < FLOOR + 2.6)]
hk = np.unique(np.floor(hi[:, :2] / VOX).astype(np.int64), axis=0)
sh = np.array([(i, j) for i in (-1, 0, 1) for j in (-1, 0, 1)])
hk = np.unique((hk[:, None, :] + sh[None]).reshape(-1, 2), axis=0)
code = lambda ij: (ij[:, 0] + 2 ** 20) * 2 ** 21 + (ij[:, 1] + 2 ** 20)  # noqa: E731
hcode = np.sort(code(hk)); vcode = code(V[:, :2])
pos = np.searchsorted(hcode, vcode).clip(0, len(hcode) - 1)
tall = hcode[pos] == vcode
cand = ~tall & ((V[:, 2] + 0.5) * VOX > FLOOR + 0.25)   # above floor noise, so floor does not chain people together
print(f'occupied voxels {len(ok)}, under tall columns {tall.sum()}, candidates {cand.sum()}')

# clusters of candidates
lo = V.min(0) - 3
G = np.zeros(V.max(0) - lo + 4, bool); G[tuple((V[cand] - lo).T)] = True
lab, nl = ndimage.label(G, structure=np.ones((3, 3, 3)))
vl = np.zeros(len(V), int); vl[cand] = lab[tuple((V[cand] - lo).T)]
# static 2D occupancy = columns of occupied voxels that are not candidates (walls etc.)
S2 = np.zeros(G.shape[:2], bool); S2[tuple((V[tall] - lo)[:, :2].T)] = True
objs = ndimage.find_objects(lab)
# driven paths, each source only where the map keeps its points (the lobby re-recording's first
# submap drifted through the corner pillar, outside its region)
_tr = []
for src in cfg['sources']:
    t_ = np.load(os.path.join(a.stats, f"traj_{src['name']}.npy"))[:, 1:3]
    inR = (t_[:, 0] < RX) & (t_[:, 1] < RY)
    _tr.append(t_[inR] if src['keep'] == 'R' else t_[~inR] if src['keep'] == 'not_R' else t_)
TR = np.vstack(_tr)
from scipy.spatial import cKDTree
TRT = cKDTree(TR)
# oversize clusters are usually people chained to walls through fringe voxels. Split them in space and time:
# keep voxels that are seen through on their own (>= half the time, >= 2 rays) and occupied within one short time
# window, and connect neighbours only if their occupation times are close (a walking person is one sweep in time,
# a wall fringe shows up on every pass)
assert np.all(ok[1:] > ok[:-1])
occ_a, free_a = st['occ'], st['free']
oi = np.searchsorted(ok, occ_a[:, 0]); ot = span[occ_a[:, 1].astype(int), 2]
tmin = np.full(len(ok), np.inf); tmax = np.full(len(ok), -np.inf)
np.minimum.at(tmin, oi, ot); np.maximum.at(tmax, oi, ot)
fi = np.searchsorted(ok, free_a[:, 0]); ft = span[free_a[:, 1].astype(int), 2]
farfree = np.zeros(len(ok), bool)
fhit = ok[fi.clip(0, len(ok) - 1)] == free_a[:, 0]
farfree[fi[fhit][np.abs(ft[fhit] - tmin[fi[fhit]]) > 60]] = True   # seen through on another pass
vfrac0 = n_free / np.maximum(n_free + n_occ, 1)
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
half = np.array([(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1) if (i, j, k) > (0, 0, 0)])
groups = []; nxt = nl + 1
for c, sl in enumerate(objs, 1):
    if sl is None:
        continue
    m = vl == c
    ext = (V[m].max(0) - V[m].min(0) + 1) * VOX
    if ext[0] > a.max_extent or ext[1] > a.max_extent:
        vl[m] = 0
        sub = m & (vfrac0 >= 0.5) & (n_free >= 2) & (tmax - tmin <= 30)
        idx = np.where(sub)[0]
        if len(idx) < 3:
            continue
        pos = {int(k): q for q, k in enumerate(ok[idx])}
        r_, c_ = [], []
        for d in half:
            nk = vkey(V[idx] + d)
            for q, k in enumerate(nk.tolist()):
                w = pos.get(k)
                if w is not None and abs(tmin[idx[q]] - tmin[idx[w]]) <= 30:
                    r_.append(q); c_.append(w)
        A = coo_matrix((np.ones(len(r_)), (r_, c_)), shape=(len(idx), len(idx)))
        n2, l2 = connected_components(A, directed=False)
        for q in range(n2):
            mm = np.zeros(len(V), bool); mm[idx[l2 == q]] = True
            if mm.sum() < 10:
                continue
            vl[mm] = nxt; groups.append((nxt, mm, c)); nxt += 1
        continue
    groups.append((c, m, None))
clusters = []
for c, m, parent in groups:
    ext = (V[m].max(0) - V[m].min(0) + 1) * VOX
    if ext[0] > a.max_extent or ext[1] > a.max_extent or min(ext[0], ext[1]) < 0.2:
        continue
    C2 = np.zeros(S2.shape, bool); C2[tuple((V[m] - lo)[:, :2].T)] = True
    ring = ndimage.binary_dilation(C2, iterations=2) & ~C2
    rs = float(S2[ring].mean())
    fo, ff = int(n_occ[m].sum()), int(n_free[m].sum())
    frac = ff / max(fo + ff, 1)
    top = float(V[m][:, 2].max() * VOX + VOX - FLOOR)
    clusters.append({'id': c, 'voxels': int(m.sum()), 'center': ((V[m].mean(0) + 0.5) * VOX).round(2).tolist(),
                     'extent': ext.round(2).tolist(), 'top_above_floor': round(top, 2), 'static_ring': round(rs, 2),
                     'sum_occ': fo, 'sum_free': ff, 'free_frac': round(frac, 2),
                     'transient': bool(rs <= a.ring_max and frac >= a.free_frac and ff >= a.min_free), 'split_from': parent})
    cx, cy = clusters[-1]['center'][:2]
    aspect = max(ext[0], ext[1]) / min(ext[0], ext[1])
    clusters[-1]['aspect'] = round(float(aspect), 2)
    pd = float(TRT.query(V[m][:, :2] * VOX + VOX / 2)[0].min())
    clusters[-1]['path_dist'] = round(pd, 2)
    pdc = float(TRT.query(np.array(clusters[-1]['center'][:2]))[0])
    clusters[-1]['centre_path_dist'] = round(pdc, 2)
    if parent is not None:
        tspan = float(tmax[m].max() - tmin[m].min())
        clusters[-1]['occ_time_span'] = round(tspan, 0)
        far = float(farfree[m].mean())
        clusters[-1]['far_pass_free'] = round(far, 2)
        clusters[-1]['transient'] = bool(tspan <= 60 and far >= 0.5 and rs <= 0.4 and frac >= 0.5 and ff >= a.min_free and pd <= 1.0)
    if pdc <= 0.3 and rs <= 0.5 and frac >= a.free_frac and ff >= a.min_free:
        clusters[-1]['transient'] = True   # the car drove through its centre: a nearby wall does not make it static
    why = None
    if aspect >= a.max_aspect and pd > 1.0:
        why = 'elongated'   # glass, rails and doors seen behind walls; a walking person's trail next to the path is long too
    if pd > a.max_path_dist:
        why = 'far from path'
    for r in a.keep_region:
        x0, x1, y0, y1 = map(float, r.split(','))
        if x0 < cx < x1 and y0 < cy < y1 and pd > a.path_override:
            why = 'keep region'
    if why and clusters[-1]['transient']:
        clusters[-1]['transient'] = False; clusters[-1]['kept_because'] = why
tr_ids = {c['id'] for c in clusters if c['transient']}
trans_vox = np.isin(vl, list(tr_ids))
# grow transient clusters into neighbouring voxels that the one-voxel wall dilation hid: each grown voxel must
# itself be seen through at least half the time (>= 2 rays) and not lie in a wall column (undilated)
hk0 = np.unique(np.floor(hi[:, :2] / VOX).astype(np.int64), axis=0)
h0 = np.sort(code(hk0)); p0 = np.searchsorted(h0, vcode).clip(0, len(h0) - 1)
wallcol = h0[p0] == vcode
vfrac = n_free / np.maximum(n_free + n_occ, 1)
slab = ((V[:, 2] + 0.5) * VOX > FLOOR + 0.25) & ((V[:, 2] + 0.5) * VOX < FLOOR + 2.0)
growable = slab & ~wallcol & (vfrac >= 0.5) & (n_free >= 2) & ~trans_vox
vk_sorted = np.argsort(ok); oks = ok[vk_sorted]
nb = np.array([(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1) if (i, j, k) != (0, 0, 0)])
grown = 0
ttag = np.where(trans_vox, tmin, np.nan)
for it in range(a.grow):
    src = np.where(trans_vox)[0]
    add = np.zeros(len(V), bool)
    for d in nb:
        nk = vkey(V[src] + d)
        jn = np.searchsorted(oks, nk).clip(0, len(oks) - 1)
        hit = oks[jn] == nk
        tgt = vk_sorted[jn[hit]]; s_ = src[hit]
        okm = growable[tgt] & (np.abs(tmin[tgt] - ttag[s_]) <= 30)
        add[tgt[okm]] = True
        ttag[tgt[okm]] = ttag[s_[okm]]
    idx = np.where(add)[0]
    if not len(idx):
        break
    trans_vox[idx] = True; growable[idx] = False; grown += len(idx)
print(f'grown by {grown} voxels next to walls')
print(f'{len(clusters)} candidate clusters (size-filtered), {len(tr_ids)} transient, {trans_vox.sum()} voxels')

# points to remove: kept points in transient voxels (slab only)
pk = vkey(np.floor(P / VOX).astype(np.int64))
# remove whole columns of each transient cluster's footprint, floor+0.06 .. floor+2.0 (feet included)
foot = np.unique(V[trans_vox][:, :2], axis=0)
fcode = np.sort(code(foot)) if len(foot) else np.array([], np.int64)
pij = np.floor(P[:, :2] / VOX).astype(np.int64)
pc = code(pij)
jj0 = np.searchsorted(fcode, pc).clip(0, max(len(fcode) - 1, 0))
infoot = (fcode[jj0] == pc) if len(fcode) else np.zeros(len(P), bool)
inslab = (P[:, 2] > FLOOR + 0.06) & (P[:, 2] < FLOOR + 2.0)
remove = KEEP & inslab & infoot
np.save(os.path.join(a.out, 'remove.npy'), remove)
# time span of each transient cluster's points
for c in clusters:
    if c['transient']:
        mv = vl == c['id']
        cf = np.sort(code(np.unique(V[mv][:, :2], axis=0))); jj = np.searchsorted(cf, pc).clip(0, len(cf) - 1)
        mp = KEEP & inslab & (cf[jj] == pc)
        subs = np.unique(SUB[mp])
        c['points'] = int(mp.sum())
        c['seen_s'] = [round(float(span[subs, 2].min()), 0), round(float(span[subs, 3].max()), 0)] if len(subs) else []
        c['sources'] = sorted(set(int(span[s, 0]) for s in subs))
json.dump(clusters, open(os.path.join(a.out, 'clusters.json'), 'w'), indent=1)
print(f'points removed {remove.sum()} of {KEEP.sum()} kept')
for c in sorted([c for c in clusters if c['transient']], key=lambda c: -c.get('points', 0)):
    print(c)

# picture: kept wall slab (grey), transient points (red), rejected candidate clusters (blue outline)
box = [float(v) for v in a.box.split(',')]
K = KEEP & inslab
rng = np.random.default_rng(0)
sel = K & ~remove & (rng.random(len(P)) < 0.25)
ext = np.array([box[1] - box[0], box[3] - box[2]])
w = 26; h = w * ext[1] / ext[0]
fig, ax = plt.subplots(figsize=(w, h), dpi=90)
ax.scatter(P[sel, 0], P[sel, 1], s=0.12, c='0.55', lw=0, rasterized=True)
ax.scatter(P[remove, 0], P[remove, 1], s=0.5, c='red', lw=0, rasterized=True)
for c in clusters:
    if c['transient']:
        ax.annotate(str(c['id']), c['center'][:2], fontsize=8, color='darkred', weight='bold')
for k_, src in enumerate(cfg['sources']):
    t = np.load(os.path.join(a.stats, f"traj_{src['name']}.npy"))
    ax.plot(t[:, 1], t[:, 2], '-', lw=0.5, color=('tab:green', 'tab:blue', 'tab:purple')[k_ % 3])
ax.set_xlim(box[0], box[1]); ax.set_ylim(box[2], box[3]); ax.set_aspect('equal'); ax.grid(True, lw=0.3)
ax.set_title(f'transient (red, cluster id) over kept walls; free_frac>={a.free_frac}, min_free>={a.min_free}, ring<={a.ring_max}')
fig.tight_layout(); fig.savefig(os.path.join(a.out, 'transient_all.png')); plt.close(fig)
