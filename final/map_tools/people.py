#!/usr/bin/env python3
"""Find transient objects (people who stood for a while) by free-space ray casting.

usage: people.py SOURCES_JSON OUT_DIR

SOURCES_JSON: {"floor_z": -0.096, "sources": [
   {"name": "main", "dump": "v1/glim_dump", "level_normal_json": "v1/floorfit.json",
    "yaw_deg": 0, "t_xy": [0, 0], "dz": 0, "keep": "not_R"},
   {"name": "lobby", ..., "keep": "R"}], "R": [-21.9, -1.0]}

Every source is a GLIM dump. Its points and its trajectory are moved into the final map
frame (level rotation, then yaw about z and a translation, then dz). Each submap's points
get a sensor origin: the submap's own frame (matched to traj_lidar.txt by stamp) that has
the point in its field of view at the shortest range. Rays from there to each point
(0.1 m voxels, slab floor+0.15 .. floor+2.0) mark the voxels they cross as seen free by
that submap. Per occupied voxel it counts the submaps that saw it occupied and those that
saw it free. The decision is people_cluster.py's, which reads what this script writes to OUT_DIR:
vox_stats.npz (per occupied voxel: occupied/free submap counts and the pairs behind them),
P_all/I_all/SUB_all/KEEP_all.npy (every point, its submap, whether the final map keeps it),
sub_span.npy (each submap's source and time span), traj_<name>.npy, config.json.
"""
import json, os, re, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mapviz import level_rotation

VOX = 0.1
STEP = 0.05
FOV_HALF = np.radians(58.0)      # Robin-W ~120 deg horizontal
RMIN, RMAX = 0.4, 15.0
SLAB = (0.15, 2.0)               # above the floor
END_MARGIN = 0.25                # stop rays this far before their end point


def q2r(q):
    x, y, z, w = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def read_dump(dump):
    subs = sorted(d for d in os.listdir(dump) if re.fullmatch(r'\d{6}', d))
    tr = np.loadtxt(os.path.join(dump, 'traj_lidar.txt'))
    out = []
    for s in subs:
        p = os.path.join(dump, s)
        text = open(os.path.join(p, 'data.txt')).read()
        tok = text.split()
        i = tok.index('T_world_origin:')
        T = np.array([float(v) for v in tok[i + 1:i + 17]]).reshape(4, 4)
        stamps = np.array([float(v) for v in re.findall(r'^stamp:\s*([0-9.]+)', text, re.M)])
        pts = np.fromfile(os.path.join(p, 'points_compact.bin'), np.float32).reshape(-1, 3).astype(float)
        f = os.path.join(p, 'intensities_compact.bin')
        it = np.fromfile(f, np.float32).astype(float) if os.path.isfile(f) else np.zeros(len(pts))
        j = np.searchsorted(tr[:, 0], stamps).clip(1, len(tr) - 1)
        j = np.where(np.abs(tr[j - 1, 0] - stamps) < np.abs(tr[j, 0] - stamps), j - 1, j)
        ok = np.abs(tr[j, 0] - stamps) < 0.01
        out.append({'P': pts @ T[:3, :3].T + T[:3, 3], 'I': it, 'frames': j[ok]})
    return out, tr


def make_tf(src):
    R = level_rotation(json.load(open(src['level_normal_json']))['normal'])
    th = np.radians(src.get('yaw_deg', 0.0))
    Rz = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]])
    M = Rz @ R
    t = np.array([src.get('t_xy', [0, 0])[0], src.get('t_xy', [0, 0])[1], src.get('dz', 0.0)])
    return M, t


def keep_mask(P, rule, RX, RY):
    inR = (P[:, 0] < RX) & (P[:, 1] < RY)
    return {'R': inR, 'not_R': ~inR, 'all': np.ones(len(P), bool)}[rule]


def vkey(ijk):
    return ((ijk[..., 0] + 2 ** 20) << 42) | ((ijk[..., 1] + 2 ** 20) << 21) | (ijk[..., 2] + 2 ** 20)


def unkey(k):
    return np.stack([(k >> 42) - 2 ** 20, ((k >> 21) & (2 ** 21 - 1)) - 2 ** 20, (k & (2 ** 21 - 1)) - 2 ** 20], -1)


def main():
    cfg = json.load(open(sys.argv[1])); out = sys.argv[2]
    os.makedirs(out, exist_ok=True)
    floor = cfg['floor_z']; RX, RY = cfg['R']
    zlo, zhi = floor + SLAB[0], floor + SLAB[1]
    allP, allI, allSrc, allSub, keepm = [], [], [], [], []
    occ_pairs, free_pairs = [], []      # (voxel key, global submap id)
    trajs = {}
    gsub = 0
    sub_span = []
    for si, src in enumerate(cfg['sources']):
        subs, tr = read_dump(src['dump'])
        excl = set(src.get('exclude_submaps', []))
        M, t = make_tf(src)
        pos = tr[:, 1:4] @ M.T + t
        fwd = np.stack([q2r(q)[:, 2] for q in tr[:, 4:8]]) @ M.T     # lidar z = forward
        trajs[src['name']] = (pos, tr[:, 0] - tr[0, 0])
        for k, s in enumerate(subs):
            if k in excl:
                continue
            P = s['P'] @ M.T + t
            keep = keep_mask(P, src['keep'], RX, RY)
            allP.append(P); allI.append(s['I']); allSrc.append(np.full(len(P), si)); allSub.append(np.full(len(P), gsub))
            keepm.append(keep)
            slab = (P[:, 2] > zlo) & (P[:, 2] < zhi)
            ijk = np.floor(P / VOX).astype(np.int64)
            if (slab & keep).any():
                occ_pairs.append(np.unique(vkey(ijk[slab & keep])))
                occ_pairs[-1] = np.stack([occ_pairs[-1], np.full(len(occ_pairs[-1]), gsub)], 1)
            # ray end points: one per voxel of this submap's slab points (all of them, kept or not)
            ek, first = np.unique(vkey(ijk[slab]), return_index=True)
            E = P[slab][first]
            fr = s['frames'][::3] if len(s['frames']) > 3 else s['frames']
            O, F = pos[fr], fwd[fr]
            # choose an origin per end point: in FOV, shortest range
            best_o = np.full(len(E), -1); best_r = np.full(len(E), np.inf)
            for c0 in range(0, len(E), 20000):
                Ec = E[c0:c0 + 20000]
                D = Ec[:, None, :2] - O[None, :, :2]
                r = np.linalg.norm(Ec[:, None, :] - O[None, :, :], axis=2)
                fh = F[None, :, :2] / np.maximum(np.linalg.norm(F[None, :, :2], axis=2, keepdims=True), 1e-9)
                cosang = np.sum(D * fh, axis=2) / np.maximum(np.linalg.norm(D, axis=2), 1e-9)
                ok = (cosang > np.cos(FOV_HALF)) & (r > RMIN) & (r < RMAX)
                rr = np.where(ok, r, np.inf)
                j = np.argmin(rr, axis=1)
                best_o[c0:c0 + 20000] = np.where(np.isfinite(rr[np.arange(len(Ec)), j]), j, -1)
                best_r[c0:c0 + 20000] = rr[np.arange(len(Ec)), j]
            v = best_o >= 0
            E, Oe, L = E[v], O[best_o[v]], best_r[v]
            # free voxels along rays, restricted to this source's keep region
            fk = []
            for c0 in range(0, len(E), 4000):
                e, o, l = E[c0:c0 + 4000], Oe[c0:c0 + 4000], L[c0:c0 + 4000]
                n = int(np.ceil(l.max() / STEP))
                s_ = np.arange(1, n + 1) * STEP
                S = o[:, None, :] + (e - o)[:, None, :] / l[:, None, None] * s_[None, :, None]
                good = (s_[None, :] > 0.15) & (s_[None, :] < (l[:, None] - END_MARGIN))
                S = S[good]
                S = S[(S[:, 2] > zlo) & (S[:, 2] < zhi)]
                if len(S) == 0:
                    continue
                S = S[keep_mask(S, src['keep'], RX, RY)]
                fk.append(np.unique(vkey(np.floor(S / VOX).astype(np.int64))))
            if fk:
                fk = np.unique(np.concatenate(fk))
                free_pairs.append(np.stack([fk, np.full(len(fk), gsub)], 1))
            sub_span.append((si, k, float(tr[s['frames'][0], 0] - tr[0, 0]) if len(s['frames']) else -1.0, float(tr[s['frames'][-1], 0] - tr[0, 0]) if len(s['frames']) else -1.0))
            print(f'{src["name"]} submap {k}: {len(P)} pts, {v.sum()} rays, {len(fk) if len(fk) else 0} free voxels', flush=True)
            gsub += 1
    occ = np.concatenate(occ_pairs); free = np.concatenate(free_pairs)
    ok_keys, n_occ = np.unique(occ[:, 0], return_counts=True)
    fr_keys, n_free_all = np.unique(free[:, 0], return_counts=True)
    idx = np.searchsorted(fr_keys, ok_keys).clip(0, len(fr_keys) - 1)
    n_free = np.where(fr_keys[idx] == ok_keys, n_free_all[idx], 0)
    np.save(os.path.join(out, 'sub_span.npy'), np.array(sub_span))
    np.savez(os.path.join(out, 'vox_stats.npz'), ok_keys=ok_keys, n_occ=n_occ, n_free=n_free,
             occ=occ, free=free)
    np.save(os.path.join(out, 'P_all.npy'), np.concatenate(allP).astype(np.float32))
    np.save(os.path.join(out, 'I_all.npy'), np.concatenate(allI).astype(np.float32))
    np.save(os.path.join(out, 'SUB_all.npy'), np.concatenate(allSub).astype(np.int16))
    np.save(os.path.join(out, 'KEEP_all.npy'), np.concatenate(keepm))
    for name, (pp, tt) in trajs.items():
        np.save(os.path.join(out, f'traj_{name}.npy'), np.c_[tt, pp])
    json.dump(cfg, open(os.path.join(out, 'config.json'), 'w'), indent=1)
    print(f'occupied voxels {len(ok_keys)}; statistics written to {out}')

if __name__ == '__main__':
    main()
