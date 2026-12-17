#!/usr/bin/env python3
"""Inspect a GLIM dump: levelness, pass alignment, ghost candidates. Headless (Agg).

usage: mapviz.py TRIAL_DIR OUT_DIR [--crop name:x0,x1,y0,y1 ...] [--floor Z]
TRIAL_DIR holds glim_dump/ (lab3_map --keep-dump).
"""
import argparse, json, os, re, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from scipy import ndimage
from scipy.spatial import cKDTree


def read_submaps(dump):
    subs = sorted(d for d in os.listdir(dump) if re.fullmatch(r'\d{6}', d))
    P, I, S, origins = [], [], [], []
    for k, s in enumerate(subs):
        p = os.path.join(dump, s)
        tok = open(os.path.join(p, 'data.txt')).read().split()
        i = tok.index('T_world_origin:')
        T = np.array([float(v) for v in tok[i + 1:i + 17]]).reshape(4, 4)
        pts = np.fromfile(os.path.join(p, 'points_compact.bin'), np.float32).reshape(-1, 3).astype(float)
        f = os.path.join(p, 'intensities_compact.bin')
        it = np.fromfile(f, np.float32).astype(float) if os.path.isfile(f) else np.zeros(len(pts))
        P.append(pts @ T[:3, :3].T + T[:3, 3]); I.append(it); S.append(np.full(len(pts), k))
        origins.append(T[:3, 3])
    return np.concatenate(P), np.concatenate(I), np.concatenate(S), np.array(origins)


def read_traj(dump):
    for name in ('traj_lidar.txt', 'traj_imu.txt', 'odom_lidar.txt'):
        f = os.path.join(dump, name)
        if os.path.isfile(f):
            a = np.loadtxt(f)
            return name, a
    return None, None


def level_rotation(n):
    """The smallest rotation taking the floor normal n to +z (about the origin)."""
    n = np.asarray(n, float) / np.linalg.norm(n)
    z = np.array([0.0, 0.0, 1.0])
    v = np.cross(n, z); s = np.linalg.norm(v); c = n @ z
    if s < 1e-12:
        return np.eye(3)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K * ((1 - c) / s ** 2)


def grid(xy, cell, lo, hi, weights=None):
    nx = int(np.ceil((hi[0] - lo[0]) / cell)); ny = int(np.ceil((hi[1] - lo[1]) / cell))
    ix = np.clip(((xy[:, 0] - lo[0]) / cell).astype(int), 0, nx - 1)
    iy = np.clip(((xy[:, 1] - lo[1]) / cell).astype(int), 0, ny - 1)
    H = np.zeros((ny, nx))
    np.add.at(H, (iy, ix), 1 if weights is None else weights)
    return H, ix, iy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('trial'); ap.add_argument('out')
    ap.add_argument('--crop', action='append', default=[])
    ap.add_argument('--floor', type=float)
    ap.add_argument('--cell', type=float, default=0.05)
    ap.add_argument('--level', help='floorfit.json: rotate the map so its floor plane is horizontal')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dump = os.path.join(a.trial, 'glim_dump')
    P, I, S, origins = read_submaps(dump)
    nsub = S.max() + 1
    tname, tr = read_traj(dump)
    if a.level:
        R = level_rotation(json.load(open(a.level))['normal'])
        P = P @ R.T
        tr = tr.copy(); tr[:, 1:4] = tr[:, 1:4] @ R.T
    rep = {'points': int(len(P)), 'submaps': int(nsub), 'traj_file': tname}
    txy = tr[:, 1:3]; tz = tr[:, 3]; tt = tr[:, 0] - tr[0, 0]
    seg = np.r_[0, np.cumsum(np.linalg.norm(np.diff(tr[:, 1:4], axis=0), axis=1))]
    rep['traj'] = {'poses': len(tr), 'duration_s': round(float(tt[-1]), 1), 'length_m': round(float(seg[-1]), 1),
                   'start': np.round(tr[0, 1:4], 3).tolist(), 'end': np.round(tr[-1, 1:4], 3).tolist(),
                   'z_min': round(float(tz.min()), 3), 'z_max': round(float(tz.max()), 3)}
    # sensor -> submap time: submap k origin ~ some traj pose; assign each submap the time of nearest pose
    # in order (monotonic) to get a per-submap time.
    kd = cKDTree(tr[:, 1:4])
    sub_t = []
    last = 0
    for o in origins:
        d, j = cKDTree(tr[last:, 1:4]).query(o)
        last = last + j; sub_t.append(tt[last])
    sub_t = np.array(sub_t)
    rep['submap_time_s'] = np.round(sub_t, 1).tolist()

    # ---- floor: points near the path, below the sensor
    tree2 = cKDTree(txy)
    dpath, ipath = tree2.query(P[:, :2], distance_upper_bound=50)
    near = dpath < 1.2
    zn = P[near, 2]
    hist, edges = np.histogram(zn, bins=np.arange(zn.min(), zn.max() + 0.01, 0.01))
    # lowest strong peak: floor
    sm = np.convolve(hist, np.ones(3) / 3, 'same')
    peak = None
    thr = 0.3 * sm.max()
    for k in range(1, len(sm) - 1):
        if sm[k] >= thr and sm[k] >= sm[k - 1] and sm[k] >= sm[k + 1]:
            peak = k; break
    floor = a.floor if a.floor is not None else float(edges[peak] + 0.005)
    rep['floor_z'] = round(floor, 3)
    rep['sensor_height_above_floor'] = round(float(np.median(tz) - floor), 3)

    # floor heights along the path: every ~0.5 m of travel, median z of floor points within 0.8 m
    fl = np.abs(P[:, 2] - floor) < 0.15
    Fp = P[fl]
    ftree = cKDTree(Fp[:, :2])
    samples = []
    nxt = 0.0
    for j in range(len(tr)):
        if seg[j] < nxt:
            continue
        nxt = seg[j] + 0.5
        idx = ftree.query_ball_point(txy[j], 0.8)
        if len(idx) < 30:
            continue
        z = Fp[idx, 2]
        samples.append((seg[j], tt[j], txy[j, 0], txy[j, 1], float(np.median(z)), float(np.percentile(z, 84) - np.percentile(z, 16)), tz[j]))
    samples = np.array(samples)
    A = np.c_[samples[:, 2], samples[:, 3], np.ones(len(samples))]
    coef, *_ = np.linalg.lstsq(A, samples[:, 4], rcond=None)
    resid = samples[:, 4] - A @ coef
    tilt = np.degrees(np.arctan(np.hypot(coef[0], coef[1])))
    rep['floor_plane'] = {'dz_dx_per_m': round(float(coef[0]), 5), 'dz_dy_per_m': round(float(coef[1]), 5),
                          'tilt_deg': round(float(tilt), 3), 'resid_std_m': round(float(resid.std()), 4),
                          'floor_z_range_m': round(float(samples[:, 4].max() - samples[:, 4].min()), 3),
                          'floor_thickness_median_m': round(float(np.median(samples[:, 5])), 4)}
    # sensor z relative to local floor along path
    hgt = samples[:, 6] - samples[:, 4]
    rep['sensor_minus_floor'] = {'median': round(float(np.median(hgt)), 3), 'min': round(float(hgt.min()), 3), 'max': round(float(hgt.max()), 3)}

    lo = P[:, :2].min(0) - 0.5; hi = P[:, :2].max(0) + 0.5
    # crop the overview to the path's surroundings (stray far points)
    plo = txy.min(0) - 8; phi = txy.max(0) + 8
    lo = np.maximum(lo, plo); hi = np.minimum(hi, phi)
    rep['extent_xy'] = [np.round(lo, 2).tolist(), np.round(hi, 2).tolist()]

    wall = (P[:, 2] > floor + 0.15) & (P[:, 2] < floor + 2.0)
    half = sub_t > tt[-1] / 2

    def overview(name, mask, color_by=None, lo=lo, hi=hi, cell=a.cell, title='', path=True, marks=True, figw=None):
        ext = hi - lo
        figw = figw or min(28, max(10, ext[0] / 3))
        figh = max(6, figw * ext[1] / ext[0])
        if figh > 28:
            figh = 28; figw = figh * ext[0] / ext[1] + 2
        fig, ax = plt.subplots(figsize=(figw, figh), dpi=110)
        xy = P[mask, :2]
        inb = (xy[:, 0] > lo[0]) & (xy[:, 0] < hi[0]) & (xy[:, 1] > lo[1]) & (xy[:, 1] < hi[1])
        if color_by is None:
            H, _, _ = grid(xy[inb], cell, lo, hi)
            ax.imshow(np.ma.masked_equal(H, 0), origin='lower', extent=[lo[0], hi[0], lo[1], hi[1]],
                      cmap='magma_r', norm=LogNorm(vmin=1, vmax=max(2, np.percentile(H[H > 0], 99))), interpolation='nearest')
        else:
            c = color_by[mask][inb]
            ax.scatter(xy[inb, 0], xy[inb, 1], c=c, s=0.3, lw=0, cmap=color_by_cmap.get(name, 'coolwarm'), rasterized=True)
        if path:
            ax.plot(txy[:, 0], txy[:, 1], '-', color='lime', lw=0.8, alpha=0.8)
            k = np.searchsorted(tt, tt[-1] / 2)
            for j in range(0, len(tr), max(1, len(tr) // 40)):
                ax.annotate(f'{tt[j]:.0f}', txy[j], fontsize=6, color='green')
        if marks:
            ax.plot(*txy[0], 'o', ms=10, mfc='none', mec='lime', mew=2)
            ax.plot(*txy[-1], 's', ms=10, mfc='none', mec='cyan', mew=2)
        ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_aspect('equal')
        ax.grid(True, lw=0.3, alpha=0.5)
        ax.xaxis.set_major_locator(plt.MultipleLocator(5 if ext.max() > 20 else 1))
        ax.yaxis.set_major_locator(plt.MultipleLocator(5 if ext.max() > 20 else 1))
        ax.set_title(title, fontsize=10)
        fig.tight_layout(); fig.savefig(os.path.join(a.out, name + '.png')); plt.close(fig)

    color_by_cmap = {}
    overview('top_density', wall, title=f'density, z in floor+[0.15,2.0] m, {a.cell*100:.0f} cm cells; path lime (labels: s since start), o start, square end')
    # pass colouring: submap time
    color_by_cmap['top_time'] = 'turbo'
    overview('top_time', wall & (np.random.default_rng(0).random(len(P)) < 0.5), color_by=sub_t[S],
             title='points coloured by submap time (blue early -> red late); doubled walls show as two colours side by side')
    # height
    hmask = (P[:, 2] > floor + 0.05) & (P[:, 2] < floor + 3.5)
    color_by_cmap['top_height'] = 'viridis'
    sel = hmask & (np.random.default_rng(1).random(len(P)) < 0.5)
    overview('top_height', sel, color_by=P[:, 2] - floor, title='coloured by height above floor (0..3.5 m)')

    # side views
    fig, axs = plt.subplots(3, 1, figsize=(18, 12), dpi=100)
    r = np.random.default_rng(2).random(len(P)) < 0.3
    for ax, (i, nm) in zip(axs[:2], ((0, 'x'), (1, 'y'))):
        m = r & (P[:, 2] > floor - 1) & (P[:, 2] < floor + 4)
        ax.scatter(P[m, i], P[m, 2] - floor, s=0.1, c='k', lw=0, rasterized=True)
        ax.plot(tr[:, 1 + i], tz - floor, 'r-', lw=0.8)
        ax.axhline(0, color='b', lw=0.5)
        ax.set_xlabel(nm + ' [m]'); ax.set_ylabel('z - floor [m]'); ax.set_ylim(-0.5, 3.8)
        ax.set_title(f'side view along {nm} (all points; red = sensor path)')
    ax = axs[2]
    ax.plot(samples[:, 0], samples[:, 4] - floor, 'b.-', ms=2, label='local floor z (median within 0.8 m) - global floor')
    ax.plot(samples[:, 0], samples[:, 6] - floor - np.median(hgt), 'r.-', ms=2, label='sensor z - median height')
    ax.set_xlabel('distance driven [m]'); ax.set_ylabel('m'); ax.grid(True); ax.legend()
    ax.set_title(f'floor along the drive: plane tilt {tilt:.3f} deg, range {rep["floor_plane"]["floor_z_range_m"]*100:.1f} cm')
    fig.tight_layout(); fig.savefig(os.path.join(a.out, 'side_level.png')); plt.close(fig)

    # floor-height map (top view): median floor z per 0.5 m cell
    Fm = Fp[(Fp[:, 0] > lo[0]) & (Fp[:, 0] < hi[0]) & (Fp[:, 1] > lo[1]) & (Fp[:, 1] < hi[1])]
    Hs, ix, iy = grid(Fm[:, :2], 0.5, lo, hi, Fm[:, 2])
    Hn, _, _ = grid(Fm[:, :2], 0.5, lo, hi)
    Hm = np.where(Hn > 20, Hs / np.maximum(Hn, 1), np.nan) - floor
    ext = hi - lo
    fig, ax = plt.subplots(figsize=(min(24, ext[0] / 3), max(5, min(24, ext[0] / 3) * ext[1] / ext[0])), dpi=100)
    im = ax.imshow(Hm * 100, origin='lower', extent=[lo[0], hi[0], lo[1], hi[1]], cmap='RdBu_r', vmin=-8, vmax=8)
    ax.plot(txy[:, 0], txy[:, 1], 'k-', lw=0.5)
    plt.colorbar(im, ax=ax, label='floor height - global floor [cm]', shrink=0.7)
    ax.set_title('floor height map (0.5 m cells)'); ax.set_aspect('equal')
    fig.tight_layout(); fig.savefig(os.path.join(a.out, 'floor_map.png')); plt.close(fig)

    # ---- ghost candidates: columns occupied in [floor+0.15, floor+1.9] with nothing in [floor+2.1, floor+4]
    c = 0.1
    low = (P[:, 2] > floor + 0.15) & (P[:, 2] < floor + 1.9)
    up = (P[:, 2] > floor + 2.1) & (P[:, 2] < floor + 4.0)
    Hl, ixl, iyl = grid(P[low, :2], c, lo, hi)
    Hu, _, _ = grid(P[up, :2], c, lo, hi)
    upd = ndimage.binary_dilation(Hu > 0, iterations=2)
    cand = (Hl >= 3) & ~upd
    lab, n = ndimage.label(cand, structure=np.ones((3, 3)))
    objs = ndimage.find_objects(lab)
    lowidx = np.nonzero(low)[0]
    inb = (ixl >= 0)
    plab = lab[iyl, ixl]
    ghosts = []
    for k, sl in enumerate(objs, 1):
        h = (sl[0].stop - sl[0].start) * c; w = (sl[1].stop - sl[1].start) * c
        if max(h, w) > 1.5:
            continue
        pi = lowidx[plab == k]
        if len(pi) < 40:
            continue
        cx, cy = P[pi, :2].mean(0)
        d, j = tree2.query([cx, cy])
        st = sub_t[S[pi]]
        zr = P[pi, 2] - floor
        ghosts.append({'id': len(ghosts), 'x': round(float(cx), 2), 'y': round(float(cy), 2), 'w': round(w, 1), 'h': round(h, 1),
                       'points': int(len(pi)), 'z_top': round(float(np.percentile(zr, 98)), 2),
                       'dist_to_path_m': round(float(d), 2),
                       'seen_t_s': [round(float(st.min()), 0), round(float(st.max()), 0)],
                       'n_submaps': int(len(np.unique(S[pi]))),
                       'box': [round(float(P[pi, 0].min()), 2), round(float(P[pi, 0].max()), 2),
                               round(float(P[pi, 1].min()), 2), round(float(P[pi, 1].max()), 2)]})
    ghosts.sort(key=lambda g: g['dist_to_path_m'])
    rep['ghost_candidates'] = ghosts
    # candidate map
    fig, ax = plt.subplots(figsize=(min(28, ext[0] / 3), max(6, min(28, ext[0] / 3) * ext[1] / ext[0])), dpi=110)
    Hw, _, _ = grid(P[wall, :2], a.cell, lo, hi)
    ax.imshow(np.ma.masked_equal(Hw, 0), origin='lower', extent=[lo[0], hi[0], lo[1], hi[1]], cmap='Greys',
              norm=LogNorm(vmin=1, vmax=max(2, np.percentile(Hw[Hw > 0], 99))), interpolation='nearest')
    ax.plot(txy[:, 0], txy[:, 1], '-', color='lime', lw=0.8)
    for g in ghosts:
        b = g['box']
        ax.add_patch(plt.Rectangle((b[0], b[2]), b[1] - b[0], b[3] - b[2], fill=False, ec='red', lw=1))
        ax.annotate(f"{g['id']}", (b[1], b[3]), color='red', fontsize=7)
    ax.set_aspect('equal'); ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1])
    ax.set_title('ghost candidates: small columns in floor+[0.15,1.9] m with nothing above 2.1 m (red boxes, id)')
    fig.tight_layout(); fig.savefig(os.path.join(a.out, 'ghost_candidates.png')); plt.close(fig)

    # ---- crops
    for spec in a.crop:
        name, box = spec.split(':')
        x0, x1, y0, y1 = map(float, box.split(','))
        clo, chi = np.array([x0, y0]), np.array([x1, y1])
        cell = 0.02 if max(x1 - x0, y1 - y0) < 15 else 0.04
        overview(f'crop_{name}_density', wall, lo=clo, hi=chi, cell=cell, title=f'{name}: density floor+[0.15,2.0] m, {cell*100:.0f} cm cells', figw=12)
        color_by_cmap[f'crop_{name}_time'] = 'turbo'
        overview(f'crop_{name}_time', wall, color_by=sub_t[S], lo=clo, hi=chi, title=f'{name}: coloured by submap time (s)', figw=12)

    json.dump(rep, open(os.path.join(a.out, 'report.json'), 'w'), indent=1)
    np.save(os.path.join(a.out, 'traj.npy'), tr)
    print(json.dumps({k: v for k, v in rep.items() if k not in ('submap_time_s', 'ghost_candidates')}, indent=1))
    print('ghost candidates:', len(ghosts))
    for g in ghosts[:40]:
        print(g)


if __name__ == '__main__':
    main()
