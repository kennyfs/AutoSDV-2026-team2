"""Final overview (cleaned 0.1 m map, colour = height) and before/after crops.
usage: final_views.py UNCLEANED_PCD CLEANED_PCD OUT_DIR"""
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
F = -0.096   # floor z of this map (floorfit.json plane_c of the main map)


def read(p):
    with open(p, 'rb') as f:
        n = 0
        while True:
            l = f.readline().decode()
            if l.startswith('POINTS'): n = int(l.split()[1])
            if l.startswith('DATA'): break
        return np.frombuffer(f.read(n * 16), dtype='<f4').reshape(n, 4)


U, C, out = read(sys.argv[1]), read(sys.argv[2]), sys.argv[3]


def top(ax, A, box, s):
    m = (A[:, 2] > F + 0.15) & (A[:, 2] < F + 2.0)
    m &= (A[:, 0] > box[0]) & (A[:, 0] < box[1]) & (A[:, 1] > box[2]) & (A[:, 1] < box[3])
    o = np.argsort(A[m, 2])
    sc = ax.scatter(A[m, 0][o], A[m, 1][o], c=A[m, 2][o] - F, s=s, cmap='viridis', vmin=0.15, vmax=2.0, lw=0)
    ax.set_xlim(box[0], box[1]); ax.set_ylim(box[2], box[3]); ax.set_aspect('equal'); ax.grid(True, lw=0.3)
    return sc


box = [-28, 12.5, -11.5, 30]
fig, ax = plt.subplots(figsize=(15, 15.5), dpi=110)
sc = top(ax, C, box, 0.6)
fl = (C[:, 2] > F - 0.08) & (C[:, 2] < F + 0.08)
ax.scatter(C[fl, 0], C[fl, 1], s=0.15, c='0.85', lw=0, zorder=0)
ax.axhline(-1.0, xmax=(-21.9 - box[0]) / (box[1] - box[0]), color='r', lw=0.6, ls='--')
ax.plot([-21.9, -21.9], [box[2], -1.0], color='r', lw=0.6, ls='--')
fig.colorbar(sc, ax=ax, shrink=0.5, label='height above floor (m)')
ax.set_title(f'final pointcloud_map.pcd (0.1 m voxels, {len(C)} pts): obstacles floor+0.15..2.0 m coloured by height, floor light grey\n'
             'red dashed: south of here is the re-recorded lobby')
fig.tight_layout(); fig.savefig(f'{out}/final_top.png'); plt.close(fig)

crops = {'start (-5..1, -1.6..2.4)': [-5, 1, -1.6, 2.4], 'first corner / junction (-24.5..-17.5, -1.6..3.4)': [-24.5, -17.5, -1.6, 3.4],
         'top-right U-turn (0.5..6.5, 24..28)': [0.5, 6.5, 24, 28],
         'top-left corridor (-24.5..-15.5, 23.8..28.8)': [-24.5, -15.5, 23.8, 28.8]}
fig, axs = plt.subplots(len(crops), 2, figsize=(14, 4.6 * len(crops)), dpi=100)
for r, (name, b) in enumerate(crops.items()):
    for k, (lab, A) in enumerate((('before (uncleaned)', U), ('after (cleaned)', C))):
        top(axs[r, k], A, b, 6); axs[r, k].set_title(f'{name}: {lab}', fontsize=10)
fig.tight_layout(); fig.savefig(f'{out}/before_after.png')
