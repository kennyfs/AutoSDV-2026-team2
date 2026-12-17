"""0.1 m voxel centroid (as pcl_voxel_grid: mean xyz and intensity per floor(p/leaf) cell), binary PCD.
usage: voxel_pcd.py IN_PCD OUT_PCD [leaf]"""
import sys
import numpy as np
src, dst = sys.argv[1], sys.argv[2]; leaf = float(sys.argv[3]) if len(sys.argv) > 3 else 0.1
with open(src, 'rb') as f:
    n = 0
    while True:
        line = f.readline().decode()
        if line.startswith('POINTS'): n = int(line.split()[1])
        if line.startswith('DATA'): assert 'binary' in line; break
    a = np.frombuffer(f.read(n * 16), dtype='<f4').reshape(n, 4).astype(np.float64)
k = np.floor(a[:, :3] / leaf).astype(np.int64)
_, inv, cnt = np.unique(k, axis=0, return_inverse=True, return_counts=True)
inv = inv.reshape(-1); m = len(cnt)
out = np.zeros((m, 4))
for c in range(4):
    out[:, c] = np.bincount(inv, weights=a[:, c], minlength=m) / cnt
o = np.empty(m, dtype=[('x', '<f4'), ('y', '<f4'), ('z', '<f4'), ('intensity', '<f4')])
o['x'], o['y'], o['z'], o['intensity'] = out[:, 0], out[:, 1], out[:, 2], out[:, 3]
with open(dst, 'wb') as f:
    f.write((f'# .PCD v0.7 - Point Cloud Data file format\nVERSION 0.7\nFIELDS x y z intensity\n'
             f'SIZE 4 4 4 4\nTYPE F F F F\nCOUNT 1 1 1 1\nWIDTH {m}\nHEIGHT 1\n'
             f'VIEWPOINT 0 0 0 1 0 0 0\nPOINTS {m}\nDATA binary\n').encode())
    f.write(o.tobytes())
print(f'{n} -> {m} points, {dst}')
