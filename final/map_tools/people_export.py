"""Write the merged map with and without detected people (raw PCDs) from people.py's saved points.
usage: people_export.py STATS_DIR CLUSTER_DIR OUT_DIR"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
st, cd, out = sys.argv[1:4]
P = np.load(f'{st}/P_all.npy'); I = np.load(f'{st}/I_all.npy'); K = np.load(f'{st}/KEEP_all.npy')
rm = np.load(f'{cd}/remove.npy')


def write_pcd(path, pts, inten):
    a = np.empty(len(pts), dtype=[('x', '<f4'), ('y', '<f4'), ('z', '<f4'), ('intensity', '<f4')])
    a['x'], a['y'], a['z'], a['intensity'] = pts[:, 0], pts[:, 1], pts[:, 2], inten
    with open(path, 'wb') as f:
        f.write((f'# .PCD v0.7 - Point Cloud Data file format\nVERSION 0.7\nFIELDS x y z intensity\n'
                 f'SIZE 4 4 4 4\nTYPE F F F F\nCOUNT 1 1 1 1\nWIDTH {len(a)}\nHEIGHT 1\n'
                 f'VIEWPOINT 0 0 0 1 0 0 0\nPOINTS {len(a)}\nDATA binary\n').encode())
        f.write(a.tobytes())


write_pcd(f'{out}/raw_uncleaned.pcd', P[K], I[K])
write_pcd(f'{out}/raw_cleaned.pcd', P[K & ~rm], I[K & ~rm])
print('kept', K.sum(), 'removed', (K & rm).sum(), 'cleaned', (K & ~rm).sum())
