"""Training-free neighbourhood controls on the spora-bench cohorts, matched to CentiGraph's graph (k = 8), as
non-learned neighbourhood baselines.

  markers_mean8   [z_i, mean of z over the 8 nearest spatial neighbours]   (the input CentiGraph's local view sees, flat)
  markers_avg8    mean of z over the cell and its 8 nearest neighbours      (plain neighbourhood smoothing)

z = the `markers` control of centigraph.evaluate (log1p, z-scored per marker within the FOV, all segmented cells of the FOV),
neighbours among all segmented cells of the FOV, self excluded; rows in the same order as markers.npz.
Sets whose FOVs have different panels (moldoveanu2022spatially) use the markers measured in every FOV, as
scripts/controls_common.py does.
  usage: sb_controls_k8.py DATASET_DIR OUT_DIR [--common]"""
import glob
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

import centigraph.evaluate as ev

ds, out = sys.argv[1], Path(sys.argv[2])
K = 8
if '--common' in sys.argv:
    common = None
    for f in sorted(glob.glob(str(Path(ds) / '*/cells.npz'))):
        z = np.load(f)
        if len(z['label_id']) == 0:
            continue
        s = {n for n in ev.npz_canonical(z) if n and n != ev.NUCLEAR}
        common = s if common is None else common & s
    _orig = ev.marker_table

    def marker_table(dataset_dir, fov, keep_nuclear=False, floored=False):
        m, use, xy = _orig(dataset_dir, fov, keep_nuclear, floored)
        k = [i for i, n in enumerate(use) if n in common]
        return m[:, k], [use[i] for i in k], xy
    ev.marker_table = marker_table
    print('common markers', len(common), flush=True)

cells = ev.load_cells(ds)
res = {'markers_mean8': [], 'markers_avg8': []}
fovs, ids = [], []
for fov, g in cells.groupby('fov', sort=True):
    m, names, xy = ev.marker_table(ds, fov)
    z = ev.log_z(m)
    i = g['cell'].to_numpy()
    kk = min(K, len(xy) - 1)
    _, nb = cKDTree(xy).query(xy[i], k=kk + 1)
    nb = np.asarray(nb).reshape(len(i), -1)
    nbr = np.stack([r[r != c][:kk] for r, c in zip(nb, i)])
    nbm = z[nbr].mean(1)
    res['markers_mean8'].append(np.concatenate([z[i], nbm], 1))
    res['markers_avg8'].append((z[i] + nbm * kk) / (kk + 1))
    fovs.append(np.full(len(i), fov)); ids.append(i)
fov = np.concatenate(fovs); cell = np.concatenate(ids)
ref = np.load(out / 'markers.npz', allow_pickle=True)          # same rows as the scored markers control
assert (ref['fov'].astype(str) == fov).all() and (ref['cell'] == cell).all(), 'row order differs from markers.npz'
for k, v in res.items():
    ev.save_emb(out / f'{k}.npz', np.concatenate(v), fov, cell)
    print(k, np.concatenate(v).shape, flush=True)
