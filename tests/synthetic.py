"""Write a tiny synthetic corpus in the documented shard format (for tests and smoke runs)."""
import json
import sys
from pathlib import Path

import numpy as np

from centigraph.features import standardize_markers, minmax_coords
from centigraph.graph import knn_graph


def write(root: Path, rows=('row_a', 'row_b'), samples=2, n=400, seed=0):
    rng = np.random.default_rng(seed)
    for r in rows:
        for s in range(samples):
            d = root / r / f's{s}'
            d.mkdir(parents=True, exist_ok=True)
            xy = rng.uniform(0, 2000, (n, 2))
            meas = np.zeros(152, bool); meas[rng.choice(152, 30, replace=False)] = True
            raw = rng.gamma(2, 50, (n, 152)) * meas
            nb = knn_graph(xy).astype(np.int32)
            t = (xy[:, 1] // 256).astype(int) * 8 + (xy[:, 0] // 256).astype(int)
            np.save(d / 'markers.npy', standardize_markers(raw, meas).astype(np.float16))
            np.save(d / 'measured.npy', np.broadcast_to(meas, (n, 152)).copy())
            np.save(d / 'xy.npy', minmax_coords(xy))
            np.save(d / 'nbr.npy', nb)
            np.save(d / 'crop_feat.npy', rng.normal(size=(n, 256)).astype(np.float16))
            np.save(d / 'tile_of.npy', t.astype(np.int32))
            np.save(d / 'tile_feat.npy', rng.normal(size=(64, 256)).astype(np.float16))
            (d / 'meta.json').write_text(json.dumps({'row': r, 'sample': f's{s}', 'n_cells': n}))


if __name__ == '__main__':
    write(Path(sys.argv[1]))
