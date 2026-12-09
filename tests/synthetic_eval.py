"""Synthetic evaluation set in the centigraph.eval_crc layout (cells.parquet + <fov>/{cells.npz, meta.json, image.tif})."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

NAMES = ['HOECHST1', 'blank', 'CD3 - T cells', 'CD20 - B cells', 'CD68 - macrophages', 'Cytokeratin - epithelia',
         'Vimentin - stroma', 'CD31 - vasculature', 'Ki67 - proliferation', 'HOECHST2', 'CD4 - T helper',
         'CD8 - cytotoxic T cells', 'FOXP3 - Tregs', 'CD45 - immune', 'HLA-DR - MHC-II', 'CD11c - DCs', 'aSMA - smooth muscle']


def make_dataset(root, n_fov=8, n_per_fov=600, n_types=5, size=640, image=True, seed=0):
    """Cell types are spatially organised (type = horizontal band of the FOV, with 20 % noise); marker means depend on
    the type; 2 FOVs per patient, patients alternate between group 1 and 2, FOVs alternate between TMA A and B."""
    rng = np.random.default_rng(seed)
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    prof = rng.gamma(2.0, 200.0, (n_types, len(NAMES)))
    prof[:, [0, 9]] = 3000.0; prof[:, 1] = 5.0
    rows = []
    for f in range(n_fov):
        fov = f'reg{f + 1:03d}_{"AB"[f % 2]}'
        d = root / fov
        d.mkdir(exist_ok=True)
        xy = rng.uniform(8, size - 8, (n_per_fov, 2)).astype(np.float32)
        t = np.minimum((xy[:, 1] / size * n_types).astype(int), n_types - 1)
        flip = rng.random(n_per_fov) < 0.2
        t[flip] = rng.integers(0, n_types, flip.sum())
        mean = prof[t] * rng.lognormal(0, 0.3, (n_per_fov, len(NAMES)))
        mean *= 1.0 + 0.3 * (f % 2)                   # TMA batch effect on raw intensities
        np.savez(d / 'cells.npz', label_id=np.arange(1, n_per_fov + 1), xy_px=xy, area=np.full(n_per_fov, 80),
                 mean=mean.astype(np.float32), names=np.asarray(NAMES), pixel_um=np.float32(0.377),
                 shape=np.asarray([size, size]))
        meta = dict(fov=fov, n_cells=n_per_fov, names=NAMES)
        if image:
            import tifffile
            img = np.zeros((len(NAMES), size, size), np.uint16)
            yy, xx = np.mgrid[-4:5, -4:5]
            disk = (yy ** 2 + xx ** 2) <= 16
            for i, (x, y) in enumerate(np.round(xy).astype(int)):
                sl = (slice(y - 4, y + 5), slice(x - 4, x + 5))
                img[:, sl[0], sl[1]] = np.where(disk, mean[i][:, None, None], img[:, sl[0], sl[1]]).astype(np.uint16)
            tifffile.imwrite(d / 'image.tif', img, ome=True, metadata={'axes': 'CYX', 'Channel': {'Name': NAMES}})
            meta['image'] = str(d / 'image.tif')
        (d / 'meta.json').write_text(json.dumps(meta))
        patient = f // 2
        rows.append(pd.DataFrame(dict(fov=fov, cell=np.arange(n_per_fov), label_id=np.arange(1, n_per_fov + 1),
                                      x=xy[:, 0], y=xy[:, 1], type=[f'type{k}' for k in t],
                                      evaluated=rng.random(n_per_fov) < 0.9, patient=patient,
                                      group=1 + patient % 2, tma='AB'[f % 2])))
    t = pd.concat(rows, ignore_index=True)
    t.to_parquet(root / 'cells.parquet')
    return t
