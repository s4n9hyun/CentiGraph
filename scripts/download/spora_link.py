"""Make one corpus row folder per spora cohort: data/raw/spora_<name>/<tissue_id>.ome.zarr -> symlink to the
downloaded image (native resolution, or the 1.0 mpp copy when spora has no native image). Only train-split tissues
are linked; a test tissue found on disk is an error. Re-run after downloads; existing links are kept.

  python scripts/download/spora_link.py NAME ...
"""
import os
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(os.environ.get('CENTIGRAPH_ROOT', Path(__file__).resolve().parents[3])).resolve()
SP = ROOT / 'data/raw/spora'


def link(name):
    t = pd.read_parquet(SP / name / 'metadata/tissues.parquet')
    split = dict(zip(t['tissue_id'], t['split']))
    imgs = {}
    for z in sorted(SP.glob(f'{name}/*/*mpp/images/*.ome.zarr')):
        if z.parts[-4] == 'he':                       # H&E stains are not multiplex marker images: never linked
            continue
        tid = z.name[:-len('.ome.zarr')]
        res = float(re.search(r'/(\d+_\d+)mpp/', str(z)).group(1).replace('_', '.'))
        if split.get(tid) != 'train':
            raise SystemExit(f'{name}: {tid} is {split.get(tid)!r}, not train: remove it from the download')
        if tid not in imgs or res < imgs[tid][0]:     # prefer the native (finest) resolution
            imgs[tid] = (res, z)
    out = ROOT / 'data/raw' / f'spora_{name}'
    out.mkdir(exist_ok=True)
    for tid, (res, z) in imgs.items():
        l = out / z.name
        if not l.exists():
            l.symlink_to(z)
    by_res = pd.Series([r for r, _ in imgs.values()]).value_counts().to_dict()
    print(f'{name}: {len(imgs)} train tissues linked in {out.name} (by mpp: {by_res}); '
          f'train in metadata: {sum(v == "train" for v in split.values())}')


if __name__ == '__main__':
    for n in sys.argv[1:]:
        link(n)
