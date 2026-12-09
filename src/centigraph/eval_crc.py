"""Colorectal CODEX evaluation set (Schurch et al. 2020) [paper 4.1, C.2, C.7].

Per FOV (140 regions: reg001-070 of TMA A and B, bestFocus images, 92 channels = 23 cycles x 4, 0.377 um/px):
  1. nuclear image (HOECHST of cycle 1) log-transformed and rescaled between its 1st and 99.9th percentiles, Cellpose
     nuclear segmentation (cellpose-SAM, nuclear channel only; variant UNSPECIFIED in the paper);
  2. non-overlapping nearest-label expansion by 5 px -> cell masks (~1.9 um at 0.377 um/px);
  3. per-cell centroid and mean of every channel inside the expanded mask;
  4. author labels transferred by mutual nearest centroid within 10 px (~3.77 um); unmatched cells and author labels
     dirt, undefined or containing '/' get no evaluation label (the 25 remaining types).

  python -m centigraph.eval_crc prepare OUT [--gpu 0]        -> OUT/<fov>/{cells.npz, mask.npy, meta.json}, OUT/cells.parquet
  python -m centigraph.eval_crc select OUT [--intersect IDX.parquet ...] [--n-target N | --per-fov-cap K] [--name NAME]
                                                        -> OUT/scored_<NAME>.parquet (fov, cell, label_id, type, ...)
  python -m centigraph.eval_crc candidates OUT                -> prints the candidate definitions of the 52,158-cell set

Scored set [paper Table 1, Table 2, C.2, C.6]: the paper defines the CRC evaluation cells only as the matched and
filtered subset (C.2) and "the intersection of representation outputs on the fixed colorectal cell set" (C.6), and
reports 52,158 cells, 140 FOVs, 35 patients. It states no subsampling, FOV/patient/TMA subset or border rule for CRC.
With this segmentation the matched and filtered set is 201,529 cells (all 140 FOVs, 35 patients, 25 types), so the
paper's 52,158 (25.9%) is not reproduced by any rule the paper states; `candidates` lists what was checked. `select`
implements the stated definition (evaluated cells, intersected with the index files of every representation that
is scored) and, optionally, a per-FOV proportional random subsample to an exact target count (UNSPECIFIED; only to
match the paper's cell count, the paper does not describe it).
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.spatial import cKDTree

from .markers import canonical, NUCLEAR
from .paths import EVAL

CRC = EVAL / 'schurch2020_crc_codex'
EXCLUDE = {'dirt', 'undefined'}
MATCH_PX = 10.0
EXPAND_PX = 5


def fovs():
    out = []
    for tma in ('A', 'B'):
        for f in sorted((CRC / f'images/CRC_TMA_{tma}/bestFocus').glob('reg*.tif')):
            out.append((f'{f.name[:6]}_{tma}', f, tma))
    return out


def channel_names(tma):
    return [l.strip() for l in (CRC / f'images/CRC_TMA_{tma}/channelNames.txt').read_text().splitlines() if l.strip()]


def read_fov(path):
    import tifffile
    a = tifffile.imread(path)                       # (23, 4, H, W) TCYX
    return a.reshape(-1, *a.shape[-2:])             # cycle-major: channel = 4 * cycle + ch


def author_table():
    t = pd.read_csv(CRC / 'tables/CRC_clusters_neighborhoods_markers.csv',
                    usecols=['File Name', 'X:X', 'Y:Y', 'ClusterName', 'patients', 'groups', 'TMA_AB', 'Region'])
    return t.rename(columns={'File Name': 'fov', 'X:X': 'x', 'Y:Y': 'y', 'ClusterName': 'type', 'patients': 'patient'})


def mutual_nearest(a, b, r):
    """Pairs (i, j): a[i] and b[j] are each other's nearest neighbour and closer than r."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((0, 2), int)
    da, ia = cKDTree(b).query(a)
    db, ib = cKDTree(a).query(b)
    i = np.flatnonzero((ib[ia] == np.arange(len(a))) & (da < r))
    return np.stack([i, ia[i]], 1)


def segment_fov(img, names, model, batch=64):
    from skimage.segmentation import expand_labels
    nuc = [i for i, n in enumerate(names) if canonical(n) == NUCLEAR][0]
    x = np.log1p(img[nuc].astype(np.float32))
    lo, hi = np.percentile(x, 1), np.percentile(x, 99.9)
    x = np.clip((x - lo) / max(hi - lo, 1e-6), 0, 1)
    inp = np.stack([x, np.zeros_like(x), np.zeros_like(x)], -1)
    nuclei = model.eval(inp, channel_axis=-1, normalize=False, batch_size=batch)[0].astype(np.int32)
    return expand_labels(nuclei, EXPAND_PX), nuc


def quantify(mask, img):
    ids = np.unique(mask); ids = ids[ids > 0]
    yy, xx = np.indices(mask.shape)
    cy = ndimage.mean(yy, mask, ids); cx = ndimage.mean(xx, mask, ids)
    area = ndimage.sum(np.ones_like(mask), mask, ids)
    means = np.stack([ndimage.mean(img[c].astype(np.float32), mask, ids) for c in range(img.shape[0])], 1)
    return ids, np.stack([cx, cy], 1).astype(np.float32), area.astype(np.int32), means.astype(np.float32)


def prepare(out, gpu=0):
    import torch
    from cellpose import models
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    auth = author_table()
    model = models.CellposeModel(gpu=True, device=torch.device(f'cuda:{gpu}'))
    rows = []
    for fov, path, tma in fovs():
        d = out / fov
        names = channel_names(tma)
        if not (d / 'meta.json').exists():
            t0 = time.time()
            img = read_fov(path)
            mask, nuc = segment_fov(img, names, model)
            ids, xy, area, means = quantify(mask, img)
            d.mkdir(exist_ok=True)
            np.save(d / 'mask.npy', mask.astype(np.uint32))
            np.savez(d / 'cells.npz', label_id=ids, xy_px=xy, area=area, mean=means, names=np.asarray(names),
                     pixel_um=np.float32(0.377), shape=np.asarray(mask.shape))
            (d / 'meta.json').write_text(json.dumps(dict(fov=fov, image=str(path), n_cells=int(len(ids)), names=names,
                                                         nuclear=nuc, seconds=round(time.time() - t0, 1))))
        z = np.load(d / 'cells.npz')
        a = auth[auth.fov == fov].reset_index(drop=True)
        pairs = mutual_nearest(z['xy_px'], a[['x', 'y']].to_numpy(np.float32), MATCH_PX)
        lab = np.full(len(z['xy_px']), '', dtype=object)
        lab[pairs[:, 0]] = a.type.to_numpy()[pairs[:, 1]]
        keep = np.array([bool(l) and l not in EXCLUDE and '/' not in l for l in lab])
        info = a.iloc[0] if len(a) else None
        rows.append(pd.DataFrame(dict(fov=fov, cell=np.arange(len(lab)), label_id=z['label_id'], x=z['xy_px'][:, 0],
                                      y=z['xy_px'][:, 1], type=lab, evaluated=keep,
                                      patient=int(info.patient) if info is not None else -1,
                                      group=int(info.groups) if info is not None else -1, tma=tma)))
        print(fov, len(lab), 'matched', len(pairs), 'evaluated', int(keep.sum()), flush=True)
    t = pd.concat(rows, ignore_index=True)
    t.to_parquet(out / 'cells.parquet')
    ev = t[t.evaluated]
    print('cells', len(t), 'evaluated', len(ev), 'types', ev.type.nunique(), 'FOVs', ev.fov.nunique(),
          'patients', ev.patient.nunique())


def load_eval(out):
    t = pd.read_parquet(Path(out) / 'cells.parquet')
    return t[t.evaluated].reset_index(drop=True)


def intersect(t, idx_paths):
    """Keep cells present in every representation index (parquet/csv with fov and cell or label_id)."""
    for p in idx_paths:
        p = Path(p)
        r = pd.read_parquet(p) if p.suffix == '.parquet' else pd.read_csv(p)
        key = ['fov', 'cell'] if 'cell' in r.columns else ['fov', 'label_id']
        t = t.merge(r[key].drop_duplicates(), on=key, how='inner')
        print('intersect', p, '->', len(t), flush=True)
    return t


def proportional(t, n_target, seed=0):
    """Per-FOV random subsample, FOV quotas proportional to FOV size (largest remainder), total exactly n_target."""
    n = t.groupby('fov').size()
    q = n * n_target / n.sum()
    k = np.floor(q).astype(int)
    k[(q - k).sort_values(ascending=False).index[:n_target - int(k.sum())]] += 1
    rng = np.random.default_rng(seed)
    keep = np.zeros(len(t), bool)
    for fov, idx in t.groupby('fov').indices.items():
        keep[rng.choice(idx, int(k[fov]), replace=False)] = True
    return t[keep]


def capped(t, cap, seed=0):
    rng = np.random.default_rng(seed)
    keep = np.zeros(len(t), bool)
    for fov, idx in t.groupby('fov').indices.items():
        keep[rng.choice(idx, min(cap, len(idx)), replace=False)] = True
    return t[keep]


def select(out, intersect_paths=(), n_target=None, per_fov_cap=None, name='all', seed=0):
    t = intersect(load_eval(out), intersect_paths)
    if n_target:
        t = proportional(t, n_target, seed)
    elif per_fov_cap:
        t = capped(t, per_fov_cap, seed)
    t = t.sort_values(['fov', 'cell']).reset_index(drop=True)
    t.to_parquet(Path(out) / f'scored_{name}.parquet')
    print(name, 'cells', len(t), 'types', t.type.nunique(), 'FOVs', t.fov.nunique(), 'patients', t.patient.nunique(),
          'per TMA', t.tma.value_counts().to_dict())
    return t


def candidates(out):
    """Counts of every candidate definition checked against the paper's 52,158."""
    t = pd.read_parquet(Path(out) / 'cells.parquet')
    ev = t[t.evaluated]
    n = ev.groupby('fov').size().to_numpy()
    print('segmented', len(t), '| matched', int((t.type != '').sum()), '| matched+filtered (paper C.2)', len(ev))
    cap = next(c for c in range(1, 10000) if np.minimum(n, c).sum() >= 52158)
    print('per-FOV cap', cap - 1, '->', int(np.minimum(n, cap - 1).sum()), '; cap', cap, '->', int(np.minimum(n, cap).sum()))
    for m in (32, 112):
        ins = (ev.x >= m) & (ev.x < 1920 - m) & (ev.y >= m) & (ev.y < 1440 - m)
        print(f'crop of {2 * m} px fully inside the 1920x1440 FOV:', int(ins.sum()))
    auth = author_table()
    tot = dict(r3=0, r2=0, swap=0)
    for fov, g in t.groupby('fov'):
        z = np.load(Path(out) / fov / 'cells.npz'); xy = z['xy_px']
        a = auth[auth.fov == fov]; ok = np.array([l not in EXCLUDE and '/' not in l for l in a.type])
        b = a[['x', 'y']].to_numpy(np.float32)
        for k, (p, r) in dict(r3=(xy, 3.0), r2=(xy, 2.0), swap=(xy[:, ::-1], MATCH_PX)).items():
            pr = mutual_nearest(p, b, r); tot[k] += int(ok[pr[:, 1]].sum())
    print('match radius 3 px:', tot['r3'], '| radius 2 px:', tot['r2'], '| x/y swapped (bug):', tot['swap'])


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    a1 = sub.add_parser('prepare'); a1.add_argument('out'); a1.add_argument('--gpu', type=int, default=0)
    a2 = sub.add_parser('select'); a2.add_argument('out'); a2.add_argument('--intersect', nargs='*', default=[])
    a2.add_argument('--n-target', type=int); a2.add_argument('--per-fov-cap', type=int)
    a2.add_argument('--name', default='all'); a2.add_argument('--seed', type=int, default=0)
    a3 = sub.add_parser('candidates'); a3.add_argument('out')
    a = ap.parse_args()
    if a.cmd == 'prepare':
        prepare(a.out, a.gpu)
    elif a.cmd == 'select':
        select(a.out, a.intersect, a.n_target, a.per_fov_cap, a.name, a.seed)
    else:
        candidates(a.out)
