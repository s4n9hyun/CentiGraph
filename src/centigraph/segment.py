"""Cell segmentation and per-cell quantification of one sample image [paper 4.1, C.2].

Cellpose (Stringer et al. 2021) is the software family the paper names; the exact model variant was not pinned
(UNSPECIFIED). Here: Cellpose-SAM (cellpose 4, `cpsam`), whole-cell, input = [nuclear, max of the other channels],
each channel scaled by its sample-level 1st-99.9th percentile of nonzero pixels.

extra_nuclear (opt-in, e.g. ('lamin',)): when every nuclear stain is dim (P99.9 < DIM_NUCLEAR in the 8-bit viewer
data, as on most ImmunoAtlas COMET slides), source channels whose name contains one of the substrings and that do carry
signal (P99.9 >= DIM_NUCLEAR) join the nuclear input (max). They stay in the second input as well.

Whole-slide images are processed in core tiles (TILE px) with a MARGIN px context ring; a cell is kept only by the tile
whose core contains its centroid, so cells duplicated at tile seams (removed in the paper's corpus after the fact,
Table S1 caption) do not arise.

Output `<out>/cells.npz`: xy_px [n, 2] (x, y), area [n], mean [n, C] (raw units, every source channel), names [C],
pixel_um, shape; and `<out>/meta.json`.
  python -m centigraph.segment IMAGE OUT [--gpu 0]
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy import ndimage

from .markers import canonical, NUCLEAR
from .readers import open_image

TILE, MARGIN = 2048, 128
P_LO, P_HI = 1.0, 99.9
DIM_NUCLEAR = 16.0


def channel_percentiles(im, rng, n_tiles=48, size=512, p_lo=P_LO, p_hi=P_HI):
    """Per-channel (P1, P99.9) of nonzero pixels from random windows (whole-image percentiles of huge images)."""
    h, w = im.shape
    lo = np.zeros(len(im.names)); hi = np.ones(len(im.names))
    wins = [(int(rng.integers(0, max(1, h - size))), int(rng.integers(0, max(1, w - size)))) for _ in range(n_tiles)]
    for c in range(len(im.names)):
        vals = []
        for y, x in wins:
            r = im.region(c, y, min(h, y + size), x, min(w, x + size)).ravel()
            vals.append(r[r > 0][::4])
        v = np.concatenate(vals) if vals else np.zeros(1)
        if v.size:
            lo[c], hi[c] = np.percentile(v, p_lo), np.percentile(v, p_hi)
    return lo, np.maximum(hi, lo + 1e-6)


def cellpose_input(stack, nuc, others, lo, hi):
    s = (stack.astype(np.float32) - lo[:, None, None]) / (hi - lo)[:, None, None]
    s = np.clip(s, 0, 1)
    n = s[nuc].max(0) if len(nuc) else np.zeros(s.shape[1:], np.float32)
    m = s[others].max(0) if len(others) else np.zeros_like(n)
    return np.stack([n, m, np.zeros_like(n)], -1)


def quantify(labels, stack, offset, core):
    """Centroid, area and per-channel means of cells whose centroid lies in the tile core."""
    ids = np.unique(labels); ids = ids[ids > 0]
    if ids.size == 0:
        return None
    lab = labels.ravel()
    order = np.argsort(lab, kind='stable')
    cnt = np.bincount(lab, minlength=ids.max() + 1)[ids]
    yy, xx = np.indices(labels.shape)
    cy = ndimage.mean(yy, labels, ids); cx = ndimage.mean(xx, labels, ids)
    (y0, y1), (x0, x1) = core
    keep = (cy >= y0) & (cy < y1) & (cx >= x0) & (cx < x1)
    if not keep.any():
        return None
    ids, cnt, cy, cx = ids[keep], cnt[keep], cy[keep], cx[keep]
    means = np.stack([ndimage.mean(stack[c].astype(np.float32), labels, ids) for c in range(stack.shape[0])], 1)
    return np.stack([cx + offset[1], cy + offset[0]], 1), cnt, means


def drop_seam_duplicates(xy, tile=TILE, near=10.0, radius=3.0):
    """Indices to keep after removing cells segmented twice across a tile seam: the two copies get slightly different
    masks in the two tiles, so their centroids can fall on both sides of the seam. Pairs closer than `radius` px with
    both cells within `near` px of a seam keep one copy (the first)."""
    from scipy.spatial import cKDTree
    if len(xy) < 2:
        return np.arange(len(xy))
    d = lambda v: np.minimum(v % tile, tile - v % tile) < near
    at_seam = d(xy[:, 0]) | d(xy[:, 1])
    idx = np.flatnonzero(at_seam)
    drop = set()
    for i, j in cKDTree(xy[idx]).query_pairs(radius):
        a, b = idx[i], idx[j]
        if a not in drop and b not in drop:
            drop.add(max(a, b))
    return np.setdiff1d(np.arange(len(xy)), np.fromiter(drop, np.int64, len(drop)))


def nuclear_input(names, nuc, hi, extra_nuclear=()):
    """Nuclear input channels: the nuclear stains, plus the extra_nuclear channels when every nuclear stain is dim."""
    if not extra_nuclear or not nuc or max(hi[i] for i in nuc) >= DIM_NUCLEAR:
        return list(nuc)
    extra = [i for i, n in enumerate(names) if i not in nuc and hi[i] >= DIM_NUCLEAR
             and any(x in str(n).lower() for x in extra_nuclear)]
    return list(nuc) + extra


def segment(path, out, gpu=0, seed=0, batch=128, extra_nuclear=()):
    from cellpose import models
    import torch
    im = open_image(path)
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    canon = [canonical(n) for n in im.names]
    nuc = [i for i, c in enumerate(canon) if c == NUCLEAR]
    others = [i for i, c in enumerate(canon) if c not in (None, NUCLEAR)]
    lo, hi = channel_percentiles(im, rng)
    nuc_in = nuclear_input(im.names, nuc, hi, extra_nuclear)
    model = models.CellposeModel(gpu=True, device=torch.device(f'cuda:{gpu}'))
    h, w = im.shape
    xy, area, means = [], [], []
    t0 = time.time()
    for ty in range(0, h, TILE):
        for tx in range(0, w, TILE):
            y0, x0 = max(0, ty - MARGIN), max(0, tx - MARGIN)
            y1, x1 = min(h, ty + TILE + MARGIN), min(w, tx + TILE + MARGIN)
            stack = im.stack(y0, y1, x0, x1)
            if not stack[nuc_in].any() if nuc_in else not stack.any():
                continue
            x = cellpose_input(stack, nuc_in, others, lo, hi)
            if x[..., 0].max() == 0 and x[..., 1].max() == 0:
                continue
            labels = model.eval(x, channel_axis=-1, normalize=False, batch_size=batch)[0]
            r = quantify(labels.astype(np.int64), stack, (y0, x0),
                         ((ty - y0, min(ty + TILE, h) - y0), (tx - x0, min(tx + TILE, w) - x0)))
            if r is not None:
                xy.append(r[0]); area.append(r[1]); means.append(r[2])
    xy = np.concatenate(xy) if xy else np.zeros((0, 2))
    area = np.concatenate(area) if area else np.zeros(0)
    means = np.concatenate(means) if means else np.zeros((0, len(im.names)))
    n_raw = len(xy)
    keep = drop_seam_duplicates(xy)
    xy, area, means = xy[keep], area[keep], means[keep]
    np.savez(out / 'cells.npz', xy_px=xy.astype(np.float32), area=area.astype(np.int32), mean=means.astype(np.float32),
             names=np.asarray(im.names), canonical=np.asarray([c or '' for c in canon]),
             pixel_um=np.float32(im.pixel_um or np.nan), shape=np.asarray(im.shape))
    meta = dict(image=str(im.path), n_cells=int(len(xy)), n_seam_duplicates=int(n_raw - len(xy)), shape=list(im.shape), pixel_um=im.pixel_um,
                names=im.names, canonical=canon, nuclear=nuc, nuclear_input=nuc_in, extra_nuclear=list(extra_nuclear),
                p_lo=lo.tolist(), p_hi=hi.tolist(),
                model='cellpose ' + __import__('importlib.metadata').metadata.version('cellpose') + ' cpsam',
                tile=TILE, margin=MARGIN, seconds=round(time.time() - t0, 1),
                unreadable_chunks=sorted(map(list, getattr(im, 'bad_chunks', ()))))
    (out / 'meta.json').write_text(json.dumps(meta, indent=1))
    return meta


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('image'); ap.add_argument('out'); ap.add_argument('--gpu', type=int, default=0)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument('--extra_nuclear', nargs='*', default=())
    a = ap.parse_args()
    m = segment(a.image, a.out, a.gpu, batch=a.batch, extra_nuclear=tuple(a.extra_nuclear))
    print(json.dumps({k: m[k] for k in ('n_cells', 'shape', 'seconds')}))
