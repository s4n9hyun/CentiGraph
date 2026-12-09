"""Processed corpus, sampler and view construction [paper 3.1, 3.4, 4.1, C.3, C.5].

A processed sample is a folder `CORPUS/<row>/<sample>/` of .npy arrays (memory-mapped):
  markers.npy   [n, 152] float16   standardised marker values (0 where unmeasured)       features.standardize_markers
  measured.npy  [n, 152] bool      measurement indicators
  xy.npy        [n, 2]   float32   min-max normalised coordinates (per axis, per sample)
  nbr.npy       [n, 8]   int32     outgoing kNN neighbours (k reduced for tiny samples; padded with -1)
  crop_feat.npy [n, 256] float16   frozen CNN feature of the 64 px cell crop
  tile_of.npy   [n]      int32     row of the cell's 256 px grid tile in tile_feat
  tile_feat.npy [T, 256] float16   frozen CNN feature of each grid tile
  comp_local.npy / comp_tile.npy [n, 10] float16 (optional composition input, off in the released model)
  meta.json     {"row": ..., "sample": ..., "n_cells": ...}

Sampling: centres are drawn with replacement; each dataset row (Table S1 entry) gets equal probability mass, and
within a row every eligible centre has the same probability (weight inverse to the row's centre count) [C.5].
"""
import json
from pathlib import Path

import numpy as np
import torch

from .graph import local_view, global_view, GLOBAL_CAP

LOCAL_CAP = 9
MARKER_DROPOUT = 0.1
IMAGE_DROPOUT = 0.1
COORD_JITTER = 0.01
CENTER_MASK = 0.3


IMAGE_FIELDS = ('crop_feat', 'tile_of', 'tile_feat')
IMAGE_DIM = 256


class Sample:
    FIELDS = ('markers', 'measured', 'xy', 'nbr') + IMAGE_FIELDS

    def __init__(self, path: Path, composition: bool = False, markers: str = 'markers', image: bool = True):
        """image=False (the --no_image ablation) does not read the frozen CNN features; views then carry zeros there,
        which the model without image projections never reads."""
        self.path = Path(path)
        self.meta = json.loads((self.path / 'meta.json').read_text())
        f = self.FIELDS + (('comp_local', 'comp_tile') if composition else ())
        for k in f:            # markers='markers_floored' reads the floored marker file into the same field
            if not image and k in IMAGE_FIELDS:
                setattr(self, k, None)
                continue
            setattr(self, k, np.load(self.path / f'{markers if k == "markers" else k}.npy', mmap_mode='r'))
        self.n = len(self.xy)
        self.composition = composition
        self._nbr = None

    @property
    def neighbours(self):          # list-of-arrays view without the -1 padding, cached per worker
        if self._nbr is None:
            nb = np.asarray(self.nbr)
            self._nbr = nb if (nb >= 0).all() else [r[r >= 0] for r in nb]
        return self._nbr


class Corpus:
    def __init__(self, root: Path, rows: list | None = None, composition: bool = False, markers: str = 'markers',
                 image: bool = True):
        root = Path(root)
        self.samples, self.row_of = [], []
        row_names = sorted(p.name for p in root.iterdir() if p.is_dir()) if rows is None else rows
        self.rows = row_names
        for r, name in enumerate(row_names):
            for sp in sorted((root / name).iterdir()):
                if (sp / 'meta.json').exists():
                    self.samples.append(Sample(sp, composition, markers, image))
                    self.row_of.append(r)
        self.row_of = np.asarray(self.row_of)
        self.cells_per_sample = np.asarray([s.n for s in self.samples], dtype=np.int64)

    def draw(self, rng: np.random.Generator, b: int):
        """b (sample, cell) centres: row uniform, then sample proportional to cells, then cell uniform."""
        rows = rng.integers(0, len(self.rows), b)
        out = []
        for r in rows:
            idx = np.flatnonzero(self.row_of == r)
            w = self.cells_per_sample[idx].astype(np.float64)
            s = idx[rng.choice(len(idx), p=w / w.sum())] if len(idx) > 1 else idx[0]
            out.append((int(s), int(rng.integers(0, self.samples[s].n))))
        return out


def _rotate(rel: np.ndarray, rng) -> np.ndarray:
    t = rng.uniform(0, 2 * np.pi)
    c, s = np.cos(t), np.sin(t)
    return rel @ np.array([[c, -s], [s, c]], dtype=np.float32).T


def build_view(sample: Sample, nodes: np.ndarray, view: int, rng=None, augment: bool = True,
               center_mask: float = 0.0):
    """Arrays of one view. view 0 = local (cell crop features), 1 = global (tile features)."""
    a = nodes[0]
    xy = np.asarray(sample.xy[nodes], dtype=np.float32)
    if augment:
        xy = xy + rng.normal(0, COORD_JITTER, xy.shape).astype(np.float32)
    rel = xy - xy[0]
    if augment:
        rel = _rotate(rel, rng)
    geom = np.concatenate([rel, np.linalg.norm(rel, axis=1, keepdims=True)], 1).astype(np.float32)
    markers = np.asarray(sample.markers[nodes], dtype=np.float32)
    present = np.asarray(sample.measured[nodes], dtype=np.float32)
    if sample.crop_feat is None:             # no-image ablation: zeros, same random draws below
        image = np.zeros((len(nodes), IMAGE_DIM), np.float32)
    elif view == 0:
        image = np.asarray(sample.crop_feat[nodes], dtype=np.float32)
    else:
        image = np.asarray(sample.tile_feat[np.asarray(sample.tile_of[nodes])], dtype=np.float32)
    if augment:
        keep = (rng.random(markers.shape) >= MARKER_DROPOUT).astype(np.float32)
        markers, present = markers * keep, present * keep
        image = image * (rng.random((len(nodes), 1)) >= IMAGE_DROPOUT).astype(np.float32)
    if center_mask > 0:                       # extra Bernoulli mask on the focal cell's markers [B.3]
        hide = (rng.random(markers.shape[1]) < center_mask).astype(np.float32)
        markers[0] *= 1 - hide
        present[0] *= 1 - hide
    v = dict(markers=markers, present=present, geom=geom, image=image, nodes=nodes)
    if sample.composition:
        comp = np.asarray((sample.comp_local if view == 0 else sample.comp_tile)[nodes], dtype=np.float32)
        avail = np.isfinite(comp).all(1).astype(np.float32)
        if view == 0:
            avail[0] = 0                      # local ratios exclude the cell itself; stored per cell already
        v['comp'] = np.nan_to_num(comp)
        v['comp_avail'] = avail
    return v


def adjacency(sample: Sample, nodes: np.ndarray) -> np.ndarray:
    m = len(nodes)
    adj = np.zeros((m, m), dtype=bool)
    lut = {int(v): i for i, v in enumerate(nodes)}
    nb = sample.neighbours
    for i, u in enumerate(nodes):
        for v in nb[u]:
            j = lut.get(int(v))
            if j is not None:
                adj[i, j] = adj[j, i] = True
    return adj


def pad(views: list, cap: int, view_id: int) -> dict:
    b = len(views)
    v0 = views[0]
    out = {k: np.zeros((b, cap) + v0[k].shape[1:], dtype=np.float32) for k in v0 if k not in ('nodes', 'adj')}
    valid = np.zeros((b, cap), dtype=bool)
    adj = np.zeros((b, cap, cap), dtype=bool)
    for i, v in enumerate(views):
        m = len(v['nodes'])
        for k in out:
            out[k][i, :m] = v[k]
        valid[i, :m] = True
        adj[i, :m, :m] = v['adj']
    t = {k: torch.from_numpy(x) for k, x in out.items()}
    t['valid'] = torch.from_numpy(valid)
    t['adj'] = torch.from_numpy(adj)
    t['view'] = torch.full((b,), view_id, dtype=torch.long)
    return t


def make_batch(corpus: Corpus, centres: list, rng: np.random.Generator) -> dict:
    """Four views per centre: student local, student global, teacher global (independent augmentation), and the
    separately augmented local view with the extra centre mask, plus the unaugmented reconstruction target."""
    sl, sg, tg, rc, tgt, msk = [], [], [], [], [], []
    for s, a in centres:
        smp = corpus.samples[s]
        nb = smp.neighbours
        ln = local_view(nb, a)
        gn = global_view(nb, a, cap=GLOBAL_CAP)
        la, ga = adjacency(smp, ln), adjacency(smp, gn)
        for lst, nodes, adj, view, cm in ((sl, ln, la, 0, 0.0), (sg, gn, ga, 1, 0.0), (tg, gn, ga, 1, 0.0),
                                          (rc, ln, la, 0, CENTER_MASK)):
            v = build_view(smp, nodes, view, rng, True, cm)
            v['adj'] = adj
            lst.append(v)
        tgt.append(np.asarray(smp.markers[a], dtype=np.float32))
        msk.append(np.asarray(smp.measured[a], dtype=np.float32))
    return dict(student_local=pad(sl, LOCAL_CAP, 0), student_global=pad(sg, GLOBAL_CAP, 1),
                teacher_global=pad(tg, GLOBAL_CAP, 1), recon_local=pad(rc, LOCAL_CAP, 0),
                target=torch.from_numpy(np.stack(tgt)), measured=torch.from_numpy(np.stack(msk)))


def inference_view(sample: Sample, cells: np.ndarray) -> dict:
    """Unaugmented local views for inference [paper 3.4, Inference]."""
    nb = sample.neighbours
    vs = []
    for a in cells:
        n = local_view(nb, int(a))
        v = build_view(sample, n, 0, None, augment=False)
        v['adj'] = adjacency(sample, n)
        vs.append(v)
    return pad(vs, LOCAL_CAP, 0)


class Stream(torch.utils.data.IterableDataset):
    """Endless stream of batches; each worker (and DDP rank) has its own RNG stream."""

    def __init__(self, root, batch: int, seed: int, rank: int = 0, composition: bool = False, markers: str = 'markers',
                 image: bool = True):
        self.root, self.batch, self.seed, self.rank, self.composition = root, batch, seed, rank, composition
        self.markers, self.image = markers, image

    def __iter__(self):
        wi = torch.utils.data.get_worker_info()
        wid = wi.id if wi else 0
        rng = np.random.default_rng([self.seed, self.rank, wid])
        corpus = Corpus(self.root, composition=self.composition, markers=self.markers, image=self.image)
        while True:
            yield make_batch(corpus, corpus.draw(rng, self.batch), rng)
