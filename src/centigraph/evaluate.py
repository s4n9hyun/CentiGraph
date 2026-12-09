"""Evaluation CLI: CentiGraph embeddings for an evaluation set, controls, and the paper's tables [4.2, 4.3, 5, C.6, C.7].

Two environments (torch is only in envs/centigraph, scib/kBET/scGraph only in envs/eval):

  # (a) CentiGraph embeddings (the training env; CPU or --device cuda)
  python -m centigraph.evaluate embed DATASET_DIR OUT.npz --ckpt RESULTS/centigraph/ckpt/step_20000.pt \
      --image_encoder RESULTS/image_encoder/ckpt/step_200000.pt --vocab configs/vocab.tsv
  python -m centigraph.evaluate embed DATASET_DIR OUT.npz --untrained --seed 17 --config RESULTS/centigraph/config.json ...
  # controls (either env; numpy / sklearn only)
  python -m centigraph.evaluate controls DATASET_DIR OUT_DIR [--kronos results/baselines/kronos/crc.npz]
  # (b) scoring (envs/eval; export R_HOME=$CENTIGRAPH_ROOT/envs/eval/lib/R)
  python -m centigraph.evaluate score DATASET_DIR OUT_DIR --emb centigraph_s17=... --emb centigraph_s18=... --emb centigraph_s19=... \
      --emb kronos=... --emb markers=OUT_DIR/markers.npz --group centigraph=centigraph_s17,centigraph_s18,centigraph_s19 --reference kronos
  python -m centigraph.evaluate patient DATASET_DIR OUT_DIR --emb ... --group centigraph=... --reference kronos --target group

Evaluation-set layout (as written by centigraph.eval_crc prepare): DATASET_DIR/cells.parquet with one row per segmented cell
(columns fov, cell, x, y, label column, `evaluated`, patient, batch column, ...), and per FOV DATASET_DIR/<fov>/cells.npz
(xy_px [n, 2], mean [n, C], names [C]) and <fov>/meta.json ("image": source image path, "names"). `cell` is the row index
into that FOV's cells.npz.

Embedding files: .npz with `emb` [n, d] float, `fov` [n] str, `cell` [n] int (keys `X`/`embedding` and `label_id`
instead of `cell` are also read), .parquet with columns fov, cell and numeric feature columns, or a folder with
embeddings.npy [n, d] + index.parquet (row, fov, cell), the layout of results/baselines/kronos/<set>.  Every representation
is scored on the intersection of the cells present in all files (C.6: "intersection of representation outputs").
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .markers import canonical, NUCLEAR
from .features import floor_p1_p99   # Table S7 background-floored input (shared with build_corpus)


# ============================================================================================ dataset and embedding IO
def load_cells(dataset_dir, select='evaluated'):
    t = pd.read_parquet(Path(dataset_dir) / 'cells.parquet')
    t['fov'] = t['fov'].astype(str)
    if select and select in t:
        t = t[t[select].astype(bool)]
    return t.reset_index(drop=True)


def save_emb(path, emb, fov, cell, **extra):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, emb=np.asarray(emb, np.float32), fov=np.asarray(fov).astype(str), cell=np.asarray(cell, np.int64),
             **extra)


def load_emb(path, cells: pd.DataFrame | None = None) -> pd.DataFrame:
    """-> DataFrame indexed by (fov, cell) with the feature matrix in column 'emb' as rows (object) and an array."""
    path = Path(path)
    if path.is_dir():                         # results/baselines/kronos/<set>: embeddings.npy + index.parquet (row order)
        ix = pd.read_parquet(path / 'index.parquet')
        x = np.load(path / 'embeddings.npy', mmap_mode='r')
        if 'row' in ix and not (ix['row'].to_numpy() == np.arange(len(ix))).all():
            raise ValueError(f'{path}: index rows are not in file order')
        idx = pd.MultiIndex.from_arrays([ix['fov'].astype(str).to_numpy(), ix['cell'].to_numpy(np.int64)],
                                        names=['fov', 'cell'])
        return x, idx
    if path.suffix == '.parquet':
        d = pd.read_parquet(path)
        fov, key = d['fov'].astype(str).to_numpy(), d['cell'].to_numpy()
        x = d.drop(columns=[c for c in d if c in ('fov', 'cell', 'label_id')]).select_dtypes('number').to_numpy(np.float32)
        kind = 'cell'
    else:
        z = np.load(path, allow_pickle=True)            # local files only (object string arrays)
        x = next(z[k] for k in ('emb', 'X', 'embedding') if k in z.files).astype(np.float32)
        fov = z['fov'].astype(str)
        kind = 'cell' if 'cell' in z.files else 'label_id'
        key = z[kind]
    if kind == 'label_id':                    # map segmentation label ids to cell rows via cells.parquet
        if cells is None:
            raise ValueError(f'{path}: label_id keys need the cell table')
        m = cells.set_index(['fov', 'label_id'])['cell']
        key = m.reindex(pd.MultiIndex.from_arrays([fov, key])).to_numpy()
        ok = np.isfinite(key.astype(float))
        x, fov, key = x[ok], fov[ok], key[ok]
    idx = pd.MultiIndex.from_arrays([fov, np.asarray(key, np.int64)], names=['fov', 'cell'])
    if idx.has_duplicates:
        raise ValueError(f'{path}: duplicated (fov, cell) keys')
    return x, idx


def align(cells: pd.DataFrame, embs: dict):
    """Restrict the scored cells to the intersection of all representations; returns (cells, {name: array})."""
    idx = pd.MultiIndex.from_frame(cells[['fov', 'cell']].astype({'fov': str, 'cell': np.int64}))
    keep = np.ones(len(cells), bool)
    for name, (_, ix) in embs.items():
        keep &= idx.isin(ix)
    cells = cells[keep].reset_index(drop=True)
    idx = idx[keep]
    out = {}
    for name, (x, ix) in embs.items():
        pos = ix.get_indexer(idx)
        order = np.argsort(pos)                   # sorted gather (fast on memory-mapped files)
        y = np.empty((len(pos), x.shape[1]), np.float32)
        y[order] = x[pos[order]]
        out[name] = y
    return cells, out


# ============================================================================================ measured-marker controls
def npz_canonical(z):
    """Canonical channel names of a cells.npz: its own `canonical` array when the preparation step corrected names
    (cHL CODEX: file 'CD46' is CD45, 'Cytokeritin' is PANCK), else canonical() of the stored names."""
    if 'canonical' in z.files:
        return [str(n) for n in z['canonical']]
    return [canonical(str(n)) or '' for n in z['names']]


def marker_table(dataset_dir, fov, keep_nuclear=False, floored=False):
    """Mean intensities of one FOV's canonical marker channels (duplicate names averaged; blank / non-marker channels
    dropped; nuclear stains dropped unless keep_nuclear).  UNSPECIFIED: the paper's marker set for the baseline (CRC:
    56 antibody channels here; KRONOS used 51)."""
    z = np.load(Path(dataset_dir) / fov / 'cells.npz')
    names = npz_canonical(z)
    use = sorted({n for n in names if n and (keep_nuclear or n != NUCLEAR)})
    raw = floor_p1_p99(z['mean']) if floored else z['mean']
    m = np.stack([raw[:, [i for i, n in enumerate(names) if n == u]].mean(1) for u in use], 1)
    return m.astype(np.float64), use, z['xy_px'].astype(np.float64)


def log_z(m):
    """Measured-marker baseline [4.2 L213-215]: log(1 + x), standardised per marker within the FOV."""
    x = np.log1p(np.clip(m, 0, None))
    sd = x.std(0)
    return ((x - x.mean(0)) / np.where(sd < 1e-6, 1, sd)).astype(np.float32)


def equal_block_weight(*blocks):
    """Concatenate blocks scaled to equal total variance (UNSPECIFIED: 'equal block weight' read as each block divided
    by the square root of its summed column variances)."""
    out = []
    for b in blocks:
        b = np.asarray(b, np.float64)
        b = b - b.mean(0)
        out.append(b / np.sqrt(max(b.var(0).sum(), 1e-12)))
    return np.concatenate(out, 1).astype(np.float32)


def coord_lookup(dataset_dir):
    """Per-FOV z-scored coordinates of every segmented cell, indexed by (fov, cell)."""
    t = load_cells(dataset_dir, select=None)
    z = t.groupby('fov')[['x', 'y']].transform(lambda s: (s - s.mean()) / max(s.std(ddof=0), 1e-9))
    z.index = pd.MultiIndex.from_arrays([t['fov'].astype(str), t['cell'].astype(np.int64)], names=['fov', 'cell'])
    return z


def fov_coords(xy):
    """Coordinates for the coordinate controls: per-FOV z-scored pixel coordinates (UNSPECIFIED normalisation)."""
    xy = np.asarray(xy, np.float64)
    return ((xy - xy.mean(0)) / np.maximum(xy.std(0), 1e-9)).astype(np.float32)


def build_controls(dataset_dir, cells: pd.DataFrame, k_banksy=12, noise_frac=0.9, seed=0, keep_nuclear=False,
                   floored=False):
    """Marker-based controls on the scored cells [4.2 L207-215, Table S5]:
      markers         log1p + per-FOV z-score of the measured markers (z over all segmented cells of the FOV)
      markers_coords  markers and coordinates at equal block weight
      markers_mean12  markers concatenated with the mean of their 12 nearest spatial neighbours' markers (BANKSY-style;
                      neighbours among all segmented cells of the FOV, self excluded; UNSPECIFIED: no lambda weighting)
      coords_noise    per-FOV z-scored coordinates + isotropic Gaussian noise with sd = noise_frac x the FOV's median
                      nearest-neighbour distance (UNSPECIFIED noise model and scale; 0.9 gives overlap@8 = 0.649 on
                      every 7th CRC FOV, the paper's CRC value, i.e. it is calibrated to the paper)"""
    from scipy.spatial import cKDTree
    rng = np.random.default_rng(seed)
    out = {k: [] for k in ('markers', 'markers_coords', 'markers_mean12', 'coords_noise')}
    order = []
    names0 = None
    for fov, g in cells.groupby('fov', sort=True):
        m, names, xy = marker_table(dataset_dir, fov, keep_nuclear, floored)
        if names0 is None:
            names0 = names
        elif names != names0:
            raise ValueError(f'{fov}: marker set differs from the first FOV')
        z = log_z(m)
        i = g['cell'].to_numpy()
        kk = min(k_banksy, len(xy) - 1)
        _, nb = cKDTree(xy).query(xy[i], k=kk + 1)
        nb = np.asarray(nb).reshape(len(i), -1)
        nbm = np.stack([z[r[r != c][:kk]].mean(0) for r, c in zip(nb, i)])
        c = fov_coords(xy)[i]
        d, _ = cKDTree(c).query(c, k=2) if len(c) > 1 else (np.ones((len(c), 2)), None)
        sd = noise_frac * float(np.median(np.asarray(d)[:, 1]))
        out['markers'].append(z[i])
        out['markers_mean12'].append(np.concatenate([z[i], nbm], 1))
        out['coords_noise'].append(c + rng.normal(0, sd, c.shape).astype(np.float32))
        out['markers_coords'].append((z[i], c))
        order.append(g[['fov', 'cell']])
    keys = pd.concat(order, ignore_index=True)
    res = {k: np.concatenate(v) for k, v in out.items() if k != 'markers_coords'}
    res['markers_coords'] = equal_block_weight(np.concatenate([a for a, _ in out['markers_coords']]),
                                               np.concatenate([b for _, b in out['markers_coords']]))
    return res, keys, names0


def kronos_controls(kx, coords, n_pca=256, seed=0):
    """KRONOS reduced to 256 dimensions by PCA (fitted on the scored cells), and KRONOS + coordinates at equal block
    weight [4.2 L210-211]."""
    from sklearn.decomposition import PCA
    n_pca = min(n_pca, kx.shape[1], kx.shape[0])
    return dict(kronos_pca256=PCA(n_pca, random_state=seed).fit_transform(kx).astype(np.float32),
                kronos_coords=equal_block_weight(kx, coords))


# ============================================================================================ CentiGraph inference
class ArrayImage:
    """Minimal in-memory image with the interface segment.channel_percentiles expects."""

    def __init__(self, arr, names):
        self.a, self.names, self.shape = arr, list(names), arr.shape[1:]

    def region(self, c, y0, y1, x0, x1):
        return self.a[c, y0:y1, x0:x1]


def load_image(meta):
    """[C, H, W] source image of one FOV.  CRC bestFocus TIFFs are (cycles, 4, H, W) -> cycle-major channels, as in
    centigraph.eval_crc.read_fov; other sources go through centigraph.readers.open_image."""
    path = meta['image']
    n = len(meta['names'])
    if Path(path).is_dir():                   # cHL CODEX / MIBI: one <name>.tiff per channel (centigraph.eval_chl)
        import tifffile
        return np.stack([tifffile.imread(Path(path) / f'{c}.tiff') for c in meta['names']])
    try:
        import tifffile
        a = tifffile.imread(path)
        a = a.reshape(-1, *a.shape[-2:])
        if a.shape[0] == n:
            return a
    except Exception:
        pass
    from .readers import open_image
    im = open_image(path)
    return np.stack([im.region(c, 0, im.shape[0], 0, im.shape[1]) for c in range(len(im.names))])


def image_store(img, names, vocab, canon=None):
    """Replicates build_corpus.build_images + write_slots in memory: channels with a canonical name inside the
    vocabulary, divided by their sample-level P99.9 of nonzero pixels (48 random 512 px windows, rng seed 0),
    clipped to [0, 1], stored as uint8; slots = vocabulary positions."""
    from .segment import channel_percentiles
    canon = canon if canon is not None else [canonical(str(n)) for n in names]
    pos = {v: i for i, v in enumerate(vocab)}
    keep = [c for c, n in enumerate(canon) if n and n in pos]
    _, hi = channel_percentiles(ArrayImage(img, names), np.random.default_rng(0), p_hi=99.9)
    st = np.stack([np.round(np.clip(img[c].astype(np.float32) / hi[c], 0, 1) * 255).astype(np.uint8) for c in keep])
    return st, np.asarray([pos[canon[c]] for c in keep], np.int64)


class EvalSample:
    """Duck-typed centigraph.data.Sample built in memory from one evaluation FOV (same arrays and dtypes as the corpus)."""
    composition = False

    def __init__(self, markers, measured, xy, nbr, crop_feat, tile_feat, tile_of):
        self.markers, self.measured, self.xy, self.nbr = markers, measured, xy, nbr
        self.crop_feat, self.tile_feat, self.tile_of = crop_feat, tile_feat, tile_of
        self.n = len(xy)
        nb = np.asarray(nbr)
        self.neighbours = nb if (nb >= 0).all() else [r[r >= 0] for r in nb]


def fov_inputs(fov_dir, vocab, floored=False):
    """markers / measured / xy / nbr exactly as build_corpus.build_cells writes them (float16 markers, k=8 graph over
    all segmented cells of the FOV, min-max coordinates)."""
    from .build_corpus import canon_names, slot_map
    from .features import standardize_markers, minmax_coords
    from .graph import knn_graph, K
    z = np.load(Path(fov_dir) / 'cells.npz')
    n, v = len(z['xy_px']), len(vocab)
    raw = floor_p1_p99(z['mean']) if floored else z['mean']
    slots = slot_map(npz_canonical(z), vocab)
    vals = np.zeros((n, v)); hits = np.zeros(v, np.int64)
    for c, s in enumerate(slots):
        if s is not None:
            vals[:, s] += raw[:, c]; hits[s] += 1
    measured = hits > 0
    vals[:, measured] /= hits[measured]
    markers = standardize_markers(vals, measured).astype(np.float16)
    xy = minmax_coords(z['xy_px'].astype(np.float64))
    nb = knn_graph(z['xy_px'].astype(np.float64), K)
    if nb.shape[1] < K:
        nb = np.concatenate([nb, -np.ones((n, K - nb.shape[1]), nb.dtype)], 1)
    return markers, np.broadcast_to(measured, (n, v)).copy(), xy, nb.astype(np.int64), z['xy_px'].astype(np.float32)


def image_features(enc, img_store, slots, pix_xy, nodes, device, batch=256):
    """Frozen CNN features (float16, as stored in the corpus) of the 64 px cell-centred crops of `nodes`
    (crop_feat [n, 256], zeros elsewhere).  Inference uses only the local view, whose image input is the cell crop
    [3.2, 3.4 Inference], so grid-tile features are not computed (tile_feat is a zero placeholder)."""
    import torch
    from .cnn import crop_at, CROP
    from .pretrain_image_encoder import to_slots
    n = len(pix_xy)
    nch = enc.net.conv1.in_channels
    sl = torch.from_numpy(slots).to(device)
    crop = np.zeros((n, 256), np.float16)
    nodes = np.asarray(nodes)
    with torch.no_grad():
        for i in range(0, len(nodes), batch):
            idx = nodes[i:i + batch]
            x = torch.from_numpy(np.stack([crop_at(img_store, pix_xy[a, 0], pix_xy[a, 1], CROP) for a in idx]))
            x = to_slots(x.to(device), sl, nch)
            if device.type == 'cuda':                 # as centigraph.extract_features
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    f = enc(x).float()
            else:
                f = enc(x).float()
            crop[idx] = f.cpu().numpy().astype(np.float16)
    return crop, np.zeros((1, 256), np.float16), np.zeros(n, np.int32)


def load_model(ckpt=None, config=None, untrained=False, seed=17):
    """Released student from a training checkpoint (keys student, config), or the untrained control: same config,
    torch.manual_seed(seed) before CentiGraph(cfg) as in centigraph.train, i.e. the same initialisation as the seed's run."""
    import torch
    from .model import CentiGraph, CentiGraphConfig
    ck = torch.load(ckpt, map_location='cpu', weights_only=False) if ckpt else None
    if config:
        c = json.loads(Path(config).read_text())
        cfg = CentiGraphConfig(**c.get('model', c))
    else:
        cfg = CentiGraphConfig(**ck['config'])
    if untrained:
        torch.manual_seed(seed)
        m = CentiGraph(cfg)
    else:
        m = CentiGraph(cfg)
        m.load_state_dict(ck['student'])
    return m.eval(), cfg


def embed(dataset_dir, out, ckpt=None, image_encoder=None, vocab=None, config=None, untrained=False, seed=17,
          device='cpu', batch=1024, select='evaluated', cache=None, threads=None, floored=False):
    import torch
    from .build_corpus import load_vocab
    from .cnn import ImageEncoder
    from .data import inference_view
    if threads:
        torch.set_num_threads(threads)
    dev = torch.device(device)
    vocab = load_vocab(vocab)
    model, cfg = load_model(ckpt, config, untrained, seed)
    if cfg.n_markers != len(vocab):
        raise ValueError(f'model has {cfg.n_markers} marker slots, vocabulary {len(vocab)}')
    if cfg.use_cell_type_ratio_features:
        raise NotImplementedError('composition input (off in the released model) needs Astir ratios per cell')
    model = model.to(dev)
    enc = None
    if cfg.use_image_features:
        ek = torch.load(image_encoder, map_location='cpu', weights_only=False)
        enc = ImageEncoder(ek.get('channels', len(vocab))).eval().to(dev)
        enc.load_state_dict(ek['encoder'])
        if enc.net.conv1.in_channels != len(vocab):
            raise ValueError('image encoder channels != vocabulary size')
        tag = hashlib.md5(Path(image_encoder).read_bytes()[:1 << 20] + str(Path(image_encoder).stat().st_size).encode()
                          ).hexdigest()[:10]
        cache = Path(cache) / f'imgfeat_{tag}' if cache else None
    cells = load_cells(dataset_dir, select)
    embs, fovs, ids = [], [], []
    t0 = time.time()
    for fov, g in cells.groupby('fov', sort=True):
        fd = Path(dataset_dir) / fov
        markers, measured, xy, nbr, pix = fov_inputs(fd, vocab, floored)
        targets = g['cell'].to_numpy()
        if enc is not None:            # image features of every cell / tile of the FOV (cached per image encoder)
            cf = cache / f'{fov}.npz' if cache else None
            if cf is not None and cf.exists():
                z = np.load(cf); crop, tile, tile_of = z['crop'], z['tile'], z['tile_of']
            else:
                meta = json.loads((fd / 'meta.json').read_text())
                st, slots = image_store(load_image(meta), meta['names'], vocab,
                                        npz_canonical(np.load(Path(dataset_dir) / fov / 'cells.npz')))
                crop, tile, tile_of = image_features(enc, st, slots, pix, np.arange(len(pix)), dev)
                if cf is not None:
                    cf.parent.mkdir(parents=True, exist_ok=True)
                    np.savez(cf, crop=crop, tile=tile, tile_of=tile_of)
        else:
            crop = np.zeros((len(xy), cfg.img_feat), np.float16); tile = crop[:1]; tile_of = np.zeros(len(xy), np.int32)
        s = EvalSample(markers, measured, xy, nbr, crop, tile, tile_of)
        with torch.no_grad():
            for i in range(0, len(targets), batch):
                v = inference_view(s, targets[i:i + batch])
                v = {k: x.to(dev) for k, x in v.items()}
                embs.append(model.cell(model.encode(v)).float().cpu().numpy())
        fovs += [fov] * len(targets); ids.append(targets)
        print(f'{fov} {len(targets)} cells {time.time() - t0:.0f}s', flush=True)
    save_emb(out, np.concatenate(embs), fovs, np.concatenate(ids),
             source=str(ckpt or 'untrained'), untrained=bool(untrained), seed=int(seed), floored=bool(floored))


# ============================================================================================ scoring
def _subsample(cells, per_unit, unit, seed):
    """Per-core sampling: up to N random cells per core (UNSPECIFIED sampler; numpy default_rng(seed))."""
    if not per_unit:
        return cells
    rng = np.random.default_rng(seed)
    keep = [g.index.to_numpy() if len(g) <= per_unit else rng.choice(g.index.to_numpy(), per_unit, replace=False)
            for _, g in cells.groupby(unit, sort=True)]
    return cells.loc[np.sort(np.concatenate(keep))].reset_index(drop=True)


def parse_named(items):
    out = {}
    for s in items or []:
        k, v = s.split('=', 1)
        out[k] = v
    return out


def summary_table(points: dict, groups: dict, cols):
    """Paper-shaped table: model groups as seed mean with (min-max) range, other representations as point values."""
    rows, grouped = [], set()
    for g, members in groups.items():
        grouped |= set(members)
        r = {'representation': g, 'n_seeds': len(members)}
        for c in cols:
            v = [points[m][c] for m in members if c in points[m]]
            if v:
                r[c] = float(np.mean(v)); r[c + '_min'] = float(np.min(v)); r[c + '_max'] = float(np.max(v))
        rows.append(r)
    for name, p in points.items():
        if name not in grouped:
            rows.append({'representation': name, 'n_seeds': 1, **{c: p[c] for c in cols if c in p}})
    return pd.DataFrame(rows)


def _emb_identity(path):
    """(resolved path, size, mtime_ns) of an embedding file (folder layout: its embeddings.npy)."""
    p = Path(path).resolve()
    f = p / 'embeddings.npy' if p.is_dir() else p
    st = f.stat()
    return [str(p), st.st_size, st.st_mtime_ns]


def score(dataset_dir, out_dir, embs: dict, groups: dict, reference=None, markers='markers', label='type',
          batch='tma', unit='fov', patient='patient', select='evaluated', n_boot=1000, per_unit=None, do_batch=True,
          do_scgraph=True, ilisi_subsample=None, n_cores=8, seed=0, cache=None, only=None):
    """cache: folder of per-representation metric results, keyed by the embedding file, the exact scored cell set and
    the metric settings (so representations can be scored by parallel `--only` runs and aggregated by a final run).
    only: score (and cache) just these representations, then stop before the tables."""
    import pickle
    from . import metrics as M
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    cells = load_cells(dataset_dir, select)
    if select and select not in cells.columns and select != 'evaluated':
        raise ValueError(f'select column {select!r} not in cells.parquet')
    loaded = {k: load_emb(v, cells) for k, v in embs.items()}
    cells, X = align(cells, loaded)
    cells = _subsample(cells, per_unit, unit, seed)
    if per_unit:
        cells, X = align(cells, loaded)
    print(f'scored cells {len(cells)}  types {cells[label].nunique()}  FOVs {cells.fov.nunique()}', flush=True)
    lab = cells[label].astype(str).to_numpy()
    bat = cells[batch].astype(str).to_numpy() if batch and batch in cells else None
    xy = cells[['x', 'y']].to_numpy(np.float64)
    fov = cells['fov'].to_numpy()
    xref = None
    if do_scgraph:                       # scGraph reference expression: measured-marker baseline on the same cells
        ctrl, keys, _ = build_controls(dataset_dir, cells)
        kidx = pd.MultiIndex.from_frame(keys.astype({'fov': str, 'cell': np.int64}))
        xref = ctrl['markers'][kidx.get_indexer(pd.MultiIndex.from_frame(cells[['fov', 'cell']]))]
    cache = Path(cache) if cache else None
    cell_key = hashlib.sha1(cells[['fov', 'cell']].astype({'fov': str, 'cell': np.int64}).to_numpy().astype(str)
                            .tobytes()).hexdigest()[:16]
    settings = dict(cells=cell_key, label=label, batch=batch if bat is not None else None, do_batch=do_batch,
                    do_scgraph=do_scgraph, ilisi_subsample=ilisi_subsample, seed=seed, select=select)
    points, arts, timings = {}, {}, {}
    for name, x in X.items():
        if only and name not in only:
            continue
        key = hashlib.sha1(json.dumps([settings, _emb_identity(embs[name])]).encode()).hexdigest()[:16]
        cf = cache / f'{name}__{key}.pkl' if cache else None
        if cf is not None and cf.exists():
            points[name], arts[name], timings[name] = pickle.loads(cf.read_bytes())
            print(name, 'cached', cf.name, flush=True)
            continue
        t = {}
        t0 = time.time()
        points[name], arts[name] = M.score_embedding(x, lab, bat, xy, fov, xref, do_batch=do_batch,
                                                     do_scgraph=do_scgraph, ilisi_subsample=ilisi_subsample,
                                                     n_cores=n_cores, seed=seed, timings=t)
        t['total'] = time.time() - t0
        timings[name] = t
        print(name, {k: round(v, 4) for k, v in points[name].items()}, f'{t["total"]:.0f}s', flush=True)
        if cf is not None:
            cf.parent.mkdir(parents=True, exist_ok=True)
            tmp = cf.with_suffix('.tmp'); tmp.write_bytes(pickle.dumps((points[name], arts[name], t))); tmp.replace(cf)
    if only:
        return None
    cols = ['ARI', 'NMI', 'ASW', 'Bio', 'Spatial', 'BatchASW', 'iLISI', 'kBET', 'Batch',
            'Rank-PCA', 'Corr-PCA', 'Corr-Weighted', 'scGraph', 'leiden_resolution']
    per_rep = pd.DataFrame(points).T.reindex(columns=[c for c in cols if any(c in p for p in points.values())])
    per_rep.index.name = 'representation'
    per_rep.to_csv(out / 'metrics_per_representation.csv')
    summ = summary_table(points, groups, [c for c in cols if c != 'leiden_resolution'])
    if markers in points:                # "keeps 103.5% of the cell-type score of the measured markers"
        summ['Bio_vs_markers'] = summ['Bio'] / points[markers]['Bio']
    if reference in points:
        for c in ('Bio', 'Spatial', 'Batch'):
            if c in summ:
                summ[f'{c}_rel_vs_{reference}'] = M.relative_difference(summ[c], points[reference][c])
    summ.to_csv(out / 'summary.csv', index=False)
    result = dict(n_cells=len(cells), n_types=int(cells[label].nunique()), n_fovs=int(cells.fov.nunique()),
                  points=points, timings=timings, groups=groups, reference=reference, n_boot=n_boot)
    if reference in points and n_boot:
        procs = {unit: cells[unit].astype(str).to_numpy()}
        if patient and patient in cells and patient != unit and cells[patient].nunique() >= 3:
            procs[patient] = cells[patient].astype(str).to_numpy()
        comps = []
        for pname, u in procs.items():
            rs = M.Resampler(u, fov, n_boot=n_boot, seed=seed)
            reps = {k: rs.replicate(rs.stats(lab, a)) for k, a in arts.items()}
            for g, members in groups.items():
                c = M.compare([reps[m] for m in members], reps[reference], [points[m] for m in members],
                              points[reference], a=g, b=reference)
                c.insert(0, 'resampling', pname); c.insert(0, 'representation', g); comps.append(c)
            for name in points:
                if name not in sum(groups.values(), []) and name != reference:
                    c = M.compare([reps[name]], reps[reference], [points[name]], points[reference], a=name,
                                  b=reference)
                    c.insert(0, 'resampling', pname); c.insert(0, 'representation', name); comps.append(c)
        comp = pd.concat(comps, ignore_index=True)
        comp.to_csv(out / f'relative_vs_{reference}.csv', index=False)
        result['relative'] = comp.to_dict(orient='records')
    (out / 'results.json').write_text(json.dumps(result, indent=1, default=float))
    print(summ.to_string(), flush=True)
    return result


def patient(dataset_dir, out_dir, embs: dict, groups: dict, reference, target='group', positive=None,
            patient_col='patient', labels_csv=None, select='evaluated', features=('mean', 'clusters'), n_boot=1000,
            seed=0, restrict=None):
    """Table 4: leave-one-patient-out logistic regression, AUROC with paired patient-bootstrap intervals.
    Patient labels: column `target` of the cell table (constant per patient), or a CSV (patient, label) via labels_csv.
    positive: label value coded 1 (AUROC is invariant to the choice).  restrict: optional CSV of patients to keep
    (e.g. the 35 single-diagnosis tonsil patients)."""
    from . import metrics as M
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    cells = load_cells(dataset_dir, select)
    loaded = {k: load_emb(v, cells) for k, v in embs.items()}
    cells, X = align(cells, loaded)
    pid = cells[patient_col].astype(str).to_numpy()
    if labels_csv:
        lab = pd.read_csv(labels_csv).astype({'patient': str}).set_index('patient')['label']
    else:
        lab = cells.groupby(pid)[target].agg(lambda s: s.iloc[0] if s.nunique() == 1 else np.nan)
    lab = lab.dropna()
    if restrict:
        lab = lab[lab.index.isin(pd.read_csv(restrict)['patient'].astype(str))]
    keep = np.isin(pid, lab.index.astype(str))
    pid = pid[keep]
    X = {k: v[keep] for k, v in X.items()}
    ids = np.unique(pid)
    vals = lab.reindex(ids).astype(str)
    pos = str(positive) if positive is not None else sorted(vals.unique())[-1]
    y = (vals.to_numpy() == pos).astype(int)
    print(f'patients {len(ids)} positives {y.sum()} ({pos})', flush=True)
    rows = []
    for feat in features:
        preds = {}
        for name, x in X.items():
            f, fid = (M.patient_mean_features(x, pid) if feat == 'mean' else
                      M.patient_cluster_features(x, pid, seed=seed))
            assert (fid == ids).all()
            preds[name] = M.loo_logistic_predictions(f, y)
        for g, members in groups.items():
            r = M.patient_task(y, [preds[m] for m in members], preds[reference], n_boot, seed)
            rows.append(dict(task=target, n_patients=len(ids), features=feat, representation=g, **r))
        for name in X:
            if name not in sum(groups.values(), []):
                lo, hi = M.percentile_ci(M.patient_bootstrap(y, {name: preds[name]}, n_boot, seed)[name])
                rows.append(dict(task=target, n_patients=len(ids), features=feat, representation=name,
                                 auroc=M.auroc(y, preds[name]), auroc_lo=lo, auroc_hi=hi))
    t = pd.DataFrame(rows)
    t.to_csv(out / f'patient_{target}.csv', index=False)
    print(t.to_string(), flush=True)
    return t


# ============================================================================================ CLI
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    e = sub.add_parser('embed', help='CentiGraph embeddings of an evaluation set (needs torch: the training env)')
    e.add_argument('dataset_dir'); e.add_argument('out')
    e.add_argument('--ckpt'); e.add_argument('--config', help='config.json of a run (for --untrained without ckpt)')
    e.add_argument('--untrained', action='store_true'); e.add_argument('--seed', type=int, default=17)
    e.add_argument('--image_encoder'); e.add_argument('--vocab', required=True)
    e.add_argument('--device', default='cpu'); e.add_argument('--batch', type=int, default=1024)
    e.add_argument('--select', default='evaluated'); e.add_argument('--cache', help='folder for image-feature cache')
    e.add_argument('--threads', type=int); e.add_argument('--floored', action='store_true')
    c = sub.add_parser('controls', help='markers / coordinate / BANKSY-style / KRONOS controls')
    c.add_argument('dataset_dir'); c.add_argument('out_dir'); c.add_argument('--kronos')
    c.add_argument('--select', default='evaluated'); c.add_argument('--noise_frac', type=float, default=0.9)
    c.add_argument('--keep_nuclear', action='store_true'); c.add_argument('--seed', type=int, default=0)
    c.add_argument('--floored', action='store_true', help='background-floored markers (Table S7)')
    for name in ('score', 'patient'):
        s = sub.add_parser(name)
        s.add_argument('dataset_dir'); s.add_argument('out_dir')
        s.add_argument('--emb', action='append', required=True, help='NAME=PATH (repeat)')
        s.add_argument('--group', action='append', help='GROUP=name1,name2,name3 seed group (repeat)')
        s.add_argument('--reference', default='kronos'); s.add_argument('--select', default='evaluated')
        s.add_argument('--boot', type=int, default=1000); s.add_argument('--seed', type=int, default=0)
        if name == 'score':
            s.add_argument('--label', default='type'); s.add_argument('--batch', default='tma')
            s.add_argument('--unit', default='fov'); s.add_argument('--patient', default='patient')
            s.add_argument('--markers', default='markers'); s.add_argument('--per_unit', type=int)
            s.add_argument('--no_batch', action='store_true'); s.add_argument('--no_scgraph', action='store_true')
            s.add_argument('--ilisi_subsample', type=int, help='percent of cells for iLISI (default all)'); s.add_argument('--n_cores', type=int, default=8)
            s.add_argument('--cache', help='per-representation result cache folder (default OUT_DIR/../score_cache)')
            s.add_argument('--only', help='comma-separated representations to score and cache (no tables)')
        else:
            s.add_argument('--target', default='group'); s.add_argument('--positive')
            s.add_argument('--patient_col', default='patient'); s.add_argument('--labels_csv')
            s.add_argument('--restrict'); s.add_argument('--features', default='mean,clusters')
    a = ap.parse_args(argv)
    if a.cmd == 'embed':
        if not a.untrained and not a.ckpt:
            ap.error('--ckpt or --untrained')
        embed(a.dataset_dir, a.out, a.ckpt, a.image_encoder, a.vocab, a.config, a.untrained, a.seed, a.device,
              a.batch, a.select, a.cache, a.threads, a.floored)
    elif a.cmd == 'controls':
        cells = load_cells(a.dataset_dir, a.select)
        res, keys, names = build_controls(a.dataset_dir, cells, noise_frac=a.noise_frac, seed=a.seed,
                                          keep_nuclear=a.keep_nuclear, floored=a.floored)
        out = Path(a.out_dir)
        for k, v in res.items():
            save_emb(out / f'{k}.npz', v, keys['fov'], keys['cell'])
        print('markers', len(names), names)
        if a.kronos:
            kx, kidx = load_emb(a.kronos, cells)
            c = coord_lookup(a.dataset_dir).reindex(kidx)
            ok = c.notna().all(1).to_numpy()
            kx, kidx = kx[ok], kidx[ok]
            for k, v in kronos_controls(kx, c.to_numpy(np.float32)[ok], seed=a.seed).items():
                save_emb(out / f'{k}.npz', v, kidx.get_level_values(0), kidx.get_level_values(1))
    else:
        groups = {k: v.split(',') for k, v in parse_named(a.group).items()}
        embs = parse_named(a.emb)
        if a.cmd == 'score':
            score(a.dataset_dir, a.out_dir, embs, groups, a.reference, a.markers, a.label, a.batch, a.unit,
                  a.patient, a.select, a.boot, a.per_unit, not a.no_batch, not a.no_scgraph, a.ilisi_subsample,
                  a.n_cores, a.seed, cache=a.cache or Path(a.out_dir).parent / 'score_cache',
                  only=set(a.only.split(',')) if a.only else None)
        else:
            patient(a.dataset_dir, a.out_dir, embs, groups, a.reference, a.target, a.positive, a.patient_col,
                    a.labels_csv, a.select, tuple(a.features.split(',')), a.boot, a.seed, a.restrict)


if __name__ == '__main__':
    main()
