"""KRONOS cell-protocol baseline embeddings [paper 4.2, C.7, Supplementary Table S8].

Paper protocol (the method specification, C.7): the KRONOS cell-phenotyping tutorial (checkout 26f1bc02), ViT-S/16 checkpoint
e1c7d9aa with overlapping patch tokens (stride 8); crops centred on rounded integer cell coordinates, from centre-32 to
centre+32 on each axis, zero-padded at image boundaries; uint16 intensities / 65,535, standardised with KRONOS
marker-specific means and stds, *then* multiplied by the binary cell mask; batches of 16, float32, eval mode; per-marker
mean token features flattened marker-major, no PCA / no post-extraction standardisation. CRC: 51 markers x 384 = 19,584.

Implementation notes
  * Per marker: x = (raw / max_value - kronos_mean) / kronos_std, crop, x *= (crop_mask == label_id); KRONOS
    forward(x, marker_ids) -> marker features (B, M, 384) = mean over the 7x7 overlapping tokens; flatten marker-major
    in dataset channel order. Identical to tutorials/utils/cell_phenotyping.py (zero padding of the raw image there
    becomes irrelevant because the padded mask is 0 too).
  * Crop rows [round(y)-32, round(y)+32), cols [round(x)-32, round(x)+32) (tutorial: x1 = x - 32, x2 = x + 32).
  * Marker matching to the KRONOS vocabulary (marker_metadata.csv, 177 names) is explicit, see match_markers():
    1. exact upper-case name (the tutorial's own rule), 2. the explicit ALIAS table below, 3. a unique match after
    removing punctuation / the " - description" suffix. Only the first nuclear channel is mapped to DAPI.
  * Scaling: 'max65535' (uint16 / 65,535, CRC and cHL CODEX), 'mean_match' (cHL MIBI float counts: each channel is
    scaled so that its dataset-wide pixel mean equals the KRONOS marker mean, paper S8 "scaled per channel to its own
    marker means"; the exact formula is UNSPECIFIED), 'max255'.

  python -m centigraph.baseline_kronos crc [--gpus 0,1] [--batch 16]       (GPU indices within CUDA_VISIBLE_DEVICES)
  -> results/baselines/kronos/<dataset>/{embeddings.npy (N x M*384 float32), index.parquet, markers.tsv,
     matching.json, meta.json}
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .paths import DATA, RESULTS, KRONOS_CODE, KRONOS_WEIGHTS

PREPARED = DATA / 'eval_prepared'
OUT = RESULTS / 'baselines' / 'kronos'
CROP = 64
KRONOS_COMMIT = '26f1bc02f9ee3a7da3d37ebc63179b2f73e5bc0b'
KRONOS_SNAPSHOT = 'e1c7d9aab62c98a8341c3f6777cdf8f1339b07d0'
DEFAULT_SCALE = {'crc': 'max65535', 'chl_codex': 'max65535', 'chl_mibi': 'mean_match'}

NUCLEAR_RE = re.compile(r'^(DAPI|HOECHST|HOCHST|DRAQ5|DSDNA|DNA|NUCLEI|NUCLEAR|IRIDIUM|IR19[13])\d*$')
# dataset key (upper alnum, description after ' - ' removed) -> KRONOS marker_name
ALIAS = {
    'COLLAGENIV': 'COLLAGEN', 'COLLAGEN4': 'COLLAGEN', 'GRANZYMEB': 'GZMB', 'CD194': 'CCR4',
    'NAKATPASE': 'NAKATP', 'CYTOKERITIN': 'CYTOKERATIN', 'PANCYTOKERATIN': 'CYTOKERATIN', 'PANCK': 'CYTOKERATIN',
    'B2MICROGLOBULIN': 'B2M', 'ANTIH2AXPS139': 'H2AX', 'H2AXPS139': 'H2AX', 'TCRGD': 'TCR_GD', 'TCRB': 'TCR_B',
    'HLAI': 'HLA1', 'HLACLASSI': 'HLA1', 'ECAD': 'E-CADHERIN', 'SMA': 'A-SMA', 'GRANZYMEA': 'GZMA', 'CD279': 'PD1',
    'CD274': 'PDL1', 'BETACATENIN': 'B-CATENIN',
    # CentiGraph canonical names (cells.npz 'canonical' of the cHL sets, src/centigraph/markers.py)
    'COLIV': 'COLLAGEN', 'PDPN': 'PODOPLANIN', 'VIM': 'VIMENTIN', 'CTNNB1': 'B-CATENIN',
}


def key(name):
    s = str(name).strip()
    if ' - ' in s:
        s = s.split(' - ')[0]
    return re.sub(r'[^A-Za-z0-9]', '', s).upper()


def kronos_vocab():
    return pd.read_csv(KRONOS_WEIGHTS / 'marker_metadata.csv')


def match_markers(names, vocab=None, canonical=None):
    """Returns (matched list of dicts in channel order, unmatched list of dicts with reason).

    With `canonical` (corrected names from the cHL preparation, e.g. CODEX file 'CD46' is CD45) the canonical name is
    tried first and the file name second, except for canonical 'NUCLEAR' where a file name that is itself a KRONOS
    marker (MIBI 'Histone H3' -> HISTONEH3) is preferred over mapping to DAPI."""
    vocab = kronos_vocab() if vocab is None else vocab
    by_name = {n.upper(): n for n in vocab.marker_name}
    by_key = {}
    for n in vocab.marker_name:
        by_key.setdefault(key(n), []).append(n)
    meta = vocab.set_index('marker_name')

    def resolve(raw):
        k = key(raw)
        if NUCLEAR_RE.match(k):
            return 'DAPI', 'nuclear->DAPI'
        if str(raw).strip().upper() in by_name:
            return by_name[str(raw).strip().upper()], 'exact'
        if k in ALIAS and ALIAS[k] in meta.index:
            return ALIAS[k], 'alias'
        if len(by_key.get(k, [])) == 1:
            return by_key[k][0], 'normalised'
        if len(by_key.get(k, [])) > 1:
            return None, f'ambiguous {by_key[k]}'
        return None, 'empty/blank channel' if k.startswith(('BLANK', 'EMPTY')) or k == '' else 'not in KRONOS vocabulary'

    matched, unmatched, used = [], [], set()
    for i, raw in enumerate(names):
        cands = [(str(raw), '')]
        if canonical is not None:
            c = str(canonical[i])
            cands = [(str(raw), ''), (c, ' (canonical)')] if c == 'NUCLEAR' else [(c, ' (canonical)'), (str(raw), '')]
        target, why = None, None
        for nm, tag in cands:
            t, r = resolve(nm)
            if t is not None:
                target, rule = t, r + tag
                break
            why = why or r
        if target is None:
            unmatched.append(dict(channel=i, name=str(raw), canonical=None if canonical is None else str(canonical[i]),
                                  reason=why))
            continue
        if target in used:
            reason = ('additional nuclear channel (first one -> DAPI)' if target == 'DAPI'
                      else f'duplicate of already matched {target}')
            unmatched.append(dict(channel=i, name=str(raw), reason=reason))
            continue
        used.add(target)
        r = meta.loc[target]
        matched.append(dict(channel=i, name=str(raw), canonical=None if canonical is None else str(canonical[i]),
                            kronos=target, rule=rule, marker_id=int(r.marker_id),
                            mean=float(r.marker_mean), std=float(r.marker_std)))
    return matched, unmatched


# ----------------------------------------------------------------------------------------------------------- datasets
def _read_image_generic(meta, names, d):
    """Image for a prepared non-CRC FOV: <fov>/image.npy, or meta['image'] (multi-page tiff or per-channel tiffs)."""
    import tifffile
    if (d / 'image.npy').exists():
        return np.load(d / 'image.npy', mmap_mode='r')
    p = Path(meta['image']) if 'image' in meta else None
    if p is None:
        raise FileNotFoundError(f'{d}: no image.npy and no "image" in meta.json; add a reader for this dataset')
    if p.is_dir():
        files = {f.stem: f for f in p.glob('*.tif*')}
        return np.stack([tifffile.imread(files[n]) for n in names], 0)
    a = tifffile.imread(p)
    return a.reshape(-1, *a.shape[-2:])


def dataset_fovs(ds):
    """Yields (fov, names, canonical or None, image loader, mask path, cells.npz path)."""
    root = PREPARED / ds
    if ds == 'crc':
        from .eval_crc import fovs, channel_names, read_fov
        for fov, path, tma in fovs():
            yield fov, channel_names(tma), None, (lambda p=path: read_fov(p)), root / fov / 'mask.npy', root / fov / 'cells.npz'
        return
    for d in sorted(p for p in root.iterdir() if (p / 'cells.npz').exists()):
        z = np.load(d / 'cells.npz')
        names = [str(n) for n in z['names']]
        meta = json.loads((d / 'meta.json').read_text()) if (d / 'meta.json').exists() else {}
        canon = [str(n) for n in z['canonical']] if 'canonical' in z.files else None
        yield d.name, names, canon, (lambda m=meta, n=names, dd=d: _read_image_generic(m, n, dd)), d / 'mask.npy', d / 'cells.npz'


def channel_means(ds, matched):
    """Dataset-wide pixel mean per matched channel (for 'mean_match')."""
    s, n = np.zeros(len(matched)), 0
    for fov, names, _, load, _, _ in dataset_fovs(ds):
        img = load()
        for j, m in enumerate(matched):
            s[j] += float(np.asarray(img[m['channel']], dtype=np.float64).sum())
        n += img.shape[-1] * img.shape[-2]
    return s / n


# ------------------------------------------------------------------------------------------------------------ worker
def load_model(device):
    import torch
    sys.path.insert(0, str(KRONOS_CODE))
    from kronos import create_model_from_pretrained
    model, precision, dim = create_model_from_pretrained(
        checkpoint_path=str(KRONOS_WEIGHTS / 'kronos_vits16_model.pt'), cfg_path=None, hf_auth_token=None,
        cache_dir=str(KRONOS_WEIGHTS / '.cache'), cfg={'model_type': 'vits16', 'token_overlap': True})
    assert precision == torch.float32 and dim == 384 and model.stride_size == 8
    return model.to(device).eval()


def extract_fov(model, img, mask, label_id, xy, matched, scale, batch, device):
    import torch
    h = CROP // 2
    ch = [m['channel'] for m in matched]
    mean = torch.tensor([m['mean'] for m in matched], device=device, dtype=torch.float32)[:, None, None]
    std = torch.tensor([m['std'] for m in matched], device=device, dtype=torch.float32)[:, None, None]
    x = torch.from_numpy(np.ascontiguousarray(np.asarray(img)[ch]).astype(np.float32)).to(device)
    x = (x / torch.tensor(scale, device=device, dtype=torch.float32)[:, None, None] - mean) / std
    x = torch.nn.functional.pad(x, (h, h, h, h))                          # value irrelevant: padded mask is 0
    mk = torch.nn.functional.pad(torch.from_numpy(mask.astype(np.int64)).to(device), (h, h, h, h))
    ids = torch.tensor([m['marker_id'] for m in matched], device=device, dtype=torch.int64)
    col = np.rint(xy[:, 0]).astype(np.int64); row = np.rint(xy[:, 1]).astype(np.int64)
    ar = torch.arange(CROP, device=device)
    feats = np.empty((len(label_id), len(matched) * 384), np.float32)
    inside = np.empty(len(label_id), np.int32)
    with torch.no_grad():
        for s in range(0, len(label_id), batch):
            r = torch.from_numpy(row[s:s + batch]).to(device); c = torch.from_numpy(col[s:s + batch]).to(device)
            rr = (r[:, None] + ar)[:, :, None]; cc = (c[:, None] + ar)[:, None, :]  # padded coords: centre-32 .. +32
            lab = torch.from_numpy(label_id[s:s + batch].astype(np.int64)).to(device)
            cm = (mk[rr, cc] == lab[:, None, None]).float()                      # (B, 64, 64) binary cell mask
            patch = x[:, rr, cc].permute(1, 0, 2, 3) * cm[:, None]               # (B, M, 64, 64)
            _, mf, _ = model(patch, marker_ids=ids[None].expand(len(lab), -1))
            feats[s:s + len(lab)] = mf.reshape(len(lab), -1).cpu().numpy()   # marker-major flatten
            inside[s:s + len(lab)] = cm.sum((1, 2)).int().cpu().numpy()
    return feats, inside


def worker(ds, shard, nshard, gpu, batch):
    import torch
    device = torch.device(f'cuda:{gpu}')
    out = OUT / ds; parts = out / 'parts'; parts.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((out / 'matching.json').read_text())
    model = load_model(device)
    todo = [f for i, f in enumerate(dataset_fovs(ds)) if i % nshard == shard]
    subset = None
    if cfg['cells'] == 'evaluated':                       # cells.parquet rows with evaluated == True
        t = pd.read_parquet(PREPARED / ds / 'cells.parquet', columns=['fov', 'cell', 'label_id', 'evaluated'])
        subset = {f: g for f, g in t[t.evaluated].groupby('fov')}
    for fov, names, _, load, mpath, cpath in todo:
        if (parts / f'{fov}.done').exists():
            continue
        t0 = time.time()
        assert [str(n) for n in names] == cfg['names'][fov], f'{fov}: channel names changed since planning'
        z = np.load(cpath)
        cell = np.arange(len(z['label_id']))
        if subset is not None:
            g = subset.get(fov)
            cell = np.sort(g.cell.to_numpy()) if g is not None else cell[:0]
            assert (z['label_id'][cell] == g.set_index('cell').label_id.loc[cell].to_numpy()).all() if len(cell) else 1
        lab, xy = z['label_id'][cell], z['xy_px'][cell]
        matched = cfg['matched_by_fov'][fov]
        scale = [cfg['scale_value'][m['kronos']] for m in matched]
        if len(cell):
            feats, inside = extract_fov(model, load(), np.load(mpath), lab, xy, matched, scale, batch, device)
        else:
            feats, inside = np.zeros((0, len(matched) * 384), np.float32), np.zeros(0, np.int32)
        np.save(parts / f'{fov}.npy', feats)
        np.savez(parts / f'{fov}.idx.npz', cell=cell, label_id=lab, xy_px=xy, mask_px_in_crop=inside)
        (parts / f'{fov}.done').write_text(json.dumps(dict(n=len(feats), seconds=round(time.time() - t0, 1))))
        print(f'[gpu{gpu}] {fov} cells={len(feats)} {time.time() - t0:.1f}s', flush=True)


# ------------------------------------------------------------------------------------------------------------ driver
def plan(ds, scale_mode, cells='all'):
    vocab = kronos_vocab()
    fovs = list(dataset_fovs(ds))
    per, names_by = {}, {}
    for fov, names, canon, _, _, _ in fovs:
        names_by[fov] = list(names)
        per[fov] = match_markers(names, vocab, canon)
    first = per[fovs[0][0]]
    sets = {tuple(m['kronos'] for m in per[f][0]) for f in per}
    assert len(sets) == 1, f'marker sets differ between FOVs: {sets}'   # same feature layout in every FOV
    matched, unmatched = first
    if scale_mode == 'max65535':
        sv = {m['kronos']: 65535.0 for m in matched}
    elif scale_mode == 'max255':
        sv = {m['kronos']: 255.0 for m in matched}
    elif scale_mode == 'mean_match':                  # x / (channel_mean / kronos_mean) -> channel mean == kronos mean
        cm = channel_means(ds, matched)
        sv = {m['kronos']: float(c / m['mean']) if c > 0 else 1.0 for m, c in zip(matched, cm)}
    else:
        raise ValueError(scale_mode)
    return dict(dataset=ds, cells=cells, scale_mode=scale_mode, scale_value=sv, names=names_by,
                matched=matched, unmatched=unmatched, matched_by_fov={f: per[f][0] for f in per},
                n_markers=len(matched), dim=len(matched) * 384, n_fovs=len(fovs))


def merge(ds, keep_parts=False):
    from numpy.lib.format import open_memmap
    out = OUT / ds; parts = out / 'parts'
    fovs = [f[0] for f in dataset_fovs(ds)]
    missing = [f for f in fovs if not (parts / f'{f}.done').exists()]
    assert not missing, f'missing parts: {missing[:5]} ... ({len(missing)})'
    n = [json.loads((parts / f'{f}.done').read_text())['n'] for f in fovs]
    dim = json.loads((out / 'matching.json').read_text())['dim']
    emb = open_memmap(out / 'embeddings.npy', mode='w+', dtype=np.float32, shape=(sum(n), dim))
    rows, s = [], 0
    for f, k in zip(fovs, n):
        emb[s:s + k] = np.load(parts / f'{f}.npy')
        z = np.load(parts / f'{f}.idx.npz')
        rows.append(pd.DataFrame(dict(row=np.arange(s, s + k), fov=f, cell=z['cell'], label_id=z['label_id'],
                                      x=z['xy_px'][:, 0], y=z['xy_px'][:, 1], mask_px_in_crop=z['mask_px_in_crop'])))
        s += k
    emb.flush(); del emb
    idx = pd.concat(rows, ignore_index=True)
    idx.to_parquet(out / 'index.parquet')
    if not keep_parts:
        for p in parts.iterdir():
            p.unlink()
        parts.rmdir()
    return idx


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('dataset', help='crc | chl_codex | chl_mibi (folder in data/eval_prepared)')
    ap.add_argument('--gpus', default='0', help='comma-separated device indices within CUDA_VISIBLE_DEVICES')
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--scale', default=None, help='max65535 | max255 | mean_match (default per dataset)')
    ap.add_argument('--cells', default=None, help='all | evaluated (default: all for crc, evaluated for chl_*)')
    ap.add_argument('--keep-parts', action='store_true')
    ap.add_argument('--plan-only', action='store_true', help='write matching.json and print the marker matching')
    ap.add_argument('--worker', default=None, help=argparse.SUPPRESS)          # "shard/nshard/gpu"
    a = ap.parse_args()
    ds = a.dataset
    if a.worker:
        shard, nshard, gpu = map(int, a.worker.split('/'))
        worker(ds, shard, nshard, gpu, a.batch)
        return
    out = OUT / ds; out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    cfg = plan(ds, a.scale or DEFAULT_SCALE.get(ds, 'max65535'), a.cells or ('all' if ds == 'crc' else 'evaluated'))
    old = out / 'matching.json'
    if old.exists() and (out / 'parts').exists():
        prev = json.loads(old.read_text())
        assert prev['matched'] == cfg['matched'] and prev['scale_value'] == cfg['scale_value'] \
            and prev.get('cells', 'all') == cfg['cells'], \
            'matching changed since parts were written; delete parts/ first'
    old.write_text(json.dumps(cfg, indent=1))
    pd.DataFrame(cfg['matched']).to_csv(out / 'markers.tsv', sep='\t', index=False)
    print(f'{ds}: {cfg["n_markers"]} KRONOS markers -> {cfg["dim"]} dims, scale={cfg["scale_mode"]}')
    print('matched  :', ', '.join(f'{m["name"]}->{m["kronos"]}({m["rule"]})' for m in cfg['matched']))
    print('unmatched:', ', '.join(f'{u["name"]} [{u["reason"]}]' for u in cfg['unmatched']))
    print('cells    :', cfg['cells'])
    if a.plan_only:
        return
    gpus = [int(g) for g in a.gpus.split(',')]
    procs = [subprocess.Popen([sys.executable, '-m', 'centigraph.baseline_kronos', ds, '--batch', str(a.batch),
                               '--worker', f'{i}/{len(gpus)}/{g}']) for i, g in enumerate(gpus)]
    codes = [p.wait() for p in procs]
    assert all(c == 0 for c in codes), f'worker exit codes {codes}'
    idx = merge(ds, a.keep_parts)
    meta = dict(dataset=ds, cells=cfg['cells'], n_cells=len(idx), n_fovs=idx.fov.nunique(), n_markers=cfg['n_markers'], dim=cfg['dim'],
                layout='marker-major: column = marker_index * 384 + feature; marker order = markers.tsv',
                crop=CROP, crop_rule='rows [rint(y)-32, rint(y)+32), cols [rint(x)-32, rint(x)+32), zero-padded',
                normalisation='(raw / scale - kronos_mean) / kronos_std, then x binary cell mask (label == label_id)',
                scale_mode=cfg['scale_mode'], token_overlap=True, stride=8, model='vits16',
                kronos_commit=KRONOS_COMMIT, kronos_snapshot=KRONOS_SNAPSHOT, batch=a.batch, dtype='float32',
                gpus=gpus, cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
                cells_with_empty_crop_mask=int((idx.mask_px_in_crop == 0).sum()),
                seconds=round(time.time() - t0, 1))
    (out / 'meta.json').write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1))


if __name__ == '__main__':
    main()
