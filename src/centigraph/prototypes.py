"""Prototype inference on an evaluation set (per-cell soft assignment to the context prototypes).

For every selected cell one forward pass of the released student gives the cell embedding (model.cell, 256-d) and the
context logits (model.context_logits: cosine of the normalised context head with the 64 normalised prototypes).
The checkpoint holds the student only (no teacher centre), so the soft prototype assignment is the student's training
distribution softmax(logits / T_STUDENT), T_STUDENT = 0.1, and the hard assignment is its argmax.
Prototype embedding = mean cell embedding of the cells hard-assigned to the prototype (soft-weighted means are saved
as well); a Ward linkage of the used prototypes' centroids gives the domain tree (fine -> coarse).

  # (a) inference, one process per GPU, FOVs split by cell count (the training env); resumable (one shard per FOV)
  python -m centigraph.prototypes infer DATASET_DIR OUT_DIR --ckpt ... --image_encoder ... --vocab ... --device cuda:0 \
      --part 0/2 --select '' --cache OUT_DIR/imgfeat_cache
  # (b) merge shards -> assignments.npz, prototype_centroids.npy, linkage, tree / composition tables, summary.json
  python -m centigraph.prototypes merge DATASET_DIR OUT_DIR --select ''
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .evaluate import (load_cells, load_model, fov_inputs, image_store, image_features, load_image, npz_canonical,
                       EvalSample)

T_SOFT = 0.1                                   # loss.T_STUDENT


def split_fovs(cells: pd.DataFrame, n: int) -> list[list[str]]:
    """Greedy split of the FOVs into n parts of similar cell count (largest first)."""
    sizes = cells.groupby('fov').size().sort_values(ascending=False)
    parts, load = [[] for _ in range(n)], np.zeros(n)
    for fov, k in sizes.items():
        i = int(np.argmin(load)); parts[i].append(fov); load[i] += k
    return [sorted(p) for p in parts]


def assign(logits, t=T_SOFT):
    """logits [n, K] (cosine) -> soft [n, K] float32 (softmax at t), hard [n] (argmax)."""
    z = logits / t
    z = z - z.max(1, keepdims=True)
    p = np.exp(z); p /= p.sum(1, keepdims=True)
    return p, logits.argmax(1)


def infer(dataset_dir, out_dir, ckpt, image_encoder, vocab, device='cpu', batch=1024, select='', cache=None,
          part='0/1', threads=None):
    import torch
    from .build_corpus import load_vocab
    from .cnn import ImageEncoder
    from .data import inference_view
    if threads:
        torch.set_num_threads(threads)
    dev = torch.device(device)
    vocab = load_vocab(vocab)
    model, cfg = load_model(ckpt)
    if cfg.n_markers != len(vocab) or cfg.use_cell_type_ratio_features:
        raise ValueError('model / vocabulary mismatch or composition input')
    model = model.to(dev)
    enc = None
    if cfg.use_image_features:
        ek = torch.load(image_encoder, map_location='cpu', weights_only=False)
        enc = ImageEncoder(ek.get('channels', len(vocab))).eval().to(dev)
        enc.load_state_dict(ek['encoder'])
        tag = hashlib.md5(Path(image_encoder).read_bytes()[:1 << 20] + str(Path(image_encoder).stat().st_size).encode()
                          ).hexdigest()[:10]
        cache = Path(cache) / f'imgfeat_{tag}' if cache else None
    k = cfg.prototypes
    cells = load_cells(dataset_dir, select)
    i, n = map(int, part.split('/'))
    mine = split_fovs(cells, n)[i]
    sd = Path(out_dir) / 'shards'; sd.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for fov, g in cells[cells.fov.isin(mine)].groupby('fov', sort=True):
        of = sd / f'{fov}.npz'
        if of.exists():
            continue
        fd = Path(dataset_dir) / fov
        markers, measured, xy, nbr, pix = fov_inputs(fd, vocab)
        targets = g['cell'].to_numpy()
        if enc is not None:                     # as evaluate.embed (all cells of the FOV, cached per image encoder)
            cf = cache / f'{fov}.npz' if cache else None
            if cf is not None and cf.exists():
                z = np.load(cf); crop, tile, tile_of = z['crop'], z['tile'], z['tile_of']
            else:
                meta = json.loads((fd / 'meta.json').read_text())
                st, slots = image_store(load_image(meta), meta['names'], vocab, npz_canonical(np.load(fd / 'cells.npz')))
                crop, tile, tile_of = image_features(enc, st, slots, pix, np.arange(len(pix)), dev, batch=1024)
                del st
                if cf is not None:
                    cf.parent.mkdir(parents=True, exist_ok=True)
                    np.savez(cf, crop=crop, tile=tile, tile_of=tile_of)
        else:
            crop = np.zeros((len(xy), cfg.img_feat), np.float16); tile = crop[:1]; tile_of = np.zeros(len(xy), np.int32)
        s = EvalSample(markers, measured, xy, nbr, crop, tile, tile_of)
        embs, logits = [], []
        with torch.no_grad():
            for a in range(0, len(targets), batch):
                v = {kk: x.to(dev) for kk, x in inference_view(s, targets[a:a + batch]).items()}
                h = model.encode(v)             # one forward pass: cell embedding and context logits
                embs.append(model.cell(h).float().cpu().numpy())
                logits.append(model.context_logits(h).float().cpu().numpy())
        emb, lg = np.concatenate(embs), np.concatenate(logits)
        soft, hard = assign(lg)
        e64 = emb.astype(np.float64)
        sum_hard = np.zeros((k, emb.shape[1])); np.add.at(sum_hard, hard, e64)
        np.savez(of, cell=targets, soft=soft.astype(np.float16), hard=hard.astype(np.int8),
                 maxp=soft.max(1).astype(np.float16), maxcos=lg.max(1).astype(np.float16),
                 sum_hard=sum_hard, n_hard=np.bincount(hard, minlength=k), sum_soft=soft.T.astype(np.float64) @ e64,
                 n_soft=soft.sum(0, dtype=np.float64), emb_sum=e64.sum(0), emb_sq=(e64 ** 2).sum(0))
        print(f'{fov} {len(targets)} cells {time.time() - t0:.0f}s', flush=True)


# ============================================================================================ merge
def entropy(p):
    p = p.astype(np.float32)
    return -(p * np.log(np.clip(p, 1e-12, None))).sum(1)


def composition(hard, soft, keys: pd.Series, k):
    """Per group: hard fractions (cell counts / n) and mean soft assignment, long + wide tables."""
    codes, uniq = pd.factorize(keys, sort=True)
    cnt = np.zeros((len(uniq), k)); np.add.at(cnt, (codes, hard), 1)
    ms = np.zeros((len(uniq), k))
    for c in range(len(uniq)):
        ms[c] = soft[codes == c].astype(np.float32).mean(0)
    n = cnt.sum(1, keepdims=True)
    cols = [f'P{j:02d}' for j in range(k)]
    frac = pd.DataFrame(cnt / n, index=pd.Index(uniq, name=keys.name), columns=cols)
    frac.insert(0, 'n_cells', n[:, 0].astype(int))
    soft_df = pd.DataFrame(ms, index=frac.index, columns=cols)
    soft_df.insert(0, 'n_cells', n[:, 0].astype(int))
    return frac, soft_df


def merge(dataset_dir, out_dir, select='', method='ward', levels=(2, 3, 4, 6, 8, 12, 16, 24, 32)):
    from scipy.cluster.hierarchy import linkage, fcluster, dendrogram
    out = Path(out_dir); sd = out / 'shards'
    cells = load_cells(dataset_dir, select)
    fovs = sorted(cells.fov.unique())
    missing = [f for f in fovs if not (sd / f'{f}.npz').exists()]
    if missing:
        raise SystemExit(f'{len(missing)} FOV shards missing, e.g. {missing[:3]}')
    soft, hard, maxp, maxcos, fv, cl = [], [], [], [], [], []
    acc = {}
    for f in fovs:
        z = np.load(sd / f'{f}.npz')
        soft.append(z['soft']); hard.append(z['hard']); maxp.append(z['maxp']); maxcos.append(z['maxcos'])
        cl.append(z['cell']); fv.append(np.full(len(z['cell']), f, dtype=object))
        for key in ('sum_hard', 'n_hard', 'sum_soft', 'n_soft', 'emb_sum', 'emb_sq'):
            acc[key] = acc.get(key, 0) + z[key]
    soft, hard, maxp, maxcos = map(np.concatenate, (soft, hard, maxp, maxcos))
    cl, fv = np.concatenate(cl), np.concatenate(fv).astype(str)
    k = soft.shape[1]
    np.savez(out / 'assignments.npz', fov=fv, cell=cl, soft=soft, hard=hard, maxp=maxp, maxcos=maxcos, t_soft=T_SOFT)

    counts = acc['n_hard'].astype(np.int64)
    with np.errstate(invalid='ignore', divide='ignore'):
        cent = (acc['sum_hard'] / counts[:, None]).astype(np.float32)          # NaN rows: prototypes without cells
        cent_soft = (acc['sum_soft'] / acc['n_soft'][:, None]).astype(np.float32)
    np.save(out / 'prototype_centroids.npy', cent)
    np.save(out / 'prototype_centroids_soft.npy', cent_soft)
    pd.DataFrame(dict(prototype=np.arange(k), n_hard=counts, frac_hard=counts / counts.sum(),
                      soft_mass=acc['n_soft'], frac_soft=acc['n_soft'] / acc['n_soft'].sum())
                 ).to_csv(out / 'prototype_counts.csv', index=False)

    # tree over the used prototypes (Ward on Euclidean distances of the 256-d centroids)
    used = np.flatnonzero(counts > 0)
    Z = linkage(cent[used].astype(np.float64), method=method, metric='euclidean')
    np.save(out / 'linkage.npy', Z)
    order = dendrogram(Z, no_plot=True)['leaves']
    tree = pd.DataFrame(dict(prototype=used, n_cells=counts[used], leaf_order=np.argsort(order)))
    lv = [l for l in levels if l < len(used)]
    for l in lv:
        tree[f'domain_k{l}'] = fcluster(Z, l, 'maxclust')
    tree.sort_values('leaf_order').to_csv(out / 'prototype_tree.csv', index=False)
    rows = []                                   # merge steps with original prototype ids for readability
    names = {j: f'P{p:02d}' for j, p in enumerate(used)}
    for s, (a, b, d, n) in enumerate(Z):
        names[len(used) + s] = f'N{s:02d}'
        rows.append(dict(node=f'N{s:02d}', left=names[int(a)], right=names[int(b)], distance=d, n_prototypes=int(n)))
    pd.DataFrame(rows).to_csv(out / 'linkage_table.csv', index=False)

    # compositions per tissue / patient (prototype level and domain levels)
    meta = cells.set_index(['fov', 'cell'])[['tissue', 'patient', 'slide']].reindex(
        pd.MultiIndex.from_arrays([fv, cl]))
    if meta.isna().any().any():
        raise SystemExit('cells missing from cells.parquet')
    comp = {}
    for col in ('tissue', 'patient'):
        frac, sm = composition(hard, soft, meta[col].reset_index(drop=True).rename(col), k)
        if col == 'patient':
            frac.insert(0, 'tissue', meta.groupby('patient')['tissue'].first().reindex(frac.index).to_numpy())
            sm.insert(0, 'tissue', frac['tissue'].to_numpy())
        frac.to_csv(out / f'composition_{col}_hard.csv'); sm.to_csv(out / f'composition_{col}_soft.csv')
        frac.reset_index().to_parquet(out / f'composition_{col}_hard.parquet')
        sm.reset_index().to_parquet(out / f'composition_{col}_soft.parquet')
        comp[col] = frac
    dom = {}
    for l in lv:                                # tissue x domain fractions at every tree level
        m = dict(zip(tree.prototype, tree[f'domain_k{l}']))
        lab = np.array([m.get(p, 0) for p in range(k)])[hard]
        ct = pd.crosstab(meta['tissue'].to_numpy(), lab, normalize='index')
        ct.index.name = 'tissue'; ct.columns = [f'D{c}' for c in ct.columns]
        ct.insert(0, 'level', l); dom[l] = ct
    pd.concat(dom.values()).to_csv(out / 'composition_tissue_domains.csv')

    # summary numbers
    ent = entropy(soft)
    hmax = np.log(k)
    gl = counts / counts.sum()
    eff = float(np.exp(-(gl[gl > 0] * np.log(gl[gl > 0])).sum()))
    tis = comp['tissue']
    top = {t: [(c, round(float(v), 4)) for c, v in tis.loc[t].drop('n_cells').sort_values(ascending=False)[:5].items()]
           for t in tis.index}
    s = dict(n_cells=int(len(hard)), n_fov=len(fovs), prototypes=k, t_soft=T_SOFT, tree_method=method,
             used_hard=int((counts > 0).sum()), used_hard_ge_0_1pct=int((gl >= 1e-3).sum()),
             used_hard_ge_1pct=int((gl >= 1e-2).sum()), effective_prototypes_hard=eff,
             entropy_mean=float(ent.mean()), entropy_median=float(np.median(ent)), entropy_max=float(hmax),
             entropy_mean_norm=float(ent.mean() / hmax), perplexity_mean=float(np.exp(ent).mean()),
             maxp_mean=float(maxp.astype(np.float32).mean()), maxp_median=float(np.median(maxp.astype(np.float32))),
             maxp_ge_0_5=float((maxp >= 0.5).mean()), maxcos_mean=float(maxcos.astype(np.float32).mean()),
             top_prototypes_per_tissue=top,
             tissue_cells={t: int(v) for t, v in tis['n_cells'].items()},
             prototypes_used_per_tissue_ge_1pct={t: int((tis.loc[t].drop('n_cells') >= 0.01).sum()) for t in tis.index})
    (out / 'summary.json').write_text(json.dumps(s, indent=1))
    print(json.dumps(s, indent=1))
    return s


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    e = sub.add_parser('infer')
    e.add_argument('dataset_dir'); e.add_argument('out_dir')
    e.add_argument('--ckpt', required=True); e.add_argument('--image_encoder'); e.add_argument('--vocab', required=True)
    e.add_argument('--device', default='cpu'); e.add_argument('--batch', type=int, default=1024)
    e.add_argument('--select', default=''); e.add_argument('--cache'); e.add_argument('--part', default='0/1')
    e.add_argument('--threads', type=int)
    m = sub.add_parser('merge')
    m.add_argument('dataset_dir'); m.add_argument('out_dir'); m.add_argument('--select', default='')
    m.add_argument('--method', default='ward')
    a = ap.parse_args(argv)
    if a.cmd == 'infer':
        infer(a.dataset_dir, a.out_dir, a.ckpt, a.image_encoder, a.vocab, a.device, a.batch, a.select, a.cache,
              a.part, a.threads)
    else:
        merge(a.dataset_dir, a.out_dir, a.select, a.method)


if __name__ == '__main__':
    main()
