"""Build the processed corpus from segmentation outputs [paper 3.2, 4.1, C.2, C.3].

  python -m centigraph.build_corpus vocab SEG_ROOT OUT_TSV           marker vocabulary from every cells.npz (sorted names)
  python -m centigraph.build_corpus cells SEG_DIR CORPUS_DIR --vocab TSV --row ROW --sample NAME
  python -m centigraph.build_corpus images IMAGE SEG_DIR CORPUS_DIR
  python -m centigraph.build_corpus slots CORPUS_DIR --vocab TSV

SEG_DIR is the output of centigraph.segment for one sample. `cells` writes markers / measured / xy / nbr / meta (format in
centigraph.data); `images` writes the CNN image store: image.npy [C_s, H, W] uint8 = round(255 * normalize_channels(x)),
channels.json, pix_xy.npy; `slots` writes slots.npy once the vocabulary is fixed (UNSPECIFIED storage precision; the paper normalises to [0, 1] float).
Several source channels mapping to one vocabulary name (e.g. nuclear stains of several cycles) are averaged.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from .features import standardize_markers, minmax_coords, floor_p1_p99
from .graph import knn_graph, K
from .readers import open_image
from .markers import canonical


def canon_names(names):
    """Canonical names recomputed from the source channel names (the rules may have changed since segmentation)."""
    return [canonical(str(n)) or '' for n in names]


def load_vocab(tsv):
    return [l.split('\t')[0] for l in Path(tsv).read_text().splitlines() if l and not l.startswith('#')]


def build_vocab(seg_root, out_tsv):
    from collections import Counter
    cnt = Counter()
    for f in Path(seg_root).rglob('cells.npz'):
        z = np.load(f)
        for c in set(x for x in canon_names(z['names']) if x):
            cnt[c] += 1
    names = sorted(cnt)
    Path(out_tsv).parent.mkdir(parents=True, exist_ok=True)
    Path(out_tsv).write_text('# name\tsamples\n' + ''.join(f'{n}\t{cnt[n]}\n' for n in names))
    return names


def slot_map(canon, vocab):
    pos = {n: i for i, n in enumerate(vocab)}
    return [pos.get(str(c)) for c in canon]


def cell_markers(z, vocab, floored=False):
    """(markers [n, V] float16, measured [V]) of one segmentation cells.npz: source channels averaged into their
    vocabulary slot, then log(1+x) and per-sample z-score.  floored=True first applies the Table S7 background floor
    clip((x - P1) / (P99 - P1), 0, 1) per source channel over the sample's cells (as `centigraph.evaluate embed --floored`)."""
    n, v = len(z['xy_px']), len(vocab)
    raw = floor_p1_p99(z['mean']) if floored else z['mean']
    slots = slot_map(canon_names(z['names']), vocab)
    vals = np.zeros((n, v), np.float64); hits = np.zeros(v, np.int64)
    for c, s in enumerate(slots):
        if s is not None:
            vals[:, s] += raw[:, c]; hits[s] += 1
    measured = hits > 0
    vals[:, measured] /= hits[measured]
    return standardize_markers(vals, measured).astype(np.float16), measured


def build_markers_floored(seg_dir, out_dir, vocab):
    """markers_floored.npy next to markers.npy: the training-side counterpart of the Table S7 floored input (an
    extension; the released model trains on markers.npy).  Rows are the same cells as markers.npy."""
    z = np.load(Path(seg_dir) / 'cells.npz')
    m, _ = cell_markers(z, vocab, floored=True)
    out = Path(out_dir)
    assert m.shape == np.load(out / 'markers.npy', mmap_mode='r').shape, out
    np.save(out / 'markers_floored.npy.tmp.npy', m)
    (out / 'markers_floored.npy.tmp.npy').replace(out / 'markers_floored.npy')


def build_cells(seg_dir, out_dir, vocab, row, sample):
    z = np.load(Path(seg_dir) / 'cells.npz')
    n = len(z['xy_px'])
    v = len(vocab)
    markers, measured = cell_markers(z, vocab)
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    np.save(out / 'markers.npy', markers)
    np.save(out / 'measured.npy', np.broadcast_to(measured, (n, v)).copy())
    np.save(out / 'xy.npy', minmax_coords(z['xy_px'].astype(np.float64)))
    nb = knn_graph(z['xy_px'].astype(np.float64), K)
    if nb.shape[1] < K:
        nb = np.concatenate([nb, -np.ones((n, K - nb.shape[1]), nb.dtype)], 1)
    np.save(out / 'nbr.npy', nb.astype(np.int32))
    np.save(out / 'pix_xy.npy', z['xy_px'].astype(np.float32))
    (out / 'meta.json').write_text(json.dumps(dict(row=row, sample=sample, n_cells=int(n), seg_dir=str(seg_dir),
                                                   measured=[vocab[i] for i in np.flatnonzero(measured)])))


def build_images(image, seg_dir, out_dir, q=99.9):
    """CNN store, independent of the vocabulary: every channel with a canonical marker name, normalised by its
    sample-level 99.9th percentile of nonzero pixels (random windows for whole slides), clipped to [0, 1], stored as
    uint8; channel names in channels.json. `write_slots` maps them to vocabulary slots once the vocabulary is fixed."""
    from .segment import channel_percentiles
    im = open_image(image)
    meta = json.loads((Path(seg_dir) / 'meta.json').read_text())
    canon = canon_names(meta['names'])
    keep = [c for c, n in enumerate(canon) if n]
    rng = np.random.default_rng(0)
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    h, w = im.shape
    arr = np.lib.format.open_memmap(out / 'image.npy.tmp', mode='w+', dtype=np.uint8, shape=(len(keep), h, w))
    _, hi = channel_percentiles(im, rng, p_hi=q)
    step = 2048
    for j, c in enumerate(keep):
        for y in range(0, h, step):
            r = im.region(c, y, min(h, y + step), 0, w).astype(np.float32)
            arr[j, y:y + r.shape[0]] = np.round(np.clip(r / hi[c], 0, 1) * 255).astype(np.uint8)
    arr.flush(); del arr
    (out / 'channels.json').write_text(json.dumps(dict(canonical=[canon[c] for c in keep], p999=[float(hi[c]) for c in keep],
                                                       source_index=keep)))
    (out / 'image.npy.tmp').rename(out / 'image.npy')
    xy = np.load(Path(seg_dir) / 'cells.npz')['xy_px'].astype(np.float32)
    np.save(out / 'pix_xy.npy', xy)


def write_slots(out_dir, vocab, seg_dir=None):
    """slots.npy for the stored channels; channels mapping to one name are all kept (the CNN input takes the max).
    With seg_dir the canonical names are recomputed from the segmentation's source names (source_index), so a
    corrected canonical() reaches image stores built earlier; channels.json is updated to match."""
    f = Path(out_dir) / 'channels.json'
    info = json.loads(f.read_text())
    if seg_dir is not None:
        src = [str(n) for n in np.load(Path(seg_dir) / 'cells.npz')['names']]
        info['canonical'] = canon_names([src[i] for i in info['source_index']])
        f.write_text(json.dumps(info))
    pos = {n: i for i, n in enumerate(vocab)}
    np.save(Path(out_dir) / 'slots.npy', np.asarray([pos[n] for n in info['canonical']], np.int64))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    a1 = sub.add_parser('vocab'); a1.add_argument('seg_root'); a1.add_argument('out_tsv')
    a2 = sub.add_parser('cells'); a2.add_argument('seg_dir'); a2.add_argument('out_dir')
    a2.add_argument('--vocab', required=True); a2.add_argument('--row', required=True); a2.add_argument('--sample', required=True)
    a3 = sub.add_parser('images'); a3.add_argument('image'); a3.add_argument('seg_dir'); a3.add_argument('out_dir')
    a4 = sub.add_parser('slots'); a4.add_argument('out_dir'); a4.add_argument('--vocab', required=True)
    a = ap.parse_args()
    if a.cmd == 'vocab':
        print(len(build_vocab(a.seg_root, a.out_tsv)))
    elif a.cmd == 'cells':
        build_cells(a.seg_dir, a.out_dir, load_vocab(a.vocab), a.row, a.sample)
    elif a.cmd == 'images':
        build_images(a.image, a.seg_dir, a.out_dir)
    else:
        write_slots(a.out_dir, load_vocab(a.vocab))
