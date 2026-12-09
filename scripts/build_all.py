"""Build the processed corpus for every Table S1 row in configs/rows.tsv from data/seg (CPU, process pool).

  python scripts/build_all.py vocab                 -> configs/vocab.tsv from every included segmentation
  python scripts/build_all.py cells  [--procs 32]   -> data/corpus/<row>/<sample>/ markers, measured, xy, nbr, meta
  python scripts/build_all.py images [--procs 16]   -> data/corpus/<row>/<sample>/ image.npy, channels.json (CNN store)
  python scripts/build_all.py slots                 -> slots.npy of every image store (after vocab)
  python scripts/build_all.py markers_floored       -> markers_floored.npy (Table S7 floored input; training extension)
  python scripts/build_all.py counts                -> cells per row vs Table S1
  python scripts/build_all.py resolve               -> choose TBD candidates by Table S1 cell counts
Rows whose glob starts with TBD: are used only after `resolve`.
Corpus versions: CENTIGRAPH_ROWS, CENTIGRAPH_RESOLVED, CENTIGRAPH_VOCAB and CENTIGRAPH_CORPUS override configs/rows.tsv,
configs/rows_resolved.json, configs/vocab.tsv and data/corpus (corpus v2: rows_v2.tsv, rows_resolved_v2.json, data/corpus_v2).
"""
import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get('CENTIGRAPH_ROOT', REPO.parent))
SEG = ROOT / 'data/seg'
CORPUS = Path(os.environ.get('CENTIGRAPH_CORPUS', ROOT / 'data/corpus'))
VOCAB = Path(os.environ.get('CENTIGRAPH_VOCAB', REPO / 'configs/vocab.tsv'))
ROWS = Path(os.environ.get('CENTIGRAPH_ROWS', REPO / 'configs/rows.tsv'))


def rows():
    out = []
    for l in ROWS.read_text().splitlines():
        if not l or l.startswith('#'):
            continue
        r, g, n, c = l.split('\t')
        out.append(dict(row=r, glob=g, samples=int(n), cells=int(c)))
    return out


RESOLVED = Path(os.environ.get('CENTIGRAPH_RESOLVED', REPO / 'configs/rows_resolved.json'))


def resolve():
    """TBD rows: among the segmented candidates, the subset with Table S1's sample count whose total cell count is
    closest to Table S1's (written to configs/rows_resolved.json with every candidate's count)."""
    import itertools
    out = {}
    for r in rows():
        if not r['glob'].startswith('TBD:'):
            continue
        ds = [d for d in sorted(SEG.glob(r['glob'][4:])) if (d / 'meta.json').exists()]
        n = {d.name: json.loads((d / 'meta.json').read_text())['n_cells'] for d in ds}
        k = min(r['samples'], len(ds))
        best = min(itertools.combinations(sorted(n), k), key=lambda c: abs(sum(n[x] for x in c) - r['cells']))
        out[r['row']] = dict(chosen=list(best), cells=sum(n[x] for x in best), table_s1_cells=r['cells'], candidates=n)
    RESOLVED.write_text(json.dumps(out, indent=1))
    return out


def samples(include_tbd=True):
    res = json.loads(RESOLVED.read_text()) if RESOLVED.exists() else {}
    for r in rows():
        g = r['glob']
        if g.startswith('TBD:'):
            if not include_tbd or r['row'] not in res:
                continue
            chosen = set(res[r['row']]['chosen'])
            ds = [d for d in sorted(SEG.glob(g[4:])) if d.name in chosen]
        else:
            ds = sorted(SEG.glob(g))
        for d in ds:
            if (d / 'cells.npz').exists():
                yield r['row'], d


def one_cells(row, d, vocab):
    from centigraph.build_corpus import build_cells
    out = CORPUS / row / d.name
    if not (out / 'meta.json').exists():
        build_cells(d, out, vocab, row, d.name)
    return str(out)


def one_images(row, d, vocab=None):
    from centigraph.build_corpus import build_images
    out = CORPUS / row / d.name
    if not (out / 'image.npy').exists():
        meta = json.loads((d / 'meta.json').read_text())
        build_images(meta['image'], d, out)
    return str(out)


def one_markers_floored(row, d, vocab):
    from centigraph.build_corpus import build_markers_floored
    out = CORPUS / row / d.name
    if not (out / 'markers_floored.npy').exists():
        build_markers_floored(d, out, vocab)
    return str(out)


def one_slots(row, d, vocab):
    from centigraph.build_corpus import write_slots
    out = CORPUS / row / d.name
    write_slots(out, vocab, d)
    return str(out)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['vocab', 'cells', 'images', 'slots', 'markers_floored', 'counts', 'resolve'])
    ap.add_argument('--procs', type=int, default=32)
    a = ap.parse_args()
    if a.cmd == 'resolve':
        print(json.dumps(resolve(), indent=1))
        sys.exit()
    if a.cmd == 'counts':
        import numpy as np
        for r in rows():
            g = r['glob'][4:] if r['glob'].startswith('TBD:') else r['glob']
            ds = [d for d in sorted(SEG.glob(g)) if (d / 'meta.json').exists()]
            n = [json.loads((d / 'meta.json').read_text())['n_cells'] for d in ds]
            print(f"{r['row']:36s} samples {len(ds):3d}/{r['samples']:3d} cells {sum(n):>11,d} / {r['cells']:>11,d}"
                  + ('  TBD: ' + ', '.join(f'{d.name}={c:,}' for d, c in zip(ds, n)) if r['glob'].startswith('TBD:') else ''))
        sys.exit()
    if a.cmd == 'vocab':
        from collections import Counter
        import numpy as np
        from centigraph.build_corpus import canon_names
        cnt = Counter()
        for _, d in samples():
            z = np.load(d / 'cells.npz')
            for c in set(x for x in canon_names(z['names']) if x):
                cnt[c] += 1
        VOCAB.write_text('# name\tsamples\n' + ''.join(f'{n}\t{cnt[n]}\n' for n in sorted(cnt)))
        print(len(cnt), 'names')
        sys.exit()
    from centigraph.build_corpus import load_vocab
    vocab = load_vocab(VOCAB) if a.cmd in ('cells', 'slots', 'markers_floored') else None
    fn = dict(cells=one_cells, images=one_images, slots=one_slots, markers_floored=one_markers_floored)[a.cmd]
    todo = list(samples())
    with ProcessPoolExecutor(a.procs) as ex:
        futs = [ex.submit(fn, r, d, vocab) for r, d in todo]
        for i, f in enumerate(as_completed(futs)):
            try:
                print(i + 1, len(todo), f.result(), flush=True)
            except Exception as e:
                print('FAILED', repr(e), flush=True)
