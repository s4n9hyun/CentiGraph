"""Segment every readable sample image of the pretraining rows on several GPUs (one worker process per GPU).
Skips samples already done (meta.json) and files that cannot be opened yet (downloads in progress); re-run to resume.

  python scripts/segment_all.py [--gpus 0,1,2,3] [--rows ROW ...] [--samples SUBSTR ...] [--extra_nuclear lamin]
      [--seg_suffix _lamina]
Output: DATA/seg/<row><seg_suffix>/<sample_id>/{cells.npz, meta.json}; sample_id = file path below the row folder,
'/' -> '__'.  A GPU listed twice runs two workers on it (one segments while the other quantifies).
"""
import argparse
import multiprocessing as mp
import os
import sys
import traceback
from pathlib import Path

ROOT = Path(os.environ.get('CENTIGRAPH_ROOT', Path(__file__).resolve().parents[2]))
RAW, SEG = ROOT / 'data/raw', ROOT / 'data/seg'
SKIP = ('_', 'immunoatlas_index')
SKIP_EXACT = ('spora',)               # raw spora downloads (incl. evaluation sets); cohorts enter as spora_<name> links


def expected_sizes():
    """Absolute path -> source byte size from the downloaders' _filelist*.tsv (url, relative path, bytes); the relative
    path is below the list's folder or below data/raw."""
    exp = {}
    for lst in RAW.glob('*/_filelist*.tsv'):
        for line in lst.read_text().splitlines():
            parts = line.split('\t')
            if len(parts) < 3 or not parts[2].isdigit():
                continue
            for base in (lst.parent, RAW):
                exp[str((base / parts[1]).resolve())] = int(parts[2])
    return exp


def complete(f, exp):
    f = Path(f)
    if f.name.endswith('.ome.zarr'):        # spora: if the cohort's download wrote a MANIFEST.tsv, every file must be ok
        man = f.resolve().parents[3] / 'MANIFEST.tsv'
        return not man.exists() or all(l.split('\t')[3].startswith('ok') for l in man.read_text().splitlines()[1:] if l)
    if f.name.endswith('.zarr'):
        return True                         # ImmunoAtlas arrays are written only after all tiles are stitched
    e = exp.get(str(f.resolve()))
    return e is not None and f.stat().st_size == e


def jobs(rows, samples=None, suffix=''):
    from centigraph.readers import discover
    exp = expected_sizes()
    out = []
    for row in sorted(p for p in RAW.iterdir() if p.is_dir() and not p.name.startswith(SKIP) and p.name not in SKIP_EXACT):
        if rows and row.name not in rows:
            continue
        if row.name.startswith('spora_') and not os.environ.get('CENTIGRAPH_CELLPOSE_SPORA'):
            continue                        # spora cohorts use spora's own cell masks (spora_mask_cells.py)
        for f in discover(row):
            sid = str(f.relative_to(row)).replace('/', '__')
            if samples and not any(x in sid for x in samples):
                continue
            o = SEG / (row.name + suffix) / sid
            if (o / 'meta.json').exists():
                continue
            if not complete(f, exp):
                continue
            out.append((str(f), str(o)))
    return out


def worker(gpu, q, extra_nuclear=()):
    os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu)
    from centigraph.segment import segment
    while True:
        item = q.get()
        if item is None:
            return
        f, o = item
        try:
            m = segment(f, o, gpu=0, extra_nuclear=extra_nuclear)
            print(f'gpu{gpu} done {o} cells={m["n_cells"]} dup={m["n_seam_duplicates"]} s={m["seconds"]}', flush=True)
        except Exception:
            print(f'gpu{gpu} FAILED {f}\n{traceback.format_exc()}', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--gpus', default='0,1,2,3'); ap.add_argument('--rows', nargs='*')
    ap.add_argument('--samples', nargs='*', help='keep only sample ids containing one of these substrings')
    ap.add_argument('--extra_nuclear', nargs='*', default=())
    ap.add_argument('--seg_suffix', default='')
    a = ap.parse_args()
    js = jobs(a.rows, a.samples, a.seg_suffix)
    js.sort(key=lambda x: -Path(x[0]).stat().st_size if Path(x[0]).is_file() else 0)   # largest first
    print(f'{len(js)} samples to segment', flush=True)
    ctx = mp.get_context('spawn')
    q = ctx.Queue()
    for j in js:
        q.put(j)
    gpus = [int(g) for g in a.gpus.split(',')]
    for _ in gpus:
        q.put(None)
    ps = [ctx.Process(target=worker, args=(g, q, tuple(a.extra_nuclear))) for g in gpus]
    for p in ps:
        p.start()
    for p in ps:
        p.join()
    print('PASS_DONE', flush=True)
