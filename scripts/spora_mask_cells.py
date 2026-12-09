"""Cell tables of the spora pretraining cohorts from spora's own cell masks, instead of Cellpose-SAM. Output has the format of segment.py (DATA/seg/spora_<name>/<sample>/
{cells.npz, meta.json}), so the corpus builder is unchanged.

Mask: <cohort>/segmentations/<res>mpp/cell_masks/<variant>/<tissue_id>.npz under data/raw/spora. Variant priority
VARIANTS ('instances' first); among resolutions, the image's own resolution first, then the finest. Cells = every
label > 0 (no size filter). The mask is mapped onto the native image grid (scale
from the array shapes) by nearest neighbour (image pixel centre -> mask pixel), so coordinates, areas and intensities are in native image pixels as for
the other rows. Quantification as segment.py: centroid, pixel count and per-channel mean raw intensity over the mask,
exact (strip-wise sums, no tiles, so no seam duplicates).

  python scripts/spora_mask_cells.py [--procs 16] [--cohorts NAME ...]
Writes DATA/seg/SPORA_MASKS_DONE when every train tissue of every cohort has a meta.json (to_training_v3.sh waits).
"""
import argparse
import json
import os
import re
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get('CENTIGRAPH_ROOT', Path(__file__).resolve().parents[2]))
RAW, SEG = ROOT / 'data/raw', ROOT / 'data/seg'
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
COHORTS = ('ruf2023tumor', 'lin2023multiplexed', 'hoefflin2026spatial', 'hickey2023organization', 'haist2026lymph',
           'lin2023high')
# monkman2024spatial keeps its Cellpose-SAM cells (data/seg/spora_monkman2024spatial from segment_all.py): its spora
# masks (1_0mpp/instances_virtues) have the image's axes swapped and do not line up with the native images in any of
# the four axis-swapped orientations (high-pass DAPI-mask correlation ~0.00 vs 0.41 for hoefflin), 2026-11-30.
VARIANTS = ('instances', 'instances_virtues')
STRIP = 1024


def links(name):
    """Train-tissue image links made by spora_link.py (data/raw/spora_<name> or the _hold_ copy)."""
    for d in (RAW / f'spora_{name}', RAW / f'_hold_spora_{name}'):
        if d.is_dir():
            return sorted(d.glob('*.ome.zarr'))
    return []


def find_mask(name, tid, img_um):
    seg = RAW / 'spora' / name / 'segmentations'
    for v in VARIANTS:
        cands = []
        for p in seg.glob(f'*mpp/cell_masks/{v}/{tid}.npz'):
            r = float(re.search(r'/(\d+)_(\d+)mpp/', str(p)).group(0)[1:-4].replace('_', '.'))
            cands.append((abs(r - img_um) > 1e-3, r, p))
        if cands:
            _, r, p = min(cands)
            return p, r, v
    return None


def one(job):
    name, link = job
    from centigraph.readers import open_image
    from centigraph.markers import canonical, NUCLEAR
    tid = link.name[:-len('.ome.zarr')]
    out = SEG / f'spora_{name}' / link.name
    if (out / 'meta.json').exists():
        return name, tid, 'exists', 0
    t0 = time.time()
    im = open_image(str(RAW / f'spora_{name}' / link.name) if (RAW / f'spora_{name}').is_dir() else str(link))
    h, w = im.shape
    found = find_mask(name, tid, im.pixel_um)
    if found is None:
        return name, tid, 'no mask', 0
    mp, mres, variant = found
    z = np.load(mp); k = list(z.keys()); assert len(k) == 1, k
    mask = np.asarray(z[k[0]])
    # mask px per image px from the array shapes: spora's folder names are not reliable (lin2023high's "0_65mpp"
    # masks are on a 2x finer grid than the 0.65 um/px images; the image extent matches the 1.0 um/px masks)
    fy, fx = mask.shape[0] / h, mask.shape[1] / w
    assert abs(fy / fx - 1) < 0.01, (mask.shape, im.shape)
    f = (fy + fx) / 2
    mres = round(im.pixel_um / f, 4)                         # effective mask um/px
    mx = np.minimum((np.arange(w) + 0.5) * f, mask.shape[1] - 1).astype(np.int64)
    n_lab = int(mask.max()) + 1
    C = len(im.names)
    cnt = np.zeros(n_lab); sy = np.zeros(n_lab); sx = np.zeros(n_lab); s = np.zeros((C, n_lab))
    xs = np.arange(w, dtype=np.float64)
    for y0 in range(0, h, STRIP):
        y1 = min(h, y0 + STRIP)
        my = np.minimum((np.arange(y0, y1) + 0.5) * f, mask.shape[0] - 1).astype(np.int64)
        lab = mask[my][:, mx].astype(np.int64).ravel()
        if not lab.any():
            continue
        cnt += np.bincount(lab, minlength=n_lab)
        sy += np.bincount(lab, weights=np.repeat(np.arange(y0, y1, dtype=np.float64), w), minlength=n_lab)
        sx += np.bincount(lab, weights=np.tile(xs, y1 - y0), minlength=n_lab)
        st = im.stack(y0, y1, 0, w)
        for c in range(C):
            s[c] += np.bincount(lab, weights=st[c].ravel().astype(np.float64), minlength=n_lab)
    ids = np.nonzero(cnt)[0]; ids = ids[ids > 0]
    n = cnt[ids]
    xy = np.stack([sx[ids] / n, sy[ids] / n], 1)
    means = (s[:, ids] / n).T
    canon = [canonical(x) for x in im.names]
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / 'cells.npz', xy_px=xy.astype(np.float32), area=n.astype(np.int32), mean=means.astype(np.float32),
             names=np.asarray(im.names), canonical=np.asarray([c or '' for c in canon]),
             pixel_um=np.float32(im.pixel_um or np.nan), shape=np.asarray(im.shape), label=ids.astype(np.int64))
    meta = dict(image=str(RAW / f'spora_{name}' / link.name), n_cells=int(len(ids)), n_seam_duplicates=0,
                shape=list(im.shape), pixel_um=im.pixel_um, names=im.names, canonical=canon,
                nuclear=[i for i, c in enumerate(canon) if c == NUCLEAR],
                model=f'spora mask {variant} {mres}mpp', mask=str(mp.relative_to(RAW)), mask_shape=list(mask.shape),
                mask_labels_max=n_lab - 1, seconds=round(time.time() - t0, 1),
                unreadable_chunks=sorted(map(list, getattr(im, 'bad_chunks', ()))))
    (out / 'meta.json').write_text(json.dumps(meta, indent=1))
    return name, tid, f'ok {len(ids)} cells ({variant} {mres}mpp)', meta['seconds']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--procs', type=int, default=16)
    ap.add_argument('--cohorts', nargs='*', default=COHORTS)
    a = ap.parse_args()
    jobs = [(n, l) for n in a.cohorts for l in links(n)]
    print(f'{len(jobs)} tissues', flush=True)
    bad = 0
    with ProcessPoolExecutor(a.procs) as ex:
        for j, r in zip(jobs, ex.map(_safe, jobs)):
            print(*r, flush=True)
            bad += not (r[2].startswith('ok') or r[2] == 'exists' or r[2].startswith('SKIPPED'))
    done = True                      # every tissue was either written, already present or skipped as unreadable
    if done and bad == 0 and set(a.cohorts) == set(COHORTS):
        (SEG / 'SPORA_MASKS_DONE').write_text(time.strftime('%Y-%m-%dT%H:%M:%S') + '\n')
        print('SPORA_MASKS_DONE', flush=True)
    else:
        print(f'not complete: failed={bad}', flush=True)


def _safe(job):
    try:
        return one(job)
    except RuntimeError as e:
        if 'blosc' in str(e):     # corrupt image chunk in the spora copy (also unreadable for Cellpose): skipped
            return job[0], job[1].name, 'SKIPPED unreadable image chunk: ' + str(e), 0
        return job[0], job[1].name, 'FAILED ' + traceback.format_exc().replace('\n', ' | '), 0
    except Exception:
        return job[0], job[1].name, 'FAILED ' + traceback.format_exc().replace('\n', ' | '), 0


if __name__ == '__main__':
    main()
