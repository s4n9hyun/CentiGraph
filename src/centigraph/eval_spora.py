"""spora [data] test splits as extra scIB evaluation sets (Bunne Lab spora release on the BioImage Archive).
Only `split == 'test'` tissues are used; the pretraining corpus takes train-split tissues only (configs/rows.tsv),
so no evaluated tissue is seen in training.

Cohorts (COHORTS below):
  * jackson2020single: Jackson et al. 2020 breast-cancer IMC, 1.0 um/px, 139 test images (Basel / Zurich). Not in
    the corpus at all (no IMC rows). Whole images are FOVs. Types: the authors' 26 metaclusters ('Macrohage' merged
    into 'Macrophage'). Batch = cohort.
  * hoefflin2026spatial: IDH-mutant glioma CODEX (brain), native 0.5 um/px, 6 test tissues with images. Types: spora
    `cell_type` without 'low' and 'excluded' (cells the authors left unassigned). The cohort's train tissues are in
    corpus v3 (r23), so this set is held out by tissue/patient, not by cohort.
  * lin2023high: colorectal cancer CyCIF, native 0.65 um/px, 8 test whole slides (14.2 M cells). Types: spora
    `cell_type` without 'Other'. Train tissues are in corpus v3 (r27): held out by tissue/patient.
  * spora-bench cell_probe cohorts (SB_COHORTS; the main public benchmark): the 9 cohorts of spora-bench's
    configs/benchmarks/cell_probe/<cohort>.yaml, read from a spora download (SPORA_ROOT, default DATA/raw/spora:
    images, masks and metadata). 8 IMC at 1.0 um/px, phillips2021immune CODEX at native 0.37744 um/px;
    rigamonti2024integrating uses its IMC images. Whole images are FOVs; types = the yaml's label_col (first task)
    without NaN / 'None' / '' and the yaml's excluded_classes; batch = patient (patient_id).
    Evaluated cells: per_image = min(400, ceil(50000 / n_test_images)) per image (n_test_images = test tissues with an
    image of the modality), i.e. at most ~50k evaluated cells per cohort; fixed before any score. Output folders
    data/eval_prepared/sb_<cohort>. Cells = metadata cells with pixels in spora's instance mask (phillips: ~6% of the
    metadata cells are not in it); test images without an instance mask are left out (rigamonti: 3 of 35).
    moldoveanu2022spatially has two panels: its markers control uses the markers common to all FOVs
    (scripts/controls_common.py). These cohorts are not in CentiGraph's pretraining corpus (no IMC).
Whole-slide cohorts are cut into WINDOW_UM square windows (FOVs, the resampling unit), N_WINDOWS per slide, chosen
at random (seed 0) among the windows whose labelled-cell count is at least half the slide's median nonzero window;
cells whose mask touches the window border are dropped. Batch = slide (tissue_id): slide-to-slide mixing.

Segmentation: spora's instance masks at the image resolution (segmentations/<res>mpp/cell_masks/instances); cells =
rows of metadata/cells.parquet (label = cell_id). Quantification: mean raw intensity per channel inside the mask, mask
centroid (as centigraph.eval_chl). Channel names and QC (EMPTY_ for failed channels) come from centigraph.readers.SporaZarrImage,
the reader the corpus uses, so evaluation inputs are built like training inputs.

  python -m centigraph.eval_spora [COHORT] OUT [--per-image N]     (COHORT defaults to jackson2020single)
  -> OUT/<fov>/{cells.npz, mask.npy, image.tif, meta.json}, OUT/cells.parquet
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .eval_chl import canon_names, quantify, sample_per_group, write_fov
from .paths import DATA

SEED = 0
TEST_ROOT = DATA / 'raw/_spora_test'          # test-split downloads (scripts/download/spora_test_eval.py)
COHORTS = {
    'jackson2020single': dict(root=DATA / 'raw/spora', mod='imc', res='1_0', per_image=400, window_um=None,
                              drop=('', 'None'), fix={'Macrohage': 'Macrophage'}, batch='patient_cohort',
                              # combined stains to the vocabulary marker they contain; one nuclear channel (DNA1)
                              alias={'Cytokeratin 7': 'Keratin 7', 'E-Cadherin/P-Cadherin': 'ECAD', 'vWF+CD31': 'CD31',
                                     'DNA2': 'EMPTY', 'Histone H3': 'EMPTY'}, nuclear='DNA1', reader='raw'),
    'hoefflin2026spatial': dict(root=TEST_ROOT, mod='codex', res='0_5', per_image=500, window_um=1000, n_windows=12,
                                drop=('', 'None', 'low', 'excluded'), fix={}, batch='tissue', alias={},
                                nuclear='DAPI', reader='spora'),
    'lin2023high': dict(root=TEST_ROOT, mod='cycif', res='0_65', per_image=500, window_um=1000, n_windows=12,
                        drop=('', 'None', 'Other'), fix={}, batch='tissue', alias={}, nuclear='Hoechst',
                        reader='spora'),
}

# spora-bench cell_probe cohorts (docstring). alias: names the canonicaliser misses -> the vocabulary marker they name
# (combined stains -> a vocabulary marker they contain); one nuclear channel per image: the other DNA / histone H3
# channels -> EMPTY (as jackson).
SPORA_ROOT = Path(os.environ.get('SPORA_ROOT', DATA / 'raw/spora'))
_IMC = dict(root=SPORA_ROOT, meta=SPORA_ROOT, mod='imc', res='1_0', per_image='auto', window_um=None, fix={},
            batch='patient_id', reader='spora')
_COL1 = {'Collagen I': 'COL1', 'CollagenI': 'COL1', 'Coll_I': 'COL1'}
SB_COHORTS = {
    'cords2023cancer': dict(_IMC, label='celltype', drop=('', 'None', 'nan', 'other'), nuclear='DNA1',
                            alias={'DNA2': 'EMPTY', 'Histone H3': 'EMPTY', 'Indoleamine 2-3-dioxygenase': 'IDO1',
                                   'Carbonic Anhydrase IX': 'CA9', 'p75_CD271': 'CD271', 'CD140b': 'PDGFRB',
                                   'Keratin-AE1-AE3': 'PANCK', 'Fibronectin-Collagen-I': 'FN1'}),
    'cords2024cancer': dict(_IMC, label='cell_category', drop=('', 'None', 'nan', 'Other'), nuclear='Iridium',
                            alias={'Iridium (V2)': 'EMPTY', 'H3': 'EMPTY', 'PDN': 'PDPN', 'p75': 'CD271', **_COL1}),
    'danenberg2022breast': dict(_IMC, label='cell_category', drop=('', 'None', 'nan'), nuclear='DNA1',
                                alias={'DNA2': 'EMPTY', 'H3': 'EMPTY', 'PDN': 'PDPN'}),
    'hoch2022multiplexed': dict(_IMC, label='cell_category', drop=('', 'None', 'nan', 'Other'), nuclear='DNA1',
                                alias={'DNA2': 'EMPTY', 'H3': 'EMPTY'}),
    'meyer2025stratification': dict(_IMC, label='metacluster_tumor_combined', drop=('', 'None', 'nan'),
                                    nuclear='Histone H3',     # no DNA (iridium) channel in this panel
                                    alias={'Cytokeratin 7': 'KERATIN7', 'Cytokeratin 14': 'KERATIN14',
                                           'E-Cadherin / P-Cadherin': 'ECAD', 'Carbonic Anhydrase IX': 'CA9',
                                           'H3 (Lys28) trimethylate': 'EMPTY', 'p-Histone H3': 'EMPTY'}),
    'moldoveanu2022spatially': dict(_IMC, label='cell_category', drop=('', 'None', 'nan', 'others'), nuclear='DNA1',
                                    alias={'DNA2': 'EMPTY', 'Histone-H3': 'EMPTY', **_COL1}),
    'phillips2021immune': dict(_IMC, mod='codex', res='0_37744', label='cell_category', drop=('', 'None', 'nan'),
                               nuclear='Hoechst', alias={'DRAQ5': 'EMPTY'}),
    'rigamonti2024integrating': dict(_IMC, label='cell_type', drop=('', 'None', 'nan', 'other'), nuclear='DNA1',
                                     alias={'DNA2': 'EMPTY', **_COL1}),
    'schulz2024immucan': dict(_IMC, label='cell_labels', drop=('', 'None', 'nan', 'unlabelled'), nuclear='DNA1',
                              alias={'DNA2': 'EMPTY', 'HistoneH3': 'EMPTY', 'GrzB': 'GZMB', 'CarbonicAnhydrase': 'CA9'}),
}
COHORTS.update(SB_COHORTS)


def meta_dir(name):
    return COHORTS[name].get('meta', DATA / 'raw/spora') / name


def image_path(name, tid):
    c = COHORTS[name]
    return c['root'] / name / c['mod'] / f"{c['res']}mpp/images/{tid}.ome.zarr"


def open_spora(name, tid):
    """(image object with .names and .region(c, y0, y1, x0, x1), names)."""
    c = COHORTS[name]
    if c['reader'] == 'raw':                       # jackson: as before (plain zarr, no channel QC)
        import zarr
        g = zarr.open_group(str(image_path(name, tid)), mode='r')
        names = [x['label'] for x in g.attrs['ome']['omero']['channels']]
        arr = g['0']

        class Raw:
            pass
        im = Raw(); im.names = names; im.shape = arr.shape[1:]
        im.region = lambda ch, y0, y1, x0, x1: np.asarray(arr[ch, y0:y1, x0:x1])
        return im, names
    from .readers import SporaZarrImage
    _ensure_channel_tables(name)
    im = SporaZarrImage(image_path(name, tid))
    return im, list(im.names)


def _ensure_channel_tables(name):
    """SporaZarrImage reads channels.parquet / channels_per_tissue.parquet next to the resolution folders; the test
    download holds images only, so link the cohort's tables there."""
    c = COHORTS[name]
    dst = c['root'] / name / c['mod']
    for f in ('channels.parquet', 'channels_per_tissue.parquet'):
        src = meta_dir(name) / c['mod'] / f
        if (dst / f).is_symlink() and not (dst / f).exists():
            (dst / f).unlink()                                  # broken (relative) link from an earlier run
        if src.exists() and not (dst / f).exists():
            dst.mkdir(parents=True, exist_ok=True)
            (dst / f).symlink_to(src.resolve())


def mask_path(name, tid):
    c = COHORTS[name]
    return c['root'] / name / f"segmentations/{c['res']}mpp/cell_masks/instances/{tid}.npz"


def read_mask(name, tid, shape=None):
    """Instance mask; with shape (the image's H, W), mapped onto the image grid by nearest neighbour (image pixel centre
    -> mask pixel) when the stored mask has another size (lin2023high test masks are 0.325 um/px under 0_65mpp/, twice
    the image; same mapping as scripts/spora_mask_cells.py)."""
    z = np.load(mask_path(name, tid))
    k = list(z.keys())
    assert len(k) == 1, k
    m = np.asarray(z[k[0]])
    if shape is not None and tuple(m.shape) != tuple(shape):
        H, W = shape
        ys = np.minimum(((np.arange(H) + 0.5) * m.shape[0] / H).astype(np.int64), m.shape[0] - 1)
        xs = np.minimum(((np.arange(W) + 0.5) * m.shape[1] / W).astype(np.int64), m.shape[1] - 1)
        m = m[ys][:, xs]
    return m


def pixel_um(name):
    return float(COHORTS[name]['res'].replace('_', '.'))


def windows(mask, lab_ok, win, n, seed=SEED):
    """Up to n (y0, x0) window corners of size win on a grid over the slide, among windows whose labelled-cell count is
    at least half the median of nonzero windows."""
    H, W = mask.shape
    ys, xs = range(0, H - win + 1, win), range(0, W - win + 1, win)
    cnt = {}
    for y in ys:
        for x in xs:
            u = np.unique(mask[y:y + win:4, x:x + win:4])
            cnt[(y, x)] = int(np.isin(u, lab_ok).sum())
    nz = [v for v in cnt.values() if v > 0]
    if not nz:
        return []
    ok = sorted(k for k, v in cnt.items() if v >= 0.5 * np.median(nz))
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(ok), min(n, len(ok)), replace=False)
    return [ok[i] for i in sorted(pick)]


def prepare(name, out, per_image=None, tissues=None):
    import tifffile
    c = COHORTS[name]
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    tis = (pd.read_parquet(meta_dir(name) / 'metadata/tissues.parquet').query("split == 'test'")
           .drop_duplicates('tissue_id').sort_values('tissue_id'))    # one row per modality (e.g. CODEX + H&E)
    tis = tis[[image_path(name, t).exists() for t in tis.tissue_id]]
    if name in SB_COHORTS:      # spora-bench: test images without spora's instance mask are left out (rigamonti: 3)
        has = [mask_path(name, t).exists() for t in tis.tissue_id]
        if not all(has):
            print(name, 'no instance mask, skipped:', list(tis.tissue_id[~np.asarray(has)]), flush=True)
        tis = tis[has]
    if c['per_image'] == 'auto':                                     # spora-bench: <= ~50k evaluated cells per cohort
        c['per_image'] = min(400, int(np.ceil(50000 / len(tis))))
    per_image = per_image or c['per_image']
    print(name, 'test images', len(tis), 'per_image', per_image, flush=True)
    if tissues:
        tis = tis[tis.tissue_id.isin(tissues)]
    label = c.get('label', 'cell_type')
    cols = ['tissue_id', 'cell_id', label] + (['cell_category'] if name == 'jackson2020single' else [])
    cells = pd.read_parquet(meta_dir(name) / 'metadata/cells.parquet', columns=cols,
                            filters=[('tissue_id', 'in', list(tis.tissue_id))])
    if label != 'cell_type':
        cells = cells.rename(columns={label: 'cell_type'})
    rows = []
    for r in tis.itertuples():
        tid = r.tissue_id
        a = cells[cells.tissue_id == tid].sort_values('cell_id').reset_index(drop=True)
        typ_all = a.cell_type.astype(str).str.strip().replace(c['fix']).to_numpy(object)
        batch = getattr(r, c['batch']) if c['batch'] != 'tissue' else tid
        mask_full = None
        if c['window_um'] is None:
            fovs = [(tid, None)]
        else:
            wf = out / f'{tid}_windows.json'        # window choice is written first, so a rerun resumes the same windows
            if not wf.exists():
                mask_full = read_mask(name, tid, open_spora(name, tid)[0].shape)
                win = int(round(c['window_um'] / pixel_um(name)))
                lab_ok = a.cell_id.to_numpy(np.int64)[~np.isin(typ_all, c['drop'])]
                wf.write_text(json.dumps([[int(y), int(x), win] for y, x in windows(mask_full, lab_ok, win, c['n_windows'])]))
            fovs = [(f'{tid}_w{i:02d}', tuple(w)) for i, w in enumerate(json.loads(wf.read_text()))]
        im = names = None
        for fov, w in fovs:
            d = out / fov
            if not (d / 'meta.json').exists():
                t0 = time.time()
                if im is None:
                    im, names = open_spora(name, tid)
                y, x, win = w if w else (0, 0, None)
                if w is None:
                    mask = read_mask(name, tid, im.shape).astype(np.int64); H, W = mask.shape
                else:
                    if mask_full is None:
                        mask_full = read_mask(name, tid, im.shape)
                    mask = mask_full[y:y + win, x:x + win].astype(np.int64); H = W = win
                    edge = np.unique(np.concatenate([mask[0], mask[-1], mask[:, 0], mask[:, -1]]))
                    mask[np.isin(mask, edge)] = 0                     # cells cut by the window border
                img = np.stack([im.region(ch, y, y + H, x, x + W) for ch in range(len(names))])
                assert img.shape[1:] == mask.shape, (fov, img.shape, mask.shape)
                present = np.unique(mask); present = present[present > 0]
                # whole images (jackson): every spora cell, as before (cells without mask pixels get area 0 and stay
                # unlabelled); windows: the cells left inside the window
                lab = a.cell_id.to_numpy(np.int64) if w is None else np.intersect1d(a.cell_id.to_numpy(np.int64), present)
                if w is None and name in SB_COHORTS:      # spora-bench: only metadata cells that have mask pixels
                    lab = np.intersect1d(lab, present)    # (phillips2021immune: ~6% of its cells are not in the mask)
                area, xy, mean = quantify(mask, lab, lambda n: img[names.index(n)], names)
                canon = canon_names(names, c['alias'])
                d.mkdir(parents=True, exist_ok=True)
                tifffile.imwrite(d / 'image.tif', img if img.dtype != np.float64 else img.astype(np.float32))
                meta = dict(fov=fov, tissue=tid, window=[int(y), int(x), int(H)] if w else None, batch=str(batch),
                            patient=str(r.patient_id), image=str(d / 'image.tif'), source=str(image_path(name, tid)),
                            n_cells=int(len(lab)), n_meta_cells=int(len(a)), names=names, canonical=canon, pixel_um=pixel_um(name),
                            nuclear=names.index(c['nuclear']), seconds=round(time.time() - t0, 1))
                if name == 'jackson2020single':
                    meta['cohort'] = r.patient_cohort
                if hasattr(im, 'dropped'):
                    meta['qc_dropped'] = im.dropped
                write_fov(d, mask, lab, xy, area, mean, names, canon, pixel_um(name), meta)
            z = np.load(d / 'cells.npz')
            idx = pd.Index(a.cell_id.to_numpy(np.int64))
            pos = idx.get_indexer(z['label_id'])
            typ = typ_all[pos]
            labelled = ~np.isin(typ, c['drop']) & (z['area'] > 0)
            ev = sample_per_group(np.zeros(len(typ), int), labelled, per_image, seed=SEED)
            extra = dict(category=a.cell_category.astype(str).to_numpy()[pos]) if 'cell_category' in a else {}
            rows.append(pd.DataFrame(dict(fov=fov, cell=np.arange(len(typ)), label_id=z['label_id'],
                                          x=z['xy_px'][:, 0], y=z['xy_px'][:, 1], area=z['area'], type=typ, **extra,
                                          labelled=labelled, evaluated=ev, cohort=str(batch), batch=str(batch),
                                          tissue=tid, patient=str(r.patient_id))))
            print(fov, 'cells', len(typ), 'labelled', int(labelled.sum()), 'evaluated', int(ev.sum()), flush=True)
    t = pd.concat(rows, ignore_index=True)
    t.to_parquet(out / 'cells.parquet')
    e = t[t.evaluated]
    print('cells', len(t), 'evaluated', len(e), 'types', e.type.nunique(), 'fovs', e.fov.nunique(),
          'tissues', e.tissue.nunique(), 'patients', e.patient.nunique(), 'batches', e.batch.value_counts().to_dict(),
          flush=True)
    return t


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('args', nargs='+', help='[COHORT] OUT')
    ap.add_argument('--per-image', type=int)
    ap.add_argument('--tissues', nargs='+', help='only these test tissue ids (checks)')
    a = ap.parse_args()
    name, out = (a.args[0], a.args[1]) if len(a.args) == 2 else ('jackson2020single', a.args[0])
    if name not in COHORTS:
        raise SystemExit(f'unknown cohort {name}; known: {", ".join(COHORTS)}')
    prepare(name, out, a.per_image, a.tissues)
