"""External lymph-node evaluation sets: MAPS cHL CODEX and cHL MIBI (Shaban et al. 2024, Zenodo 10067010)
[paper Table 1, 4.1, 4.3, 7, Supplementary Tables S7, S8].

What the paper fixes
  * cHL CODEX: one Hodgkin-lymphoma lymph-node image "with author cell types and masks" (4.1); 25,418 scored cells
    in 64 blocks of 1,000 pixels, 16 author cell types (S7); block resampling for intervals (4.3). Markers are
    "our measured markers" (quantified by us), the author CSV values are an auxiliary check on the same cells (S7).
  * cHL MIBI: 38 images from two cohorts, 57,000 scored cells (1,500 per image), 11 author cell types harmonized
    across cohorts, 41 harmonized channels (30 in the CentiGraph vocabulary, 36 for KRONOS), batch = cohort, image
    resampling (S8, 4.3); pixel size about twice the corpus scale (7).

What this module does
  * Segmentation: the authors' masks (CODEX: segmentation/cHL_CODEX_segmentation.tiff; MIBI:
    segmentation/<id>/H3_memSUM_noCD163_deepcell060_AutoHist_mpp1.75/segmentationMap.tif). Cells = the rows of the
    author annotation CSV (label = cellLabel); mask labels without a CSV row get no cell (UNSPECIFIED).
  * Quantification: per cell, the mean raw intensity of every channel inside its author mask (no expansion), centroid
    of the mask (x, y) in pixels. Raw units are kept (CODEX uint16, MIBI float counts).
  * CODEX channels: the 49 raw_image TIFFs. The file CD46.tiff is CD45 (the author CSV has CD45 but no CD46, the
    images have CD46 but no CD45; per-cell means of CD46.tiff correlate with the CSV CD45 column, see meta.json
    'cd46_check'). `names` keeps the file stems (so image loaders can find the files); `canonical` holds the
    corrected canonical names (CD46 -> CD45, Cytokeritin -> Cytokeratin).
  * CODEX labels: 'Seg Artifact' dropped, 'Cytotoxic CD8' merged into 'CD8' (the KRONOS tutorial's preparation),
    giving the 16 author types of S7.
  * CODEX scored subset: 64 blocks = floor(x/1000), floor(y/1000) over the 8,000 x 8,000 pixels covered by whole
    blocks; up to CODEX_PER_BLOCK random labelled cells per block (seed 0). The per-block number is UNSPECIFIED;
    400 (= 25,600 / 64) gives 25,509 cells, paper 25,418 (see REPORT in the module output).
  * MIBI channels: the 41 marker columns common to both cohorts' author CSVs (cHL_1 has 41, cHL_2 46; cHL_2's
    dsDNA, pSLP-76, SLP-76, anti-H2AX (pS139), CD123 are not in cHL_1), quantified from the raw TIFFs.
  * MIBI types, harmonized to the 11 types present in both cohorts: CD4 / CD4 T / Cytotoxic CD4 -> CD4, CD8 / CD8 T /
    Cytotoxic CD8 -> CD8, Treg / CD4 Treg -> Treg, B, DC, Endothelial, M1, M2, NK, Neutrophil, Other. cHL_1 'Tumor'
    has no counterpart in cHL_2 and is not scored (UNSPECIFIED; merging it into Other is the alternative).
  * MIBI scored subset: 1,500 random labelled cells per image (seed 0), all 38 images including the three control
    samples (38 x 1,500 = 57,000 requires them).
  * Pixel sizes (UNSPECIFIED in the paper and not in the release): CODEX 0.5077 um/px (PhenoCycler-Fusion 20x; the
    median nearest-neighbour distance, 15.6 px, matches the CRC 20.1 px at 0.377 um/px), MIBI 0.78125 um/px
    (400 um per 512-pixel tile; cHL_1 images are 2,560 px = 5 tiles, cHL_2 2,048 x 1,536 = 4 x 3 tiles; the paper's
    "about twice the corpus scale").

  python -m centigraph.eval_chl codex OUT     -> OUT/cHL_CODEX/{cells.npz, mask.npy, meta.json}, OUT/cells.parquet
  python -m centigraph.eval_chl mibi OUT      -> OUT/<cHL1_<id>|cHL2_<id>>/{cells.npz, mask.npy, meta.json}, OUT/cells.parquet
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .markers import canonical
from .paths import EVAL

CODEX = EVAL / 'maps_chl_codex/dataset/cHL_CODEX'
MIBI = EVAL / 'maps_chl_mibi'
CODEX_UM, MIBI_UM = 0.5077, 0.78125            # UNSPECIFIED, see module docstring
CODEX_ALIAS = {'CD46': 'CD45', 'Cytokeritin': 'Cytokeratin'}   # file-name typos in the release
CODEX_TYPES = {'Seg Artifact': None, 'Cytotoxic CD8': 'CD8'}
BLOCK_PX, CODEX_PER_BLOCK, MIBI_PER_IMAGE, SEED = 1000, 400, 1500, 0
MIBI_TYPES = {'CD4': 'CD4', 'CD4 T': 'CD4', 'Cytotoxic CD4': 'CD4', 'CD8': 'CD8', 'CD8 T': 'CD8',
              'Cytotoxic CD8': 'CD8', 'Treg': 'Treg', 'CD4 Treg': 'Treg', 'B': 'B', 'DC': 'DC',
              'Endothelial': 'Endothelial', 'M1': 'M1', 'M2': 'M2', 'NK': 'NK', 'Neutrophil': 'Neutrophil',
              'Other': 'Other', 'Tumor': None}
MIBI_SEG = 'H3_memSUM_noCD163_deepcell060_AutoHist_mpp1.75/segmentationMap.tif'


def label_stats(mask, label_id):
    """Pixel count and centroid (x, y) of each label in label_id (bincount over the whole mask)."""
    m = mask.ravel()
    n = np.bincount(m, minlength=int(m.max()) + 1).astype(np.float64)
    yy, xx = np.divmod(np.arange(m.size, dtype=np.int64), mask.shape[1])
    sx = np.bincount(m, weights=xx, minlength=len(n)); sy = np.bincount(m, weights=yy, minlength=len(n))
    k = n[label_id]
    with np.errstate(invalid='ignore', divide='ignore'):
        return k.astype(np.int32), np.stack([sx[label_id] / k, sy[label_id] / k], 1).astype(np.float32), n


def label_means(mask_flat, img, label_id, counts):
    s = np.bincount(mask_flat, weights=np.asarray(img, dtype=np.float64).ravel(), minlength=len(counts))
    with np.errstate(invalid='ignore', divide='ignore'):
        return (s[label_id] / counts[label_id]).astype(np.float32)


def quantify(mask, label_id, read_channel, names):
    area, xy, counts = label_stats(mask, label_id)
    flat = mask.ravel()
    mean = np.stack([label_means(flat, read_channel(n), label_id, counts) for n in names], 1)
    return area, xy, mean


def canon_names(names, alias=None):
    alias = alias or {}
    return [canonical(alias.get(n, n)) or '' for n in names]


def write_fov(d, mask, label_id, xy, area, mean, names, canon, pixel_um, meta):
    d.mkdir(parents=True, exist_ok=True)
    np.save(d / 'mask.npy', mask.astype(np.uint32))
    np.savez(d / 'cells.npz', label_id=label_id.astype(np.int64), xy_px=xy, area=area, mean=mean,
             names=np.asarray(names), canonical=np.asarray(canon), pixel_um=np.float32(pixel_um),
             shape=np.asarray(mask.shape))
    (d / 'meta.json').write_text(json.dumps(meta, indent=1))


def sample_per_group(groups, eligible, k, seed=SEED):
    """Boolean mask: up to k random eligible rows per group value."""
    rng = np.random.default_rng(seed)
    out = np.zeros(len(groups), bool)
    for g in np.unique(groups[eligible]):
        idx = np.flatnonzero(eligible & (groups == g))
        out[rng.choice(idx, min(k, len(idx)), replace=False)] = True
    return out


# ---------------------------------------------------------------------------------------------------------- CODEX
def prepare_codex(out, per_block=CODEX_PER_BLOCK):
    import tifffile
    out = Path(out); d = out / 'cHL_CODEX'; t0 = time.time()
    a = pd.read_csv(CODEX / 'annotation_csv/cHL_CODEX_annotation.csv')
    files = sorted((CODEX / 'raw_image').glob('*.tiff'))
    names = [f.stem for f in files]
    canon = canon_names(names, CODEX_ALIAS)
    if not (d / 'meta.json').exists():
        mask = tifffile.imread(CODEX / 'segmentation/cHL_CODEX_segmentation.tiff').astype(np.int64)
        lab = a.cellLabel.to_numpy(np.int64)
        area, xy, mean = quantify(mask, lab, lambda n: tifffile.imread(CODEX / f'raw_image/{n}.tiff'), names)
        # CD46.tiff vs author CSV columns (Pearson r of per-cell means)
        csv_cols = [c for c in a.columns[5:]]
        j = names.index('CD46')
        r = {c: float(np.corrcoef(mean[:, j], a[c].to_numpy(np.float64))[0, 1]) for c in csv_cols}
        top = sorted(r.items(), key=lambda kv: -kv[1])[:5]
        own = {n: float(np.corrcoef(mean[:, i], a[c].to_numpy(np.float64))[0, 1])
               for i, n in enumerate(names) for c in [csv_name(n)] if c in a.columns}
        meta = dict(fov='cHL_CODEX', image=str(CODEX / 'raw_image'), mask=str(CODEX / 'segmentation'),
                    n_cells=int(len(lab)), n_mask_labels=int(len(np.unique(mask)) - 1), names=names, canonical=canon,
                    channel_alias=CODEX_ALIAS, pixel_um=CODEX_UM, nuclear=names.index('DAPI-01'),
                    cd46_check=dict(top_csv_columns=top, r_cd45=r.get('CD45')),
                    r_with_author_csv=own, seconds=round(time.time() - t0, 1))
        write_fov(d, mask, lab, xy, area, mean, names, canon, CODEX_UM, meta)
        del mask
    z = np.load(d / 'cells.npz')
    raw = a.cellType.astype(str).to_numpy()
    typ = np.array([CODEX_TYPES.get(x, x) or '' for x in raw], dtype=object)
    x, y = z['xy_px'][:, 0], z['xy_px'][:, 1]
    bx, by = np.floor(x / BLOCK_PX).astype(int), np.floor(y / BLOCK_PX).astype(int)
    nb = int(z['shape'][1]) // BLOCK_PX, int(z['shape'][0]) // BLOCK_PX           # whole blocks only (8 x 8)
    inblk = (bx < nb[0]) & (by < nb[1])
    block = np.where(inblk, by * nb[0] + bx, -1)
    labelled = (typ != '') & inblk & (z['area'] > 0)
    ev = sample_per_group(block, labelled, per_block)
    t = pd.DataFrame(dict(fov='cHL_CODEX', cell=np.arange(len(typ)), label_id=z['label_id'], x=x, y=y,
                          x_author=a.X_cent.to_numpy(), y_author=a.Y_cent.to_numpy(), area=z['area'],
                          author_type=raw, type=typ, block=block, labelled=labelled, evaluated=ev,
                          patient='cHL_CODEX', batch='cHL_CODEX'))
    t.to_parquet(out / 'cells.parquet')
    e = t[t.evaluated]
    print('cells', len(t), 'labelled (16 types, whole blocks)', int(labelled.sum()), 'evaluated', len(e),
          'types', e.type.nunique(), 'blocks', e.block.nunique(), flush=True)
    return t


def csv_name(n):
    """Raw-image file stem -> author CSV column (R make.names style; CD46 file = CD45 column)."""
    n = CODEX_ALIAS.get(n, n)
    return n.replace('-', '.').replace(' ', '.')


# ----------------------------------------------------------------------------------------------------------- MIBI
def mibi_images():
    """[(fov, cohort, image_id, raw dir, mask path, control)] for both cohorts."""
    out = []
    m1 = pd.read_csv(MIBI / 'cHL_1_MIBI/cHL1_metadata.csv')
    for r in m1.itertuples():
        out.append((f'cHL1_{r.image_id:02d}', 'cHL1', int(r.image_id), MIBI / f'cHL_1_MIBI/raw_image/{r.image_id}',
                    MIBI / f'cHL_1_MIBI/segmentation/{r.image_id}/{MIBI_SEG}', r.control_sample == 'Yes', int(r.case_id)))
    m2 = pd.read_csv(MIBI / 'cHL_2_MIBI/cHL2_metadata.csv')
    for r in m2.itertuples():
        out.append((f'cHL2_{r.image_id:02d}', 'cHL2', int(r.image_id), MIBI / f'cHL_2_MIBI/raw_image/{r.image_id}',
                    MIBI / f'cHL_2_MIBI/segmentation/{r.image_id}/{MIBI_SEG}', r.control_sample == 'Yes', -1))
    return sorted(out)


def mibi_tables():
    c1 = pd.read_csv(MIBI / 'cHL_1_MIBI/annotation_csv/cHL1_MIBI.csv').rename(
        columns={'centroidX': 'X_cent', 'centroidY': 'Y_cent'})
    c2 = {i: pd.read_csv(MIBI / f'cHL_2_MIBI/annotation_csv/{i}.csv') for i in range(1, 7)}
    meta = {'cellLabel', 'Annotation', 'Annotation_num', 'X_cent', 'Y_cent', 'cellSize', 'identifier'}
    m1 = [c for c in c1.columns if c not in meta]
    m2 = set(c for c in c2[1].columns if c not in meta)
    channels = [c for c in m1 if c in m2]                                       # 41, cHL_1 column order
    return c1, c2, channels


def prepare_mibi(out, per_image=MIBI_PER_IMAGE):
    import tifffile
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    c1, c2, names = mibi_tables()
    canon = canon_names(names)
    rows = []
    for fov, cohort, iid, raw, segp, control, case in mibi_images():
        d = out / fov
        a = (c1[c1.identifier == iid] if cohort == 'cHL1' else c2[iid]).reset_index(drop=True)
        if not (d / 'meta.json').exists():
            t0 = time.time()
            mask = tifffile.imread(segp)
            assert np.all(mask == np.round(mask)), segp
            mask = mask.astype(np.int64)
            lab = a.cellLabel.to_numpy(np.int64)
            area, xy, mean = quantify(mask, lab, lambda n: tifffile.imread(raw / f'{n}.tiff'), names)
            dxy = np.hypot(xy[:, 0] - a.X_cent.to_numpy(), xy[:, 1] - a.Y_cent.to_numpy())
            dxy_sw = np.hypot(xy[:, 1] - a.X_cent.to_numpy(), xy[:, 0] - a.Y_cent.to_numpy())
            r = {n: float(np.corrcoef(mean[:, i], a[n].to_numpy(np.float64))[0, 1]) for i, n in enumerate(names)}
            meta = dict(fov=fov, cohort=cohort, image_id=iid, case_id=case, control=bool(control), image=str(raw),
                        mask=str(segp), n_cells=int(len(lab)), n_mask_labels=int(len(np.unique(mask)) - 1),
                        names=names, canonical=canon, pixel_um=MIBI_UM, nuclear=names.index('Histone H3'),
                        centroid_vs_author_median_px=float(np.nanmedian(dxy)),
                        centroid_vs_author_swapped_median_px=float(np.nanmedian(dxy_sw)),
                        r_with_author_csv=r, seconds=round(time.time() - t0, 1))
            write_fov(d, mask, lab, xy, area, mean, names, canon, MIBI_UM, meta)
            del mask
        z = np.load(d / 'cells.npz')
        raw_t = a.Annotation.astype(str).to_numpy()
        typ = np.array([MIBI_TYPES.get(x, x) or '' for x in raw_t], dtype=object)
        unknown = set(raw_t) - set(MIBI_TYPES)
        assert not unknown, (fov, unknown)
        labelled = (typ != '') & (z['area'] > 0)
        ev = sample_per_group(np.zeros(len(typ), int), labelled, per_image, seed=SEED)
        rows.append(pd.DataFrame(dict(fov=fov, cell=np.arange(len(typ)), label_id=z['label_id'],
                                      x=z['xy_px'][:, 0], y=z['xy_px'][:, 1], x_author=a.X_cent.to_numpy(),
                                      y_author=a.Y_cent.to_numpy(), area=z['area'], author_type=raw_t, type=typ,
                                      labelled=labelled, evaluated=ev, cohort=cohort, batch=cohort,
                                      patient=f'{cohort}_case{case}' if case > 0 else fov, control=bool(control))))
        print(fov, 'cells', len(typ), 'labelled', int(labelled.sum()), 'evaluated', int(ev.sum()), flush=True)
    t = pd.concat(rows, ignore_index=True)
    t.to_parquet(out / 'cells.parquet')
    e = t[t.evaluated]
    print('cells', len(t), 'evaluated', len(e), 'types', e.type.nunique(), 'images', e.fov.nunique(),
          'cohorts', e.cohort.value_counts().to_dict(), 'channels', len(names), flush=True)
    return t


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    a1 = sub.add_parser('codex'); a1.add_argument('out'); a1.add_argument('--per-block', type=int, default=CODEX_PER_BLOCK)
    a2 = sub.add_parser('mibi'); a2.add_argument('out'); a2.add_argument('--per-image', type=int, default=MIBI_PER_IMAGE)
    a = ap.parse_args()
    if a.cmd == 'codex':
        prepare_codex(a.out, a.per_block)
    else:
        prepare_mibi(a.out, a.per_image)
