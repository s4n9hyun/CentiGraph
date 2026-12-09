"""Evaluation metrics and statistics [paper 4.3, 5.1-5.7, C.6, Tables 2-5, S5-S8].

Pure functions on arrays: an embedding `emb` [n, d], cell-type `labels` [n], batch keys `batch` [n], coordinates `xy`
[n, 2] (pixels; only used within one FOV), field-of-view / resampling ids `fov` [n] and patient ids. Every
representation (CentiGraph, KRONOS, markers, controls) is scored on the same cells.

Paper definitions (line refs into the method specification):
  * scib 1.1.7 for all six benchmark metrics (L218-222).  ARI and NMI compare Leiden clusters with the reference types;
    the Leiden resolution is optimised per representation for NMI, as in scIB (L221-222, L1152-1153).
  * Cell-type ASW, rescaled (s + 1) / 2 (L1141-1142).  Biological conservation = mean(ARI, NMI, ASW) (L221, L292-293).
  * Overlap@8: fraction of a cell's 8 nearest spatial neighbours that are also among its 8 nearest embedding
    neighbours, within each FOV, averaged over cells, then over FOVs (L223-225, L1147-1149).  "Spatial" = overlap@8.
  * Batch: batch ASW, iLISI, kBET; their mean is the batch summary (L226, L1142-1143).  Graph connectivity is not used.
  * scGraph (scgraph-eval 0.1.2), reported separately: component mean of Rank-PCA, Corr-PCA, Corr-Weighted
    (L227, L439-442).
  * Statistics: relative differences of the three-seed mean vs KRONOS with 95% percentile intervals from 1,000 paired
    resamples of FOVs (cores / blocks / images) and of patients (L228-231); resampling keeps multiplicity for means but
    uses the distinct drawn units for ARI/NMI; the patient procedure keeps each patient's FOVs together; no
    multiplicity adjustment (L1155-1160).  Wording: interval above 0 -> "CentiGraph better", below -> "KRONOS better", else
    "not resolved" (L1341-1343).  Ablation changes are "beyond" when larger than the reference seed range (for
    composition the larger of both ranges) (L430-433).
  * Patient tasks: leave-one-patient-out logistic regression on per-patient mean embeddings or on proportions of
    20 k-means clusters, AUROC with patient-bootstrap intervals; CentiGraph - KRONOS uses the seed mean and a paired patient
    bootstrap (L230-232, Table 4 caption L507-511).

Choices the paper leaves open are marked UNSPECIFIED below.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

B_DEFAULT = 1000
K_OVERLAP = 8
N_KMEANS = 20


# ----------------------------------------------------------------------------------------------------------------- utils
def _codes(x) -> tuple[np.ndarray, np.ndarray]:
    u, c = np.unique(np.asarray(x).astype(str), return_inverse=True)
    return c.astype(np.int64), u


def _scanpy_compat():
    """envs/eval pairs scib 1.1.7 / scanpy 1.11.5 with numpy 2.4, scipy 1.17 and numba 0.68: for > 4096 cells scanpy's kNN conversion calls
    csr_array.getnnz (removed) and hands non-contiguous arrays to umap's numba kernels (typing error).  Runtime patch:
    convert to csr_matrix first and return C-contiguous arrays (values unchanged)."""
    import scipy.sparse as sp
    import scanpy.neighbors as N
    if not hasattr(np, 'in1d'):          # numpy 2.4 removed in1d; scib 1.1.7 kBET uses it for split kNN components
        np.in1d = np.isin
    if getattr(N, '_centigraph_patched', False):
        return
    orig = N._get_indices_distances_from_sparse_matrix

    def wrap(d, /, n_neighbors):
        if not hasattr(d, 'getnnz'):
            d = sp.csr_matrix(d)
        i, x = orig(d, n_neighbors)
        return np.ascontiguousarray(i), np.ascontiguousarray(x)
    N._get_indices_distances_from_sparse_matrix = wrap
    N._centigraph_patched = True


def _adata(emb, labels=None, batch=None):
    import anndata as ad
    _scanpy_compat()
    obs = pd.DataFrame(index=[str(i) for i in range(len(emb))])
    if labels is not None:
        obs['label'] = pd.Categorical(np.asarray(labels).astype(str))
    if batch is not None:
        obs['batch'] = pd.Categorical(np.asarray(batch).astype(str))
    a = ad.AnnData(np.zeros((len(emb), 1), np.float32), obs=obs)
    a.obsm['X_emb'] = np.ascontiguousarray(emb, dtype=np.float32)
    return a


def relative_difference(a, b):
    """(a - b) / b; the paper's "% relative to KRONOS" is 100x this (e.g. 0.335 vs 0.280 -> +19.7%)."""
    return (np.asarray(a, float) - np.asarray(b, float)) / np.asarray(b, float)


def bio_mean(ari, nmi, asw):
    return (ari + nmi + asw) / 3.0


def batch_mean(batch_asw, ilisi, kbet):
    return (batch_asw + ilisi + kbet) / 3.0


def seed_range(values) -> tuple[float, float, float]:
    v = np.asarray(values, float)
    return float(v.min()), float(v.max()), float(v.max() - v.min())


def beyond_seed_range(delta: float, *seed_values) -> bool:
    """Table 3: a change counts only beyond the reference seed range (width max - min); pass several seed sets to use
    the larger range (composition row).  Equality counts as within (UNSPECIFIED; the paper calls 0.0043 vs 0.0040
    'borderline' and marks it beyond)."""
    width = max(seed_range(s)[2] for s in seed_values)
    return bool(abs(delta) > width)


def wording(lo: float, hi: float, a='CentiGraph', b='KRONOS') -> str:
    if lo > 0:
        return f'{a} better'
    if hi < 0:
        return f'{b} better'
    return 'not resolved'


def percentile_ci(x, level=0.95):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return float('nan'), float('nan')
    a = (1 - level) / 2 * 100
    return float(np.percentile(x, a)), float(np.percentile(x, 100 - a))


# ------------------------------------------------------------------------------------------------- biological (scib)
def leiden_nmi_optimal(emb, labels, n_neighbors=15, resolutions=None, seed=0):
    """scib.me.cluster_optimal_resolution with Leiden, maximising NMI against `labels` (L1152).
    Graph: sc.pp.neighbors(use_rep=emb) with scanpy's default 15 neighbours, as scib.metrics.metrics does when it
    recomputes neighbours for an embedding (UNSPECIFIED in the paper; scIB default).
    Resolutions: scib 1.1.7 default get_resolutions(n=10, max=2) = 0.2, 0.4, ..., 2.0 (UNSPECIFIED; scIB default).
    Returns (clusters [n] str, best resolution, NMI at best, table of all resolutions)."""
    import scanpy as sc
    import scib
    a = _adata(emb, labels)
    sc.pp.neighbors(a, n_neighbors=n_neighbors, use_rep='X_emb', random_state=seed)
    res, best, allres = scib.metrics.cluster_optimal_resolution(
        a, label_key='label', cluster_key='cluster', resolutions=resolutions, use_rep='X_emb', force=True,
        verbose=False, return_all=True)
    return a.obs['cluster'].astype(str).to_numpy(), float(res), float(best), allres


def ari_nmi_scib(labels, clusters):
    """scib.me.ari and scib.me.nmi (arithmetic NMI) of fixed clusters."""
    import scib
    a = _adata(np.zeros((len(labels), 1)), labels)
    a.obs['cluster'] = pd.Categorical(np.asarray(clusters).astype(str))
    return float(scib.metrics.ari(a, 'cluster', 'label')), float(scib.metrics.nmi(a, 'cluster', 'label'))


def ari_from_contingency(c: np.ndarray) -> float:
    """Adjusted Rand index from a [clusters, labels] contingency table (identical to sklearn / scib.me.ari)."""
    c = np.asarray(c, float)
    n = c.sum()
    if n < 2:
        return float('nan')
    comb = lambda x: x * (x - 1) / 2.0
    s_ij = comb(c).sum(); s_a = comb(c.sum(1)).sum(); s_b = comb(c.sum(0)).sum()
    exp = s_a * s_b / comb(n)
    mx = (s_a + s_b) / 2.0
    if mx == exp:
        return 1.0
    return float((s_ij - exp) / (mx - exp))


def nmi_from_contingency(c: np.ndarray) -> float:
    """Arithmetic-mean NMI from a contingency table (identical to sklearn normalized_mutual_info_score / scib.me.nmi)."""
    c = np.asarray(c, float)
    c = c[c.sum(1) > 0][:, c.sum(0) > 0]
    n = c.sum()
    if n == 0:
        return float('nan')
    pa, pb = c.sum(1) / n, c.sum(0) / n
    ha = -(pa * np.log(pa)).sum(); hb = -(pb * np.log(pb)).sum()
    if c.shape[0] == 1 and c.shape[1] == 1:
        return 1.0
    nz = c > 0
    pij = c[nz] / n
    mi = (pij * (np.log(c[nz] * n) - np.log(np.outer(c.sum(1), c.sum(0))[nz]))).sum()
    den = (ha + hb) / 2.0
    return float(mi / den) if den > 0 else 1.0


def celltype_silhouette_samples(emb, labels, metric='euclidean'):
    """Per-cell silhouette on cell types; scib.me.silhouette is (mean + 1) / 2 of exactly these values."""
    from sklearn.metrics import silhouette_samples
    return silhouette_samples(np.asarray(emb, np.float32), np.asarray(labels).astype(str), metric=metric)


def celltype_asw(emb, labels, metric='euclidean'):
    """Rescaled cell-type ASW, (silhouette + 1) / 2 (L1141)."""
    return float((celltype_silhouette_samples(emb, labels, metric).mean() + 1) / 2)


# -------------------------------------------------------------------------------------------------------- batch (scib)
def batch_asw(emb, labels, batch):
    """scib.me.silhouette_batch (scaled): per cell type, 1 - |silhouette on batch|, averaged per type then over types."""
    import scib
    return float(scib.metrics.silhouette_batch(_adata(emb, labels, batch), 'batch', 'label', 'X_emb', verbose=False))


def ilisi(emb, batch, k0=90, subsample=None, n_cores=8):
    """scib.me.ilisi_graph(type_='embed', k0=90), scaled to [0, 1], median over cells.  subsample=None scores every cell
    (deterministic); scib.metrics.metrics would pass subsample=50 (percent), which makes the value vary between runs.
    UNSPECIFIED which the paper used."""
    import scib
    return float(scib.metrics.ilisi_graph(_adata(emb, None, batch), 'batch', type_='embed', use_rep='X_emb', k0=k0,
                                          subsample=subsample, scale=True, n_cores=n_cores))


def kbet(emb, labels, batch):
    """scib.me.kBET(type_='embed', scaled=True) via R kBET: 1 - mean per-label rejection rate.  R's RNG (kBET
    subsamples test neighbourhoods) is seeded with set.seed(0) for reproducibility (UNSPECIFIED)."""
    import scib
    import rpy2.robjects as ro
    ro.r('set.seed(0)')
    return float(scib.metrics.kBET(_adata(emb, labels, batch), 'batch', 'label', type_='embed', embed='X_emb',
                                   scaled=True))


def graph_connectivity(emb, labels, n_neighbors=15):
    """Auxiliary only (the paper's batch summary does not use it)."""
    import scanpy as sc
    import scib
    a = _adata(emb, labels)
    sc.pp.neighbors(a, n_neighbors=n_neighbors, use_rep='X_emb')
    return float(scib.metrics.graph_connectivity(a, 'label'))


# ---------------------------------------------------------------------------------------------------------- spatial
def _knn_sets(x, k):
    from sklearn.neighbors import NearestNeighbors
    nn = NearestNeighbors(n_neighbors=k + 1, algorithm='brute' if x.shape[1] > 16 else 'auto').fit(x)
    idx = nn.kneighbors(x, return_distance=False)
    n = len(x)
    out = np.empty((n, k), np.int64)
    for i in range(n):                      # drop the cell itself by identity (duplicates may displace it from slot 0)
        r = idx[i][idx[i] != i][:k]
        out[i] = r
    return out


def overlap_at_k(emb, xy, fov, k=K_OVERLAP, metric='euclidean'):
    """Overlap@k (L223, L1147).  Per FOV: spatial kNN on xy and embedding kNN on emb among the FOV's scored cells,
    per-cell |S cap E| / k, mean over cells; then the mean over FOVs.
    UNSPECIFIED ("small-FOV handling follows the evaluator implementation"): FOVs with n <= k use k' = n - 1;
    FOVs with < 2 cells are skipped.  Embedding distance: Euclidean (UNSPECIFIED).
    Returns (overlap, per-FOV pd.Series, per-cell array)."""
    emb = np.asarray(emb, np.float32)
    if metric == 'cosine':
        emb = emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12)
    xy = np.asarray(xy, np.float64)
    fov = np.asarray(fov).astype(str)
    cell = np.full(len(emb), np.nan)
    per = {}
    for f in np.unique(fov):
        i = np.flatnonzero(fov == f)
        kk = min(k, len(i) - 1)
        if kk < 1:
            continue
        s, e = _knn_sets(xy[i], kk), _knn_sets(emb[i], kk)
        hit = (s[:, :, None] == e[:, None, :]).any(2).sum(1) / kk
        cell[i] = hit
        per[f] = float(hit.mean())
    per = pd.Series(per, dtype=float)
    return float(per.mean()), per, cell


# ---------------------------------------------------------------------------------------------------------- scGraph
def scgraph(emb, labels, batch, x_ref, trim_rate=0.05, thres_batch=100, thres_celltype=10):
    """scGraph (scgraph-eval 0.1.2) components and their mean (L227, L439-442).
    The package reads an .h5ad; here the same class runs on an in-memory AnnData.  Reference consensus: per batch,
    1000 HVGs (all features when fewer) of adata.X -> PCA(10) -> trimmed type centroids -> normalised distances.
    UNSPECIFIED: the reference matrix adata.X (here: the measured-marker baseline, log1p + per-FOV z-score), the batch
    key (here: the same batch key as the batch metrics), only_umap (must be False for a 256-d embedding).
    Package defaults are kept for trim_rate, thres_batch, thres_celltype."""
    import contextlib
    import io
    import anndata as ad
    from scgraph import scGraph
    if np.asarray(x_ref).shape[1] <= 10:
        raise ValueError('scGraph runs PCA(10) per batch on the reference matrix: it needs > 10 features')
    obs = pd.DataFrame({'label': pd.Categorical(np.asarray(labels).astype(str)),
                        'batch': pd.Categorical(np.asarray(batch).astype(str))},
                       index=[str(i) for i in range(len(emb))])
    a = ad.AnnData(np.asarray(x_ref, np.float32), obs=obs)
    a.obsm['emb'] = np.asarray(emb, np.float32)
    g = scGraph.__new__(scGraph)
    g.trim_rate, g.thres_batch, g.thres_celltype = trim_rate, thres_batch, thres_celltype
    g.ignore_celltype, g._collect_pca_, g.concensus_df_pca = [], dict(), None
    g.adata, g.batch_key, g.label_key, g.only_umap = a, 'batch', 'label', False
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        r = g.main(['emb'])
    out = {k: float(r.loc['emb', k]) for k in ('Rank-PCA', 'Corr-PCA', 'Corr-Weighted')}
    out['scGraph'] = float(np.mean(list(out.values())))
    return out


# ------------------------------------------------------------------------------------------------- full scoring
def score_embedding(emb, labels, batch=None, xy=None, fov=None, x_ref=None, *, do_batch=True, do_scgraph=True,
                    ilisi_subsample=None, n_cores=8, seed=0, timings=None):
    """All metrics of one representation on the scored cells.  Returns (point dict, artefacts for resampling)."""
    import time
    t = timings if timings is not None else {}
    emb = np.asarray(emb, np.float32)
    labels = np.asarray(labels).astype(str)
    p, art = {}, {}

    t0 = time.time()
    clusters, res, _, allres = leiden_nmi_optimal(emb, labels, seed=seed)
    p['ARI'], p['NMI'] = ari_nmi_scib(labels, clusters)
    p['leiden_resolution'] = res
    art['clusters'] = clusters
    t['leiden_ari_nmi'] = time.time() - t0

    t0 = time.time()
    sil = celltype_silhouette_samples(emb, labels)
    p['ASW'] = float((sil.mean() + 1) / 2)
    art['sil'] = sil
    t['celltype_asw'] = time.time() - t0
    p['Bio'] = bio_mean(p['ARI'], p['NMI'], p['ASW'])

    if xy is not None and fov is not None:
        t0 = time.time()
        p['Spatial'], per_fov, cell_ov = overlap_at_k(emb, xy, fov)
        art['overlap_fov'], art['overlap_cell'] = per_fov, cell_ov
        t['overlap8'] = time.time() - t0

    if do_batch and batch is not None and len(np.unique(batch)) > 1:
        t0 = time.time(); p['BatchASW'] = batch_asw(emb, labels, batch); t['batch_asw'] = time.time() - t0
        t0 = time.time(); p['iLISI'] = ilisi(emb, batch, subsample=ilisi_subsample, n_cores=n_cores)
        t['ilisi'] = time.time() - t0
        t0 = time.time(); p['kBET'] = kbet(emb, labels, batch); t['kbet'] = time.time() - t0
        p['Batch'] = batch_mean(p['BatchASW'], p['iLISI'], p['kBET'])

    if do_scgraph and x_ref is not None and batch is not None:
        t0 = time.time(); p.update(scgraph(emb, labels, batch, x_ref)); t['scgraph'] = time.time() - t0
    return p, art


# ------------------------------------------------------------------------------------------------- resampling
class Resampler:
    """Paired resampling over units (FOVs, cores, 1,000 px blocks, images, or patients with all their FOVs).

    Per draw, units are sampled with replacement (B draws, shared by every representation -> paired).  Means keep the
    multiplicity (cell-type ASW: multiplicity-weighted mean of per-cell silhouettes from the full-data fit); ARI/NMI use
    the cells of the distinct drawn units with the fixed full-data Leiden clustering (C.6 L1155-1157).  Overlap@8 keeps
    its FOV structure: per FOV the multiplicity-weighted mean of the per-cell overlaps, then the mean over FOVs weighted
    by the FOV's multiplicity (units containing FOVs: the unit's count; FOVs split into blocks: drawn or not).
    UNSPECIFIED: clustering, silhouettes and kNN sets are not refitted per draw (re-running Leiden 1,000 times per
    representation is not implied by the text)."""

    def __init__(self, unit, fov, n_boot=B_DEFAULT, seed=0):
        self.unit = np.asarray(unit).astype(str)
        self.fov = np.asarray(fov).astype(str)
        self.units, self.u_idx = np.unique(self.unit, return_inverse=True)
        self.fovs, self.f_idx = np.unique(self.fov, return_inverse=True)
        rng = np.random.default_rng(seed)
        nu = len(self.units)
        self.draws = np.stack([np.bincount(rng.integers(0, nu, nu), minlength=nu) for _ in range(n_boot)])  # [B, U]

    def stats(self, labels, art):
        """Per-representation sufficient statistics per unit."""
        lab, _ = _codes(labels)
        clu, _ = _codes(art['clusters'])
        nu, nl, nc, nf = len(self.units), lab.max() + 1, clu.max() + 1, len(self.fovs)
        cont = np.zeros((nu, nc, nl))
        np.add.at(cont, (self.u_idx, clu, lab), 1)
        sil_sum = np.bincount(self.u_idx, weights=art['sil'], minlength=nu)
        n_cell = np.bincount(self.u_idx, minlength=nu).astype(float)
        st = dict(cont=cont, sil_sum=sil_sum, n_cell=n_cell)
        if 'overlap_cell' in art:
            ov = np.asarray(art['overlap_cell'], float)
            ok = np.isfinite(ov)                                         # NaN: cells of skipped tiny FOVs
            S = np.zeros((nu, nf)); N = np.zeros((nu, nf))
            np.add.at(S, (self.u_idx[ok], self.f_idx[ok]), ov[ok])
            np.add.at(N, (self.u_idx[ok], self.f_idx[ok]), 1)
            st['ov_S'], st['ov_N'] = S, N
        return st

    def replicate(self, st) -> pd.DataFrame:
        """[B] rows of ARI, NMI, ASW, Bio (and Spatial) for one representation."""
        rows = []
        for m in self.draws:
            present = m > 0
            c = st['cont'][present].sum(0)
            ari, nmi = ari_from_contingency(c), nmi_from_contingency(c)
            asw = ((m * st['sil_sum']).sum() / (m * st['n_cell']).sum() + 1) / 2
            r = dict(ARI=ari, NMI=nmi, ASW=asw, Bio=bio_mean(ari, nmi, asw))
            if 'ov_S' in st:
                num, den = m @ st['ov_S'], m @ st['ov_N']
                w = (m[:, None] * (st['ov_N'] > 0)).max(0)
                f = den > 0
                r['Spatial'] = float((w[f] * num[f] / den[f]).sum() / w[f].sum())
            rows.append(r)
        return pd.DataFrame(rows)


def compare(rep_model: list[pd.DataFrame], rep_ref: pd.DataFrame, point_model: list[dict], point_ref: dict,
            metrics=('Bio', 'Spatial', 'ARI', 'NMI', 'ASW'), level=0.95, a='CentiGraph', b='KRONOS') -> pd.DataFrame:
    """Relative difference of the seed mean vs a reference (KRONOS) with paired percentile intervals and wording."""
    out = []
    for k in metrics:
        if k not in rep_ref or not all(k in r for r in rep_model):
            continue
        pm = float(np.mean([p[k] for p in point_model]))
        rel = relative_difference(pm, point_ref[k])
        boot = relative_difference(np.mean([r[k].to_numpy() for r in rep_model], 0), rep_ref[k].to_numpy())
        lo, hi = percentile_ci(boot, level)
        lo_s, hi_s, _ = seed_range([p[k] for p in point_model])
        out.append(dict(metric=k, model=pm, seed_min=lo_s, seed_max=hi_s, reference=point_ref[k], rel=rel,
                        rel_lo=lo, rel_hi=hi, wording=wording(lo, hi, a, b)))
    return pd.DataFrame(out)


# ------------------------------------------------------------------------------------------------- patient tasks
def patient_mean_features(emb, patient):
    """Per-patient mean embedding over the patient's scored cells (UNSPECIFIED: which cells; here the scored set)."""
    p = np.asarray(patient).astype(str)
    ids = np.unique(p)
    df = pd.DataFrame(np.asarray(emb, np.float64)).groupby(p).mean()
    return df.loc[ids].to_numpy(), ids


def patient_cluster_features(emb, patient, k=N_KMEANS, seed=0):
    """Per-patient proportions of k = 20 k-means clusters fitted on all scored cells pooled.
    UNSPECIFIED: k-means fitted once on all patients (unsupervised, outside the LOO loop), sklearn KMeans k-means++,
    n_init=1, random_state=0."""
    from sklearn.cluster import KMeans
    km = KMeans(n_clusters=k, n_init=1, random_state=seed).fit(np.asarray(emb, np.float32))
    p = np.asarray(patient).astype(str)
    ids = np.unique(p)
    tab = pd.crosstab(p, km.labels_).reindex(index=ids, columns=range(k), fill_value=0).to_numpy(float)
    return tab / tab.sum(1, keepdims=True), ids


def loo_logistic_predictions(X, y, C=1.0):
    """Leave-one-patient-out logistic regression; returns the held-out P(y = 1) per patient.
    UNSPECIFIED: StandardScaler fitted inside each fold, sklearn LogisticRegression(C=1, lbfgs, max_iter=10000)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    X, y = np.asarray(X, float), np.asarray(y).astype(int)
    pred = np.zeros(len(y))
    for i in range(len(y)):
        tr = np.arange(len(y)) != i
        m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=10000))
        m.fit(X[tr], y[tr])
        pred[i] = m.predict_proba(X[i:i + 1])[0, 1]
    return pred


def auroc(y, s):
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y).astype(int)
    if y.min() == y.max():
        return float('nan')
    return float(roc_auc_score(y, s))


def patient_bootstrap(y, preds: dict, n_boot=B_DEFAULT, seed=0):
    """AUROC of the held-out predictions on [B] patient resamples (same draws for every representation -> paired).
    The classifiers are not refitted per draw (UNSPECIFIED).  Draws with a single class are dropped."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y).astype(int)
    n = len(y)
    out = {k: [] for k in preds}
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        if y[i].min() == y[i].max():
            continue
        for k, s in preds.items():
            out[k].append(auroc(y[i], np.asarray(s)[i]))
    return {k: np.asarray(v) for k, v in out.items()}


def patient_task(y, model_preds: list, ref_preds, n_boot=B_DEFAULT, seed=0, level=0.95):
    """Table 4 row: model seed range of AUROC, reference AUROC, and model (seed mean) - reference with a paired patient
    bootstrap interval."""
    preds = {f'm{i}': p for i, p in enumerate(model_preds)}
    preds['ref'] = ref_preds
    bs = patient_bootstrap(y, preds, n_boot, seed)
    au = [auroc(y, p) for p in model_preds]
    ref = auroc(y, ref_preds)
    diff = np.mean([bs[f'm{i}'] for i in range(len(model_preds))], 0) - bs['ref']
    lo, hi = percentile_ci(diff, level)
    lo_m = percentile_ci(np.mean([bs[f'm{i}'] for i in range(len(model_preds))], 0), level)
    rlo, rhi = percentile_ci(bs['ref'], level)
    return dict(model_min=min(au), model_max=max(au), model_mean=float(np.mean(au)), model_lo=lo_m[0],
                model_hi=lo_m[1], reference=ref, reference_lo=rlo, reference_hi=rhi, diff=float(np.mean(au) - ref),
                diff_lo=lo, diff_hi=hi, wording=wording(lo, hi))
