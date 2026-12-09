"""Linear cell-type probe on the evaluated spora-bench test cells, every representation on the same cells.

Protocol (fixed before any result): per cohort, cross-validation grouped by patient (GroupKFold, min(5, patients)
folds), so no patient is in both the training and the test fold. Features standardised on the training fold;
multinomial logistic regression (lbfgs, C = 1, max_iter 2000). Predictions pooled over folds; macro F1, weighted F1 and
accuracy over the cohort's evaluated cells. This is not spora-bench's own cell probe, which fits on the train split:
CentiGraph has no embeddings of the train split here, so the probe is fitted on test-split patients only.
  usage: sb_linear_probe.py OUT_CSV COHORT [COHORT ...]"""
import sys
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

import os
N = os.environ.get('CENTIGRAPH_ROOT', '.')
EMB = os.environ.get('EMB_ROOT', f'{N}/results/eval')
# PROBE_REPS: representations whose cells form the common cell set; PROBE_FIT: the ones fitted (default: all).
# Embeddings are read from EMB_ROOT/sb_<cohort>/emb/<rep>.npz (scripts/evaluate_spora_bench.sh).
REPS = os.environ.get('PROBE_REPS', 'centigraph,kronos_fixed,markers,markers_mean8,markers_avg8,markers_mean12').split(',')
FIT = set(os.environ.get('PROBE_FIT', ','.join(REPS)).split(','))
out_csv, cohorts = sys.argv[1], sys.argv[2:]
rows = []
for c in cohorts:
    t = pd.read_parquet(f'{N}/data/eval_prepared/sb_{c}/cells.parquet')
    t = t[t.evaluated.astype(bool)].reset_index(drop=True)
    t['fov'] = t.fov.astype(str)
    key = pd.Index(t.fov + ':' + t.cell.astype(np.int64).astype(str))
    embs = {}
    for r in REPS:
        z = np.load(f'{EMB}/sb_{c}/emb/{r}.npz', allow_pickle=True)
        pos = key.get_indexer(pd.Index(z['fov'].astype(str)) + ':' + pd.Index(z['cell'].astype(np.int64).astype(str)))
        embs[r] = (pos, np.asarray(z['emb'], np.float32))
    common = set(range(len(t)))
    for pos, _ in embs.values():
        common &= set(pos[pos >= 0].tolist())
    idx = np.array(sorted(common))
    y = t.type.astype(str).to_numpy()[idx]; g = t.patient.astype(str).to_numpy()[idx]
    nf = min(5, len(np.unique(g)))
    folds = list(GroupKFold(n_splits=nf).split(idx, y, g))
    for r, (pos, e) in embs.items():
        if r not in FIT:
            continue
        x = np.empty((len(t), e.shape[1]), np.float32); x[pos[pos >= 0]] = e[pos >= 0]; x = x[idx]
        pred = np.empty(len(idx), dtype=object); t0 = time.time()
        for tr, te in folds:
            sc = StandardScaler().fit(x[tr])
            clf = LogisticRegression(C=1.0, max_iter=2000).fit(sc.transform(x[tr]), y[tr])
            pred[te] = clf.predict(sc.transform(x[te]))
        labels = np.unique(y)
        rows.append(dict(cohort=c, representation=r, n_cells=len(idx), n_patients=len(np.unique(g)), folds=nf,
                         dim=x.shape[1], macro_f1=f1_score(y, pred.astype(str), labels=labels, average='macro'),
                         weighted_f1=f1_score(y, pred.astype(str), labels=labels, average='weighted'),
                         accuracy=accuracy_score(y, pred.astype(str))))
        print(f'{c} {r} dim {x.shape[1]} macroF1 {rows[-1]["macro_f1"]:.4f} ({time.time() - t0:.0f} s)', flush=True)
    pd.DataFrame(rows).to_csv(out_csv, index=False)
print('PROBE_DONE', flush=True)
