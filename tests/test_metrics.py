"""Metric and evaluation-CLI tests on synthetic data (envs/eval: scib 1.1.7, R kBET, scgraph-eval).

  R_HOME=$EVAL_ENV/lib/R PATH=$EVAL_ENV/bin:$PATH PYTHONPATH=src \
      $EVAL_ENV/bin/python -m unittest tests.test_metrics -v

Full-size run: every metric on 20,000 synthetic cells (20 FOVs, 2 batches, 10 types) for a well-separated, a random
and a batch-split embedding; timings are printed and written to CENTIGRAPH_ROOT/tmp/test_metrics_timings.json.
"""
import json
import os
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from centigraph import metrics as M

ROOT = Path(__file__).resolve().parents[2]
N_FULL = int(os.environ.get('CENTIGRAPH_TEST_N', 20000))


def synth(n=N_FULL, n_types=10, n_fov=20, dim=32, seed=0):
    rng = np.random.default_rng(seed)
    lab = rng.integers(0, n_types, n)
    fov = np.repeat(np.arange(n_fov), int(np.ceil(n / n_fov)))[:n]
    batch = np.where(fov < n_fov // 2, 'A', 'B')
    xy = rng.uniform(0, 1000, (n, 2))
    cent = rng.normal(0, 1, (n_types, dim)) * 6
    good = cent[lab] + rng.normal(0, 1, (n, dim))
    rand = rng.normal(0, 1, (n, dim))
    split = good + (batch == 'B')[:, None] * 25.0                # batches far apart along every axis
    return dict(lab=lab.astype(str), fov=fov.astype(str), batch=batch, xy=xy, good=good, rand=rand, split=split,
                ref=good[:, :16] + rng.normal(0, 0.5, (n, 16)))


class Pure(unittest.TestCase):
    """Fast exactness checks of the hand-written pieces against sklearn / scib."""

    def test_contingency_ari_nmi(self):
        from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
        rng = np.random.default_rng(1)
        for _ in range(5):
            a, b = rng.integers(0, 7, 3000), rng.integers(0, 5, 3000)
            b[:1500] = a[:1500] % 5
            c = pd.crosstab(a, b).to_numpy()
            self.assertAlmostEqual(M.ari_from_contingency(c), adjusted_rand_score(a, b), places=10)
            self.assertAlmostEqual(M.nmi_from_contingency(c), normalized_mutual_info_score(a, b), places=10)
        ari, nmi = M.ari_nmi_scib(a.astype(str), b.astype(str))
        self.assertAlmostEqual(ari, adjusted_rand_score(a, b), places=10)
        self.assertAlmostEqual(nmi, normalized_mutual_info_score(a, b), places=10)

    def test_asw_matches_scib(self):
        import scib
        d = synth(3000)
        ours = M.celltype_asw(d['good'], d['lab'])
        theirs = scib.metrics.silhouette(M._adata(d['good'], d['lab']), 'label', 'X_emb')
        self.assertAlmostEqual(ours, theirs, places=5)

    def test_overlap(self):
        d = synth(4000)
        ov, per, cell = M.overlap_at_k(d['xy'], d['xy'], d['fov'])      # embedding = coordinates -> 1
        self.assertAlmostEqual(ov, 1.0)
        ov_r, _, _ = M.overlap_at_k(d['rand'], d['xy'], d['fov'])       # random: ~ k / (n_fov - 1)
        self.assertLess(ov_r, 0.05)
        self.assertEqual(len(per), 20)
        ov_s, per_s, _ = M.overlap_at_k(d['rand'][:5], d['xy'][:5], np.zeros(5))   # tiny FOV: k' = n - 1
        self.assertEqual(len(per_s), 1)

    def test_aggregates_and_rules(self):
        self.assertAlmostEqual(M.bio_mean(0.222, 0.300, 0.483), 0.335)
        self.assertAlmostEqual(100 * M.relative_difference(0.335, 0.280), 19.64, places=2)
        self.assertEqual(M.wording(0.01, 0.2), 'CentiGraph better')
        self.assertEqual(M.wording(-0.3, -0.01), 'KRONOS better')
        self.assertEqual(M.wording(-0.1, 0.2), 'not resolved')
        self.assertTrue(M.beyond_seed_range(0.030, [0.32, 0.345, 0.335]))           # range 0.025
        self.assertFalse(M.beyond_seed_range(0.0024, [0.32, 0.3451, 0.335]))
        self.assertTrue(M.beyond_seed_range(0.0043, [0.1, 0.104], [0.2, 0.2035]))    # larger range 0.004

    def test_resampler(self):
        d = synth(4000)
        rs = M.Resampler(d['fov'], d['fov'], n_boot=200, seed=0)
        ov, _, ov_cell = M.overlap_at_k(d['good'], d['xy'], d['fov'])
        art = dict(clusters=d['lab'], sil=M.celltype_silhouette_samples(d['good'], d['lab']), overlap_cell=ov_cell)
        rep = rs.replicate(rs.stats(d['lab'], art))
        ident = M.Resampler(d['fov'], d['fov'], n_boot=1); ident.draws[:] = 1     # all units once = point estimate
        self.assertAlmostEqual(ident.replicate(ident.stats(d['lab'], art)).Spatial[0], ov)
        self.assertEqual(len(rep), 200)
        self.assertTrue(np.allclose(rep['ARI'], 1) and np.allclose(rep['NMI'], 1))
        lo, hi = M.percentile_ci(rep['ASW'])
        full = (art['sil'].mean() + 1) / 2
        self.assertLessEqual(lo, full); self.assertGreaterEqual(hi, full)
        c = M.compare([rep, rep, rep], rep, [dict(Bio=0.5)] * 3, dict(Bio=0.5), metrics=('Bio',))
        self.assertAlmostEqual(c.rel_lo[0], 0); self.assertAlmostEqual(c.rel_hi[0], 0)
        # patient units keep their FOVs together
        pat = (d['fov'].astype(int) // 4).astype(str)
        rp = M.Resampler(pat, d['fov'], n_boot=50)
        self.assertEqual(rp.draws.shape, (50, 5))
        self.assertEqual(len(rp.replicate(rp.stats(d['lab'], art))), 50)
        # one image resampled in spatial blocks (cHL CODEX): units nested in a single FOV
        one = np.zeros(4000, int)
        ov1, _, c1 = M.overlap_at_k(d['good'], d['xy'], one)
        blocks = (d['xy'][:, 0] // 250).astype(int) * 4 + (d['xy'][:, 1] // 250).astype(int)
        rb = M.Resampler(blocks, one, n_boot=100)
        r1 = rb.replicate(rb.stats(d['lab'], dict(art, overlap_cell=c1)))
        lo, hi = M.percentile_ci(r1.Spatial)
        self.assertLessEqual(lo, ov1 + 1e-3); self.assertGreaterEqual(hi, ov1 - 1e-3)

    def test_patient_tasks(self):
        rng = np.random.default_rng(0)
        n_pat, per = 36, 200
        pid = np.repeat([f'p{i:02d}' for i in range(n_pat)], per)
        y = np.arange(n_pat) % 2                   # patient order = sorted ids
        sig = rng.normal(0, 1, (len(pid), 16)); sig[:, 0] += 1.5 * np.repeat(y, per)
        noise = rng.normal(0, 1, (len(pid), 16))
        out = {}
        for name, x in (('sig', sig), ('noise', noise)):
            f, ids = M.patient_mean_features(x, pid)
            self.assertTrue((ids == np.unique(pid)).all())
            out[name] = M.loo_logistic_predictions(f, y)
            fc, _ = M.patient_cluster_features(x, pid)
            self.assertEqual(fc.shape, (n_pat, 20)); self.assertTrue(np.allclose(fc.sum(1), 1))
        self.assertGreater(M.auroc(y, out['sig']), 0.9)
        self.assertLess(abs(M.auroc(y, out['noise']) - 0.5), 0.3)
        r = M.patient_task(y, [out['sig']] * 3, out['noise'], n_boot=300)
        self.assertGreater(r['diff_lo'], 0); self.assertEqual(r['wording'], 'CentiGraph better')


class Full(unittest.TestCase):
    """Every metric end-to-end on N_FULL synthetic cells; separated clusters score high, random low."""

    @classmethod
    def setUpClass(cls):
        cls.d = synth()
        cls.res, cls.tim = {}, {}
        for name in ('good', 'rand', 'split'):
            t = {}
            t0 = time.time()
            cls.res[name], _ = M.score_embedding(cls.d[name], cls.d['lab'], cls.d['batch'], cls.d['xy'], cls.d['fov'],
                                                 cls.d['ref'], n_cores=16, timings=t)
            t['total'] = time.time() - t0
            cls.tim[name] = t
        out = dict(n_cells=len(cls.d['lab']), scores=cls.res, seconds=cls.tim)
        (ROOT / 'tmp').mkdir(exist_ok=True)
        (ROOT / 'tmp/test_metrics_timings.json').write_text(json.dumps(out, indent=1, default=float))
        print(json.dumps(out, indent=1, default=float))

    def test_separated_high(self):
        g = self.res['good']
        self.assertGreater(g['ARI'], 0.9); self.assertGreater(g['NMI'], 0.9); self.assertGreater(g['ASW'], 0.75)
        self.assertGreater(g['BatchASW'], 0.9); self.assertGreater(g['iLISI'], 0.8); self.assertGreater(g['kBET'], 0.8)
        self.assertGreater(g['scGraph'], 0.6)

    def test_random_low(self):
        r = self.res['rand']
        self.assertLess(r['ARI'], 0.05); self.assertLess(r['NMI'], 0.1); self.assertLess(abs(r['ASW'] - 0.5), 0.05)
        self.assertLess(r['Bio'], self.res['good']['Bio'] - 0.5)
        self.assertLess(r['Spatial'], 0.05)
        self.assertLess(r['scGraph'], self.res['good']['scGraph'])

    def test_batch_split_low(self):
        s = self.res['split']
        self.assertLess(s['BatchASW'], 0.5); self.assertLess(s['iLISI'], 0.1); self.assertLess(s['kBET'], 0.2)
        self.assertLess(s['Batch'], self.res['good']['Batch'] - 0.5)


class Cli(unittest.TestCase):
    """controls + score + patient CLI on a small synthetic evaluation set."""

    def test_cli(self):
        from centigraph import evaluate as E
        from tests.synthetic_eval import make_dataset
        (ROOT / 'tmp').mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=ROOT / 'tmp') as tmp:
            ds, out = Path(tmp) / 'ds', Path(tmp) / 'out'
            cells = make_dataset(ds, n_fov=16, n_per_fov=300, image=False)
            ev = cells[cells.evaluated]
            rng = np.random.default_rng(0)
            # fake KRONOS file keyed by segmentation label ids (90% of cells; intersection is tested)
            sub = ev.sample(frac=0.9, random_state=0)
            kx = rng.normal(0, 1, (len(sub), 64)) + pd.get_dummies(sub.type).to_numpy(float) @ rng.normal(0, 2, (5, 64))
            np.savez(Path(tmp) / 'kronos.npz', emb=kx, fov=sub.fov.to_numpy(str), label_id=sub.label_id.to_numpy())
            E.main(['controls', str(ds), str(out), '--kronos', str(Path(tmp) / 'kronos.npz')])
            for k in ('markers', 'markers_coords', 'markers_mean12', 'coords_noise', 'kronos_pca256', 'kronos_coords'):
                self.assertTrue((out / f'{k}.npz').exists(), k)
            m = np.load(out / 'markers.npz')
            self.assertEqual(m['emb'].shape, (len(ev), 14))          # 14 antibody channels, nuclear and blank dropped
            self.assertEqual(np.load(out / 'kronos_pca256.npz')['emb'].shape[1], 64)   # PCA capped by input dim
            seeds = []
            for s in (17, 18, 19):
                x = m['emb'] + np.random.default_rng(s).normal(0, 0.3, m['emb'].shape)
                E.save_emb(Path(tmp) / f'centigraph_s{s}.npz', x, m['fov'], m['cell'])
                seeds.append(f'centigraph_s{s}={Path(tmp) / f"centigraph_s{s}.npz"}')
            embs = sum([['--emb', s] for s in seeds], []) + [
                '--emb', f'kronos={Path(tmp) / "kronos.npz"}', '--emb', f'markers={out / "markers.npz"}',
                '--emb', f'coords_noise={out / "coords_noise.npz"}']
            grp = ['--group', 'centigraph=centigraph_s17,centigraph_s18,centigraph_s19']
            t0 = time.time()
            E.main(['score', str(ds), str(out / 'score')] + embs + grp + ['--boot', '200', '--n_cores', '8'])
            print(f'score CLI {time.time() - t0:.0f}s')
            summ = pd.read_csv(out / 'score/summary.csv')
            self.assertIn('centigraph', summ.representation.values)
            rel = pd.read_csv(out / 'score/relative_vs_kronos.csv')
            self.assertEqual(set(rel.resampling), {'fov', 'patient'})
            r = rel[(rel.representation == 'centigraph') & (rel.metric == 'Bio') & (rel.resampling == 'fov')].iloc[0]
            self.assertLessEqual(r.rel_lo, r.rel); self.assertGreaterEqual(r.rel_hi, r.rel)
            cn = summ.set_index('representation').loc['coords_noise']
            self.assertGreater(cn.Spatial, summ.set_index('representation').loc['centigraph'].Spatial)
            js = json.loads((out / 'score/results.json').read_text())
            self.assertEqual(js['n_cells'], len(sub))
            t = E.patient(ds, out / 'patient', dict(centigraph_s17=str(Path(tmp) / 'centigraph_s17.npz'),
                                                    centigraph_s18=str(Path(tmp) / 'centigraph_s18.npz'),
                                                    centigraph_s19=str(Path(tmp) / 'centigraph_s19.npz'),
                                                    kronos=str(Path(tmp) / 'kronos.npz')),
                          dict(centigraph=['centigraph_s17', 'centigraph_s18', 'centigraph_s19']), 'kronos', target='group', n_boot=100)
            self.assertEqual(set(t.features), {'mean', 'clusters'})
            self.assertEqual(int(t.n_patients.iloc[0]), 8)


if __name__ == '__main__':
    unittest.main()
