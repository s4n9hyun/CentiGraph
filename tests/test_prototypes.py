"""centigraph.prototypes on a synthetic set (envs/centigraph, CPU): embeddings equal evaluate.embed, soft = softmax(logits / 0.1),
hard = argmax, centroids = per-prototype mean embedding, merge writes the tree / composition tables.

  CUDA_VISIBLE_DEVICES= PYTHONPATH=src python -m unittest tests.test_prototypes -v
"""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from centigraph import evaluate as E, prototypes as P
from centigraph.build_corpus import canon_names
from centigraph.cnn import ImageEncoder
from centigraph.model import CentiGraph, CentiGraphConfig
from tests.synthetic_eval import make_dataset, NAMES

ROOT = Path(__file__).resolve().parents[2]


class Prototypes(unittest.TestCase):
    def test_infer_merge(self):
        (ROOT / 'tmp').mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=ROOT / 'tmp') as tmp:
            tmp = Path(tmp); ds = tmp / 'ds'
            make_dataset(ds, n_fov=4, n_per_fov=150, size=256)
            t = pd.read_parquet(ds / 'cells.parquet')
            t['tissue'] = np.where(t.fov.astype(str).isin(sorted(t.fov.astype(str).unique())[:2]), 'a', 'b')
            t['slide'] = t['tissue']; t.to_parquet(ds / 'cells.parquet')
            vocab = sorted(set(c for c in canon_names(NAMES) if c))
            (tmp / 'vocab.tsv').write_text('# name\tsamples\n' + ''.join(f'{v}\t1\n' for v in vocab))
            torch.manual_seed(0)
            enc = ImageEncoder(len(vocab)).eval()
            torch.save(dict(encoder=enc.state_dict(), channels=len(vocab), step=0), tmp / 'enc.pt')
            cfg = CentiGraphConfig(n_markers=len(vocab))
            torch.manual_seed(17)
            model = CentiGraph(cfg).eval()
            torch.save(dict(student=model.state_dict(), config=cfg.to_dict(), step=0), tmp / 'ck.pt')
            args = ['--ckpt', str(tmp / 'ck.pt'), '--image_encoder', str(tmp / 'enc.pt'), '--vocab', str(tmp / 'vocab.tsv'),
                    '--cache', str(tmp / 'cache')]
            out = tmp / 'out'
            for i in range(2):
                P.main(['infer', str(ds), str(out), '--part', f'{i}/2', '--batch', '64'] + args)
            s = P.merge(ds, out, levels=(2, 4))
            E.main(['embed', str(ds), str(tmp / 'emb.npz'), '--select', ''] + args)
            e = np.load(tmp / 'emb.npz'); a = np.load(out / 'assignments.npz')
            self.assertEqual(len(a['hard']), len(t)); self.assertEqual(s['n_cells'], len(t))
            np.testing.assert_array_equal(a['fov'], e['fov']); np.testing.assert_array_equal(a['cell'], e['cell'])
            soft = a['soft'].astype(np.float32)
            np.testing.assert_allclose(soft.sum(1), 1, atol=2e-2)
            self.assertGreater((soft.argmax(1) == a['hard']).mean(), 0.99)        # float16 ties aside
            cent = np.load(out / 'prototype_centroids.npy')
            for p in np.unique(a['hard']):
                np.testing.assert_allclose(cent[p], e['emb'][a['hard'] == p].mean(0), atol=1e-4)
            lg = np.array([[0.5, 0.4, -0.2]]); p, h = P.assign(lg)
            np.testing.assert_allclose(p[0], np.exp(lg[0] / 0.1) / np.exp(lg[0] / 0.1).sum()); self.assertEqual(h[0], 0)
            tree = pd.read_csv(out / 'prototype_tree.csv')
            self.assertEqual(len(tree), s['used_hard'])
            comp = pd.read_csv(out / 'composition_tissue_hard.csv', index_col=0)
            np.testing.assert_allclose(comp.drop(columns='n_cells').sum(1), 1, atol=1e-9)
            self.assertEqual(set(json.loads((out / 'summary.json').read_text())['tissue_cells']), {'a', 'b'})


if __name__ == '__main__':
    unittest.main()
