"""Contract tests: graph views, view construction, model shapes, leakage of the hidden centre markers, losses."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from centigraph import graph, data, loss
from centigraph.model import CentiGraph, CentiGraphConfig, Decoder
from tests.synthetic import write


class T(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[2] / 'tmp')
        write(Path(cls.tmp.name))
        cls.corpus = data.Corpus(Path(cls.tmp.name))

    def test_graph(self):
        xy = np.random.default_rng(0).uniform(size=(50, 2))
        nb = graph.knn_graph(xy)
        self.assertEqual(nb.shape, (50, 8))
        self.assertFalse((nb == np.arange(50)[:, None]).any())
        self.assertEqual(len(graph.local_view(nb, 3)), 9)
        g = graph.global_view(nb, 3)
        self.assertEqual(g[0], 3); self.assertLessEqual(len(g), 134); self.assertEqual(len(set(g)), len(g))
        self.assertEqual(graph.knn_graph(xy[:5]).shape, (5, 4))

    def test_batch_and_model(self):
        rng = np.random.default_rng(1)
        b = data.make_batch(self.corpus, self.corpus.draw(rng, 6), rng)
        self.assertEqual(b['student_local']['markers'].shape, (6, 9, 152))
        self.assertEqual(b['student_global']['markers'].shape[1], 134)
        self.assertTrue((b['student_local']['geom'][:, 0] == 0).all())
        m = CentiGraph(CentiGraphConfig(layers=2))
        h, z, lg = m(b['student_global'])
        self.assertEqual((h.shape, z.shape, lg.shape), ((6, 512), (6, 256), (6, 64)))
        self.assertTrue(torch.isfinite(lg).all())
        p = Decoder(m.c)(m(b['recon_local'])[1])
        l = loss.cell_loss(p, b['target'], b['measured']); l.backward()
        self.assertTrue(torch.isfinite(l))

    def test_padding_invariance(self):
        """Padded tokens must not change the focal output."""
        rng = np.random.default_rng(2)
        smp = self.corpus.samples[0]
        n = graph.local_view(smp.neighbours, 5)
        v = data.build_view(smp, n, 0, None, augment=False); v['adj'] = data.adjacency(smp, n)
        m = CentiGraph(CentiGraphConfig(layers=2)).eval()
        a = m.encode(data.pad([v], 9, 0)); c = m.encode(data.pad([v], 20, 0))
        torch.testing.assert_close(a, c, atol=1e-5, rtol=1e-5)

    def test_center_mask_hides_values_and_flags(self):
        rng = np.random.default_rng(3)
        smp = self.corpus.samples[0]
        n = graph.local_view(smp.neighbours, 7)
        v = data.build_view(smp, n, 0, rng, augment=False, center_mask=0.999999)
        self.assertEqual(v['markers'][0].sum(), 0); self.assertEqual(v['present'][0].sum(), 0)
        self.assertGreater(v['present'][1].sum(), 0)

    def test_usage_and_context(self):
        c = loss.ContextLoss(64)
        s = [torch.randn(8, 64), torch.randn(8, 64)]
        l = c(s, torch.randn(8, 64), 0.04)
        self.assertTrue(torch.isfinite(l))
        self.assertLessEqual(loss.usage_loss(s).item(), 0)
        self.assertAlmostEqual(loss.teacher_temperature(10_000), 0.055)
        self.assertAlmostEqual(loss.ema_momentum(0, 100), 0.996); self.assertAlmostEqual(loss.ema_momentum(100, 100), 1.0)


if __name__ == '__main__':
    unittest.main()
