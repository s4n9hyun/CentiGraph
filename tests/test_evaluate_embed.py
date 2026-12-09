"""CentiGraph inference on an evaluation set (envs/centigraph, CPU): evaluate.embed must give the same embeddings as the training
corpus path (build_corpus cells/images/slots -> extract_features -> data.Sample -> data.inference_view).

  CUDA_VISIBLE_DEVICES= PYTHONPATH=src python -m unittest tests.test_evaluate_embed -v
"""
import json
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np
import torch

from centigraph import evaluate as E
from centigraph.build_corpus import build_cells, build_images, write_slots, canon_names
from centigraph.cnn import ImageEncoder
from centigraph.data import Sample, inference_view
from centigraph.extract_features import extract
from centigraph.model import CentiGraph, CentiGraphConfig
from tests.synthetic_eval import make_dataset, NAMES

ROOT = Path(__file__).resolve().parents[2]


class Embed(unittest.TestCase):
    def test_embed_matches_corpus_path(self):
        (ROOT / 'tmp').mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=ROOT / 'tmp') as tmp:
            tmp = Path(tmp)
            ds = tmp / 'ds'
            cells = make_dataset(ds, n_fov=2, n_per_fov=250, size=320)
            vocab = sorted(set(c for c in canon_names(NAMES) if c) | {'CD99', 'ZZZ1'})   # unmeasured slots too
            (tmp / 'vocab.tsv').write_text('# name\tsamples\n' + ''.join(f'{v}\t1\n' for v in vocab))
            torch.manual_seed(0)
            enc = ImageEncoder(len(vocab)).eval()
            torch.save(dict(encoder=enc.state_dict(), channels=len(vocab), step=0), tmp / 'enc.pt')
            cfg = CentiGraphConfig(n_markers=len(vocab))
            (tmp / 'config.json').write_text(json.dumps({'model': cfg.to_dict()}))
            torch.manual_seed(17)
            student = CentiGraph(cfg)
            torch.save(dict(student=student.state_dict(), config=cfg.to_dict(), step=0), tmp / 'step_0.pt')

            t0 = time.time()
            E.main(['embed', str(ds), str(tmp / 'untrained.npz'), '--untrained', '--seed', '17', '--config',
                    str(tmp / 'config.json'), '--image_encoder', str(tmp / 'enc.pt'), '--vocab', str(tmp / 'vocab.tsv'),
                    '--cache', str(tmp / 'cache'), '--batch', '128'])
            print(f'embed {len(cells[cells.evaluated])} cells on CPU: {time.time() - t0:.1f}s')
            E.main(['embed', str(ds), str(tmp / 'ckpt.npz'), '--ckpt', str(tmp / 'step_0.pt'), '--image_encoder',
                    str(tmp / 'enc.pt'), '--vocab', str(tmp / 'vocab.tsv'), '--cache', str(tmp / 'cache')])
            a, b = np.load(tmp / 'untrained.npz'), np.load(tmp / 'ckpt.npz')
            self.assertEqual(a['emb'].shape, (int(cells.evaluated.sum()), 256))
            np.testing.assert_allclose(a['emb'], b['emb'], atol=1e-5)    # same init = seed's untrained control
            self.assertEqual(len(list((tmp / 'cache').rglob('*.npz'))), 2)

            # reference: the training corpus path on the same FOVs
            model = student.eval()
            for fov in sorted(cells.fov.unique()):
                d = tmp / 'corpus/eval' / fov
                build_cells(ds / fov, d, vocab, 'eval', fov)
                build_images(ds / fov / 'image.tif', ds / fov, d)
                write_slots(d, vocab)
                extract(enc, d, batch=64, workers=0, dev='cpu')
                s = Sample(d)
                tgt = cells[(cells.fov == fov) & cells.evaluated].cell.to_numpy()
                with torch.no_grad():
                    ref = model.cell(model.encode(inference_view(s, tgt))).numpy()
                sel = a['fov'] == fov
                np.testing.assert_array_equal(a['cell'][sel], tgt)
                np.testing.assert_allclose(a['emb'][sel], ref, atol=2e-4, rtol=1e-3)
                z = np.load(tmp / 'cache' / next((tmp / 'cache').iterdir()).name / f'{fov}.npz')
                np.testing.assert_allclose(z['crop'].astype(np.float32), np.load(d / 'crop_feat.npy').astype(np.float32),
                                           atol=2e-3)


if __name__ == '__main__':
    unittest.main()
