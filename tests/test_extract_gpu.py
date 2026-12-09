"""GPU window gathering of extract_features == crop_at / tile_at (exact, incl. image borders)."""
import unittest
import numpy as np
import torch
from centigraph import extract_features as X
from centigraph.cnn import crop_at, tile_at, tile_index, CROP, TILE


@unittest.skipUnless(torch.cuda.is_available(), 'needs a GPU')
class TestExtractGpu(unittest.TestCase):
    def test_windows(self):
        rng = np.random.default_rng(0)
        X.STRIP = 512                                   # several strips on a small image
        h, w = 1300, 777
        img = rng.integers(0, 256, (3, h, w), dtype=np.uint8)
        xy = np.concatenate([rng.uniform(-0.4, [w - 0.6, h - 0.6], (300, 2)),
                             [[0, 0], [w - 1, h - 1], [10.5, 511.5], [11.5, 512.5], [3, 1023.5]]]).astype(np.float32)
        dev = torch.device('cuda')
        cx0 = np.rint(xy[:, 0]).astype(np.int64) - CROP // 2
        cy0 = np.rint(xy[:, 1]).astype(np.int64) - CROP // 2
        cs = np.clip(cy0 + CROP // 2, 0, h - 1) // X.STRIP
        tid = np.unique(tile_index(xy[:, 0], xy[:, 1], w)); ntx = (w + TILE - 1) // TILE
        ty, tx = np.divmod(tid, ntx); ts = ty * TILE // X.STRIP
        nc = nt = 0
        for y0, buf in X.strips(img, dev):
            k = y0 // X.STRIP
            j = np.nonzero(cs == k)[0]
            if len(j):
                g = X.gather(buf, y0, torch.from_numpy(cy0[j]).to(dev), torch.from_numpy(cx0[j]).to(dev), CROP).cpu().numpy()
                for a, i in enumerate(j):
                    np.testing.assert_array_equal(g[a], crop_at(img, xy[i, 0], xy[i, 1], CROP)); nc += 1
            j = np.nonzero(ts == k)[0]
            if len(j):
                g = X.gather(buf, y0, torch.from_numpy(ty[j] * TILE).to(dev), torch.from_numpy(tx[j] * TILE).to(dev), TILE).cpu().numpy()
                for a, i in enumerate(j):
                    np.testing.assert_array_equal(g[a], tile_at(img, tid[i], TILE)); nt += 1
        self.assertEqual(nc, len(xy)); self.assertEqual(nt, len(tid))


if __name__ == '__main__':
    unittest.main()
