"""Tiled image store: crops and tiles identical to cnn.crop_at / cnn.tile_at of the row-major store."""
import tempfile, unittest
from pathlib import Path
import numpy as np
from centigraph import cnn, tiled


class TestTiled(unittest.TestCase):
    def test_same_pixels(self):
        rng = np.random.default_rng(0)
        for c, h, w in ((3, 300, 517), (5, 64, 64), (2, 129, 1000)):
            img = rng.integers(1, 256, (c, h, w), dtype=np.uint8)
            with tempfile.TemporaryDirectory() as d:
                np.save(Path(d) / 'image.npy', img)
                tiled.to_tiled(Path(d) / 'image.npy', Path(d) / tiled.NAME, rows=1)
                t = np.load(Path(d) / tiled.NAME, mmap_mode='r')
                pts = [(0, 0), (w - 1, h - 1), (-3.4, 10.6), (w + 20, h / 2), (w / 2, -40)] + \
                      [tuple(p) for p in rng.uniform(-40, max(h, w) + 40, (200, 2))]
                for t in (t, tiled.Store(Path(d) / tiled.NAME)):
                    for cx, cy in pts:
                        np.testing.assert_array_equal(tiled.crop_at(t, h, w, cx, cy, 64), cnn.crop_at(img, cx, cy, 64))
                    for i in range(((h + 255) // 256) * ((w + 255) // 256)):
                        np.testing.assert_array_equal(tiled.tile_at(t, w, i, 256), cnn.tile_at(img, i, 256))


if __name__ == '__main__':
    unittest.main()
