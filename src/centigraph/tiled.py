"""Tiled copy of the CNN image store for random-access reads (SimCLR input pipeline, 2026-12-01).

image.npy is [C, H, W] uint8, row-major per channel: a 64 x 64 crop touches 64 separate rows in every channel, and on
the data volume (md RAID, 6 MB read-ahead) the page faults read far more than the crop. The SimCLR loader (random crops
of whole slides, 2.6 TB, more than the page cache) was disk-bound at ~4.8 steps/s with the GPU idle more than half the
time. image_t64.npy holds the same pixels as [nty, ntx, C, T, T] (T = 64, zero padded to whole tiles): a crop reads
at most 2 x 2 tiles of C*T*T contiguous bytes and a 256 x 256 tile exactly 4 x 4 tiles. crop_at / tile_at below return
exactly cnn.crop_at / cnn.tile_at of image.npy (tests/test_tiled.py). Reads go through Store: one pread per row of
adjacent tiles with read-ahead off (POSIX_FADV_RANDOM), so only the needed tiles come off the disk (mmap page faults
would trigger the volume's 6 MB read-ahead each).
"""
import os

import numpy as np

T = 64
NAME = 'image_t64.npy'


def to_tiled(src, dst, rows=8):
    """image.npy -> image_t64.npy, written strip by strip (rows tile rows at a time; sequential reads and writes)."""
    img = np.load(src, mmap_mode='r')
    c, h, w = img.shape
    nty, ntx = -(-h // T), -(-w // T)
    out = np.lib.format.open_memmap(str(dst) + '.tmp', mode='w+', dtype=np.uint8, shape=(nty, ntx, c, T, T))
    for ty0 in range(0, nty, rows):
        ty1 = min(nty, ty0 + rows)
        blk = np.zeros((c, (ty1 - ty0) * T, ntx * T), np.uint8)
        part = img[:, ty0 * T:ty1 * T, :]
        blk[:, :part.shape[1], :w] = part
        out[ty0:ty1] = blk.reshape(c, ty1 - ty0, T, ntx, T).transpose(1, 3, 0, 2, 4)
    out.flush(); del out
    import os
    os.replace(str(dst) + '.tmp', dst)


class Store:
    """image_t64.npy opened for preads: .shape = (nty, ntx, C, T, T); t[a:b, d:e] -> array like a memmap slice."""

    def __init__(self, path):
        m = np.load(path, mmap_mode='r')
        self.shape, self.offset = m.shape, m.offset
        del m
        self.fd = os.open(path, os.O_RDONLY)
        os.posix_fadvise(self.fd, 0, 0, os.POSIX_FADV_RANDOM)
        self.tile = int(np.prod(self.shape[2:]))

    def __del__(self):
        try:
            os.close(self.fd)
        except Exception:
            pass

    def read(self, a, b, d, e):
        """tiles [a:b, d:e] -> [b - a, e - d, C, T, T]; each tile row is contiguous: one pread."""
        out = np.empty((b - a, e - d) + tuple(self.shape[2:]), np.uint8)
        n = (e - d) * self.tile
        for i, ty in enumerate(range(a, b)):
            off = self.offset + (ty * self.shape[1] + d) * self.tile
            got = os.preadv(self.fd, [memoryview(out[i]).cast('B')], off)
            assert got == n, (got, n)
        return out


def window(t, y0, x0, hh, ww):
    """[C, hh, ww] window with top-left (y0, x0) in image pixels; zero outside the stored tiles. t: Store or array."""
    nty, ntx, c = t.shape[:3]
    ty0, tx0 = y0 // T, x0 // T
    ty1, tx1 = (y0 + hh - 1) // T + 1, (x0 + ww - 1) // T + 1
    buf = np.zeros((ty1 - ty0, tx1 - tx0, c, T, T), np.uint8)
    a, b = max(ty0, 0), min(ty1, nty)
    d, e = max(tx0, 0), min(tx1, ntx)
    if b > a and e > d:
        buf[a - ty0:b - ty0, d - tx0:e - tx0] = t.read(a, b, d, e) if isinstance(t, Store) else t[a:b, d:e]
    buf = buf.transpose(2, 0, 3, 1, 4).reshape(c, (ty1 - ty0) * T, (tx1 - tx0) * T)
    oy, ox = y0 - ty0 * T, x0 - tx0 * T
    return buf[:, oy:oy + hh, ox:ox + ww]


def crop_at(t, h, w, cx, cy, size):
    """== cnn.crop_at(image, cx, cy, size) (image [C, h, w]): zero outside the image, also inside the tile padding."""
    x0, y0 = int(round(cx)) - size // 2, int(round(cy)) - size // 2
    out = window(t, y0, x0, size, size).copy()
    if y0 + size > h:
        out[:, max(h - y0, 0):] = 0
    if x0 + size > w:
        out[:, :, max(w - x0, 0):] = 0
    return out


def tile_at(t, w, idx, size):
    """== cnn.tile_at(image, idx, size): the size x size grid tile idx (row-major over ceil(w / size) columns)."""
    ntx = (w + size - 1) // size
    ty, tx = divmod(int(idx), ntx)
    return window(t, ty * size, tx * size, size, size).copy()     # padding beyond the image is zero in the store
