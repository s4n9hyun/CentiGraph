"""Frozen image features for every node [C.4 "Feature extraction"]: the 64 px crop of every cell and every 256 px
grid tile that contains a cell, once, without augmentation; a node points to its tile's row.

  python -m centigraph.extract_features ENCODER_CKPT CORPUS_SAMPLE_DIR [...] [--batch 512]
Writes crop_feat.npy [n, 256] float16, tile_feat.npy [T, 256] float16, tile_of.npy [n] int32 into each sample dir.

GPU windows (2026-12-01): the image is read in row strips (STRIP rows plus a zero margin) straight onto the GPU and the
crops / tiles are gathered there by tensor indexing, identical to crop_at / tile_at (tests/test_extract_gpu.py). The
per-cell Python crop_at path left the GPU at 19% (10k cells/s per GPU on the dry-run corpus).
"""
import argparse
from pathlib import Path

import threading
import queue

import numpy as np
import torch

from .cnn import ImageEncoder, crop_at, tile_at, tile_index, CROP, TILE
from .pretrain_image_encoder import to_slots


class Windows(torch.utils.data.Dataset):
    def __init__(self, d, kind, items, n):
        self.d, self.kind, self.items, self.n = Path(d), kind, items, n
        self.img = None

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        if self.img is None:
            self.img = np.load(self.d / 'image.npy', mmap_mode='r')
        it = self.items[i]
        w = crop_at(self.img, it[0], it[1], CROP) if self.kind == 'crop' else tile_at(self.img, int(it), TILE)
        return torch.from_numpy(w)                    # stored uint8 channels; scattered to slots on the GPU


@torch.no_grad()
def run(enc, ds, batch, workers, dev):
    out = []
    slots = torch.from_numpy(np.load(ds.d / 'slots.npy')).to(dev)
    for x in torch.utils.data.DataLoader(ds, batch_size=batch, num_workers=workers, pin_memory=True):
        x = to_slots(x.to(dev, non_blocking=True), slots, ds.n)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            out.append(enc(x).float().cpu().numpy().astype(np.float16))
    return np.concatenate(out) if out else np.zeros((0, 256), np.float16)


def extract(enc, d, batch=512, workers=16, dev='cuda'):
    d = Path(d)
    xy = np.load(d / 'pix_xy.npy')
    w = np.load(d / 'image.npy', mmap_mode='r').shape[2]
    tid = tile_index(xy[:, 0], xy[:, 1], w)
    uniq, tile_of = np.unique(tid, return_inverse=True)
    n = enc.net.conv1.in_channels
    crop = run(enc, Windows(d, 'crop', xy, n), batch, workers, dev)
    tile = run(enc, Windows(d, 'tile', uniq, n), max(1, batch // 16), workers, dev)
    np.save(d / 'crop_feat.npy', crop)
    np.save(d / 'tile_feat.npy', tile)
    np.save(d / 'tile_of.npy', tile_of.astype(np.int32))


STRIP = 4096                     # rows per strip (a multiple of TILE)
PAD = TILE                       # zero margin around a strip (>= CROP // 2 and >= TILE for edge tiles)


def strips(img, dev):
    """(y0, buffer) per strip; buffer [C, STRIP + 2 PAD, W + 2 PAD] uint8 on dev holds image rows y0 - PAD ..
    y0 + STRIP + PAD (zeros outside the image). Read by a background thread one strip ahead."""
    c, h, w = img.shape
    q = queue.Queue(2)

    def work():
        for y0 in range(0, h, STRIP):
            a, b = max(0, y0 - PAD), min(h, y0 + STRIP + PAD)
            q.put((y0, a, b, torch.from_numpy(np.ascontiguousarray(img[:, a:b])).pin_memory()))
        q.put(None)
    threading.Thread(target=work, daemon=True).start()
    while (item := q.get()) is not None:
        y0, a, b, x = item
        buf = torch.zeros((c, STRIP + 2 * PAD, w + 2 * PAD), dtype=torch.uint8, device=dev)
        buf[:, a - (y0 - PAD):b - (y0 - PAD), PAD:PAD + w] = x.to(dev, non_blocking=True)
        yield y0, buf


def gather(buf, y0, ys, xs, size):
    """Windows [B, C, size, size] with top-left image corners (ys, xs) (long tensors on buf's device)."""
    ar = torch.arange(size, device=buf.device)
    r = (ys - (y0 - PAD))[:, None] + ar[None, :]
    cc = (xs + PAD)[:, None] + ar[None, :]
    return buf[:, r[:, :, None], cc[:, None, :]].permute(1, 0, 2, 3)


@torch.no_grad()
def extract_gpu(enc, d, batch=1024, dev='cuda'):
    d = Path(d)
    img = np.load(d / 'image.npy', mmap_mode='r')
    _, h, w = img.shape
    xy = np.load(d / 'pix_xy.npy')
    n_ch = enc.net.conv1.in_channels
    slots = torch.from_numpy(np.load(d / 'slots.npy')).to(dev)
    tid = tile_index(xy[:, 0], xy[:, 1], w)
    uniq, tile_of = np.unique(tid, return_inverse=True)
    ntx = (w + TILE - 1) // TILE
    # crop corners exactly as crop_at: int(round(c)) - CROP // 2 (round half to even, as Python / numpy)
    cx0 = np.rint(xy[:, 0]).astype(np.int64) - CROP // 2
    cy0 = np.rint(xy[:, 1]).astype(np.int64) - CROP // 2
    cs = np.clip(cy0 + CROP // 2, 0, h - 1) // STRIP          # strip of each cell (by its rounded centre row)
    ty, tx = np.divmod(uniq.astype(np.int64), ntx)
    ts = (ty * TILE) // STRIP
    crop = np.zeros((len(xy), 256), np.float16)
    tile = np.zeros((len(uniq), 256), np.float16)

    def encode(x):
        x = to_slots(x, slots, n_ch).contiguous(memory_format=torch.channels_last)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            return enc(x).to(torch.float16)
    for y0, buf in strips(img, dev):
        k = y0 // STRIP
        for idx, ys, xs, size, out, bs in ((np.nonzero(cs == k)[0], cy0, cx0, CROP, crop, batch),
                                           (np.nonzero(ts == k)[0], ty * TILE, tx * TILE, TILE, tile, max(1, batch // 16))):
            for i in range(0, len(idx), bs):
                j = idx[i:i + bs]
                win = gather(buf, y0, torch.from_numpy(ys[j]).to(dev), torch.from_numpy(xs[j]).to(dev), size)
                out[j] = encode(win).cpu().numpy()
        del buf
    np.save(d / 'crop_feat.npy', crop)
    np.save(d / 'tile_feat.npy', tile)
    np.save(d / 'tile_of.npy', tile_of.astype(np.int32))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('ckpt'); ap.add_argument('dirs', nargs='+')
    ap.add_argument('--batch', type=int, default=1024); ap.add_argument('--workers', type=int, default=16)
    a = ap.parse_args()
    ck = torch.load(a.ckpt, map_location='cpu')
    enc = ImageEncoder(ck.get('channels', 152)).cuda().eval().to(memory_format=torch.channels_last)
    enc.load_state_dict(ck['encoder'])
    for d in a.dirs:
        if not (Path(d) / 'tile_of.npy').exists():
            extract_gpu(enc, d, a.batch)
            print('done', d, flush=True)
