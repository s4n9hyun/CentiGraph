"""SimCLR pretraining of the frozen image encoder [C.4].

Image store per sample (written by the preprocessing step): `CORPUS/<row>/<sample>/`
  image.npy   [C_s, H, W] uint8 = 255 x normalised value (build_corpus images), or float in [0, 1]
  slots.npy   [C_s] int, vocabulary slot of each stored channel (scattered into 152 channels; others stay zero)
  pix_xy.npy  [n, 2] float32, cell centres in pixels (x, y)

Sampling: cells drawn in proportion to each sample's node count (large datasets dominate), in blocks of 512 crops
(128 tiles) from one sample, blocks shuffled. Each step: 256 crops (64 px) and 64 tiles (256 px), two augmented
copies each; loss = NT-Xent(crops) + NT-Xent(tiles), temperature 0.1. AdamW lr 1e-3, wd 0.05, 500 warmup steps then
constant, mixed precision, seed 0, 200,000 steps, checkpoints every 20,000.

Multi-GPU (torchrun, DDP) keeps the single-GPU semantics of a step: every rank draws the same block stream (same
seed) and takes its 1/world share of the step's crops and tiles; BatchNorm is synchronised (SyncBatchNorm) and the
NT-Xent negatives are all-gathered with gradients, so each step still contrasts all 256 crops / 64 tiles of one
sample. Augmentation draws differ per rank (one 90-degree rotation per rank-batch instead of per batch).

  python -m centigraph.pretrain_image_encoder --corpus DATA/corpus --out RESULTS/image_encoder
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from . import tiled
from .aug_triton import augment_slots, slot_sources
from .cnn import ImageEncoder, ProjectionHead, nt_xent, augment, crop_at, tile_at, tile_index, effective_rank, \
    N_CHANNELS, CROP, TILE

CROPS, TILES = 256, 64
BLOCK_CROPS, BLOCK_TILES = 512, 128


def scatter(img, slots, n=N_CHANNELS):
    """Stored channels (uint8 = 255 x normalised value) into the 152 vocabulary slots as float32 in [0, 1]."""
    out = np.zeros((n,) + img.shape[1:], dtype=np.float32)
    v = img.astype(np.float32) / (255.0 if img.dtype == np.uint8 else 1.0)
    for j, s in enumerate(slots):
        np.maximum(out[s], v[j], out=out[s])     # several channels of one name: max
    return out


class ImageSamples:
    def __init__(self, root):
        self.dirs = sorted(p for p in Path(root).glob('*/*') if (p / 'image.npy').exists())
        self.n = np.asarray([len(np.load(d / 'pix_xy.npy', mmap_mode='r')) for d in self.dirs], dtype=np.float64)

    def block(self, rng, n_crops, n_tiles, keep_c=None, keep_t=None):
        """Random draws do not depend on keep_c / keep_t (indices of the crops / tiles actually read), so ranks that
        share a seed draw identical blocks and each reads only its share."""
        d = self.dirs[rng.choice(len(self.dirs), p=self.n / self.n.sum())]
        img = np.load(d / 'image.npy', mmap_mode='r')              # header only when the tiled copy exists
        slots = np.load(d / 'slots.npy')
        xy = np.load(d / 'pix_xy.npy', mmap_mode='r')
        cells = rng.integers(0, len(xy), n_crops)
        tid = np.unique(tile_index(xy[:, 0], xy[:, 1], img.shape[2]))
        tsel = rng.choice(tid, n_tiles)
        cells = cells if keep_c is None else cells[keep_c]
        tsel = tsel if keep_t is None else tsel[keep_t]
        if (d / tiled.NAME).exists():      # same pixels, ~10x faster from disk (tiled.py, scripts/tile_images.py)
            st, (_, h, w) = tiled.Store(d / tiled.NAME), img.shape
            crops = np.stack([tiled.crop_at(st, h, w, *xy[c], CROP) for c in cells])
            tiles = np.stack([tiled.tile_at(st, w, t, TILE) for t in tsel])
        else:
            crops = np.stack([crop_at(img, *xy[c], CROP) for c in cells])      # stored channels, uint8
            tiles = np.stack([tile_at(img, t, TILE) for t in tsel])
        return crops, tiles, slots


class Blocks(torch.utils.data.IterableDataset):
    def __init__(self, root, seed=0, rank=0, world=1):
        self.root, self.seed, self.rank, self.world = root, seed, rank, world

    def __iter__(self):
        wi = torch.utils.data.get_worker_info()
        rng = np.random.default_rng([self.seed, wi.id if wi else 0])     # rank-independent: same blocks on every rank
        s = ImageSamples(self.root)
        steps = BLOCK_CROPS // CROPS                     # 2 steps per block, in order
        pc, pt = CROPS // self.world, TILES // self.world
        kc = np.concatenate([np.arange(i * CROPS + self.rank * pc, i * CROPS + (self.rank + 1) * pc) for i in range(steps)])
        kt = np.concatenate([np.arange(i * TILES + self.rank * pt, i * TILES + (self.rank + 1) * pt) for i in range(steps)])
        while True:
            c, t, sl = s.block(rng, BLOCK_CROPS, BLOCK_TILES, kc, kt)
            sl = torch.from_numpy(sl)
            for i in range(steps):
                yield (torch.from_numpy(np.ascontiguousarray(c[i * pc:(i + 1) * pc])),
                       torch.from_numpy(np.ascontiguousarray(t[i * pt:(i + 1) * pt])), sl)


class Prefetch:
    """Next batches copied to the GPU on a side stream by a background thread (pinned there), so the host->device
    copy of ~0.1-0.3 GB per step overlaps with the current step instead of stalling kernel launches."""

    def __init__(self, it, dev, n_channels, depth=3):
        import queue, threading
        self.q, self.dev, self.n = queue.Queue(depth), dev, n_channels
        self.stream = torch.cuda.Stream(dev)
        threading.Thread(target=self._run, args=(it,), daemon=True).start()

    def _run(self, it):
        try:
            self._fill(it)
        except BaseException as e:      # hand the error to the training loop (else it waits on the queue forever)
            self.q.put(e)

    def _fill(self, it):
        torch.cuda.set_device(self.dev)
        for c, t, sl in it:
            src = slot_sources(sl.numpy(), self.n)
            c, t, src = c.pin_memory(), t.pin_memory(), src.pin_memory()
            with torch.cuda.stream(self.stream):
                c, t, src = (x.to(self.dev, non_blocking=True) for x in (c, t, src))
                ev = torch.cuda.Event(); ev.record(self.stream)
            self.q.put((c, t, sl, src, ev))

    def __next__(self):
        item = self.q.get()
        if isinstance(item, BaseException):
            raise RuntimeError('prefetch thread failed') from item
        c, t, sl, src, ev = item
        torch.cuda.current_stream(self.dev).wait_event(ev)
        for x in (c, t, src):
            x.record_stream(torch.cuda.current_stream(self.dev))
        return c, t, sl, src


def to_slots(x, slots, n=N_CHANNELS, scale=255.0):
    """[B, C_s, S, S] stored channels (uint8) -> [B, 152, S, S] float in [0, 1] on x's device."""
    out = torch.zeros((x.shape[0], n) + tuple(x.shape[2:]), device=x.device, dtype=torch.float32)
    v = x.float() / (scale if x.dtype == torch.uint8 else 1.0)
    idx = slots.view(1, -1, 1, 1).expand_as(v)
    return out.scatter_reduce(1, idx, v, reduce='amax', include_self=True)   # several channels of one name: max


def gather(z):
    """All ranks' rows in rank order, differentiable (gradients flow back to the owning rank)."""
    if not dist.is_initialized():
        return z
    import torch.distributed.nn.functional as dnf
    return torch.cat(dnf.all_gather(z))


def contrast(z1, z2):
    return nt_xent(gather(z1), gather(z2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--corpus', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--steps', type=int, default=200_000)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--wd', type=float, default=0.05)
    ap.add_argument('--warmup', type=int, default=500)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--ckpt_every', type=int, default=20_000)
    ap.add_argument('--pin_memory', type=int, default=0, help='1: pinned host batches (measured slower here: one\n'
                    'pin thread copies ~0.1-0.3 GB per step)')
    ap.add_argument('--channels', type=int, default=N_CHANNELS, help='vocabulary size (152 in the paper)')
    a = ap.parse_args()
    ddp = 'RANK' in os.environ
    if ddp:
        dist.init_process_group('nccl')
    rank = dist.get_rank() if ddp else 0
    world = dist.get_world_size() if ddp else 1
    assert CROPS % world == 0 and TILES % world == 0
    dev = torch.device('cuda', int(os.environ.get('LOCAL_RANK', 0)))
    torch.cuda.set_device(dev)
    torch.backends.cudnn.benchmark = True        # fixed input shapes ([256|64, channels, 64|256, 64|256])
    torch.manual_seed(a.seed)
    out = Path(a.out)
    if rank == 0:
        (out / 'ckpt').mkdir(parents=True, exist_ok=True)
        (out / 'config.json').write_text(json.dumps(dict(vars(a), world=world), indent=1))
    enc, head = ImageEncoder(a.channels).to(dev, memory_format=torch.channels_last), ProjectionHead().to(dev)
    if ddp:
        torch.manual_seed(a.seed)                       # identical initial weights on every rank (DDP also broadcasts)
        enc = torch.nn.SyncBatchNorm.convert_sync_batchnorm(enc)
    opt = torch.optim.AdamW(list(enc.parameters()) + list(head.parameters()), lr=a.lr, weight_decay=a.wd)
    start = 0
    last = out / 'ckpt/last.pt'
    if last.exists():
        ck = torch.load(last, map_location='cpu')
        enc.load_state_dict(ck['encoder']); head.load_state_dict(ck['head']); opt.load_state_dict(ck['opt'])
        start = ck['step']
    run_enc = torch.nn.parallel.DistributedDataParallel(enc, [dev.index]) if ddp else enc
    run_head = torch.nn.parallel.DistributedDataParallel(head, [dev.index]) if ddp else head
    # Blocks shuffled across workers: the loader interleaves blocks of different workers (one sample per block).
    loader = torch.utils.data.DataLoader(Blocks(a.corpus, a.seed + start, rank, world), batch_size=None, num_workers=a.workers,
                                         pin_memory=a.pin_memory, prefetch_factor=4, persistent_workers=True)
    it = Prefetch(iter(loader), dev, a.channels)
    log = open(out / 'log.jsonl', 'a') if rank == 0 else None
    t0 = time.time()
    g = torch.Generator(device=dev).manual_seed(a.seed + start + 7919 * rank)
    cg = torch.Generator().manual_seed(a.seed + start + 7919 * rank)   # rotation count and kernel seeds (CPU)
    for step in range(start, a.steps):
        c, t, sl, src = next(it)                         # already on the GPU (Prefetch)
        for pg in opt.param_groups:
            pg['lr'] = a.lr * min(1.0, (step + 1) / a.warmup)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            # fused Triton to_slots + augment (aug_triton.py): bf16 channels-last, no host sync
            aug = lambda x: augment_slots(x, src, a.channels, g, cg)[0]
            lc = contrast(run_head(run_enc(aug(c))), run_head(run_enc(aug(c))))
            lt = contrast(run_head(run_enc(aug(t))), run_head(run_enc(aug(t))))
            loss = lc + lt
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        if rank == 0 and (step % 100 == 0 or step + 1 == a.steps):
            rec = dict(step=step, loss=loss.item(), crop=lc.item(), tile=lt.item(), elapsed=round(time.time() - t0, 1),
                       chance_crop=float(np.log(2 * CROPS - 1)), chance_tile=float(np.log(2 * TILES - 1)))
            log.write(json.dumps(rec) + '\n'); log.flush()
        if (step + 1) % a.ckpt_every == 0 or step + 1 == a.steps:
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):    # all ranks (SyncBatchNorm forward)
                sd = sl.to(dev)
                er = dict(erank_crop=effective_rank(enc(to_slots(c, sd, a.channels))),
                          erank_tile=effective_rank(enc(to_slots(t, sd, a.channels))))
        if rank == 0 and ((step + 1) % a.ckpt_every == 0 or step + 1 == a.steps):
            torch.save(dict(encoder=enc.state_dict(), head=head.state_dict(), opt=opt.state_dict(), step=step + 1, channels=a.channels), last)
            torch.save(dict(encoder=enc.state_dict(), step=step + 1, channels=a.channels, **er), out / f'ckpt/step_{step + 1}.pt')
            log.write(json.dumps(dict(step=step + 1, **er)) + '\n'); log.flush()
    if rank == 0:
        (out / 'TRAIN_DONE').write_text(time.strftime('%Y-%m-%d %H:%M:%S'))
    if ddp:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
