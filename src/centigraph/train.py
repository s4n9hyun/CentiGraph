"""Graph pretraining [paper 3.4, 4.2, B, C.5].

Per step and focal cell the student runs three times with the same weights: local and global views for context
matching, and a separately augmented local view (extra 0.3 centre mask) for marker reconstruction. The teacher (same
architecture; encoder and context head/prototypes follow the student's EMA) processes an independently augmented
global view. L = L_context + 1.0 L_cell + 0.05 L_usage.

Released configuration: batch 512 (global), AdamW lr 2e-4, weight decay 1e-4, cosine schedule with 2,000 warmup
steps, 20,000 steps, mixed precision, seeds 17/18/19, no composition input. One GPU per seed in the paper; DDP with
per-rank batch 512 / world is supported (local-rank DINO centre and usage statistics, as in the archived 4-GPU runs).

  torchrun --nproc_per_node 1 -m centigraph.train --corpus DATA/corpus --out RESULTS/centigraph_s17 --seed 17
"""
import argparse
import copy
import json
import math
import os
import subprocess
import threading
import time
from pathlib import Path

import torch
import torch.distributed as dist

from .data import Stream
from .loss import ContextLoss, cell_loss, usage_loss, teacher_temperature, ema_momentum, W_CELL, W_USAGE
from .model import CentiGraph, CentiGraphConfig, Decoder


class StudentPasses(torch.nn.Module):
    """The three student passes of one step in a single forward, so DDP sees one forward per backward."""

    def __init__(self, student, decoder):
        super().__init__()
        self.student, self.decoder = student, decoder

    def forward(self, b):
        _, _, s_loc = self.student(b['student_local'])
        _, _, s_glb = self.student(b['student_global'])
        _, z_rec, _ = self.student(b['recon_local'])
        return s_loc, s_glb, self.decoder(z_rec)


def _worker_init(_):
    """Data workers yield the CPU to the training process (kernel launches) under contention."""
    os.nice(5)


def lr_at(step, total, warmup, base):
    if step < warmup:
        return base * (step + 1) / warmup
    return base * 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))


def to(dev, d):
    return {k: (to(dev, v) if isinstance(v, dict) else v.to(dev, non_blocking=True)) for k, v in d.items()}


class Prefetch:
    """Next batches moved to the GPU on a side stream by a background thread (overlaps the copy with the step)."""

    def __init__(self, it, dev, depth=3):
        import queue
        self.q, self.dev = queue.Queue(depth), dev
        self.stream = torch.cuda.Stream(dev)
        threading.Thread(target=self._run, args=(it,), daemon=True).start()

    def _run(self, it):
        try:
            self._fill(it)
        except BaseException as e:      # hand the error to the training loop (else it waits on the queue forever)
            self.q.put(e)

    def _fill(self, it):
        torch.cuda.set_device(self.dev)
        for b in it:
            with torch.cuda.stream(self.stream):
                b = to(self.dev, b)
                ev = torch.cuda.Event(); ev.record(self.stream)
            self.q.put((b, ev))

    def __next__(self):
        item = self.q.get()
        if isinstance(item, BaseException):
            raise RuntimeError('prefetch thread failed') from item
        b, ev = item
        cur = torch.cuda.current_stream(self.dev)
        cur.wait_event(ev)
        _record(b, cur)
        return b


def _record(d, s):
    for v in d.values():
        _record(v, s) if isinstance(v, dict) else v.record_stream(s)


def gpu_util():
    try:
        r = subprocess.run(['nvidia-smi', '--query-gpu=index,utilization.gpu,memory.used', '--format=csv,noheader,nounits'],
                           capture_output=True, text=True, timeout=5).stdout
        return [[int(x) for x in l.split(',')] for l in r.strip().splitlines()]
    except Exception:
        return None


class GpuMonitor(threading.Thread):
    """nvidia-smi in a background thread (it can take ~1 s), so logging never stalls the training loop."""

    def __init__(self, every=10.0):
        super().__init__(daemon=True)
        self.every, self.value = every, None

    def run(self):
        while True:
            self.value = gpu_util()
            time.sleep(self.every)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--corpus', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--seed', type=int, default=17)
    ap.add_argument('--steps', type=int, default=20_000)
    ap.add_argument('--batch', type=int, default=512, help='global batch of focal cells')
    ap.add_argument('--lr', type=float, default=2e-4)
    ap.add_argument('--wd', type=float, default=1e-4)
    ap.add_argument('--warmup', type=int, default=2_000)
    ap.add_argument('--t_warmup', type=int, default=20_000, help='teacher temperature warmup steps')
    ap.add_argument('--composition', action='store_true', help='enable the optional composition input')
    ap.add_argument('--no_image', action='store_true', help='ablation: remove image-feature projections')
    ap.add_argument('--context_weight', type=float, default=1.0, help='ablation: 0 removes context and usage terms')
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--markers', default='markers', choices=['markers', 'markers_floored'],
                    help='marker file of every corpus sample; markers_floored = Table S7 floored input (extension)')
    # DINO / objective hyperparameters for the sweep; the defaults are the released configuration
    ap.add_argument('--prototypes', type=int, default=64, help='number of context prototypes K')
    ap.add_argument('--t_teacher_final', type=float, default=0.07, help='teacher temperature after warmup')
    ap.add_argument('--ema_base', type=float, default=0.996, help='teacher EMA momentum at step 0 (cosine to 1)')
    ap.add_argument('--w_cell', type=float, default=W_CELL, help='weight of the marker reconstruction loss')
    ap.add_argument('--ckpt_every', type=int, default=5_000)
    ap.add_argument('--log_every', type=int, default=50)
    a = ap.parse_args()

    ddp = 'RANK' in os.environ
    if ddp:
        dist.init_process_group('nccl')
    rank = dist.get_rank() if ddp else 0
    world = dist.get_world_size() if ddp else 1
    local = int(os.environ.get('LOCAL_RANK', 0))
    dev = torch.device('cuda', local)
    torch.cuda.set_device(dev)
    torch.manual_seed(a.seed)
    out = Path(a.out)
    if rank == 0:
        (out / 'ckpt').mkdir(parents=True, exist_ok=True)

    from .data import Corpus
    n_markers = Corpus(a.corpus, image=not a.no_image).samples[0].markers.shape[1]        # vocabulary size of the corpus (152 in the paper)
    cfg = CentiGraphConfig(n_markers=n_markers, use_image_features=not a.no_image, use_cell_type_ratio_features=a.composition,
                     prototypes=a.prototypes)
    student = CentiGraph(cfg).to(dev)
    decoder = Decoder(cfg).to(dev)
    teacher = copy.deepcopy(student).requires_grad_(False)
    ctx_loss = ContextLoss(cfg.prototypes).to(dev)
    params = list(student.parameters()) + list(decoder.parameters())
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=a.wd, fused=True)   # same update, one kernel
    start = 0
    last = out / 'ckpt/last.pt'
    if last.exists():
        ck = torch.load(last, map_location='cpu')
        student.load_state_dict(ck['student']); teacher.load_state_dict(ck['teacher'])
        decoder.load_state_dict(ck['decoder']); opt.load_state_dict(ck['opt'])
        ctx_loss.center.copy_(ck['center'].to(dev)); start = ck['step']
    passes = StudentPasses(student, decoder)
    run = torch.nn.parallel.DistributedDataParallel(passes, [local]) if ddp else passes

    if rank == 0:
        (out / 'config.json').write_text(json.dumps({'args': vars(a), 'model': cfg.to_dict(), 'world': world}, indent=1))
    per_rank = a.batch // world
    stream = Stream(a.corpus, per_rank, a.seed + 1000 * start, rank, a.composition, a.markers, image=not a.no_image)
    loader = torch.utils.data.DataLoader(stream, batch_size=None, num_workers=a.workers, pin_memory=True,
                                         prefetch_factor=4, persistent_workers=True, worker_init_fn=_worker_init)
    t_par = list(teacher.parameters())                   # EMA over parameter lists (fused foreach kernels)
    s_par = [p.detach() for p in student.parameters()]
    log = open(out / 'log.jsonl', 'a') if rank == 0 else None
    mon = GpuMonitor() if rank == 0 else None
    if mon is not None:
        mon.start()
    t0 = time.time()
    it = Prefetch(iter(loader), dev)
    for step in range(start, a.steps):
        tw = time.time()
        b = next(it)
        wait = time.time() - tw
        for g in opt.param_groups:
            g['lr'] = lr_at(step, a.steps, a.warmup, a.lr)
        tt = teacher_temperature(step, a.t_warmup, a.t_teacher_final)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            s_loc, s_glb, pred = run(b)
            with torch.no_grad():
                _, _, t_glb = teacher(b['teacher_global'])
        l_ctx = ctx_loss([s_loc.float(), s_glb.float()], t_glb.float(), tt)
        l_use = usage_loss([s_loc, s_glb])
        l_cell = cell_loss(pred, b['target'], b['measured'])
        loss = a.context_weight * (l_ctx + W_USAGE * l_use) + a.w_cell * l_cell
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        m = ema_momentum(step, a.steps, a.ema_base)
        with torch.no_grad():                            # same update as pt.mul_(m).add_(ps, alpha=1 - m) per tensor
            torch._foreach_mul_(t_par, m)
            torch._foreach_add_(t_par, s_par, alpha=1 - m)
        if rank == 0 and (step % a.log_every == 0 or step == a.steps - 1):
            rec = dict(step=step, loss=loss.item(), context=l_ctx.item(), cell=l_cell.item(), usage=l_use.item(),
                       lr=opt.param_groups[0]['lr'], t_teacher=tt, momentum=m, data_wait=round(wait, 4),
                       elapsed=round(time.time() - t0, 1), gpu=mon.value)
            log.write(json.dumps(rec) + '\n'); log.flush()
        if rank == 0 and ((step + 1) % a.ckpt_every == 0 or step + 1 == a.steps):
            ck = dict(student=student.state_dict(), teacher=teacher.state_dict(), decoder=decoder.state_dict(),
                      opt=opt.state_dict(), center=ctx_loss.center.cpu(), step=step + 1, config=cfg.to_dict())
            torch.save(ck, out / 'ckpt/last.pt.tmp'); os.replace(out / 'ckpt/last.pt.tmp', last)
            torch.save({k: ck[k] for k in ('student', 'decoder', 'config', 'step')}, out / f'ckpt/step_{step + 1}.pt')
    if rank == 0:
        (out / 'TRAIN_DONE').write_text(time.strftime('%Y-%m-%d %H:%M:%S'))
    if ddp:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
