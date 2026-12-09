"""Fused SimCLR input pipeline in one Triton kernel (GPU utilisation, 2026-11-30): to_slots (stored uint8 channels
-> vocabulary slots, max over channels of one name, /255) followed by cnn.augment (H/V flips p 0.5 per image, one
multiple of 90 degrees per batch, channel dropout p 0.2, random border zeroing up to 1/8 of the side, Gaussian noise
sd 0.05), written as bf16 in channels-last layout for the encoder. Same transformation and distributions as
to_slots + cnn.augment (checked against them in tests/test_aug_triton.py with the noise off); the random numbers come
from different streams. The rotation count is drawn on the CPU, so no GPU->host synchronisation per call.
"""
import numpy as np
import torch
import triton
import triton.language as tl

MIN_SRC = 4                 # width of the slot -> stored-channel table (padded to a power of two, >= 4)


def slot_sources(slots, n):
    """slots [C_s] (stored channel -> slot) -> int32 [n, W] stored-channel indices per slot, -1 padded. W = the
    largest number of stored channels sharing one slot (duplicates of one marker name), rounded up to a power of two
    (>= MIN_SRC) so the kernel is compiled for few widths. Some corpus samples have > 4 duplicates."""
    s = np.asarray(slots).astype(np.int64)
    cnt = np.bincount(s, minlength=n)
    w = max(MIN_SRC, 1 << int(max(cnt.max(), 1) - 1).bit_length())
    src = -np.ones((n, w), np.int32)
    fill = np.zeros(n, np.int64)
    for j, v in enumerate(s):
        src[v, fill[v]] = j; fill[v] += 1
    return torch.from_numpy(src)


@triton.jit
def _aug_kernel(x_ptr, src_ptr, keep_ptr, fh_ptr, fv_ptr, w_ptr, side_ptr, out_ptr, seed, k, noise_sd,
                CS: tl.constexpr, S: tl.constexpr, N: tl.constexpr, NOISE: tl.constexpr,
                BP: tl.constexpr, BC: tl.constexpr, W: tl.constexpr):
    pid_p = tl.program_id(0)
    pid_c = tl.program_id(1)
    # The program walks SOURCE pixels (coalesced uint8 loads; the rotation would otherwise make them strided by S) and
    # scatters to the output pixel; NHWC stores are BC contiguous channels per pixel whatever the permutation.
    # BP divides S * S, so a program stays in one image: b is a scalar and yx = start + arange is provably contiguous
    # (Triton then coalesces/vectorises the loads; with b = p // (S * S) per element it cannot).
    b = (pid_p * BP) // (S * S)
    yx = (pid_p * BP) % (S * S) + tl.arange(0, BP)    # source pixel (ys, xs) in image b
    c = pid_c * BC + tl.arange(0, BC)                  # output slot
    ys = yx // S
    xs = yx % S
    cm = c < N
    fh = tl.load(fh_ptr + b)
    fv = tl.load(fv_ptr + b)
    r = tl.where(fv != 0, S - 1 - ys, ys)             # flips, then rot90 k (torch.rot90(z, k, dims=(-2, -1))):
    q = tl.where(fh != 0, S - 1 - xs, xs)             # z (r, q) -> output (y, xx)
    y = tl.where(k == 0, r, tl.where(k == 1, S - 1 - q, tl.where(k == 2, S - 1 - r, q)))
    xx = tl.where(k == 0, q, tl.where(k == 1, r, tl.where(k == 2, S - 1 - q, S - 1 - r)))
    w = tl.load(w_ptr + b)
    sd = tl.load(side_ptr + b)
    kill = ((sd == 0) & (y < w)) | ((sd == 1) & (y >= S - w)) | ((sd == 2) & (xx < w)) | ((sd == 3) & (xx >= S - w))
    pix = (b * CS) * (S * S) + yx                     # offset of stored channel 0 at the source pixel
    val = tl.zeros((BP, BC), tl.float32)
    for j in tl.static_range(W):
        sc = tl.load(src_ptr + c * W + j, mask=cm, other=-1)
        ok = (sc >= 0)[None, :]
        v = tl.load(x_ptr + pix[:, None] + sc[None, :] * (S * S), mask=ok & cm[None, :], other=0)
        val = tl.maximum(val, v.to(tl.float32))
    val = val * (1.0 / 255.0)
    keep = tl.load(keep_ptr + b * N + c[None, :], mask=cm[None, :], other=0)
    val = val * keep.to(tl.float32)
    val = tl.where(kill[:, None], 0.0, val)
    po = b * (S * S) + y * S + xx                     # flat output pixel
    o = po[:, None] * N + c[None, :]                  # NHWC
    if NOISE:
        val = val + tl.randn(seed, o) * noise_sd
    tl.store(out_ptr + o, val.to(tl.bfloat16), mask=cm[None, :])


def augment_slots(x, src, n, gen, cpu_gen, noise=True):
    """x [B, C_s, S, S] uint8 (stored channels, on GPU); src [n, W] int32 on GPU (slot_sources); gen: torch.Generator
    on the GPU; cpu_gen: torch.Generator on the CPU (rotation count, kernel seed). -> [B, n, S, S] bf16, channels last."""
    b, cs, s, _ = x.shape
    dev = x.device
    kw = dict(device=dev, generator=gen)
    fh = (torch.rand(b, **kw) < 0.5).to(torch.int32)
    fv = (torch.rand(b, **kw) < 0.5).to(torch.int32)
    k = int(torch.randint(0, 4, (1,), generator=cpu_gen))
    keep = (torch.rand(b, n, **kw) >= 0.2).to(torch.uint8)
    m = s // 8
    w = torch.randint(0, m + 1, (b,), **kw).to(torch.int32)
    side = torch.randint(0, 4, (b,), **kw).to(torch.int32)
    seed = int(torch.randint(0, 2 ** 31 - 1, (1,), generator=cpu_gen))
    out = torch.empty((b, s, s, n), device=dev, dtype=torch.bfloat16)
    BP, BC = 64, 32
    assert (s * s) % BP == 0
    grid = (triton.cdiv(b * s * s, BP), triton.cdiv(n, BC))
    _aug_kernel[grid](x.contiguous(), src, keep, fh, fv, w, side, out, seed, k, 0.05, CS=cs, S=s, N=n,
                      NOISE=noise, BP=BP, BC=BC, W=src.shape[1])
    return out.permute(0, 3, 1, 2), dict(fh=fh, fv=fv, k=k, keep=keep, w=w, side=side)
