"""Frozen image encoder [paper 3.2, C.4].

torchvision ResNet-18 without pretrained weights; first convolution takes the 152 vocabulary channels; the classifier
is replaced by LayerNorm -> Linear(512, 256) -> GELU -> LayerNorm. One network encodes both the 64 x 64 cell-centred
crop and the 256 x 256 non-overlapping grid tile. SimCLR (NT-Xent, temperature 0.1) with a training-only projection
head Linear(256, 256) -> GELU -> Linear(256, 128).
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

N_CHANNELS = 152
FEAT = 256
CROP = 64
TILE = 256


class ImageEncoder(nn.Module):
    def __init__(self, in_ch: int = N_CHANNELS, feat: int = FEAT):
        super().__init__()
        net = torchvision.models.resnet18(weights=None)
        net.conv1 = nn.Conv2d(in_ch, 64, kernel_size=7, stride=2, padding=3, bias=False)
        net.fc = nn.Sequential(nn.LayerNorm(512), nn.Linear(512, feat), nn.GELU(), nn.LayerNorm(feat))
        self.net = net

    def forward(self, x):
        return self.net(x)


class ProjectionHead(nn.Module):
    def __init__(self, feat: int = FEAT):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(feat, 256), nn.GELU(), nn.Linear(256, 128))

    def forward(self, x):
        return self.mlp(x)


def nt_xent(z1: torch.Tensor, z2: torch.Tensor, t: float = 0.1) -> torch.Tensor:
    """SimCLR loss; the other images of the batch are the negatives. Chance level = log(2B - 1)."""
    z = F.normalize(torch.cat([z1, z2]), dim=1).float()
    b = z1.shape[0]
    sim = z @ z.T / t
    sim.fill_diagonal_(float('-inf'))
    target = (torch.arange(2 * b, device=z.device) + b) % (2 * b)      # built on the GPU: no host-device sync
    return F.cross_entropy(sim, target)


def augment(x: torch.Tensor, gen: torch.Generator | None = None) -> torch.Tensor:
    """Whole-image augmentations [C.4]: H/V flips (p 0.5 each, per image), one random multiple of 90 degrees per batch,
    independent channel dropout (p 0.2), zeroing a random border of up to 1/8 of the side, additive Gaussian noise
    (sd 0.05). No rescaling or interpolation. x [B, C, S, S]; gen must live on x's device (or be None)."""
    b, c, s, _ = x.shape
    dev = x.device
    kw = dict(device=dev, generator=gen)
    x = torch.where((torch.rand(b, **kw) < 0.5).view(b, 1, 1, 1), x.flip(-1), x)
    x = torch.where((torch.rand(b, **kw) < 0.5).view(b, 1, 1, 1), x.flip(-2), x)
    k = int(torch.randint(0, 4, (1,), **kw))
    x = torch.rot90(x, k, dims=(-2, -1))
    x = x * (torch.rand(b, c, 1, 1, **kw) >= 0.2).to(x.dtype)
    m = s // 8
    if m > 0:
        w = torch.randint(0, m + 1, (b,), **kw).view(b, 1, 1)
        side = torch.randint(0, 4, (b,), **kw).view(b, 1, 1)
        ar = torch.arange(s, device=dev)
        rows, cols = ar.view(1, s, 1), ar.view(1, 1, s)
        kill = ((side == 0) & (rows < w)) | ((side == 1) & (rows >= s - w)) | \
               ((side == 2) & (cols < w)) | ((side == 3) & (cols >= s - w))
        x = x.masked_fill(kill.unsqueeze(1), 0)
    return x + torch.randn(x.shape, **kw, dtype=x.dtype) * 0.05


def crop_at(img: np.ndarray, cx: float, cy: float, size: int = CROP) -> np.ndarray:
    """size x size window centred on the rounded cell coordinate; zero padding at image borders. img [C, H, W]."""
    c, h, w = img.shape
    x0, y0 = int(round(cx)) - size // 2, int(round(cy)) - size // 2
    out = np.zeros((c, size, size), dtype=img.dtype)
    xs, ys = max(x0, 0), max(y0, 0)
    xe, ye = min(x0 + size, w), min(y0 + size, h)
    if xe > xs and ye > ys:
        out[:, ys - y0:ye - y0, xs - x0:xe - x0] = img[:, ys:ye, xs:xe]
    return out


def tile_index(cx: np.ndarray, cy: np.ndarray, width: int, size: int = TILE) -> np.ndarray:
    """Index of the non-overlapping size x size grid tile that contains each cell (row-major)."""
    ntx = (width + size - 1) // size
    return (np.floor(cy).astype(np.int64) // size) * ntx + (np.floor(cx).astype(np.int64) // size)


def tile_at(img: np.ndarray, t: int, size: int = TILE) -> np.ndarray:
    c, h, w = img.shape
    ntx = (w + size - 1) // size
    ty, tx = divmod(int(t), ntx)
    out = np.zeros((c, size, size), dtype=img.dtype)
    blk = img[:, ty * size:(ty + 1) * size, tx * size:(tx + 1) * size]
    out[:, :blk.shape[1], :blk.shape[2]] = blk
    return out


def effective_rank(z: torch.Tensor) -> float:
    """exp(entropy of normalised singular values) [C.4 collapse check; pass threshold 10]."""
    s = torch.linalg.svdvals(z.float() - z.float().mean(0))
    p = s / s.sum()
    return float(torch.exp(-(p * torch.log(p.clamp_min(1e-12))).sum()))
