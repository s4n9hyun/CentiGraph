"""Node features [paper 3.2, C.2, C.3].

Markers: intensities aligned to the 152-name vocabulary, negatives clipped to 0, log(1+x), standardised per marker
within the sample (std < 1e-6 -> 1), plus 152 measurement indicators (unmeasured vs measured zero).
Coordinates: min-max normalised separately along each axis of the sample; the model uses positions relative to A.
"""
import numpy as np

STD_FLOOR = 1e-6


def floor_p1_p99(m):
    """Background-floored input (Table S7): per channel and sample clip((x - P1) / (P99 - P1), 0, 1) before the usual
    log and z-score.  UNSPECIFIED: percentiles of the per-cell mean intensities of the sample (here)."""
    m = np.asarray(m, np.float64)
    lo, hi = np.percentile(m, 1, axis=0), np.percentile(m, 99, axis=0)
    return np.clip((m - lo) / np.maximum(hi - lo, 1e-12), 0, 1)


def standardize_markers(values: np.ndarray, measured: np.ndarray) -> np.ndarray:
    """values [n, V] raw intensities in vocabulary slots; measured [V] or [n, V] bool. Unmeasured slots -> 0."""
    x = np.log1p(np.clip(values.astype(np.float64), 0, None))
    m = np.broadcast_to(measured, x.shape)
    mu = np.where(m, x, 0).sum(0) / np.maximum(m.sum(0), 1)
    var = np.where(m, (x - mu) ** 2, 0).sum(0) / np.maximum(m.sum(0), 1)
    sd = np.sqrt(var)
    sd = np.where(sd < STD_FLOOR, 1.0, sd)
    z = (x - mu) / sd
    return np.where(m, z, 0).astype(np.float32)


def minmax_coords(xy: np.ndarray) -> np.ndarray:
    lo, hi = xy.min(0), xy.max(0)
    span = np.where(hi - lo > 0, hi - lo, 1.0)
    return ((xy - lo) / span).astype(np.float32)


def normalize_channels(img: np.ndarray, q: float = 99.9) -> np.ndarray:
    """Image input of the CNN [C.4]: each measured channel divided by its sample-level 99.9th percentile of nonzero
    pixels and clipped to [0, 1] (same rule for 8- and 16-bit sources). img [C, H, W] -> float32."""
    out = np.zeros(img.shape, dtype=np.float32)
    for c in range(img.shape[0]):
        ch = img[c]
        nz = ch[ch > 0]
        if nz.size == 0:
            continue
        p = np.percentile(nz, q)
        if p > 0:
            out[c] = np.clip(ch.astype(np.float32) / p, 0, 1)
    return out
