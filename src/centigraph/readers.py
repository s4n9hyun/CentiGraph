"""One reader interface over the source formats of the corpus and evaluation sets.

  Imaris .ims (HDF5)        NIH-NIAID CellDive, IBEX, MxIF    DataSet/ResolutionLevel 0/TimePoint 0/Channel c/Data
                                                              names in DataSetInfo/Channel c/Name ("AF532:CD3")
  OME-TIFF (pyramidal)      UF CODEX (HuBMAP), others         series 0 level 0, CYX; names in OME-XML
  zarr array [C, H, W]      ImmunoAtlas viewer derivatives    attrs['channel_names'], uint8

A sample = one image file. `discover(row_dir)` lists the samples of one Table S1 row folder.
"""
import json
import re
from pathlib import Path

import numpy as np


class Image:
    names: list
    shape: tuple          # (H, W)
    dtype: np.dtype
    pixel_um: float | None
    path: Path

    def channel(self, c: int) -> np.ndarray:
        raise NotImplementedError

    def region(self, c: int, y0: int, y1: int, x0: int, x1: int) -> np.ndarray:
        raise NotImplementedError

    def stack(self, y0=0, y1=None, x0=0, x1=None, channels=None) -> np.ndarray:
        y1 = self.shape[0] if y1 is None else y1
        x1 = self.shape[1] if x1 is None else x1
        chans = range(len(self.names)) if channels is None else channels
        return np.stack([self.region(c, y0, y1, x0, x1) for c in chans])


def _attr(a, k):
    v = a.get(k)
    if v is None:
        return None
    return v.tobytes().decode(errors='ignore') if hasattr(v, 'tobytes') else str(v)


class ImsImage(Image):
    def __init__(self, path):
        import h5py
        self.path = Path(path)
        self.h = h5py.File(self.path, 'r')
        tp = self.h['DataSet/ResolutionLevel 0/TimePoint 0']
        n = len([k for k in tp.keys() if k.startswith('Channel ')])
        self.ds = [tp[f'Channel {c}/Data'] for c in range(n)]
        info = self.h['DataSetInfo']
        self.names = [_attr(info[f'Channel {c}'].attrs, 'Name') or f'ch{c}' for c in range(n)]
        im = info['Image'].attrs
        self.shape = (int(_attr(im, 'Y')), int(_attr(im, 'X')))        # true size (the dataset is padded)
        self.dtype = self.ds[0].dtype
        self.bad_chunks = set()
        try:
            self.nz = max(1, int(_attr(im, 'Z')))
        except (TypeError, ValueError):
            self.nz = 1
        try:
            self.pixel_um = (float(_attr(im, 'ExtMax0')) - float(_attr(im, 'ExtMin0'))) / self.shape[1]
        except (TypeError, ValueError):
            self.pixel_um = None

    def region(self, c, y0, y1, x0, x1):
        """Unreadable HDF5 chunks (corrupt B-tree nodes found in some idr0158 files) are read chunk by chunk and filled
        with zeros; their count is kept in self.bad_chunks[(c, cy, cx)]."""
        d = self.ds[c]
        nz = self.nz
        try:
            return d[:nz, y0:y1, x0:x1].max(0)                    # Z stacks: maximum projection (UNSPECIFIED)
        except OSError:
            out = np.zeros((y1 - y0, x1 - x0), dtype=d.dtype)
            _, ch, cw = d.chunks
            for cy in range(y0 // ch * ch, y1, ch):
                for cx in range(x0 // cw * cw, x1, cw):
                    a, b = max(cy, y0), min(cy + ch, y1)
                    l, r = max(cx, x0), min(cx + cw, x1)
                    for z in range(nz):
                        try:
                            blk = d[z, a:b, l:r]
                            o = out[a - y0:b - y0, l - x0:r - x0]
                            np.maximum(o, blk, out=o)
                        except OSError:
                            self.bad_chunks.add((c, z, cy, cx))
            return out

    def channel(self, c):
        return self.region(c, 0, self.shape[0], 0, self.shape[1])


class OmeTiffImage(Image):
    def __init__(self, path):
        import tifffile
        import zarr
        self.path = Path(path)
        self.t = tifffile.TiffFile(self.path)
        s = self.t.series[0]
        self.z = zarr.open(s.aszarr(level=0), mode='r')
        shp = s.levels[0].shape if s.levels else s.shape
        axes = s.axes
        assert axes.endswith('YX'), axes
        self.shape = tuple(shp[-2:])
        xml = self.t.ome_metadata or ''
        names = re.findall(r'<Channel [^>]*?Name="([^"]+)"', xml)
        n = shp[axes.index('C')] if 'C' in axes else 1
        self.names = names[:n] if len(names) >= n else [f'ch{c}' for c in range(n)]
        self.dtype = s.dtype
        ps = re.findall(r'PhysicalSizeX="([^"]+)"', xml)
        unit = re.findall(r'PhysicalSizeXUnit="([^"]+)"', xml)
        self.pixel_um = None
        if ps:
            v = float(ps[0])
            u = unit[0] if unit else 'µm'
            self.pixel_um = v / 1000 if u in ('nm',) or v > 50 else v     # some writers store nm without the unit
        self._lead = len(shp) - 3

    def region(self, c, y0, y1, x0, x1):
        idx = (0,) * self._lead + (c, slice(y0, y1), slice(x0, x1))
        return np.asarray(self.z[idx])

    def channel(self, c):
        return self.region(c, 0, self.shape[0], 0, self.shape[1])


class ZarrImage(Image):
    def __init__(self, path):
        import zarr
        self.path = Path(path)
        self.z = zarr.open(str(self.path), mode='r')
        a = dict(self.z.attrs)
        self.names = list(a.get('channel_names') or [c['name'] for c in a['channels']])
        self.shape = tuple(self.z.shape[1:])
        self.dtype = self.z.dtype
        self.pixel_um = a.get('um_per_px') or a.get('pixel_um') or a.get('mpp')
        self.attrs = a

    def region(self, c, y0, y1, x0, x1):
        return np.asarray(self.z[c, y0:y1, x0:x1])

    def channel(self, c):
        return np.asarray(self.z[c])


class SporaZarrImage(Image):
    """spora [data] OME-Zarr v0.5 (zarr v3): <dataset>/<modality>/<R>mpp/images/<tissue_id>.ome.zarr/0 = [C, H, W].
    Channel names from the omero labels. The pixel size comes only from the folder name: the zarr scale is 1.0.
    Channels that spora marks as absent for this tissue (<modality>/channels_per_tissue.parquet) or as failing QC
    (channels.parquet qc_pass) get the name 'EMPTY_<label>', so that markers.canonical drops them.
    (Corpus rows r21-r27, which replace the ImmunoAtlas rows.)"""

    def __init__(self, path):
        import zarr
        self.path = Path(path)
        g = json.loads((self.path / 'zarr.json').read_text())['attributes']['ome']
        labels = [c['label'] for c in g['omero']['channels']]
        self.z = zarr.open_array(str(self.path / '0'), mode='r')
        self.shape = tuple(self.z.shape[1:])
        self.dtype = self.z.dtype
        real = self.path.resolve()                      # corpus rows hold symlinks to the download tree
        m = re.search(r'/(\d+)_(\d+)mpp/images/', str(real))
        self.pixel_um = float(f'{m.group(1)}.{m.group(2)}') if m else None
        tissue = self.path.name[:-len('.ome.zarr')]
        mod_dir = real.parents[2]                       # <dataset>/<modality>
        drop = set()
        try:
            import pandas as pd
            ch = pd.read_parquet(mod_dir / 'channels.parquet')
            drop |= set(ch.loc[~ch['qc_pass'].astype(bool), 'channel_name'])
            pt = pd.read_parquet(mod_dir / 'channels_per_tissue.parquet')
            if tissue in pt.index:
                row = pt.loc[tissue]
                drop |= {c for c in pt.columns if not bool(row[c])}
        except FileNotFoundError:
            pass
        self.names = [f'EMPTY_{n}' if n in drop else n for n in labels]
        self.dropped = sorted(drop & set(labels))

    def region(self, c, y0, y1, x0, x1):
        return np.asarray(self.z[c, y0:y1, x0:x1])

    def channel(self, c):
        return np.asarray(self.z[c])

    def stack(self, y0=0, y1=None, x0=0, x1=None, channels=None):
        """One read for all channels: the chunks hold every channel, so a read per channel would decode each chunk
        C times."""
        y1 = self.shape[0] if y1 is None else y1
        x1 = self.shape[1] if x1 is None else x1
        a = np.asarray(self.z[:, y0:y1, x0:x1])
        return a if channels is None else a[list(channels)]


def open_image(path) -> Image:
    p = Path(path)
    s = p.name.lower()
    if s.endswith('.ome.zarr'):
        return SporaZarrImage(p)
    if s.endswith('.ims'):
        return ImsImage(p)
    if s.endswith(('.ome.tif', '.ome.tiff', '.tif', '.tiff', '.qptiff')):
        return OmeTiffImage(p)
    if s.endswith('.zarr'):
        return ZarrImage(p)
    raise ValueError(f'unknown image format: {p}')


def discover(row_dir) -> list:
    """Sample image files of one Table S1 row folder."""
    d = Path(row_dir)
    top = sorted(d.glob('*.ome.zarr'))             # spora cohort folder: images only, do not walk the chunk trees
    if top:
        return top
    out = sorted(d.rglob('*.ims'))
    out += sorted(p for p in d.rglob('*.ome.tif') if '/mask/' not in str(p))
    out += sorted(d.rglob('image.zarr'))
    return out
