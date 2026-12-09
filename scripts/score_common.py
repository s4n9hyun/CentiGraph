"""`centigraph.evaluate score` for a set whose FOVs have different marker panels (moldoveanu2022spatially): the scGraph
reference (measured-marker baseline, build_controls -> marker_table) uses the markers measured in every FOV, as
controls_common.py does for markers.npz; otherwise the unchanged centigraph.evaluate code.  usage: score_common.py ARGS..."""
import glob, sys
from pathlib import Path
import numpy as np
import centigraph.evaluate as ev

ds = sys.argv[1]
common = None
for f in sorted(glob.glob(str(Path(ds) / '*/cells.npz'))):
    z = np.load(f)
    if len(z['label_id']) == 0:
        continue
    s = {n for n in ev.npz_canonical(z) if n and n != ev.NUCLEAR}
    common = s if common is None else common & s
_orig = ev.marker_table


def marker_table(dataset_dir, fov, keep_nuclear=False, floored=False):
    m, use, xy = _orig(dataset_dir, fov, keep_nuclear, floored)
    k = [i for i, n in enumerate(use) if n in common]
    return m[:, k], [use[i] for i in k], xy


ev.marker_table = marker_table
print('common markers', len(common), flush=True)
ev.main(['score'] + sys.argv[1:])
