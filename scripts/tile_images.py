"""Write the tiled copy image_t64.npy (src/centigraph/tiled.py) next to every image.npy of a corpus, for the SimCLR loader.
  python scripts/tile_images.py CORPUS [--procs 16]
Skips samples that already have it; writes CORPUS/TILED_DONE when all have it.
"""
import argparse, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from centigraph import tiled


def one(d):
    if (d / tiled.NAME).exists():
        return d, 'exists', 0
    t0 = time.time()
    tiled.to_tiled(d / 'image.npy', d / tiled.NAME)
    return d, 'ok', round(time.time() - t0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('corpus')
    ap.add_argument('--procs', type=int, default=16)
    a = ap.parse_args()
    ds = sorted((p.parent for p in Path(a.corpus).glob('*/*/image.npy')), key=lambda d: -(d / 'image.npy').stat().st_size)
    print(len(ds), 'samples', flush=True)
    with ProcessPoolExecutor(a.procs) as ex:
        for i, (d, s, sec) in enumerate(ex.map(one, ds)):
            print(i + 1, d.parent.name, d.name, s, sec, flush=True)
    if all((d / tiled.NAME).exists() for d in ds):
        (Path(a.corpus) / 'TILED_DONE').write_text(time.strftime('%Y-%m-%dT%H:%M:%S') + '\n')
        print('TILED_DONE', flush=True)


if __name__ == '__main__':
    main()
