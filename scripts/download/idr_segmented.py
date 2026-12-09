"""Segmented parallel download of the IDR rows still incomplete in configs/raw_files.tsv (ftp.ebi.ac.uk over HTTPS).

Measured in 2026-11: one HTTPS stream from EBI gives about 1.5 MB/s, and streams add up linearly. So a
single stream per file (download_raw.py) leaves the largest CellDive files (up to 37 GB) at about 7 h each. Here every
missing byte range is split into SEG-sized segments. Each segment is fetched with an HTTP Range request into
<file>.parts/<start>, and a file is assembled (parts appended in order to the existing prefix) once all its segments
are complete. The final size is checked against the manifest; download_raw.py --verify and segment_all.py see the
file as complete only then. Resumable: complete segments are kept and partial segments continue.

  python scripts/download/idr_segmented.py [--conns 64] [--seg-mb 1024]
"""
import argparse
import os
import shutil
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
ROOT = Path(os.environ.get('CENTIGRAPH_ROOT', REPO.parent))
RAW = ROOT / 'data/raw'
lock = threading.Lock()


def log(d, msg):
    with lock, open(RAW / d / '_download.log', 'a') as f:
        f.write(f'{time.strftime("%Y-%m-%dT%H:%M:%S")} {msg}\n')


def size(p):
    return p.stat().st_size if p.exists() else 0


def todo():
    out = []
    for line in (REPO / 'configs/raw_files.tsv').read_text().splitlines():
        if line.startswith('#') or 'ftp.ebi.ac.uk' not in line:
            continue
        d, url, rel, b = line.split('\t')
        if size(RAW / d / rel) != int(b):
            out.append((d, url, rel, int(b)))
    return out


def fetch_segment(url, part, start, end):
    """Bytes [start, end] (inclusive) into part, continuing a partial part."""
    want = end - start + 1
    for attempt in range(30):
        have = size(part)
        if have == want:
            return True
        if have > want:
            part.unlink(); have = 0
        with open(part, 'ab') as out:
            subprocess.run(['curl', '-sS', '-L', '--connect-timeout', '60', '--speed-limit', '20000', '--speed-time', '120',
                            '-r', f'{start + have}-{end}', url], stdout=out, stderr=subprocess.DEVNULL)
        if size(part) == want:
            return True
        time.sleep(min(300, 10 * (attempt + 1)))
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--conns', type=int, default=64)
    ap.add_argument('--seg-mb', type=int, default=1024)
    a = ap.parse_args()
    seg = a.seg_mb << 20
    files = todo()
    jobs, plan = [], {}
    for d, url, rel, b in files:
        f = RAW / d / rel
        pdir = f.with_name(f.name + '.parts'); pdir.mkdir(parents=True, exist_ok=True)
        base = size(f)                                   # prefix written by download_raw.py (single stream)
        segs = [(s, min(b, s + seg) - 1) for s in range(base, b, seg)]
        plan[(d, rel)] = (f, pdir, base, b, segs)
        jobs += [(d, rel, url, pdir / f'{s:014d}', s, e) for s, e in segs]
    print(f'{len(files)} files, {len(jobs)} segments, {sum(b - size(RAW / d / r) for d, _, r, b in files) / 1e9:.1f} GB',
          flush=True)
    left = {k: len(v[4]) for k, v in plan.items()}

    def run(job):
        d, rel, url, part, s, e = job
        ok = fetch_segment(url, part, s, e)
        with lock:
            left[(d, rel)] -= 1
            last = left[(d, rel)] == 0
        if not ok:
            log(d, f'FAILED segment {rel} {s}-{e}')
        if last:
            assemble(d, rel)

    def assemble(d, rel):
        f, pdir, base, b, segs = plan[(d, rel)]
        if size(f) != base or any(size(pdir / f'{s:014d}') != e - s + 1 for s, e in segs):
            log(d, f'FAILED assemble {rel}: missing segments'); return
        with open(f, 'ab') as out:
            for s, _ in segs:
                with open(pdir / f'{s:014d}', 'rb') as src:
                    shutil.copyfileobj(src, out, 1 << 24)
        if size(f) == b:
            shutil.rmtree(pdir)
            log(d, f'done {rel} {b} (segmented)')
            print('done', rel, flush=True)
        else:
            log(d, f'FAILED assemble {rel}: size {size(f)} != {b}')

    # Interleave the files' segments so that every file progresses and small files finish first.
    order = sorted(jobs, key=lambda j: (j[4] - plan[(j[0], j[1])][2]) // seg * 10 ** 12 + plan[(j[0], j[1])][3])
    with ThreadPoolExecutor(a.conns) as ex:
        list(ex.map(run, order))
    print('IDR_SEGMENTED_DONE', flush=True)


if __name__ == '__main__':
    main()
