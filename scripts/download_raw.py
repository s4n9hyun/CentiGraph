"""Download the public pretraining sources listed in configs/raw_files.tsv (row_dir, url, rel_path, bytes) into
data/raw/<row_dir>/<rel_path>, resumably (curl -C -), with a few parallel streams per host.

Writes data/raw/<row_dir>/_filelist.tsv (url, rel_path, bytes; read by segment_all.py to tell complete files) and
appends progress to data/raw/<row_dir>/_download.log, ending with ALL_DONE when every file has its expected size.
Re-run to resume or to retry failures.  Sources: docs/data_sources.md (IDR idr0158, Zenodo 5244551, HuBMAP).

  python scripts/download_raw.py [--rows ROW ...] [--streams idr=4,zenodo=2,hubmap=3] [--verify]
"""
import argparse
import os
import subprocess
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlparse

REPO = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get('CENTIGRAPH_ROOT', REPO.parent))
RAW = ROOT / 'data/raw'
UA = 'Mozilla/5.0 (X11; Linux x86_64)'          # Zenodo and HuBMAP return 403 to curl's default user agent
HOST_KEY = {'ftp.ebi.ac.uk': 'idr', 'zenodo.org': 'zenodo', 'assets.hubmapconsortium.org': 'hubmap'}
lock = threading.Lock()


def manifest(rows=None):
    out = []
    for line in (REPO / 'configs/raw_files.tsv').read_text().splitlines():
        if line.startswith('#') or not line.strip():
            continue
        d, url, rel, b = line.split('\t')
        if rows and d not in rows:
            continue
        out.append((d, url, rel, int(b)))
    return out


def log(d, msg):
    with lock, open(RAW / d / '_download.log', 'a') as f:
        f.write(f'{time.strftime("%Y-%m-%dT%H:%M:%S")} {msg}\n')


def size(p):
    return p.stat().st_size if p.exists() else -1


def fetch(item):
    d, url, rel, b = item
    p = RAW / d / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    if size(p) == b:
        return True
    if size(p) > b:
        p.unlink()
    for attempt in range(1, 6):
        r = subprocess.run(['curl', '-sS', '-L', '-A', UA, '-C', '-', '--retry', '10', '--retry-delay', '30',
                            '--retry-all-errors', '--connect-timeout', '60', '--speed-limit', '100000',
                            '--speed-time', '300', '-o', str(p), url], capture_output=True, text=True)
        if size(p) == b:
            log(d, f'done {rel} {b}')
            return True
        log(d, f'retry{attempt} {rel} have={size(p)} want={b} rc={r.returncode} {r.stderr.strip()[-200:]}')
        time.sleep(60 * attempt)
    log(d, f'FAILED {rel}')
    return False


def finish_rows(items):
    by_row = defaultdict(list)
    for it in items:
        by_row[it[0]].append(it)
    bad = 0
    for d, its in sorted(by_row.items()):
        miss = [it for it in its if size(RAW / d / it[2]) != it[3]]
        bad += len(miss)
        got = sum(max(size(RAW / d / it[2]), 0) for it in its)
        print(f'{d}: files={len(its)} incomplete={len(miss)} GB={got / 1e9:.1f}/{sum(it[3] for it in its) / 1e9:.1f}')
        if not miss:
            log(d, 'ALL_DONE')
    print(f'TOTAL incomplete={bad}')
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rows', nargs='*')
    ap.add_argument('--streams', default='idr=4,zenodo=2,hubmap=3')
    ap.add_argument('--verify', action='store_true', help='only report completeness')
    a = ap.parse_args()
    items = manifest(a.rows)
    if a.verify:
        raise SystemExit(1 if finish_rows(items) else 0)
    for d in {it[0] for it in items}:
        (RAW / d).mkdir(parents=True, exist_ok=True)
        with open(RAW / d / '_filelist.tsv', 'w') as f:
            for it in items:
                if it[0] == d:
                    f.write(f'{it[1]}\t{it[2]}\t{it[3]}\n')
    streams = dict(kv.split('=') for kv in a.streams.split(','))
    by_host = defaultdict(list)
    for it in sorted(items, key=lambda it: it[3]):          # small files first: early rows become usable sooner
        by_host[HOST_KEY[urlparse(it[1]).hostname]].append(it)
    pools = [ThreadPoolExecutor(int(streams[h])) for h in by_host]
    futs = [pool.submit(fetch, it) for pool, (h, its) in zip(pools, by_host.items()) for it in its]
    for f in futs:
        f.result()
    raise SystemExit(1 if finish_rows(items) else 0)


if __name__ == '__main__':
    main()
