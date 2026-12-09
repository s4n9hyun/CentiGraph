"""Download the spora TEST-split tissues of labelled cohorts for held-out evaluation (never used for pretraining):
native-resolution fluorescence images (no H&E) and spora's native-resolution cell instance masks, plus metadata tables.
Train-split tissues are never fetched here. Files go to data/raw/_spora_test/<name>/ (same relative layout; the leading underscore keeps segment_all.py away), not data/raw/spora/<name>/: spora_link.py refuses a cohort folder that holds test images, and the corpus must never see them. Uses the cached S3 listing (data/raw/spora/_listing_<name>.tsv).
  python spora_test_eval.py NAME... [--jobs 40] [--plan]"""
import re, sys
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, str(__import__('pathlib').Path(__file__).parent))
import spora_select as S
import pandas as pd
F = S.F
MAIN = F.ROOT

def select(name):
    items = S.listing(name)
    t = pd.read_parquet(F.ROOT / name / 'metadata/tissues.parquet')
    test = set(t.tissue_id[t.split == 'test']); train = set(t.tissue_id[t.split == 'train'])
    img = [it for it in items if '/images/' in it[0] and f'/{name}/he/' not in it[0] and '/segmentations/' not in it[0]]
    res = sorted({re.search(r'/(\d+_\d+)mpp/', k).group(1) for k, _, _ in img}, key=lambda r: float(r.replace('_', '.')))
    native = res[0]
    sel = []
    for it in items:
        m = re.search(r'([a-z0-9]+_[a-z]{8}_\d{4})', it[0].split('/')[-1] if '/instances/' in it[0] else it[0])
        tid = m.group(1) if m else None
        if tid in train: continue
        if tid in test and f'/{native}mpp/images/' in it[0] and f'/{name}/he/' not in it[0]: sel.append(it)
        elif tid in test and f'/segmentations/{native}mpp/cell_masks/instances/' in it[0]: sel.append(it)
    tids = {re.search(r'([a-z0-9]+_[a-z]{8}_\d{4})', k).group(1) for k, _, _ in sel}
    assert not tids & train
    print(f'{name}: native={native} test tissues with image={len(tids)} objects={len(sel)} GB={sum(b for _, b, _ in sel)/1e9:.1f}', flush=True)
    return sel

if __name__ == '__main__':
    a = sys.argv[1:]; jobs = 40
    if '--jobs' in a: i = a.index('--jobs'); jobs = int(a[i + 1]); del a[i:i + 2]
    plan = '--plan' in a; a = [x for x in a if x != '--plan']
    for n in a:
        sel = select(n)
        if plan: continue
        F.ROOT = MAIN.parent / '_spora_test'
        with ThreadPoolExecutor(jobs) as ex: res = list(ex.map(F.fetch, sel))
        bad = [r for r in res if not r[3].startswith('ok')]
        F.ROOT = MAIN
        with open(MAIN.parent / '_spora_test' / n / 'MANIFEST_test_eval.tsv', 'w') as f:
            f.write('key\tbytes\tetag\tcheck\n'); [f.write('\t'.join(map(str, r)) + '\n') for r in res]
        print(f'{n}: {len(res) - len(bad)} ok, {len(bad)} failed', flush=True)
