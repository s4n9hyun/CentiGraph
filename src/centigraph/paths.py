"""Every location used by the code. CENTIGRAPH_ROOT overrides the project folder (default: the folder above the repo)."""
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
ROOT = Path(os.environ.get('CENTIGRAPH_ROOT', REPO.parent))
DATA = ROOT / 'data'
RAW = DATA / 'raw'            # public pretraining sources, one folder per Table S1 row
EVAL = DATA / 'eval'          # evaluation datasets (Schurch CRC, MAPS cHL CODEX/MIBI)
CORPUS = DATA / 'corpus'      # processed per-sample shards (cells, markers, graph, image features)
MODELS = ROOT / 'models'      # third-party code and weights (KRONOS)
RESULTS = ROOT / 'results'
KRONOS_CODE = MODELS / 'KRONOS'
KRONOS_WEIGHTS = MODELS / 'kronos_weights_e1c7d9aa'
