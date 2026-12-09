#!/bin/bash
# CentiGraph pretraining, end to end, from segmented public data to the 250-epoch model.
#   corpus (cell shards, image stores, slots) -> SimCLR image encoder (200k steps, 1 GPU) -> frozen CNN features
#   -> graph pretraining, 250 epochs with DDP.
# Every step skips outputs that already exist, so the script can be re-run after an interruption.
#
# Layout (CENTIGRAPH_ROOT, default: the folder above this repository):
#   data/raw     pretraining sources (scripts/download_raw.py, configs/raw_files.tsv; spora cohorts under data/raw/spora_<name>)
#   data/seg     segmentations (scripts/segment_all.py: Cellpose-SAM; scripts/spora_mask_cells.py: spora's own masks)
#   data/corpus  processed corpus (written here)
#   results/     image encoder and graph model (written here)
# Env: PYTHON (default python), NGPU (default 4), WORKERS (default 12), BUILD_PROCS (default 32).
set -e
REPO=$(cd "$(dirname "$0")/.." && pwd)
export CENTIGRAPH_ROOT=${CENTIGRAPH_ROOT:-$(dirname "$REPO")}
export CENTIGRAPH_CORPUS=${CENTIGRAPH_CORPUS:-$CENTIGRAPH_ROOT/data/corpus} PYTHONPATH=$REPO/src${PYTHONPATH:+:$PYTHONPATH}
PY=${PYTHON:-python}; NGPU=${NGPU:-4}; W=${WORKERS:-12}; BP=${BUILD_PROCS:-32}
C=$CENTIGRAPH_CORPUS; RES=$CENTIGRAPH_ROOT/results; VOCAB=$REPO/configs/vocab.tsv
cd $REPO
log() { echo "$(date -Is) $*"; }

# 1. corpus. configs/rows_resolved.json and configs/vocab.tsv are the released ones; `build_all.py resolve` and
#    `build_all.py vocab` rebuild them from the segmentations.
$PY scripts/build_all.py cells --procs $BP | tail -2
$PY scripts/build_all.py images --procs $BP | tail -2
$PY scripts/tile_images.py $C
$PY scripts/build_all.py slots --procs $BP | tail -1
V=$(grep -vc '^#' $VOCAB)

# 2. SimCLR image encoder on one GPU (4-GPU DDP is slower: SyncBatchNorm on 64 crops per GPU).
ENC=$RES/image_encoder
if [ ! -f $ENC/TRAIN_DONE ]; then
  log "SimCLR image encoder, $V channels"
  CUDA_VISIBLE_DEVICES=0 $PY -m centigraph.pretrain_image_encoder --corpus $C --out $ENC --channels $V --workers $W
fi

# 3. frozen crop / tile features, one process per GPU
log "feature extraction"
mapfile -t DIRS < <(ls -d $C/*/*/ | sed 's:/$::')
for ((g = 0; g < NGPU; g++)); do
  part=(); for i in "${!DIRS[@]}"; do [ $((i % NGPU)) = $g ] && part+=("${DIRS[$i]}"); done
  CUDA_VISIBLE_DEVICES=$g $PY -m centigraph.extract_features $ENC/ckpt/step_200000.pt "${part[@]}" --workers $W &
done
wait

# 4. graph pretraining: 250 epochs, one epoch = cells / 80 focal cells (the patch count of KRONOS' corpus definition),
#    global batch 2,048 (DDP, 512 per GPU on 4 GPUs).
CELLS=$($PY -c "import json,glob; print(sum(json.load(open(f))['n_cells'] for f in glob.glob('$C/*/*/meta.json')))")
STEPS=$(( (CELLS / 80 * 250 + 2047) / 2048 ))
log "250 epochs: $CELLS cells -> $STEPS steps at global batch 2048"
if [ ! -f $RES/centigraph/TRAIN_DONE ]; then
  torchrun --standalone --nproc_per_node $NGPU -m centigraph.train --corpus $C --out $RES/centigraph --seed 17 \
     --batch 2048 --steps $STEPS --workers $W --ckpt_every 20000
fi
log DONE
