#!/bin/bash
# spora-bench cell_probe benchmark: the 9 cohorts' test splits (none of them is in the pretraining corpus).
#   prepare  cell tables and per-image inputs from a spora download (SPORA_ROOT, default data/raw/spora)
#   embed    CentiGraph embeddings (GPU) and the measured-marker control (CPU)
#   score    scIB (bio conservation, batch correction; batch = patient), scGraph (reference: measured markers),
#            spatial-neighbour overlap@8; every representation in EMB_DIR is scored on the same cells
# Other representations (for example KRONOS, through spora-bench's KRONOS wrapper) can be compared by writing
# <rep>.npz (emb [n, d], fov, cell) next to centigraph.npz before `score`.
#   bash scripts/evaluate_spora_bench.sh prepare|embed|score|all [COHORT ...]
# Env: CKPT, IMAGE_ENCODER (the released weights), PYTHON (training env), EVAL_PYTHON (env from envs/make_eval_env.sh),
#      GPU (default 0), OUT (default results/eval).
set -e
REPO=$(cd "$(dirname "$0")/.." && pwd)
export CENTIGRAPH_ROOT=${CENTIGRAPH_ROOT:-$(dirname "$REPO")} PYTHONPATH=$REPO/src${PYTHONPATH:+:$PYTHONPATH}
PY=${PYTHON:-python}; EPY=${EVAL_PYTHON:-python}; GPU=${GPU:-0}
P=$CENTIGRAPH_ROOT/data/eval_prepared; R=${OUT:-$CENTIGRAPH_ROOT/results/eval}
VOCAB=$REPO/configs/vocab.tsv
mode=${1:-all}; shift || true
COHORTS=${*:-cords2023cancer cords2024cancer danenberg2022breast hoch2022multiplexed meyer2025stratification \
moldoveanu2022spatially phillips2021immune rigamonti2024integrating schulz2024immucan}
cd $REPO

prepare() { for c in $COHORTS; do
  [ -f $P/sb_$c/cells.parquet ] || $PY -m centigraph.eval_spora $c $P/sb_$c
done; }

embed() { for c in $COHORTS; do
  d=sb_$c; E=$R/$d/emb; mkdir -p $E
  [ -f $E/centigraph.npz ] || CUDA_VISIBLE_DEVICES=$GPU $PY -m centigraph.evaluate embed $P/$d $E/centigraph.npz \
      --ckpt ${CKPT:?set CKPT} --image_encoder ${IMAGE_ENCODER:?set IMAGE_ENCODER} --vocab $VOCAB --device cuda:0
  if [ ! -f $E/markers.npz ]; then
    if [ $c = moldoveanu2022spatially ]; then $PY scripts/controls_common.py $P/$d $E   # two panels: common markers
    else $PY -m centigraph.evaluate controls $P/$d $E; fi
  fi
done; }

score() { for c in $COHORTS; do
  d=sb_$c; E=$R/$d/emb; em=""
  for f in $E/*.npz; do n=$(basename $f .npz); em="$em --emb $n=$f"; done
  SC="-m centigraph.evaluate score"; [ $c = moldoveanu2022spatially ] && SC=scripts/score_common.py
  $EPY $SC $P/$d $R/$d/score $em --reference markers --batch batch --unit fov
done; }

case $mode in
  prepare) prepare ;; embed) embed ;; score) score ;;
  all) prepare; embed; score ;;
  *) echo "usage: $0 prepare|embed|score|all [COHORT ...]"; exit 1 ;;
esac
