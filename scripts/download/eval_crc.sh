#!/bin/bash
# Schurch et al. 2020 CRC CODEX (TCIA Faspex package, bestFocus images) and the Mendeley cell table.
# Needs IBM's free Aspera Transfer SDK (ascp) on PATH; tcia_faspex.py does the public-link OAuth and calls ascp.
set -e
S=$(cd "$(dirname "$0")" && pwd)
T=$S
C=${CENTIGRAPH_ROOT:-$S/../../..}/data/eval/schurch2020_crc_codex
mkdir -p $C/tables
curl -sS -L -C - -o $C/tables/CRC_clusters_neighborhoods_markers.csv \
  https://data.mendeley.com/public-files/datasets/mpjzbtfgfr/files/c24351b3-76d7-444f-9edf-0246356b0c78/file_downloaded
echo "416cc3926a7a900ce3b22a33be699535ca35ae85fca4585a8ba5dad6d7f3c677  $C/tables/CRC_clusters_neighborhoods_markers.csv" | sha256sum -c
for t in A B; do
  D=$C/images/CRC_TMA_$t/bestFocus; mkdir -p $D
  for try in 1 2 3; do
    RATE=300m python3 $T/tcia_faspex.py get $D @$T/crc_tma_${t}_bestfocus_paths.txt
    (cd $D && md5sum -c --quiet $T/crc_tma_${t}_bestfocus.md5) && break
  done
  cp $D/channelNames.txt $D/../channelNames.txt && echo "TMA $t ok"
done
echo CRC_DL_DONE
