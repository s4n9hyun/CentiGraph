#!/bin/bash
# MAPS cHL CODEX / MIBI (Zenodo 10067010)
set -e
D=${CENTIGRAPH_ROOT:-$(cd "$(dirname "$0")/../../.." && pwd)}/data/eval/_zenodo10067010
mkdir -p $D && cd $D
for f in cHL_CODEX.zip cHL_2_MIBI.zip cHL_1_MIBI.zip Source_Data.zip; do
  curl -sS -L -A "Mozilla/5.0 (X11; Linux x86_64)" -C - --retry 10 --retry-all-errors -o $f "https://zenodo.org/records/10067010/files/$f?download=1" && echo "done $f"
done
echo CHL_DL_DONE
