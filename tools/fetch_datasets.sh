#!/usr/bin/env bash
# Download the SNAP graphs used in the study into data/raw/.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/raw && cd data/raw
base=https://snap.stanford.edu/data
for f in email-EuAll.txt.gz wiki-Talk.txt.gz as-skitter.txt.gz roadNet-CA.txt.gz soc-LiveJournal1.txt.gz; do
    [ -s "$f" ] || curl -fsSL -o "$f" "$base/$f"
    echo "ok $f"
done
