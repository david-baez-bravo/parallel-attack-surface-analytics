#!/usr/bin/env bash
# Convert downloaded SNAP files to binary CSR in data/.
set -e
cd "$(dirname "$0")/.."
C=tools/snap_to_csr; R=data/raw
zcat $R/email-EuAll.txt.gz      | $C data/email-EuAll.bin
zcat $R/wiki-Talk.txt.gz        | $C data/wiki-Talk.bin
zcat $R/as-skitter.txt.gz       | $C data/as-skitter.bin -u
zcat $R/as-skitter.txt.gz       | $C data/as-skitter_rand.bin -u -r 7
zcat $R/roadNet-CA.txt.gz       | $C data/roadNet-CA.bin -u
zcat $R/soc-LiveJournal1.txt.gz | $C data/soc-LiveJournal1.bin
zcat $R/soc-LiveJournal1.txt.gz | $C data/soc-LiveJournal1_rand.bin -r 7
