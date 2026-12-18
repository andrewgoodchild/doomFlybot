#!/bin/bash
# F0: download the three MaleCNS v1.0 flat files (CC BY 4.0) to ext/data/malecns_v1 and record their hashes.
#     pueue add -g flybot -l f0-fetch -w "$PWD" -- nice -n 10 bash flybot/fetch.sh
set -euo pipefail
# ext/ may be a symlink to another drive; if that drive is missing, mkdir fails and the script stops.
BASE=https://storage.googleapis.com/flyem-male-cns/v1.0/connectome-data/flat-connectome
OUT=ext/data/malecns_v1
mkdir -p "$OUT"
for f in body-annotations-male-cns-v1.0-minconf-0.5.feather \
         body-neurotransmitters-male-cns-v1.0.feather \
         connectome-weights-male-cns-v1.0-minconf-0.5.feather; do
    curl -fL --retry 5 --retry-delay 10 -C - -o "$OUT/$f" "$BASE/$f"
done
(cd "$OUT" && shasum -a 256 *.feather | tee SHA256SUMS && ls -l *.feather)
