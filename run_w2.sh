#!/bin/bash
# W2: 6 estruturas x 2 tamanhos x T in {1,2,4,8} = 48 configurações (~40 min).
set -e
cd "$(dirname "$0")"
mkdir -p results
for T in 1 2 4 8; do
  echo "=== W2 com $T thread(s) ==="
  java -jar target/benchmarks.jar "W2" -t "$T" \
       -rf json -rff "results/w2_t${T}.json" 2>&1 | tee "results/w2_t${T}.log"
done
echo
echo "OK: resultados em results/w2_t{1,2,4,8}.json"
