#!/bin/bash
# W1: 5 estruturas x 4 tamanhos x 2 cargas x (1 sequencial + 4 valores de T) = 200 configurações (~2h40).
set -e
cd "$(dirname "$0")"
mkdir -p results
# -prof gc: mede também a taxa de alocação (MB/s)
java -jar target/benchmarks.jar "W1" -prof gc \
     -rf json -rff results/w1.json 2>&1 | tee results/w1.log
echo
echo "OK: resultados em results/w1.json"
