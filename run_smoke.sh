#!/bin/bash
# Teste rápido (~3 min): confirma que W1 e W2 funcionam antes da corrida a sério.
set -e
cd "$(dirname "$0")"
mkdir -p results/smoke
java -jar target/benchmarks.jar "W1" -f 1 -wi 1 -i 2 -w 1s -r 1s \
     -p n=1000 -p threads=2 -p structure=ArrayList,LinkedList \
     -rf json -rff results/smoke/w1.json
java -jar target/benchmarks.jar "W2" -f 1 -wi 1 -i 2 -w 1s -r 1s -t 2 \
     -p n=10000 -rf json -rff results/smoke/w2.json
echo
echo "OK: smoke test terminou (results/smoke/)."
