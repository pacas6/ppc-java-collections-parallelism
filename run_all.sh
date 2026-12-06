#!/bin/bash
# Corrida completa do paper final: W1 (~2h40) + W2 (~40 min). Total ~3h20.
# Correr com:  caffeinate -i ./run_all.sh
set -e
cd "$(dirname "$0")"
mkdir -p results

# Regista o ambiente (vai para a secção Experimental Setup)
{
  echo "date: $(date)"
  echo "cpu: $(sysctl -n machdep.cpu.brand_string 2>/dev/null || uname -p)"
  echo "cores: $(sysctl -n hw.physicalcpu 2>/dev/null) physical / $(sysctl -n hw.logicalcpu 2>/dev/null) logical"
  echo "mem: $(sysctl -n hw.memsize 2>/dev/null) bytes"
  sw_vers 2>/dev/null || uname -a
  echo "--- java -version"
  java -version 2>&1
  echo "--- power"
  pmset -g batt 2>/dev/null | head -1
} > results/env.txt
cat results/env.txt

START=$(date +%s)
./run_w1.sh
./run_w2.sh
END=$(date +%s)
echo "Duração total: $(( (END-START)/60 )) min" | tee -a results/env.txt
echo "OK: tudo terminado."
