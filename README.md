# PPC Final: How Data Structure Complexity Affects Java Parallelization Overhead

Estudo empírico (JMH) do overhead de paralelização em coleções Java.
Autor: Wesley Augusto (fc66398). Programação Paralela e Concorrente 2026/2027, FCUL.

## Workloads

**W1, map-reduce paralelo** (`pt.ulisboa.fc.ppc.w1`)
- Estruturas: ArrayList, ArrayDeque, HashSet, TreeSet, LinkedList
- N ∈ {10³, 10⁴, 10⁵, 10⁶} inteiros distintos (seed 42)
- Q_low (SplitMix64, memory-bound) / Q_high (SHA-256, CPU-bound)
- Sequencial (`stream()`) vs paralelo (`parallelStream()` num `ForkJoinPool(T)`), T ∈ {1, 2, 4, 8}
- 200 configurações

**W2, mutação concorrente** (`pt.ulisboa.fc.ppc.w2`)
- 80% leituras / 20% escritas, T ∈ {1, 2, 4, 8} threads partilhando a mesma coleção
- Pares lock global vs concorrente:
  - `synchronizedSet(HashSet)` vs `ConcurrentHashMap.newKeySet()`
  - `synchronizedSortedSet(TreeSet)` vs `ConcurrentSkipListSet`
  - `synchronizedList(ArrayList)` vs `CopyOnWriteArrayList`
- N ∈ {10⁴, 10⁵}; métrica: throughput agregado (ops/ms)
- 48 configurações

Todas as configurações: 3 forks × (5 warm-up + 10 medições de 1 s) = 30 amostras.
JVM: `-Xms4G -Xmx4G -XX:+UseG1GC`.

## Requisitos
- JDK 21 (Temurin 21.0.5 usado no estudo)
- Maven (ou o Maven incluído no IntelliJ)
- Python 3.9+ com `pip install -r analysis/requirements.txt`

## Reproduzir

```bash
mvn clean package                         # gera target/benchmarks.jar
./run_smoke.sh                            # teste rápido (~3 min)
caffeinate -i ./run_all.sh                # W1 + W2 (~3h20); em Linux, sem caffeinate
python3 analysis/analyze.py results/w1.json
python3 analysis/analyze_w2.py results/
```

## Estrutura

```
src/main/java/pt/ulisboa/fc/ppc/w1/   W1State, W1Sequential, W1Parallel
src/main/java/pt/ulisboa/fc/ppc/w2/   W2Mutation
run_*.sh                              scripts de execução
analysis/                             estatística e figuras
results/                              JSON do JMH, env.txt, summary*.csv
paper/                                paper final (LaTeX), figuras e tabelas geradas
```
