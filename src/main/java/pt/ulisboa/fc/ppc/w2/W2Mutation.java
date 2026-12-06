package pt.ulisboa.fc.ppc.w2;

import org.openjdk.jmh.annotations.*;
import org.openjdk.jmh.infra.ThreadParams;

import java.util.*;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.ConcurrentSkipListSet;
import java.util.concurrent.CopyOnWriteArrayList;
import java.util.concurrent.TimeUnit;

/**
 * Workload W2: mutação concorrente (80% leituras / 20% escritas) em coleções thread-safe.
 *
 * Três pares "lock global" vs "concorrente" (nunca se comparam coleções não thread-safe,
 * seguindo Oliveira et al. MSR'19 e Pinto et al. ICSME'16):
 *
 *   SyncHashSet      = Collections.synchronizedSet(new HashSet<>())        vs  ConcurrentHashSet    = ConcurrentHashMap.newKeySet()
 *   SyncTreeSet      = Collections.synchronizedSortedSet(new TreeSet<>())  vs  ConcurrentSkipListSet
 *   SyncArrayList    = Collections.synchronizedList(new ArrayList<>())     vs  CopyOnWriteArrayList
 *
 * Operações:
 *   Sets  : leitura = contains(k); escrita = add(k) ou remove(k) (50/50), k uniforme em [0, 2n).
 *           Começa com n chaves, por isso o tamanho fica, em média, constante em n.
 *   Lists : leitura = get(i); escrita = set(i, v), i uniforme em [0, n). Tamanho constante.
 *
 * Nº de threads (T) é dado na linha de comandos: -t 1, -t 2, -t 4, -t 8 (ver run_w2.sh).
 * Todas as threads partilham a mesma coleção (Scope.Benchmark).
 * Métrica: throughput agregado (ops/ms) de todas as threads.
 * A coleção é reconstruída no início de cada iteração (fora do tempo medido),
 * para cada iteração começar do mesmo estado.
 */
@BenchmarkMode(Mode.Throughput)
@OutputTimeUnit(TimeUnit.MILLISECONDS)
@Warmup(iterations = 5, time = 1, timeUnit = TimeUnit.SECONDS)
@Measurement(iterations = 10, time = 1, timeUnit = TimeUnit.SECONDS)
@Fork(value = 3, jvmArgsAppend = {"-Xms4G", "-Xmx4G", "-XX:+UseG1GC"})
@State(Scope.Benchmark)
public class W2Mutation {

    public static final long SEED = 42L;

    @Param({"SyncHashSet", "ConcurrentHashSet",
            "SyncTreeSet", "ConcurrentSkipListSet",
            "SyncArrayList", "CopyOnWriteArrayList"})
    public String structure;

    @Param({"10000", "100000"})
    public int n;

    /** Percentagem de escritas (o resto são leituras). */
    @Param({"20"})
    public int writePercent;

    /** Interface mínima comum para sets e listas. */
    interface Target {
        boolean read(int k);

        boolean write(int k, boolean insert);

        int keySpace();

        int size();
    }

    private Target target;

    @Setup(Level.Iteration)
    public void build() {
        target = switch (structure) {
            case "SyncHashSet" -> setTarget(Collections.synchronizedSet(new HashSet<>(n * 2)));
            case "ConcurrentHashSet" -> setTarget(ConcurrentHashMap.newKeySet(n * 2));
            case "SyncTreeSet" -> setTarget(Collections.synchronizedSortedSet(new TreeSet<>()));
            case "ConcurrentSkipListSet" -> setTarget(new ConcurrentSkipListSet<>());
            case "SyncArrayList" -> listTarget(Collections.synchronizedList(new ArrayList<>(initialList())));
            case "CopyOnWriteArrayList" -> listTarget(new CopyOnWriteArrayList<>(initialList()));
            default -> throw new IllegalArgumentException("estrutura desconhecida: " + structure);
        };
        if (target.size() != n) {
            throw new IllegalStateException("Tamanho inicial errado: " + target.size() + " != " + n);
        }
    }

    /** n chaves distintas escolhidas de [0, 2n), seed fixa. */
    private List<Integer> initialKeys() {
        List<Integer> all = new ArrayList<>(2 * n);
        for (int i = 0; i < 2 * n; i++) all.add(i);
        Collections.shuffle(all, new Random(SEED));
        return all.subList(0, n);
    }

    private List<Integer> initialList() {
        List<Integer> l = new ArrayList<>(n);
        for (int i = 0; i < n; i++) l.add(i);
        return l;
    }

    private Target setTarget(Set<Integer> set) {
        set.addAll(initialKeys());
        final int space = 2 * n;
        return new Target() {
            public boolean read(int k) { return set.contains(k); }
            public boolean write(int k, boolean insert) { return insert ? set.add(k) : set.remove(k); }
            public int keySpace() { return space; }
            public int size() { return set.size(); }
        };
    }

    private Target listTarget(List<Integer> list) {
        final int space = n;
        return new Target() {
            public boolean read(int i) { return list.get(i) != null; }
            public boolean write(int i, boolean insert) { return list.set(i, i) != null; }
            public int keySpace() { return space; }
            public int size() { return list.size(); }
        };
    }

    /** Gerador aleatório por thread, com seed derivada do índice da thread (reprodutível). */
    @State(Scope.Thread)
    public static class ThreadRng {
        public SplittableRandom rnd;

        @Setup(Level.Trial)
        public void setup(ThreadParams tp) {
            rnd = new SplittableRandom(SEED + tp.getThreadIndex());
        }
    }

    @Benchmark
    public boolean mixed(ThreadRng r) {
        int k = r.rnd.nextInt(target.keySpace());
        if (r.rnd.nextInt(100) < writePercent) {
            return target.write(k, r.rnd.nextBoolean());
        }
        return target.read(k);
    }
}
