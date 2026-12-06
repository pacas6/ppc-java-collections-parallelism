package pt.ulisboa.fc.ppc.w1;

import org.openjdk.jmh.annotations.*;

import java.nio.ByteBuffer;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.*;
import java.util.function.ToLongFunction;

/**
 * Estado partilhado pelos benchmarks do Workload W1 (Map-Reduce).
 *
 * Variáveis independentes (@Param):
 *   structure : família da coleção
 *   n         : tamanho do dataset
 *   workload  : custo por elemento (LOW = memory-bound bitwise, HIGH = CPU-bound SHA-256)
 *
 * Os dados são gerados com seed fixa (42), por isso cada fork vê exatamente
 * os mesmos elementos, pela mesma ordem de inserção.
 */
@State(Scope.Benchmark)
public abstract class W1State {

    public static final long SEED = 42L;

    @Param({"ArrayList", "LinkedList", "HashSet", "TreeSet", "ArrayDeque"})
    public String structure;

    @Param({"1000", "10000", "100000", "1000000"})
    public int n;

    @Param({"LOW", "HIGH"})
    public String workload;

    /** A coleção sob teste (só é lida durante o benchmark, nunca mutada). */
    public Collection<Integer> data;

    /** Função aplicada a cada elemento no passo "map". */
    public ToLongFunction<Integer> mapper;

    @Setup(Level.Trial)
    public void setupData() {
        List<Integer> values = distinctRandomInts(n, SEED);
        data = buildCollection(structure, values);
        mapper = switch (workload) {
            case "LOW" -> W1State::qLow;
            case "HIGH" -> W1State::qHigh;
            default -> throw new IllegalArgumentException("workload desconhecido: " + workload);
        };
        if (data.size() != n) {
            throw new IllegalStateException("Tamanho errado: " + data.size() + " != " + n);
        }
    }

    // ------------------------------------------------------------------ dados

    /** n inteiros distintos (necessário para os Sets terem tamanho n), seed fixa. */
    static List<Integer> distinctRandomInts(int n, long seed) {
        Random rnd = new Random(seed);
        LinkedHashSet<Integer> set = new LinkedHashSet<>(n * 2);
        while (set.size() < n) {
            set.add(rnd.nextInt());
        }
        return new ArrayList<>(set);
    }

    static Collection<Integer> buildCollection(String structure, List<Integer> values) {
        return switch (structure) {
            case "ArrayList" -> new ArrayList<>(values);
            case "LinkedList" -> new LinkedList<>(values);
            case "HashSet" -> new HashSet<>(values);
            case "TreeSet" -> new TreeSet<>(values);
            case "ArrayDeque" -> new ArrayDeque<>(values);
            default -> throw new IllegalArgumentException("estrutura desconhecida: " + structure);
        };
    }

    // -------------------------------------------------------------- workloads

    /**
     * Q_low: poucas operações aritméticas/bitwise por elemento (finalizador SplitMix64).
     * O custo é dominado pelo acesso à memória (percorrer a estrutura).
     */
    public static long qLow(Integer x) {
        long z = x * 0x9E3779B97F4A7C15L;
        z = (z ^ (z >>> 30)) * 0xBF58476D1CE4E5B9L;
        z = (z ^ (z >>> 27)) * 0x94D049BB133111EBL;
        return z ^ (z >>> 31);
    }

    private static final ThreadLocal<MessageDigest> SHA256 = ThreadLocal.withInitial(() -> {
        try {
            return MessageDigest.getInstance("SHA-256");
        } catch (NoSuchAlgorithmException e) {
            throw new IllegalStateException(e);
        }
    });

    /**
     * Q_high: hash SHA-256 dos 4 bytes do elemento. Custo dominado pela CPU.
     * Usa um MessageDigest por thread (MessageDigest não é thread-safe).
     */
    public static long qHigh(Integer x) {
        MessageDigest md = SHA256.get();
        byte[] in = {
                (byte) (x >>> 24), (byte) (x >>> 16), (byte) (x >>> 8), (byte) (int) x
        };
        byte[] out = md.digest(in); // digest() faz reset automaticamente
        return ByteBuffer.wrap(out).getLong();
    }
}
