package pt.ulisboa.fc.ppc.w1;

import org.openjdk.jmh.annotations.*;

import java.util.concurrent.ExecutionException;
import java.util.concurrent.ForkJoinPool;
import java.util.concurrent.TimeUnit;

/**
 * Versão paralela do W1: parallelStream().mapToLong(f).sum().
 *
 * Para controlar o número de threads (T) a stream é executada dentro de um
 * ForkJoinPool dedicado com paralelismo T: uma parallel stream iniciada a partir
 * de um worker de um ForkJoinPool usa esse pool em vez do commonPool.
 * Assim T é uma variável independente controlada, e não o valor por omissão do JVM.
 *
 * T varia em {1, 2, 4, 8} (8 = nº de threads de hardware do i7 quad-core com HT,
 * o mesmo que um parallelStream() "normal" usaria nessa máquina).
 * Para correr só um T: -p threads=8
 */
@BenchmarkMode(Mode.AverageTime)
@OutputTimeUnit(TimeUnit.MICROSECONDS)
@Warmup(iterations = 5, time = 1, timeUnit = TimeUnit.SECONDS)
@Measurement(iterations = 10, time = 1, timeUnit = TimeUnit.SECONDS)
@Fork(value = 3, jvmArgsAppend = {"-Xms4G", "-Xmx4G", "-XX:+UseG1GC"})
@State(Scope.Benchmark)
public class W1Parallel extends W1State {

    @Param({"1", "2", "4", "8"})
    public int threads;

    private ForkJoinPool pool;

    @Setup(Level.Trial)
    public void setupPool() {
        pool = new ForkJoinPool(threads);
    }

    @TearDown(Level.Trial)
    public void tearDownPool() {
        pool.shutdown();
    }

    @Benchmark
    public long parallel() throws ExecutionException, InterruptedException {
        return pool.submit(() -> data.parallelStream().mapToLong(mapper).sum()).get();
    }
}
