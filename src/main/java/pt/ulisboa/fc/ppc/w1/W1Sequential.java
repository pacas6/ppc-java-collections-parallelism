package pt.ulisboa.fc.ppc.w1;

import org.openjdk.jmh.annotations.*;

import java.util.concurrent.TimeUnit;

/**
 * Baseline sequencial do W1: stream().mapToLong(f).sum().
 * O valor devolvido é consumido pelo JMH (evita dead-code elimination).
 */
@BenchmarkMode(Mode.AverageTime)
@OutputTimeUnit(TimeUnit.MICROSECONDS)
@Warmup(iterations = 5, time = 1, timeUnit = TimeUnit.SECONDS)
@Measurement(iterations = 10, time = 1, timeUnit = TimeUnit.SECONDS)
@Fork(value = 3, jvmArgsAppend = {"-Xms4G", "-Xmx4G", "-XX:+UseG1GC"})
@State(Scope.Benchmark)
public class W1Sequential extends W1State {

    @Benchmark
    public long sequential() {
        return data.stream().mapToLong(mapper).sum();
    }
}
