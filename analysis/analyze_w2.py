#!/usr/bin/env python3
"""
Análise estatística dos resultados JMH do Workload W2 (mutação concorrente, 80/20).

Uso:
    python3 analysis/analyze_w2.py results/

Lê results/w2_t1.json, w2_t2.json, w2_t4.json, w2_t8.json e produz:
    results/summary_w2.csv              -> throughput por (estrutura, N, T)
    results/summary_w2_pairs.csv        -> lock global vs concorrente por (par, N, T)
    paper/figures/w2_throughput.pdf     -> throughput vs T (log), um painel por N
    paper/generated/table_w2.tex        -> comparação dos pares a T máximo

Métrica: throughput agregado (ops/ms), maior é melhor.
Comparação: Mann-Whitney U bilateral (Holm) + Cliff's delta, 30 amostras por lado.
Escalabilidade: throughput(T) / throughput(T=1) da mesma estrutura.
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze import cliffs_delta, delta_magnitude, holm, shapiro_p, style_axes  # noqa: E402

PAIRS = [
    ("Hash", "SyncHashSet", "ConcurrentHashSet"),
    ("Tree", "SyncTreeSet", "ConcurrentSkipListSet"),
    ("List", "SyncArrayList", "CopyOnWriteArrayList"),
]
PAIR_COLOR = {"Hash": "#1baf7a", "Tree": "#eda100", "List": "#2a78d6"}
LABEL = {
    "SyncHashSet": "sync(HashSet)", "ConcurrentHashSet": "CHM.newKeySet",
    "SyncTreeSet": "sync(TreeSet)", "ConcurrentSkipListSet": "ConcurrentSkipListSet",
    "SyncArrayList": "sync(ArrayList)", "CopyOnWriteArrayList": "CopyOnWriteArrayList",
}
RNG = np.random.default_rng(42)
CV_LIMIT = 0.5  # configurações com coeficiente de variação > 50% são marcadas como instáveis


def load(results_dir):
    files = sorted(glob.glob(os.path.join(results_dir, "w2_t*.json")))
    if not files:
        sys.exit(f"Nenhum w2_t*.json em {results_dir}")
    rows = []
    for path in files:
        with open(path) as f:
            for r in json.load(f):
                samples = [x for fork in r["primaryMetric"]["rawData"] for x in fork]
                rows.append({
                    "structure": r["params"]["structure"],
                    "n": int(r["params"]["n"]),
                    "threads": int(r["threads"]),
                    "unit": r["primaryMetric"]["scoreUnit"],
                    "samples": np.array(samples, dtype=float),
                })
    return rows


def bootstrap_ratio_ci(a, b, reps=2000):
    """IC 95% de mediana(a)/mediana(b)."""
    sa = RNG.choice(a, size=(reps, len(a)), replace=True)
    sb = RNG.choice(b, size=(reps, len(b)), replace=True)
    r = np.median(sa, axis=1) / np.median(sb, axis=1)
    return float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))


def summarize(rows):
    idx = {(r["structure"], r["n"], r["threads"]): r for r in rows}
    per = []
    for (st, n, t), r in sorted(idx.items()):
        base = idx.get((st, n, 1))
        med = float(np.median(r["samples"]))
        per.append({
            "structure": st, "n": n, "threads": t, "samples": len(r["samples"]),
            "median_ops_ms": med,
            "iqr_ops_ms": float(np.subtract(*np.percentile(r["samples"], [75, 25]))),
            "scaling_vs_t1": med / float(np.median(base["samples"])) if base else np.nan,
            "cv": float(np.std(r["samples"], ddof=1) / np.mean(r["samples"])),
            "min_ops_ms": float(np.min(r["samples"])), "max_ops_ms": float(np.max(r["samples"])),
            "shapiro_p": shapiro_p(r["samples"]),
        })
    per = pd.DataFrame(per)
    per["unstable"] = per["cv"] > CV_LIMIT
    unstable = set(zip(per.loc[per["unstable"], "structure"], per.loc[per["unstable"], "n"],
                       per.loc[per["unstable"], "threads"]))

    pairs = []
    for name, sync, conc in PAIRS:
        for (st, n, t), r in idx.items():
            if st != conc or (sync, n, t) not in idx:
                continue
            a, b = idx[(conc, n, t)]["samples"], idx[(sync, n, t)]["samples"]
            lo, hi = bootstrap_ratio_ci(a, b)
            d = cliffs_delta(a, b)
            pairs.append({
                "pair": name, "sync": sync, "concurrent": conc, "n": n, "threads": t,
                "sync_median_ops_ms": float(np.median(b)), "conc_median_ops_ms": float(np.median(a)),
                "ratio_conc_over_sync": float(np.median(a) / np.median(b)),
                "ratio_ci_lo": lo, "ratio_ci_hi": hi,
                "mwu_p": float(stats.mannwhitneyu(a, b, alternative="two-sided").pvalue),
                "cliffs_delta": d, "delta_magnitude": delta_magnitude(d),
                "unstable": (conc, n, t) in unstable or (sync, n, t) in unstable,
            })
    pairs = pd.DataFrame(pairs)
    if not pairs.empty:
        pairs["mwu_p_holm"] = holm(pairs["mwu_p"].values)
        pairs = pairs.sort_values(["pair", "n", "threads"]).reset_index(drop=True)
    return per, pairs


def plot_throughput(per, path):
    ns = sorted(per["n"].unique())
    ts = sorted(per["threads"].unique())
    fig, axes = plt.subplots(1, len(ns), figsize=(3.4, 2.1), sharey=True, squeeze=False)
    axes = axes[0]
    for ax, n in zip(axes, ns):
        for name, sync, conc in PAIRS:
            for st, ls, mfc in ((conc, "-", None), (sync, "--", "white")):
                s_all = per[(per["structure"] == st) & (per["n"] == n)].sort_values("threads")
                if s_all.empty:
                    continue
                s = s_all[~s_all["unstable"]]
                bad = s_all[s_all["unstable"]]
                ax.plot(s["threads"], s["median_ops_ms"], color=PAIR_COLOR[name], linestyle=ls,
                        marker="o", markersize=3.5, linewidth=1.2,
                        markerfacecolor=mfc if mfc else PAIR_COLOR[name],
                        markeredgecolor=PAIR_COLOR[name], label=LABEL[st])
                if not bad.empty:
                    ax.plot(bad["threads"], bad["median_ops_ms"], linestyle="none", marker="x",
                            markersize=4, color="#8a8984")
        ax.axvline(4, color="#e4e3df", linewidth=0.8)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xticks(ts)
        ax.set_xticklabels([str(t) for t in ts])
        ax.set_title(f"$N$ = {n:,}", fontsize=7, color="#2b2a27")
        ax.set_xlabel("Threads $T$", fontsize=7, color="#55544f")
        style_axes(ax)
    axes[0].set_ylabel("Throughput (ops/ms)", fontsize=7, color="#55544f")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=5.5, frameon=False,
               bbox_to_anchor=(0.5, -0.1), handlelength=2.0, columnspacing=0.8)
    fig.tight_layout(rect=(0, 0.16, 1, 1))
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def fmt_p(p):
    return r"$<$0.001" if p < 0.001 else f"{p:.3f}"


def latex_table(pairs, per, path):
    t_max = int(pairs["threads"].max())
    d = pairs[pairs["threads"] == t_max]
    lines = [
        r"\begin{table}[t]",
        r"\caption{W2 (80\% reads / 20\% writes), $T=" + str(t_max) + r"$: median throughput (ops/ms) of the "
        r"global-lock wrapper vs.\ the concurrent structure, ratio with 95\% bootstrap CI, Mann-Whitney U "
        r"$p$ (Holm) and Cliff's $\delta$ ($\delta>0$: concurrent faster). Last column: scaling of the "
        r"concurrent structure from $T{=}1$ to $T{=}" + str(t_max) + r"$. $^\dagger$See Section~\ref{sec:threats}.}",
        r"\label{tab:w2}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{2.5pt}",
        r"\begin{tabular}{lrrrrrrr}",
        r"\toprule",
        r"Pair & $N$ & sync & conc. & ratio [95\% CI] & $p_{\mathrm{Holm}}$ & $\delta$ & scal. \\",
        r"\midrule",
    ]
    for _, r in d.iterrows():
        sc = per[(per["structure"] == r["concurrent"]) & (per["n"] == r["n"]) &
                 (per["threads"] == t_max)]["scaling_vs_t1"]
        sc = f"{sc.iloc[0]:.2f}" if not sc.empty else "--"
        if r["unstable"]:
            lines.append(
                f"{r['pair']}$^\\dagger$ & $10^{{{int(round(np.log10(r['n'])))}}}$ & "
                f"\\multicolumn{{6}}{{l}}{{unstable samples (CV$>$50\\%), excluded}} \\\\")
            continue
        lines.append(
            f"{r['pair']} & $10^{{{int(round(np.log10(r['n'])))}}}$ & {r['sync_median_ops_ms']:,.0f} & "
            f"{r['conc_median_ops_ms']:,.0f} & {r['ratio_conc_over_sync']:.2f} "
            f"[{r['ratio_ci_lo']:.2f}, {r['ratio_ci_hi']:.2f}] & {fmt_p(r['mwu_p_holm'])} & "
            f"{r['cliffs_delta']:+.2f} & {sc} \\\\".replace(",", "{,}")
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def main():
    results_dir = sys.argv[1] if len(sys.argv) > 1 else "results"
    rows = load(results_dir)
    per, pairs = summarize(rows)

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    fig_dir = os.path.join(root, "paper", "figures")
    gen_dir = os.path.join(root, "paper", "generated")
    for d in (os.path.join(root, "results"), fig_dir, gen_dir):
        os.makedirs(d, exist_ok=True)

    per.to_csv(os.path.join(root, "results", "summary_w2.csv"), index=False, float_format="%.6g")
    pairs.to_csv(os.path.join(root, "results", "summary_w2_pairs.csv"), index=False, float_format="%.6g")
    plot_throughput(per, os.path.join(fig_dir, "w2_throughput.pdf"))
    latex_table(pairs, per, os.path.join(gen_dir, "table_w2.tex"))

    pd.set_option("display.width", 220)
    print("=== W2: throughput mediano (ops/ms) e escalabilidade vs T=1 ===")
    print(per[["structure", "n", "threads", "median_ops_ms", "scaling_vs_t1"]]
          .to_string(index=False, float_format=lambda x: f"{x:.3g}"))
    print("\n=== W2: concorrente / lock global ===")
    print(pairs[["pair", "n", "threads", "sync_median_ops_ms", "conc_median_ops_ms", "ratio_conc_over_sync",
                 "ratio_ci_lo", "ratio_ci_hi", "mwu_p_holm", "cliffs_delta"]]
          .to_string(index=False, float_format=lambda x: f"{x:.3g}"))
    print("\n=== Configurações instáveis (CV > 50%) ===")
    print(per[per["unstable"]][["structure", "n", "threads", "median_ops_ms", "min_ops_ms", "max_ops_ms", "cv"]]
          .to_string(index=False, float_format=lambda x: f"{x:.3g}"))
    nonnormal = (per["shapiro_p"] < 0.05).sum()
    print(f"\nShapiro-Wilk: {nonnormal}/{len(per)} amostras não normais (p<0.05).")
    print(f"Mann-Whitney (Holm): {(pairs['mwu_p_holm'] < 0.05).sum()}/{len(pairs)} comparações significativas.")
    print("Ficheiros: results/summary_w2*.csv, paper/figures/w2_throughput.pdf, paper/generated/table_w2.tex")


if __name__ == "__main__":
    main()
