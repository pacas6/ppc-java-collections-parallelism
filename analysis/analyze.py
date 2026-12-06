#!/usr/bin/env python3
"""
Análise estatística dos resultados JMH do Workload W1.

Uso:
    python3 analysis/analyze.py results/w1.json

Produz:
    results/summary.csv                -> tabela completa (todas as configurações)
    paper/figures/speedup_vs_n.pdf     -> curva de speedup vs N (por estrutura, LOW/HIGH)
    paper/figures/boxplot_nmax.pdf     -> boxplots seq vs par para o maior N
    paper/generated/table_w1.tex       -> tabela LaTeX (maior N) para incluir na página

Metodologia (inspirada em Oliveira et al., MSR'19, e Georges et al., OOPSLA'07):
  - amostras = todas as iterações de medição de todos os forks (3 x 10 = 30);
  - Shapiro-Wilk para verificar normalidade de cada amostra;
  - Mann-Whitney U (bilateral) seq vs par, porque os dados de benchmark raramente são normais;
  - correção de Holm para comparações múltiplas;
  - Cliff's delta como effect size (limiares de Romano et al.: 0.147 / 0.33 / 0.474);
  - speedup = mediana(seq) / mediana(par), com IC 95% por bootstrap (2000 reamostragens).
Nenhum outlier é removido.
"""
import json
import os
import sys

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

STRUCT_ORDER = ["ArrayList", "ArrayDeque", "HashSet", "TreeSet", "LinkedList"]
# Cores categóricas em ordem fixa (cor segue a entidade) + marcador diferente por estrutura,
# para a identidade não depender só da cor (daltonismo / impressão a preto e branco).
COLORS = {
    "ArrayList": "#2a78d6",
    "ArrayDeque": "#eb6834",
    "HashSet": "#1baf7a",
    "TreeSet": "#eda100",
    "LinkedList": "#e87ba4",
}
MARKERS = {"ArrayList": "o", "ArrayDeque": "s", "HashSet": "^", "TreeSet": "D", "LinkedList": "v"}
WORKLOAD_LABEL = {"LOW": r"$Q_{low}$ (bitwise, memory-bound)", "HIGH": r"$Q_{high}$ (SHA-256, CPU-bound)"}
RNG = np.random.default_rng(42)


# ----------------------------------------------------------------- leitura

def load_jmh(path):
    with open(path) as f:
        runs = json.load(f)
    rows = []
    for r in runs:
        mode = "seq" if r["benchmark"].endswith(".sequential") else "par"
        p = r["params"]
        samples = [x for fork in r["primaryMetric"]["rawData"] for x in fork]
        alloc = None
        for k, v in r.get("secondaryMetrics", {}).items():
            if "gc.alloc.rate" in k and not k.endswith(".norm"):
                alloc = v["score"]
        rows.append({
            "structure": p["structure"],
            "n": int(p["n"]),
            "workload": p["workload"],
            "threads": int(p.get("threads", 1)),
            "mode": mode,
            "unit": r["primaryMetric"]["scoreUnit"],
            "samples": np.array(samples, dtype=float),
            "alloc_mb_s": alloc,
        })
    return rows


# ----------------------------------------------------------- estatística

def cliffs_delta(a, b):
    """delta = P(a > b) - P(a < b). Com a = tempos seq e b = tempos par,
    delta > 0 significa que a versão paralela é mais rápida."""
    a = np.asarray(a)[:, None]
    b = np.asarray(b)[None, :]
    return float(((a > b).sum() - (a < b).sum()) / (a.size * b.size))


def delta_magnitude(d):
    d = abs(d)
    if d < 0.147:
        return "negligible"
    if d < 0.33:
        return "small"
    if d < 0.474:
        return "medium"
    return "large"


def bootstrap_speedup_ci(seq, par, reps=2000):
    s = RNG.choice(seq, size=(reps, len(seq)), replace=True)
    p = RNG.choice(par, size=(reps, len(par)), replace=True)
    ratios = np.median(s, axis=1) / np.median(p, axis=1)
    return float(np.percentile(ratios, 2.5)), float(np.percentile(ratios, 97.5))


def holm(pvals):
    p = np.asarray(pvals)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        adj[idx] = min(1.0, running)
    return adj


def shapiro_p(x):
    if len(x) < 3 or np.ptp(x) == 0:
        return float("nan")
    return float(stats.shapiro(x).pvalue)


def summarize(rows):
    seq = {(r["structure"], r["n"], r["workload"]): r for r in rows if r["mode"] == "seq"}
    out = []
    for r in rows:
        if r["mode"] != "par":
            continue
        key = (r["structure"], r["n"], r["workload"])
        if key not in seq:
            continue
        s, p = seq[key]["samples"], r["samples"]
        lo, hi = bootstrap_speedup_ci(s, p)
        d = cliffs_delta(s, p)
        out.append({
            "structure": key[0], "n": key[1], "workload": key[2], "threads": r["threads"],
            "samples_seq": len(s), "samples_par": len(p),
            "seq_median_us": float(np.median(s)), "par_median_us": float(np.median(p)),
            "seq_iqr_us": float(np.subtract(*np.percentile(s, [75, 25]))),
            "par_iqr_us": float(np.subtract(*np.percentile(p, [75, 25]))),
            "speedup": float(np.median(s) / np.median(p)), "speedup_ci_lo": lo, "speedup_ci_hi": hi,
            "shapiro_p_seq": shapiro_p(s), "shapiro_p_par": shapiro_p(p),
            "mwu_p": float(stats.mannwhitneyu(s, p, alternative="two-sided").pvalue),
            "cliffs_delta": d, "delta_magnitude": delta_magnitude(d),
            "alloc_mb_s_seq": seq[key]["alloc_mb_s"], "alloc_mb_s_par": r["alloc_mb_s"],
        })
    df = pd.DataFrame(out)
    if df.empty:
        sys.exit("Nenhum par seq/par encontrado no JSON. Correste os dois benchmarks?")
    df["mwu_p_holm"] = holm(df["mwu_p"].values)
    df["structure"] = pd.Categorical(df["structure"], STRUCT_ORDER, ordered=True)
    return df.sort_values(["workload", "structure", "n", "threads"]).reset_index(drop=True)


# ----------------------------------------------------------------- figuras

def style_axes(ax):
    ax.grid(axis="y", color="#e4e3df", linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#8a8984")
    ax.tick_params(colors="#55544f", labelsize=7)


def plot_speedup(df, path, threads):
    d = df[df["threads"] == threads]
    fig, axes = plt.subplots(1, 2, figsize=(3.4, 1.9), sharey=True)
    for ax, wl in zip(axes, ["LOW", "HIGH"]):
        sub = d[d["workload"] == wl]
        for st in STRUCT_ORDER:
            s = sub[sub["structure"] == st].sort_values("n")
            if s.empty:
                continue
            yerr = np.vstack([s["speedup"] - s["speedup_ci_lo"], s["speedup_ci_hi"] - s["speedup"]])
            ax.errorbar(s["n"], s["speedup"], yerr=yerr, color=COLORS[st], marker=MARKERS[st],
                        markersize=3.5, linewidth=1.2, capsize=1.5, elinewidth=0.7, label=st)
        ax.axhline(1.0, color="#55544f", linestyle="--", linewidth=0.8)
        ax.set_xscale("log")
        ax.set_title(WORKLOAD_LABEL[wl], fontsize=7, color="#2b2a27")
        ax.set_xlabel("N (elements)", fontsize=7, color="#55544f")
        style_axes(ax)
    axes[0].set_ylabel(f"Speedup $S_p$ (T={threads})", fontsize=7, color="#55544f")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, fontsize=6, frameon=False,
               bbox_to_anchor=(0.5, -0.04), handlelength=1.2, columnspacing=0.8)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_boxplots(rows, path, n_value, threads):
    fig, axes = plt.subplots(1, 2, figsize=(3.4, 1.9))
    for ax, wl in zip(axes, ["LOW", "HIGH"]):
        data, colors, ticks = [], [], []
        for i, st in enumerate(STRUCT_ORDER):
            for mode in ("seq", "par"):
                m = [r for r in rows if r["structure"] == st and r["n"] == n_value and r["workload"] == wl
                     and r["mode"] == mode and (mode == "seq" or r["threads"] == threads)]
                if m:
                    data.append(m[0]["samples"] / 1000.0)  # us -> ms
                    colors.append((COLORS[st], mode))
        pos = []
        for i in range(len(data)):
            pos.append(i // 2 * 2.6 + (i % 2) * 1.0)
        bp = ax.boxplot(data, positions=pos, widths=0.8, patch_artist=True, showfliers=True,
                        flierprops={"markersize": 2, "markeredgewidth": 0.4},
                        medianprops={"color": "#2b2a27", "linewidth": 1})
        for box, (c, mode) in zip(bp["boxes"], colors):
            box.set_facecolor(c if mode == "par" else "white")
            box.set_edgecolor(c)
            box.set_linewidth(1)
            if mode == "seq":
                box.set_hatch("////")
        centers = [p + 0.5 for p in pos[::2]]
        ax.set_xticks(centers)
        ax.set_xticklabels([s for s in STRUCT_ORDER][:len(centers)], rotation=35, ha="right", fontsize=6)
        ax.set_yscale("log")
        ax.set_title(WORKLOAD_LABEL[wl], fontsize=7, color="#2b2a27")
        style_axes(ax)
    axes[0].set_ylabel(f"Time per op (ms), N={n_value:,}", fontsize=7, color="#55544f")
    from matplotlib.patches import Patch
    legend = [Patch(facecolor="white", edgecolor="#55544f", hatch="////", label="sequential"),
              Patch(facecolor="#8a8984", edgecolor="#55544f", label=f"parallel (T={threads})")]
    fig.legend(handles=legend, loc="lower center", ncol=2, fontsize=6, frameon=False, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------ tabela LaTeX

def fmt_p(p):
    return r"$<$0.001" if p < 0.001 else f"{p:.3f}"


def latex_table(df, path, n_value, threads):
    d = df[(df["n"] == n_value) & (df["threads"] == threads)]
    lines = [
        r"\begin{table}[t]",
        r"\caption{W1, $N=" + f"{n_value:,}".replace(",", "{,}") + r"$, $T=" + str(threads) +
        r"$: speedup (median ratio, 95\% bootstrap CI), Mann-Whitney U $p$ (Holm-adjusted) and Cliff's $\delta$ ($\delta>0$: parallel faster). 30 samples per side.}",
        r"\label{tab:w1}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{llrrr}",
        r"\toprule",
        r"Structure & $Q$ & $S_p$ [95\% CI] & $p_{\mathrm{Holm}}$ & $\delta$ \\",
        r"\midrule",
    ]
    for wl in ["LOW", "HIGH"]:
        for _, r in d[d["workload"] == wl].iterrows():
            lines.append(
                f"{r['structure']} & {wl.lower()} & {r['speedup']:.2f} [{r['speedup_ci_lo']:.2f}, {r['speedup_ci_hi']:.2f}]"
                f" & {fmt_p(r['mwu_p_holm'])} & {r['cliffs_delta']:+.2f} \\\\"
            )
        if wl == "LOW":
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


# -------------------------------------------------------------------- main

def main():
    if len(sys.argv) < 2:
        sys.exit("Uso: python3 analysis/analyze.py results/w1.json [threads]")
    src = sys.argv[1]
    rows = load_jmh(src)
    df = summarize(rows)
    threads = int(sys.argv[2]) if len(sys.argv) > 2 else int(df["threads"].max())
    n_max = int(df["n"].max())

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for d in ("results", "paper/figures", "paper/generated"):
        os.makedirs(os.path.join(root, d), exist_ok=True)

    df.to_csv(os.path.join(root, "results", "summary.csv"), index=False, float_format="%.6g")
    plot_speedup(df, os.path.join(root, "paper", "figures", "speedup_vs_n.pdf"), threads)
    plot_boxplots(rows, os.path.join(root, "paper", "figures", "boxplot_nmax.pdf"), n_max, threads)
    latex_table(df, os.path.join(root, "paper", "generated", "table_w1.tex"), n_max, threads)

    pd.set_option("display.width", 200)
    cols = ["structure", "n", "workload", "seq_median_us", "par_median_us", "speedup",
            "speedup_ci_lo", "speedup_ci_hi", "mwu_p_holm", "cliffs_delta", "delta_magnitude"]
    print(df[cols].to_string(index=False, float_format=lambda x: f"{x:.3g}"))
    nonnormal = ((df["shapiro_p_seq"] < 0.05) | (df["shapiro_p_par"] < 0.05)).sum()
    print(f"\nShapiro-Wilk: {nonnormal}/{len(df)} configurações com pelo menos uma amostra não normal (p<0.05).")
    print("Ficheiros gerados: results/summary.csv, paper/figures/*.pdf, paper/generated/table_w1.tex")


if __name__ == "__main__":
    main()
