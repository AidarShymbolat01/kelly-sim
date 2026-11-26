"""Reproduce every figure and table in the README.

    python run_experiments.py

Writes results/summary.md and three PNG figures. All runs are seeded.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from kelly import (breakeven_fraction, growth_rate, kelly_fraction,
                   simulate_log_wealth, summarize)

OUT = "results"
P, B = 0.55, 1.0          # win probability and payout odds (even money)
N_BETS, N_PATHS = 1000, 5000
SEED = 0
MULTIPLES = [0.25, 0.5, 1.0, 1.5, 2.0, 3.0]   # multiples of the Kelly fraction


def fmt(x):
    return f"{x:.3g}"


def fraction_sweep():
    f_star = kelly_fraction(P, B)
    f_break = breakeven_fraction(P, B)
    results = {}
    for m in MULTIPLES:
        f = m * f_star
        log_wealth = simulate_log_wealth(P, B, f, N_BETS, N_PATHS, SEED)
        results[m] = (summarize(log_wealth, P, B, f), np.median(log_wealth, axis=0))

    header = ["x Kelly", "f", "growth/bet (theory)", "growth/bet (sim)", "median wealth",
              "10th-90th pct", "mean wealth (sim)", "mean wealth (theory)",
              "P(end below start)", "median max drawdown"]
    lines = ["| " + " | ".join(header) + " |", "|" + "---:|" * len(header)]
    for m, (s, _) in results.items():
        lines.append("| " + " | ".join([
            f"{m:g}", f"{s['fraction']:.3f}", f"{s['theory_growth']:+.5f}",
            f"{s['sim_growth']:+.5f}", fmt(s["median_wealth"]),
            f"{fmt(s['p10_wealth'])} - {fmt(s['p90_wealth'])}", fmt(s["mean_wealth"]),
            fmt(s["theory_mean_wealth"]), f"{s['prob_loss']:.1%}",
            f"{s['median_max_drawdown']:.0%}"]) + " |")
    table = "\n".join(lines)
    with open(os.path.join(OUT, "summary.md"), "w") as fh:
        fh.write(table + "\n")

    # Figure 1: median bankroll over time.
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for m, (_, median_log) in results.items():
        # 0.5x and 1.5x Kelly grow almost identically, so draw 0.5x dashed on top.
        ax.plot(np.exp(median_log), label=f"{m:g} x Kelly",
                ls="--" if m == 0.5 else "-", lw=2.2 if m == 0.5 else 1.5,
                zorder=5 if m == 0.5 else 2)
    ax.set_yscale("log")
    ax.set_xlabel("number of bets")
    ax.set_ylabel("median bankroll (start = 1)")
    ax.set_title("Typical bankroll: growth peaks at Kelly, collapses far above it")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig1_median_wealth.png"), dpi=140)
    plt.close(fig)

    # Figure 2: growth rate against bet size.
    grid = np.linspace(0, 0.36, 400)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(grid, growth_rate(grid, P, B), label="theory")
    ax.scatter([s["fraction"] for s, _ in results.values()],
               [s["sim_growth"] for s, _ in results.values()],
               color="black", zorder=5, label="simulated (5000 paths)")
    ax.axhline(0, color="black", lw=0.8)
    ax.axvline(f_star, color="green", ls="--", label=f"Kelly f* = {f_star:.2f}")
    ax.axvline(f_break, color="red", ls="--", label=f"break-even f = {f_break:.3f}")
    ax.set_xlabel("fraction of bankroll bet each time")
    ax.set_ylabel("expected log growth per bet")
    ax.set_title("Betting more than Kelly only adds risk")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig2_growth_vs_fraction.png"), dpi=140)
    plt.close(fig)
    return table, f_star, f_break


def misestimation():
    """What if the edge you believe in is bigger than the real one?"""
    f_full = kelly_fraction(P, B)
    f_half = f_full / 2
    true_p = np.linspace(0.50, 0.60, 201)
    se = np.sqrt(P * (1 - P) / 1000)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(true_p, growth_rate(f_full, true_p, B), label=f"full Kelly (f = {f_full:.2f})")
    ax.plot(true_p, growth_rate(f_half, true_p, B), label=f"half Kelly (f = {f_half:.2f})")
    ax.axhline(0, color="black", lw=0.8)
    ax.axvline(P, color="gray", ls=":", label=f"believed p = {P}")
    ax.axvspan(P - se, P + se, color="gray", alpha=0.15,
               label=f"+-1 std error of p after 1000 bets ({se:.3f})")
    ax.set_xlabel("true win probability")
    ax.set_ylabel("expected log growth per bet")
    ax.set_title(f"Sizing bets from a believed p = {P}")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig3_misestimated_edge.png"), dpi=140)
    plt.close(fig)

    out = {"se": se}
    for true in (0.52, 0.50):
        for name, f in (("full", f_full), ("half", f_half)):
            lw = simulate_log_wealth(true, B, f, N_BETS, N_PATHS, SEED)
            out[(true, name)] = (float(growth_rate(f, true, B)),
                                 float(np.exp(np.median(lw[:, -1]))))
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    table, f_star, f_break = fraction_sweep()
    print(f"Kelly fraction f* = {f_star:.4f}, break-even fraction = {f_break:.4f}\n")
    print(table)
    info = misestimation()
    print(f"\nStd error of p estimated from 1000 bets: {info['se']:.4f}")
    for true in (0.52, 0.50):
        for name in ("full", "half"):
            g, med = info[(true, name)]
            print(f"True p = {true}, {name} Kelly (sized for p=0.55): "
                  f"growth/bet {g:+.5f}, median wealth after {N_BETS} bets {med:.3g}")


if __name__ == "__main__":
    main()
