"""Summary statistics for simulated bankrolls."""
import numpy as np

from .core import expected_multiplier, growth_rate


def summarize(log_wealth, p, b, f):
    n_bets = log_wealth.shape[1] - 1
    final = log_wealth[:, -1]
    running_max = np.maximum.accumulate(log_wealth, axis=1)
    max_drawdown = (1 - np.exp(log_wealth - running_max)).max(axis=1)
    return {
        "fraction": f,
        "theory_growth": float(growth_rate(f, p, b)),
        "sim_growth": final.mean() / n_bets,
        "median_wealth": float(np.exp(np.median(final))),
        "p10_wealth": float(np.exp(np.percentile(final, 10))),
        "p90_wealth": float(np.exp(np.percentile(final, 90))),
        "mean_wealth": float(np.exp(final).mean()),
        "theory_mean_wealth": float(expected_multiplier(f, p, b) ** n_bets),
        "prob_loss": float((final < 0).mean()),
        "median_max_drawdown": float(np.median(max_drawdown)),
    }
