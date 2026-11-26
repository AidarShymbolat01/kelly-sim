"""Kelly criterion: how much of your bankroll to bet when you have an edge.

A bet wins with probability p and pays `b` times the stake (b = 1 means even
odds); a loss costs the stake. Betting a fixed fraction f of the current
bankroll each time multiplies the bankroll by (1 + b*f) after a win and by
(1 - f) after a loss.
"""
import numpy as np


def _check(p, f=None):
    p_arr = np.asarray(p, dtype=float)
    if not np.all((p_arr > 0) & (p_arr < 1)):
        raise ValueError("p must be strictly between 0 and 1")
    if f is not None:
        f_arr = np.asarray(f, dtype=float)
        if not np.all((f_arr >= 0) & (f_arr < 1)):
            raise ValueError("f must satisfy 0 <= f < 1")


def kelly_fraction(p, b=1.0):
    """Fraction that maximises the long-run growth rate (0 if there is no edge)."""
    _check(p)
    q = 1 - p
    return max(0.0, (b * p - q) / b)


def growth_rate(f, p, b=1.0):
    """Expected log growth of the bankroll per bet when wagering fraction f."""
    _check(p)
    q = 1 - p
    f = np.asarray(f, dtype=float)
    return p * np.log1p(b * f) + q * np.log1p(-f)


def expected_multiplier(f, p, b=1.0):
    """Expected (not typical!) bankroll multiplier per bet: 1 + f * (b*p - q)."""
    return 1 + f * (b * p - (1 - p))


def breakeven_fraction(p, b=1.0, tol=1e-10):
    """The over-betting fraction above Kelly where the growth rate drops to zero."""
    f_star = kelly_fraction(p, b)
    if f_star == 0:
        raise ValueError("no edge, so there is no break-even fraction")
    lo, hi = f_star, 1 - 1e-12
    while hi - lo > tol:
        mid = (lo + hi) / 2
        if growth_rate(mid, p, b) > 0:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def simulate_log_wealth(p, b, f, n_bets, n_paths, seed=0):
    """Simulate n_paths bankrolls (starting at 1) and return log-wealth.

    Shape (n_paths, n_bets + 1); column 0 is log(1) = 0. The same seed gives
    the same sequence of wins and losses for every f, so strategies can be
    compared on identical luck.
    """
    _check(p, f)
    rng = np.random.default_rng(seed)
    wins = rng.random((n_paths, n_bets)) < p
    step = np.where(wins, np.log1p(b * f), np.log1p(-f))
    log_wealth = np.zeros((n_paths, n_bets + 1))
    np.cumsum(step, axis=1, out=log_wealth[:, 1:])
    return log_wealth
