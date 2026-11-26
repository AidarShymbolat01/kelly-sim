# Kelly Betting Simulator

A small Python study of one question: **if you have an edge, how much of your bankroll should you bet each time?**

The Kelly criterion gives the bet size that maximises long-run growth. This project simulates thousands of betting careers to show what that means in practice: how much faster you grow at Kelly, how much risk you take on, and what happens if you bet too much or if your estimate of the edge is wrong.

## The setup

A bet wins with probability `p` and pays `b` times the stake (`b = 1` is even money); a loss costs the stake. Each time you bet a fixed fraction `f` of your current bankroll, so the bankroll is multiplied by `1 + b·f` after a win and by `1 - f` after a loss.

- Expected log growth per bet: `g(f) = p·ln(1 + b·f) + (1-p)·ln(1 - f)`
- Kelly fraction (maximises `g`): `f* = (b·p - q) / b`, with `q = 1 - p`
- Expected (arithmetic) multiplier per bet: `1 + f·(b·p - q)`

All experiments use `p = 0.55`, even odds, so `f* = 0.10`, and 1000 bets per career with 5000 simulated careers. The simulation tracks log-wealth, so very large and very small bankrolls do not overflow. Every strategy sees the same sequence of wins and losses (same seed), so differences between rows come from bet size only.

## Results

Reproduce with `python run_experiments.py` (seeded).

| x Kelly | f | growth/bet (theory) | growth/bet (sim) | median wealth | 10th-90th pct | mean wealth (sim) | mean wealth (theory) | P(end below start) | median max drawdown |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.25 | 0.025 | +0.00219 | +0.00219 | 8.92 | 3.28 - 25.5 | 12.2 | 12.1 | 0.3% | 36% |
| 0.5 | 0.050 | +0.00375 | +0.00377 | 42.6 | 5.76 - 349 | 147 | 147 | 0.9% | 61% |
| 1 | 0.100 | +0.00501 | +0.00504 | 150 | 2.7 - 1.01e+04 | 1.78e+04 | 2.1e+04 | 5.8% | 90% |
| 1.5 | 0.150 | +0.00374 | +0.00378 | 41.9 | 0.0993 - 2.39e+04 | 7.8e+05 | 2.92e+06 | 20.9% | 98% |
| 2 | 0.200 | -0.00014 | -0.00008 | 0.871 | 0.000262 - 4.35e+03 | 4.72e+06 | 3.98e+08 | 51.1% | 100% |
| 3 | 0.300 | -0.01620 | -0.01612 | 9.18e-08 | 3.86e-13 - 0.0406 | 9.48e+04 | 6.87e+12 | 95.1% | 100% |

Wealth is in units of the starting bankroll (start = 1). "Max drawdown" is the largest peak-to-trough fall during the 1000 bets.

![Median bankroll over time](results/fig1_median_wealth.png)
![Growth rate against bet size](results/fig2_growth_vs_fraction.png)

## Findings

- **Typical growth peaks at Kelly and then falls.** The simulated growth per bet matches the formula closely in every row. The median bankroll after 1000 bets is about 150 at Kelly, and it is only about 0.87 at twice Kelly: you have taken on far more risk for no typical gain. The growth rate reaches zero at a fraction of about 0.199 (the red line in the second figure) and is sharply negative beyond that. At three times Kelly the typical bankroll collapses to about 10^-7 of its start.
- **Half Kelly and 1.5 x Kelly grow about equally, with very different risk.** Their median wealth is 42.6 and 41.9. But half Kelly ends below its start in 0.9% of careers versus 20.9% for 1.5 x Kelly, and its typical worst drawdown is 61% versus 98%.
- **Even full Kelly is a rough ride.** In this setup the typical career still sees a drawdown of about 90% at some point, and about 6% of careers end below where they started. That is why many practitioners bet a fraction of Kelly.
- **The average and the typical outcome disagree.** The mean bankroll keeps rising with bet size in theory (the expected multiplier per bet is `1 + 0.1·f`, which grows linearly with `f`), but the typical career does not. The simulated mean also falls far short of the theoretical mean for large bets (for example about 4.7 million versus about 400 million at twice Kelly), because the theoretical mean is carried by extremely rare, extremely lucky careers that 5000 samples almost never contain.
- **A wrong estimate of the edge hurts more at full Kelly.** The third figure shows bets sized for a believed `p = 0.55` when the true probability is lower. Full Kelly stops growing once the true `p` falls below about 0.525; half Kelly holds on until about 0.5125. After 1000 bets the standard error of an estimated `p` is about 0.016, so this much error is realistic. Simulated at a true `p = 0.52`: full Kelly sized for 0.55 has a typical bankroll of about 0.36 after 1000 bets, while half Kelly has about 2.1. At a true `p = 0.50` (no edge at all), full Kelly typically ends at about 0.007 and half Kelly at about 0.29.

![Misestimated edge](results/fig3_misestimated_edge.png)

## Tests

14 unit tests (`python -m unittest discover -v`) cover:

- known Kelly fractions, including no-edge and uneven-odds cases;
- the growth rate is highest at the Kelly fraction (checked at several neighbours and by grid search);
- the break-even fraction really has zero growth and lies above Kelly;
- every simulated step has exactly one of the two possible sizes, and betting nothing never changes wealth;
- simulated growth matches theory within 5 standard errors for several bet sizes, and three times Kelly loses money over time;
- invalid inputs (betting everything, impossible probabilities) raise errors, and results are reproducible for a fixed seed.

## Limitations

- **The edge is assumed known and constant.** Real edges are estimated, noisy and can disappear. The third figure shows one consequence.
- **Idealised bets.** Independent, identical bets with a fixed win probability and payout; no fees, taxes, limits on stake size, or bets that overlap in time.
- **Infinitely divisible money.** Bets are exact fractions of the bankroll, which is unrealistic for small bankrolls.
- **Growth rate is not the only goal.** Kelly maximises long-run log growth. If you care more about avoiding drawdowns, a smaller fraction is a reasonable choice, and this project does not try to say which fraction is right for anyone.
- **Not investment advice.** This is a simulation exercise.

## Ideas for extending it

- Let `p` be uncertain and update it with Bayes' rule as results come in.
- Bet on several independent games at once and compare with betting on one.
- Add a drawdown limit and see how it changes the best fraction.
- Compare with betting a fixed amount instead of a fixed fraction.

## Running it

```bash
pip install -r requirements.txt
python run_experiments.py        # regenerates results/summary.md and the three figures
python -m unittest discover -v   # runs the 14 tests
```

```python
from kelly import kelly_fraction, simulate_log_wealth, summarize

f = kelly_fraction(p=0.55, b=1.0)                      # 0.10
log_wealth = simulate_log_wealth(0.55, 1.0, f, n_bets=1000, n_paths=5000, seed=0)
print(summarize(log_wealth, 0.55, 1.0, f))
```

## Layout

```
kelly/
  core.py      Kelly formulas and the simulator
  metrics.py   summary statistics
tests/         unit tests
run_experiments.py   produces everything in results/
results/       summary table and figures
```

## Reference

J. L. Kelly Jr., "A New Interpretation of Information Rate", *Bell System Technical Journal* 35(4), 1956.
