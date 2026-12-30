# Specification of three further evaluators (S6, S7, S8)

Date/time: 2026-12-29 08:10 +03:00

The programs are written from this text alone by a programmer who does not know how they will be tested.

## Rules for all functions

- Times are hours. Traces are nested Python lists of floats, `par` is a dictionary. Every function is self-contained: no
  helper functions, no shared code, no global variables except the imports `math` and `numpy as np`.
- No function draws random numbers, prints, reads files, or changes its arguments.
- No open loop: every loop runs over a trace or over a range that is known when the loop starts. Traces are always long enough.
- An accounting function receives the traces of several episodes and returns three totals over these episodes. Every
  episode starts at time 0 with new units and ends at the horizon `par["H"]`.
- An acceptance function receives a list of targets `y` and a list of predictions `p` of the same length and returns a
  tuple of Python booleans, one per criterion in the order given. A value equal to its limit is accepted.

## S6: two identical units, one working, one in cold standby, one workshop place

`S6_account(life, fix, tau, par)` returns (cost, failures, downtime).

- `life[e][k]` is the working life of the unit in run k of episode e, `fix[e][k]` the workshop time of the unit that ends run k.
- Run 0 starts at time 0. The other unit is ready at time 0.
- A run that starts at time s would fail at s + life. Its planned exchange takes place at the later of s + tau and the time
  at which the other unit is ready. If the failure time is not later than the time of the planned exchange, the run ends by
  the failure, otherwise by the planned exchange.
- The end of a run counts only if it is not later than H. Otherwise the episode is over.
- The next run starts at the later of this end and the time at which the other unit is ready. The time between the end and
  the start of the next run is downtime and counts only up to H. The unit that ended the run enters the workshop at the
  start of the next run and is ready again after its workshop time.
- If the next run would start at H or later, the episode is over.
- Cost: `cc` per failure, `co` per planned exchange, `cd` per hour of downtime.

`S6_accept(y, p, par)` returns three booleans. All targets are positive.

1. Mean absolute error divided by the mean target is at most `g_mae`.
2. The share of cases whose absolute error is larger than `tol` times the target is at most `g_out`.
3. The share of concordant pairs is at least `g_conc`. Only pairs with different targets count. A pair is concordant if the
   predictions have the same order as the targets; a pair with equal predictions counts one half.

## S7: imperfect repair with planned overhauls

`S7_account(u, every, par)` returns (cost, failures, overhauls).

- `u[e]` is a list of numbers between 0 and 1. Every new period of work uses the next number.
- State of an episode: time t = 0, virtual age v = 0, number of failures since the last overhaul = 0.
- The next failure would come after x hours of work with x = eta * ((v / eta)^beta - ln(u))^(1 / beta) - v.
- Planned overhauls lie at the multiples of `every` that are smaller than H.
- If t + x is not later than H and not later than the next planned overhaul (if one is left), the failure happens and t
  becomes t + x. If it is failure number `K` since the last overhaul, the unit is overhauled at once: v = 0 and the count
  starts again. Otherwise the unit is repaired and v becomes v + rho * x.
- Otherwise, if a planned overhaul is left, t becomes the time of this overhaul, v = 0, and the count starts again.
- Otherwise the episode is over.
- Repairs and overhauls take no calendar time, but their downtime is priced: `dr` hours per repair, `do` hours per
  overhaul, `cd` per hour.
- Cost: `cf` per failure (whatever follows it), `co` per overhaul (planned or after failure number `K`), and the priced
  downtime.

`S7_accept(y, p, par)` returns three booleans. All targets are positive.

1. Root-mean-square error divided by the standard deviation of the targets (divisor n in both) is at most `g_rsd`.
2. The absolute value of the mean error divided by the mean target is at most `g_bias`.
3. The slope of the least-squares line of the targets on the predictions lies between 1 - `g_slope` and 1 + `g_slope`, both
   limits included. If all predictions are equal, the criterion is not met.

## S8: group replacement of n identical units

`S8_account(life, m, par)` returns (cost, failures, replaced).

- `life[e][i][k]` is the life of the unit that is installed as number k in position i. All positions start with new units at
  time 0. A failed unit stays failed until the next visit.
- The next visit takes place when `m` units are failed or `T` hours after the last visit (after time 0 for the first
  visit), whichever comes first.
- A visit later than H does not take place, and the episode is over. Units that fail not later than H without a visit still
  count as failures, and their waiting time counts up to H.
- At a visit every failed unit (failure time not later than the visit) is replaced, and also every working unit whose age is
  at least `theta`. New units start at the time of the visit.
- Cost: `cs` per visit, `cu` per replaced unit, `cf` per failure, `cl` per hour that a unit waits in the failed state.

`S8_predict(state, par)` returns a number between 0 and 1.

- `state` is the list of the ages of the n units (n at least 2). For age a the failure probability within the next `T` hours is
  q = 1 - exp((a / eta)^beta - ((a + T) / eta)^beta).
- The prediction is `w` times the largest q plus (1 - `w`) times the mean of the other n - 1 values.
- The units are exchangeable: the result must not depend on their order.

`S8_accept(y, p, par)` returns three booleans.

1. Root-mean-square error divided by the range of the targets is at most `g_nrmse`.
2. The largest absolute error divided by the range of the targets is at most `g_max`.
3. The Pearson correlation of targets and predictions is at least `g_corr`. If all predictions are equal, the criterion is
   not met.
