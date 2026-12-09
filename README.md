# 0/1 Knapsack Blitz: Fastest Solver Wins

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.13](https://img.shields.io/badge/Python-3.13-blue.svg)](https://www.python.org/)
[![Competition](https://make.fun/badge/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313.svg)](https://make.fun/bounty/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313)
[![Rank](https://make.fun/badge/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313/Poetra93/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313/rank.svg)](https://make.fun/bounty/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313)
[![Reward](https://make.fun/badge/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313/Poetra93/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313/reward.svg)](https://make.fun/bounty/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313)

Exact solver for batches of 0/1 knapsack cases, built for the
[make.fun bounty](https://make.fun/bounty/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313)
by [Poetra93](https://github.com/Poetra93).

`main.py` (Python 3.13, standard library only) reads the only file in
`/input` (`<id>.in`) and writes one maximum total value per case to
`/output/<id>.out`.

## How it works

Per case, after dropping unusable items (heavier than the capacity, or
value 0) and checking whether everything usable fits:

- **Per-weight reduction** when items far outnumber capacities: keep only
  the `floor(W / w)` most valuable items of each weight `w`.
- **Branch and bound** in density order with a fractional-knapsack bound
  and a node budget scaled to the estimated fallback cost — this settles
  most random shapes in a few hundred nodes. Near-equal densities abort
  immediately.
- **Packed DP over capacity** or **over value**: the whole DP table is one
  big integer, one field per capacity/value with a guard bit, so each
  item transition is a shift, an add and a parallel max/min done by
  CPython's C bigint code. Field width is narrowed by an upper bound on
  the answer (the `k` largest values, where `k` is how many of the
  lightest items fit).
- **Meet in the middle** for small `n` with large weights/values
  (Pareto frontier of one half, two-pointer scan of the other).
- **Pareto frontier** as an exact fallback.

The cheapest estimated method wins; every method is exact and
deterministic.

## License

MIT — see [LICENSE](LICENSE).
