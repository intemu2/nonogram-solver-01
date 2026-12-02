# Nonogram Solver

One program (`main.ts`, Node 22, no dependencies) that answers a set of
10 nonogram puzzles: it reads `/input/<id>/puzzle.txt` and writes
`/output/<id>/solution.txt` (`#` filled, `.` empty, one line per row).

## Method

A portfolio of exact and probabilistic techniques, run cheap-first per
puzzle, every budget counted in work units (line solves) so two runs are
byte-identical — the program never reads the clock:

1. Exact line solving (forward/backward DP) propagated to a fixed point.
2. Probing: try each unknown cell both ways, keep what both trials agree on.
3. Belief propagation over the row/column line factors (sum-product
   marginals from the same block DP, in log-odds), then decimation:
   fix the most-believed cells, re-run BP, repeat — with an early stop,
   so the search starts from a nearly complete grid.
4. Depth-first search over the cells BP leaves undecided, branching on
   the most-believed cell first, with dirty-line propagation only.

Small puzzles are solved by (1)+(2) alone; the 60–70 puzzles need
(3)+(4). A puzzle no attempt solves still gets a format-valid partial
grid.

## Results (local)

- Practice set: 10/10 solved, ~5 s per run, deterministic (two runs
  byte-identical).
- Two self-made sets from the kit generator: 7/10 each (all small and
  medium puzzles solved; big puzzles 1/4).

## Run

```sh
MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```

## License

MIT. See LICENSE.
