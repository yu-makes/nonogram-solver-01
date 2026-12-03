# Nonogram Solver — make.fun bounty entry

An entry for the make.fun bounty **"Build the best nonogram solver, 2 December 2026"**:
https://make.fun/bounty/nonogram-solver-01-run-20261202

![make.fun bounty](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)
![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/yu-makes/nonogram-solver-01/rank.svg)
![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/yu-makes/nonogram-solver-01/reward.svg)

One program, `main.ts`, answers a set of ten nonogram instances: it reads
`/input/<id>/puzzle.txt` for each instance and writes
`/output/<id>/solution.txt` in the required `#`/`.` grid format. It runs
on Node 22 with no dependencies.

## How it works

The solver is a portfolio of engines that share one deterministic work
budget (counted operations, never the clock — so two runs of the program
always produce byte-identical output):

1. **Exact line solving.** A forward/backward dynamic program over block
   placements decides, for every row and column, which cells are filled or
   empty in *every* legal placement, and counts placements per cell.
   Iterated to a fixed point, this settles the easy tiers outright.

2. **Probing.** Tentatively setting a cell and re-propagating exposes
   contradictions (ruling the other value in) and conclusions both trials
   agree on. A light contradiction-only pass runs first; the full merging
   probe is what collapses the medium tiers.

3. **Depth-first search.** Propagation at every node, branching on the
   most constrained line's most evenly split cell (placement counts from
   both its row and its column), the majority value first.

4. **Placement descent (local search).** For the large, sparse tiers —
   where propagation barely bites because the planted puzzles sit near
   density 0.5 — a second dynamic program counts *mismatches* instead of
   possibilities. Rows and columns are alternately re-placed at their
   cheapest placement given the crossing lines' exact post-move costs,
   minimising the total flips all lines need to fit their clues. Guided
   line weights and seeded perturbations escape local optima.

5. **Flip walk (min-conflicts).** Single-cell flips scored by their exact
   objective change from cached pin tables, with tabu tenure, walk moves
   and restarts, seeded from the descent's best grid — the two engines'
   local optima differ, and each can profit from the other's.

Routing is by how much propagation leaves open: probing and search take
the small and medium puzzles, the heuristic engines take the large ones.
Every stage is capped as a fraction of the puzzle's budget, and a set-wide
budget bounds the whole run, so the program always finishes far inside
the time limit and answers every instance in format — a wrong-but-formed
grid still counts as answered, and only a fully correct grid scores.

**v2** keeps that routing and rebalances it on benchmark evidence: the
medium tier's search is a single deep run instead of a capped search
plus a from-scratch restart of the same tree; when probing leaves a
giant open core in a medium puzzle, the remaining budget is spent as a
portfolio of short seed-perturbed search restarts, then the heuristic
chain, instead of one long burn; the heuristic engines' best grids are
no longer fed to the search as value-order guides (measured to slow it
down); and the largest tier's per-puzzle cap is halved — its engines
plateau long before it — which roughly halves the whole set's wall time
while the medium tier's cap grows to fund the portfolio.

## Verification

Both dynamic programs are unit-tested against brute-force enumeration
over thousands of random lines (deductions, placement counts, pin costs
and post-move costs all exact). The entry was benchmarked on the kit's
practice set and on freshly generated sets drawn with the kit's own
generator: it solves the first three tiers (up to 50×50) on typical draws
— 6 of 10 instances on the practice set, against the house baseline's 2 —
and stays deterministic across repeated runs.
