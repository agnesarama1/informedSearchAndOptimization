# Informed Search and Optimization

Solutions to the four problems of **Assignment 2 — Artificial Intelligence 2026**: informed search (A*), Boolean satisfiability (SAT), constraint programming (CSP) and metaheuristic optimization.

All algorithms are implemented from scratch in Python using only the standard library. The single core external dependency, [PySAT](https://pysathq.github.io/), is used only to run a SAT solver on the generated formula. Every solution is checked by an independent validator, and the project ships with 38 unit and end-to-end tests.

| # | Problem | Technique | Module |
|---|---|---|---|
| 1 | [Blocked N-Queens](#1-blocked-n-queens--a-search) | A* search with four heuristics | `blocked_n_queens.py` |
| 2 | [Guest Seating](#2-guest-seating--sat-encoding) | SAT encoding in CNF (DIMACS) | `guest_seating.py` |
| 3 | [Killer Sudoku](#3-killer-sudoku--constraint-programming) | CSP: propagation + MRV backtracking | `killer_sudoku.py` |
| 4 | [Torso Decompositions](#4-torso-decompositions--metaheuristics) | Hill Climbing, neuroevolution, Pareto front | `torso_decomposition.py` |

## Table of Contents

- [Getting Started](#getting-started)
- [Project Structure](#project-structure)
- [1. Blocked N-Queens — A\* Search](#1-blocked-n-queens--a-search)
- [2. Guest Seating — SAT Encoding](#2-guest-seating--sat-encoding)
- [3. Killer Sudoku — Constraint Programming](#3-killer-sudoku--constraint-programming)
- [4. Torso Decompositions — Metaheuristics](#4-torso-decompositions--metaheuristics)
- [Testing](#testing)
- [Limitations](#limitations)
- [References](#references)

## Getting Started

**Requirements:** Python 3.10 or newer.

```bash
git clone https://github.com/agnesarama1/informedSearchAndOptimization.git
cd informedSearchAndOptimization
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python3 -m unittest discover -s tests -v
```

`requirements.txt` contains only `python-sat`, which is needed for `sat --solve`. Every other command, including generating the SAT formula, runs without any installed packages.

**Run all four problems:**

```bash
python3 main.py queens examples/blocked_20.asp --heuristic all
python3 main.py sat    examples/seating_100.json --solve
python3 main.py sudoku examples/killer_hard.json
python3 main.py torso  examples/easy.gr
```

Use `python3 main.py <command> --help` for every option.

## Project Structure

```text
informedSearchAndOptimization/
├── main.py                        # Command-line interface for all four problems
├── ai_optimization/
│   ├── blocked_n_queens.py        # Model, heuristics, A*, validation, ASP I/O
│   ├── guest_seating.py           # CNF builder, cardinality encodings, PySAT solving
│   ├── killer_sudoku.py           # Constraints, propagation, MRV backtracking, uniqueness
│   └── torso_decomposition.py     # Elimination widths, min-degree, Hill Climbing,
│                                  # neuroevolution, Pareto front, ESA export
├── examples/                      # Problem instances
├── tests/                         # Unit and end-to-end tests
├── submissions/                   # Three independently validated Neuroevolution submissions
├── validation/                    # Official evaluation runner and archived results
├── requirements-esa.txt           # Optional dependencies for the original ESA evaluators
└── requirements.txt
```

Each module follows the same pipeline: **parse input → build model → run algorithm → validate → output**. Validation is independent of the algorithm, so a solution is never reported unless it satisfies every constraint.

| Instance | Description |
|---|---|
| `blocked_4.asp` | Official 4×4 example from the KU Leuven benchmark |
| `blocked_20.asp` | 20×20 board with 20 blocked squares |
| `seating_100.json` | 100 guests (50 M / 50 F), 10 tables, 5 *apart* and 4 *together* pairs |
| `killer_sudoku_com.json` | Killer Sudoku from [sudoku.com/killer](https://sudoku.com/killer) (Easy), 32 cages, 31 givens |
| `killer_hard.json` | Killer Sudoku with no givens, 32 cages, unique solution |
| `killer_sample.json` | Easier Killer Sudoku with 25 givens |
| `torso_example.gr` | 10-vertex example graph from the ESA challenge description |
| `easy.gr` | Official ESA SpOC 3 *easy* graph (1,357 vertices, 2,280 edges) |
| `medium.gr` | Official ESA SpOC 3 *medium* graph (1,399 vertices, 13,799 edges) |
| `hard.gr` | Official ESA SpOC 3 *hard* graph (2,426 vertices, 253,895 edges) |

---

## 1. Blocked N-Queens — A\* Search

**Problem.** Place *N* non-attacking queens on an *N×N* board where some squares are blocked ([problem definition](https://dtai.cs.kuleuven.be/events/ASP-competition/Benchmarks/BlockedQueens.shtml)). Input and output follow the benchmark's ASP format: `num(1). … num(N).`, `block(i,j).` → `queen(i,j).`, 1-based.

```bash
python3 main.py queens examples/blocked_4.asp --heuristic all
python3 main.py queens examples/blocked_20.asp --heuristic admissible_matching
```

### Search formulation

| Component | Definition |
|---|---|
| State | Tuple `(c₀, …, c_{k−1})`: the column of the queen in each filled row |
| Initial state | `()` |
| Actions | Place a queen in the next row, on a free, unblocked, diagonally safe column |
| Goal test | `k = N` |
| Path cost | `g(n) = k` (unit cost per queen) |

States are generated row by row and only on legal squares, so every state in the frontier is conflict-free. Children in which some remaining row has no legal square are discarded (*forward feasibility*). `--max-expanded` (default 20,000) bounds the search; when a heuristic reaches the limit, the CLI reports it and continues with the next heuristic.

### Heuristics

| Heuristic | Definition | Admissible |
|---|---|---|
| `remaining` | `N − k` | Yes |
| `blocked_pressure` | `N − k` + (blocked squares in remaining rows) / `N` | No |
| `domain_pressure` | `N − k` + Σ over remaining rows of (`N` − legal columns) / `N` | No |
| `admissible_matching` | `N − k` if a row-to-column matching exists, otherwise `∞` | **Yes** |

**Proposed admissible heuristic — `admissible_matching`.** It keeps the information that `blocked_pressure` and `domain_pressure` use (blocked squares and remaining options per row) but only in a form that can never overestimate. The problem is relaxed to *rooks*: each remaining row must receive a distinct column on a square that is unblocked and not attacked diagonally by an already placed queen, while diagonal conflicts among future queens are ignored. Existence of such an assignment is a bipartite matching problem, solved with augmenting paths (Kuhn's algorithm, *O(N³)*).

- If no matching exists, the relaxed problem is unsolvable, so the real one is too: `h = ∞` and the state is pruned without entering the open list.
- Otherwise `h = N − k`, which is the exact remaining cost of any solvable state.

Hence `h(n) ≤ h*(n)` for every state, and the heuristic is admissible. It is strictly stronger than forward feasibility, because it also requires the rows to use *different* columns.

### Results

`blocked_20.asp`, `--heuristic all`:

| Heuristic | Expanded | Generated | Pruned | Solved |
|---|---:|---:|---:|---|
| `remaining` | 167 | 256 | 0 | Yes |
| `blocked_pressure` | 167 | 256 | 0 | Yes |
| `domain_pressure` | > 20,000 | — | 0 | No (limit) |
| `admissible_matching` | **132** | **220** | **26** | Yes |

- `admissible_matching` expands 21% fewer nodes than `remaining` by detecting dead ends early.
- `blocked_pressure` adds almost the same penalty to all children of a node, so it does not change their order.
- `domain_pressure` grows with depth, because deeper states have fewer options left. Deep nodes receive larger *f* values, and A* degenerates into a near breadth-first search.
- On the official 4×4 instance, all four heuristics return the benchmark's solution `queen(1,3). queen(2,1). queen(3,4). queen(4,2).`

> **Note.** Every solution of this model has cost *N*, so A* is not used here to find a cheapest path. The heuristic's value lies in ordering and, for `admissible_matching`, in pruning provably unsolvable states.

---

## 2. Guest Seating — SAT Encoding

**Problem.** Seat 100 guests at 10 tables of 10 chairs such that given pairs sit apart, given pairs sit together, and at each table the difference between men and women is at most ±3.

```bash
python3 main.py sat examples/seating_100.json --output seating.cnf   # write the formula
python3 main.py sat examples/seating_100.json --solve                # solve with PySAT
```

### Variables

One Boolean variable per guest–table pair, 100 × 10 = 1,000 primary variables:

`x[g,t]` is true ⟺ guest *g* sits at table *t*.

### Constraints

| # | Constraint | CNF encoding |
|---|---|---|
| 1 | Each guest sits at least at one table | `x[g,1] ∨ … ∨ x[g,10]` |
| 2 | Each guest sits at most at one table | `¬x[g,i] ∨ ¬x[g,j]` for all *i < j* (pairwise, 45 clauses) |
| 3 | Each table seats exactly 10 guests | at-most-10 ∧ at-least-10, sequential counter |
| 4 | Pair (*a*, *b*) sits apart | `¬x[a,t] ∨ ¬x[b,t]` for every table *t* |
| 5 | Pair (*a*, *b*) sits together | `(¬x[a,t] ∨ x[b,t]) ∧ (¬x[b,t] ∨ x[a,t])`, i.e. `x[a,t] ↔ x[b,t]` |
| 6 | Gender balance ±3 | 4 ≤ men at the table ≤ 6, sequential counter |

### SAT formula

Let *G* = {1, …, 100} be the guests, *T* = {1, …, 10} the tables, *Men* ⊆ *G* the male guests, *A* the pairs that must sit apart and *S* the pairs that must sit together. The formula is the conjunction

$$
\Phi = \Phi_{\text{one}} \wedge \Phi_{\text{cap}} \wedge \Phi_{\text{apart}} \wedge \Phi_{\text{together}} \wedge \Phi_{\text{gender}}
$$

where

$$
\Phi_{\text{one}} = \bigwedge_{g \in G} \Big( \bigvee_{t \in T} x_{g,t} \Big) \wedge \bigwedge_{g \in G} \; \bigwedge_{t < t'} \big( \neg x_{g,t} \vee \neg x_{g,t'} \big)
$$

$$
\Phi_{\text{cap}} = \bigwedge_{t \in T} \Big( \sum_{g \in G} x_{g,t} = 10 \Big)
$$

$$
\Phi_{\text{apart}} = \bigwedge_{(a,b) \in A} \; \bigwedge_{t \in T} \big( \neg x_{a,t} \vee \neg x_{b,t} \big)
$$

$$
\Phi_{\text{together}} = \bigwedge_{(a,b) \in S} \; \bigwedge_{t \in T} \big( \neg x_{a,t} \vee x_{b,t} \big) \wedge \big( \neg x_{b,t} \vee x_{a,t} \big)
$$

$$
\Phi_{\text{gender}} = \bigwedge_{t \in T} \Big( 4 \le \sum_{g \in Men} x_{g,t} \le 6 \Big)
$$

The cardinality constraints in Φ_cap and Φ_gender are not clauses by themselves; each is translated to CNF with the sequential counter described below. A seating exists if and only if Φ is satisfiable, and a satisfying assignment gives the table of every guest.

**Gender bound.** With capacity 10, *F = 10 − M*, so `|M − F| ≤ 3` becomes `|2M − 10| ≤ 3`, i.e. `3.5 ≤ M ≤ 6.5`. Since *M* is an integer, `4 ≤ M ≤ 6`. The bound on women follows from the capacity constraint and is not encoded twice, which keeps the formula about 20% smaller.

**Cardinality encoding.** A naive at-most-*k* constraint needs one clause for every subset of *k + 1* variables, about 10¹³ clauses for *n = 100, k = 10*. The project uses the sequential counter of [Sinz (2005)](https://doi.org/10.1007/11564751_73), which introduces auxiliary counter variables and needs only *O(n·k)* clauses. At-least-*k* is encoded as at-most-(*n − k*) over negated literals.

### Results

| Metric | Value |
|---|---|
| Variables | 125,480 (1,000 primary + auxiliary counter variables) |
| Clauses | 255,130 |
| Solver | Glucose 3 (PySAT) |
| Result | SAT — all constraints verified; men per table: 6, 4, 6, 5, 4, 4, 4, 6, 6, 5 |

The formula is written in standard **DIMACS** format and can be passed to any SAT solver. Guest IDs are 0-based in the JSON input and 1-based in the printed seating.

---

## 3. Killer Sudoku — Constraint Programming

**Problem.** Fill a 9×9 grid following the [Killer Sudoku](https://sudoku.com/killer) rules: each row, column and 3×3 box contains 1–9 exactly once, and the grid is partitioned into cages whose digits sum to a given total without repetition.

```bash
python3 main.py sudoku examples/killer_sudoku_com.json
python3 main.py sudoku examples/killer_hard.json
```

### CSP formulation

| Component | Definition |
|---|---|
| Variables | 81 cells `(r, c)` |
| Domains | `{1, …, 9}`, or `{v}` for a given cell |
| Constraints | 27 *AllDifferent* units (9 rows, 9 columns, 9 boxes) and one sum + *AllDifferent* constraint per cage |

The input is validated before solving: cages must partition all 81 cells, each cage must be orthogonally connected, and each sum must be achievable for its cage size.

### Algorithm

**Constraint propagation** is applied until a fixed point:

1. **Elimination** — a fixed value is removed from every peer in its unit.
2. **Hidden singles** — a digit that fits only one cell of a unit is assigned there.
3. **Cage reduction** — all valid digit combinations of a cage are enumerated against the current domains, and only supported values are kept (generalized arc consistency for the cage constraint).

**Backtracking search** selects the cell with the fewest remaining values (**MRV**, ties broken by the number of bivalue peers), tries each value on a copy of the domains, and propagates again. Empty domains or units missing a digit cut the branch immediately.

`count_solutions(puzzle, limit=2)` continues the search past the first solution; a result of 1 proves that the puzzle is uniquely solvable.

### Results

| Instance | Givens | Cages | Search nodes | Unique solution |
|---|---:|---:|---:|---|
| `killer_sudoku_com.json` | 31 | 32 | 0 | Yes |
| `killer_sudoku_com.json`, cages only | 0 | 32 | 4 | Yes |
| `killer_hard.json` | 0 | 32 | 8 | Yes |
| `killer_sample.json` | 25 | 34 | 0 | — |

`killer_sudoku_com.json` was transcribed from an Easy puzzle on [sudoku.com/killer](https://sudoku.com/killer), with the cages and the digits the site shows at the start. With these givens propagation alone solves it. With the givens removed, the cages alone still define a unique solution, and the solver needs 4 search nodes.

`killer_hard.json` follows the standard Killer Sudoku rules (cages only, no givens). It was generated from a solved grid by forming connected cages without repeated digits, and was kept only after `count_solutions` confirmed a unique solution. Propagation alone does not solve it, so the search component is exercised.

**Input format:**

```json
{ "cages": [ { "sum": 11, "cells": [[0, 0], [1, 0]] } ], "givens": [[0, 0, 5]] }
```

Coordinates are 0-based; `givens` is optional.

---

## 4. Torso Decompositions — Metaheuristics

**Problem.** [ESA SpOC 3 — Torso Decompositions](https://optimise.esa.int/challenge/spoc-3-torso-decompositions/About). A decision vector is `[v0, v1, ..., v(n-1), t]`, where the first `n` integers form a permutation of the zero-based vertex IDs and `0 ≤ t < n`. The first `t` vertices are eliminated to form a torso of size `n − t`.

### Evaluation

Eliminating a vertex joins all its current neighbours into a clique, then removes the vertex. That fill-in applies to the neighbours of the eliminated vertex. Edges among the remaining vertices depend on the graph and the elimination order.

The torso width is the maximum elimination degree from position `t` through the end of the permutation. ESA checks the degree at **every** step, including steps before `t`. If any degree exceeds **500**, the evaluator returns a penalty width of **501** for that permutation at any threshold.

ESA minimizes both `(width, threshold)`. It computes the dominated hypervolume of the submitted objective pairs against the reference point `(n, n)`, then reports its **negative** as the leaderboard score. The implementation maximizes positive hypervolume internally and prints both the hypervolume and the negative ESA score for the exported front.

### Algorithms

**Min-degree construction.** Repeatedly eliminate the vertex with the smallest current degree, including fill-in, using a heap with lazy deletion. Random degree biases diversify later Hill Climbing restarts.

**Hill Climbing.** First-improvement search over permutations, using pairwise swaps (75%) and segment reversals (25%). The first restart starts from the min-degree order. Each candidate permutation is scored by the hypervolume of up to 20 selected points across its thresholds. A move is accepted when it increases that hypervolume.

**Neuroevolution.** A fixed 6–8–1 network ranks vertices by score. Its eight hidden units use tanh and its output is linear. The genome has **56 weights and 9 biases**. Each generation keeps the top quarter of the genomes, with a minimum of two elites, and fills the next population with mutated copies. Fitness is the hypervolume of up to 20 selected points across the thresholds of the permutation produced by the network.

- **Static (`--neuro-variant static`, default).** Compute degree, neighbourhood sparsity and neighbour-degree features on the original graph and rank the vertices once per distinct genome.
- **Dynamic (`--neuro-variant dynamic`).** After each pivot, complete its neighbourhood with fill-in edges and remove it. Recompute the ranks of its surviving neighbours before choosing the next pivot. The six inputs describe current degree, surviving original degree, fill-in degree, fill-in fraction, lost original-neighbour fraction and initial degree. Their scales are fixed for the graph, so vertices outside the pivot's neighbourhood retain valid scores. A heap selects the lowest neural score, breaking ties by vertex ID. One initial genome implements min-degree and the remaining genomes start randomly. The flag also selects the Neuroevolution variant when using `--algorithm both`.

**Pareto archive and export.** The archive keeps the smallest width seen for each torso size, with its permutation and threshold. It can retain points from a Hill Climbing candidate even when the move is rejected. For both per-permutation fitness and final export, dominated pairs are removed and the point with the smallest exclusive hypervolume contribution is repeatedly removed until at most 20 remain. The JSON export contains a single record with the `challenge`, `problem` and `decisionVector` fields. Each entry in `decisionVector` is one complete permutation followed by its threshold.

**Computational optimizations.** Integer bitsets represent adjacency for the ESA graphs. A single elimination pass computes all degrees for a permutation, and a backward pass computes the suffix maxima for every threshold. Neuroevolution caches the permutation for each evaluated genome and the fitness for each distinct permutation. This skips reconstruction for unchanged elites and skips rescoring when different genomes produce the same permutation. The dynamic variant also reuses neural scores for identical feature states within a permutation. Use `--neuro-progress` for generation number, best per-permutation hypervolume, unique permutations, both cache-hit counts, penalized permutations and elapsed search time. Generation zero evaluates the initial population.

### Results on all three official graphs

The saved static Neuroevolution submissions use 20 generations, a population of 12 and seed 42. These commands write new outputs in the repository root. The verified submissions are in [submissions/](submissions/).

```bash
python3 main.py torso examples/easy.gr --algorithm neuro --generations 20 --population 12 --seed 42 --problem-id small-graph --output torso_easy_neuro.json
python3 main.py torso examples/medium.gr --algorithm neuro --generations 20 --population 12 --seed 42 --problem-id medium-graph --output torso_medium_neuro.json
python3 main.py torso examples/hard.gr --algorithm neuro --generations 20 --population 12 --seed 42 --problem-id large-graph --output torso_hard_neuro.json
```

| Graph | Vertices | Decision vectors | Official hypervolume | ESA score | Official evaluation time |
|---|---:|---:|---:|---:|---:|
| Easy | 1,357 | 20 | 1,782,135 | −1,782,135 | 1.423 s |
| Medium | 1,399 | 20 | 1,606,080 | −1,606,080 | 3.917 s |
| Hard | 2,426 | 20 | 4,851,987 | −4,851,987 | 14.195 s |

Evaluation times cover serial execution of ESA’s fitness function on the saved vectors and ESA’s score aggregation. Optimization runtime measures the search that produced those vectors and is separate.

### Static and dynamic comparison

To repeat the matched comparison, run from the repository root. Each budget uses seed 42, and each variant writes to a separate file under `results/`. Use `generations=0 population=4` for the initial-population experiment and `generations=4 population=6` for the intermediate budget.

```bash
generations=20
population=12
mkdir -p results/neuro
for graph in easy medium hard; do
    case "$graph" in
        easy) problem=small-graph ;;
        medium) problem=medium-graph ;;
        hard) problem=large-graph ;;
    esac
    for variant in static dynamic; do
        python3 main.py torso "examples/$graph.gr" --algorithm neuro \
            --neuro-variant "$variant" --neuro-progress --generations "$generations" \
            --population "$population" --seed 42 --problem-id "$problem" \
            --output "results/neuro/$graph-$variant-g$generations-p$population.json"
    done
done
```

At 20 generations, a population of 12 and seed 42, the unchanged ESA evaluators returned the following hypervolumes. The search timings include feature setup and exclude official evaluation.

| Graph | Static hypervolume | Dynamic hypervolume | Static search | Dynamic search |
|---|---:|---:|---:|---:|
| Easy | 1,782,135 | 1,821,297 | 2.206 s | 5.375 s |
| Medium | 1,606,080 | 1,679,836 | 9.035 s | 65.428 s |
| Hard | 4,851,987 | 5,148,261 | 53.431 s | 171.603 s |

Across 18 runs, including 12 smaller-budget runs, every one of the 357 exported width and threshold pairs matched ESA. The full-budget static runs also reproduced the archived JSON files byte for byte.

On Hard, the static run assessed 252 candidates including generation zero. It evaluated 192 distinct permutations, reused 60 unchanged genomes and had 0 additional permutation cache hits. ESA’s width rule penalized 39 distinct permutations. Dynamic best-permutation fitness went from 5,064,222 at generation zero to 5,112,875 by generation 19. These are single-seed results. The dynamic variant also changes the input features and adds a min-degree seed, so the comparison measures the two complete variants.

### Independent submission validation

All 60 saved vectors produced matching width and threshold values under our implementation and ESA’s original evaluators. The three local graphs matched the ESA datasets byte for byte. The [validation report](validation/esa-validation-results.json) records the objective pairs and SHA-256 checksums for each dataset, evaluator and submission. [Pinned ESA dataset source](https://github.com/esa/SpOC3/tree/b45d23bb1950212510fde3d7b6159e9f9f6fbad4/Challenge%201%20Torso%20Decompositions/data)

Download the original evaluation code from the three ESA problem pages. The download filenames below identify the exact revisions used for the report. [Small graph](https://optimise.esa.int/challenge/spoc-3-torso-decompositions/p/small-graph) · [Medium graph](https://optimise.esa.int/challenge/spoc-3-torso-decompositions/p/medium-graph) · [Large graph](https://optimise.esa.int/challenge/spoc-3-torso-decompositions/p/large-graph)

```bash
mkdir -p esa_official
for revision in small-graph-1711380312223 medium-graph-1711380328535 large-graph-1711380341869; do
    file="spoc-3-torso-decompositions-${revision}.py"
    curl -fL "https://api.optimize.esa.int/media/problems/$file" -o "esa_official/$file" || exit 1
done

python3 -m venv .venv-esa
.venv-esa/bin/python -m pip install -r requirements-esa.txt
MPLBACKEND=Agg .venv-esa/bin/python validation/run_esa.py esa_official
```

Use a Python version and platform with compatible PyTorch and PyGMO binaries. On Apple Silicon, conda-forge supplies a native PyGMO build. The validation run used PyTorch and that build with a single OpenMP runtime. If both packages bring their own OpenMP libraries, point the dynamic loader at PyTorch’s library directory. For the existing macOS validation environment with the native PyGMO build installed in `.venv`, use

```bash
torch_lib=$(.venv/bin/python -c 'from importlib.util import find_spec; from pathlib import Path; print(Path(find_spec("torch").origin).parent / "lib")')
DYLD_LIBRARY_PATH="$torch_lib" MPLBACKEND=Agg .venv/bin/python validation/run_esa.py esa_official
```

The runner verifies the checksums, loads the unchanged evaluators and applies their fitness and score functions to the saved JSON. It independently cross-checks the hypervolume with PyGMO at `(n, n)`. The ordinary optimization commands use the core dependencies only.

---

## Testing

```bash
python3 -m unittest discover -s tests -v
```

| Test file | Coverage |
|---|---|
| `test_blocked_n_queens.py` | Official example with all heuristics, unsolvable boards, dead-end detection, admissibility of `admissible_matching`, input validation |
| `test_guest_seating.py` | Cardinality encodings and a small seating formula checked against truth tables, full 100-guest CNF generation, gender balance, invalid input |
| `test_killer_sudoku.py` | Solving, the sudoku.com puzzle with and without givens, uniqueness of the no-givens puzzle, contradictory givens, invalid cages |
| `test_torso_decomposition.py` | Fill-in and permutation validation, the official ESA example, known hypervolumes, the full-permutation width penalty, min-degree, Hill Climbing, deterministic static and dynamic neuroevolution, dynamic fill-in reranking against a full rerank, progress counters, Pareto archive, contribution-based selection and export format |
| `test_cli.py` | End-to-end runs of all four commands, including the negative ESA score, dynamic progress logging and Torso JSON export |

## Limitations

- **Blocked N-Queens:** all solutions have equal cost, so A* gains from heuristics only through ordering and pruning; `domain_pressure` does not scale to 20×20 within the expansion limit.
- **Guest Seating:** the ±3 gender rule is interpreted per table. The cardinality constraints are encoded over all 100 guests per table, which makes the formula large (125,480 variables).
- **Killer Sudoku:** sudoku.com offers no export, so its puzzle was transcribed by hand from the website.
- **Torso:** the static variant cannot adapt to fill-in. The dynamic variant uses local graph features and requires more work to maintain ranks when the graph changes. The finite search budget limits the permutations explored. Neither variant guarantees a better front with a different seed or guarantees global optimality. Greedy contribution pruning can miss the best subset of up to 20 vectors.

## References

- [Assignment 2 — Artificial Intelligence 2026](https://github.com/adrianymeri/Artificial-Intelligence-2026/blob/main/Detyra2.md)
- [Blocked N-Queens — ASP Competition benchmark, KU Leuven](https://dtai.cs.kuleuven.be/events/ASP-competition/Benchmarks/BlockedQueens.shtml)
- [Killer Sudoku — sudoku.com](https://sudoku.com/killer)
- [ESA SpOC 3 — Torso Decompositions](https://optimise.esa.int/challenge/spoc-3-torso-decompositions/About) · [data and description](https://github.com/esa/SpOC3/tree/main/Challenge%201%20Torso%20Decompositions)
- C. Sinz, *Towards an Optimal CNF Encoding of Boolean Cardinality Constraints*, CP 2005
- S. Russell, P. Norvig, *Artificial Intelligence: A Modern Approach*, 4th ed. — A*, CSP and local search
