# Distributed Budgeted Maximum Weight Clique Solver

An exact solver for the **Budgeted Maximum Weight Clique** problem: a recursive
Branch-and-Bound (B&B) search, pruned with a graph-coloring structural bound and a
fractional-knapsack resource bound, distributed across MPI ranks with three
graph-adaptive parallelization strategies. Written for the "Assignment 3: Budgeted
Maximum Weight Clique using MPI" coursework (`MPI assignment.pdf`), implemented in a
single `main.cpp` (~410 lines, C++17 + MPI).

---

## 1. Problem Definition

Given an undirected graph `G = (V, E)`, each vertex `v` carries a **profit** `p(v)`
and a **cost** `c(v)`, and the instance specifies one global **budget** `B`. A subset
`C ⊆ V` is a *clique* if every pair in `C` is adjacent. The goal is to find the
clique maximizing `P(C) = Σ p(v)` subject to `Σ c(v) ≤ B` (sums over `v ∈ C`).

So the budget is a **knapsack-style feasibility constraint layered on top of the
clique constraint**: a single scalar cap on the *sum of vertex costs* in the chosen
clique, not a per-edge cost or a cardinality limit. A vertex can only join the clique
under construction if the running cost plus its own cost stays ≤ `B`
(`main.cpp:148`, `curr_cost + vertices[v].c <= B`); vertices whose individual cost
already exceeds `B` are excluded as roots entirely.

On load (`constructGraph`, `main.cpp:26-61`), vertices are immediately **sorted in
descending order of profit/cost ratio** and the adjacency matrix is re-indexed to
that order (each vertex keeps its original `id` for output). This sort is not
cosmetic — it's load-bearing for both the search order and the knapsack bound
(§2, §4).

**I/O**: input is `N E B`, then `N` lines of `p(v) c(v)`, then `E` edges `u v`.
Output is two lines: total profit, then the sorted original vertex ids in the clique
(`writeOutput`, `main.cpp:172-181`).

---

## 2. Branch-and-Bound Search — `findClique`

The search is `findClique(C_cand, curr_profit, curr_cost, curr_clique)`
(`main.cpp:130-170`), a depth-first recursion carrying four pieces of state:

- `C_cand` — candidates still eligible to extend the *current* partial clique: every
  vertex left in this list is adjacent to *every* vertex already committed, because
  `C_cand` is rebuilt by intersecting with each newly-added vertex's neighborhood
  (see below). This invariant is what makes any completion of the recursion a valid
  clique without needing to re-check adjacency at commit time.
- `curr_profit`, `curr_cost` — running totals for the partial clique, threaded
  through as plain function arguments (not backtracked — each recursive call gets
  its own copies).
- `curr_clique` — the actual vertex list, passed **by reference** and mutated in
  place: pushed immediately before a recursive call, popped immediately after
  (`main.cpp:152` / `167`). This is the one piece of state that *is* explicitly
  backtracked, since it's shared mutable storage across the whole call tree.

**Base case**: `C_cand.empty()` returns immediately (`main.cpp:132-133`) — there's
nothing left to extend with. There is no separate "found a maximal clique, evaluate
it" callback; instead, every time a vertex is actually added inside the branching
loop, its resulting profit is compared against `global_max_profit` right there
(`main.cpp:154-158`) and the global incumbent is updated in place if it's a new best.
So the incumbent can be updated at *any* depth, not just at leaves — a small
clique with high enough profit is recorded the moment it's formed, even before the
recursion tries to extend it further.

**Bound checks before branching** (`main.cpp:135-141`): two upper bounds are
computed on the live `C_cand` — the coloring bound (§3) first, then, only if that
one fails to prune, the knapsack bound (§4). Ordering matters for performance: the
coloring bound is the cheaper/tighter structural filter and is tried first so the
knapsack computation is skipped whenever possible.

**Branching loop** (`main.cpp:143-169`): repeatedly pops one vertex `v` off the
*back* of `C_cand` (why the back specifically matters — see §4, it's the
highest-ratio remaining candidate). If `curr_cost + c(v) ≤ B`:
1. Push `v` onto `curr_clique`; compute `new_profit`/`new_cost`.
2. Update the global incumbent if `new_profit` beats it.
3. Build `C_next` by filtering the *remaining* `C_cand` (after `v` was popped) down
   to only vertices adjacent to `v` — this is the step that both maintains the
   clique-adjacency invariant and shrinks the search space at every level.
4. Recurse: `findClique(C_next, new_profit, new_cost, curr_clique)`.
5. Pop `v` back off `curr_clique` (backtrack) and loop to the next candidate.

If the budget check fails for `v`, that vertex is silently dropped (not pushed,
no recursion) and the loop just continues to the next popped candidate — there's no
`break`, since a later (lower-ratio, typically cheaper) candidate could still fit.

---

## 3. Graph Coloring for Structural Pruning

`colorBound(cand)` (`main.cpp:63-100`) is a **greedy sequential coloring** used
purely to compute an upper bound, not an actual coloring assignment retained by the
caller:

1. Copy and sort candidates by **descending profit** (`main.cpp:66-67`) — a local
   sort, independent of the global ratio order.
2. Walk the sorted list. For each vertex `v`, scan existing color classes *in the
   order they were created*; place `v` into the first class where `v` is
   non-adjacent to every current member (`canBeColored`, checked against the full
   adjacency matrix row for `v`).
3. If no existing class accepts `v` (it's adjacent to at least one member of every
   class so far), **open a new class** containing just `v`, and add `p(v)` to the
   running `bound`.

The bound is valid because vertices inside one color class are pairwise
non-adjacent, i.e. an **independent set** — and a clique, by definition, can contain
at most one vertex from any independent set. So the maximum profit a clique could
still draw from a color class is bounded by that class's single best vertex.
Sorting by descending profit before coloring is what makes the *class-opening*
vertex always that class's maximum: every vertex considered later in the loop has
profit ≤ the vertex that opened the class it eventually lands in, so summing only
the profits added at class-opening time (step 3) is exactly "sum of the max-profit
vertex per color class" — the bound specified by the assignment.

**Pruning condition** (`main.cpp:135-137`):
```cpp
int U_color = colorBound(C_cand);
if (curr_profit + U_color <= global_max_profit)
    return;
```
If even a perfect structural completion (one best vertex per color class) can't
strictly beat the incumbent, the whole subtree under `C_cand` is abandoned — no
`C_next` is ever built for it, and the (more expensive) knapsack bound below is
never computed for this node.

---

## 4. Fractional Knapsack for Budget Pruning — and Why It's Cheap Here

`fractKnpsackBound(cand, remaining_budget)` (`main.cpp:102-128`) is the standard
LP-relaxation bound for 0/1 knapsack: treat remaining candidates as divisible items,
greedily fill the remaining budget in **descending profit/cost ratio** order,
allowing the final item to be taken fractionally.

The interesting implementation detail is that this function does **not** sort its
input — the sort call is present in the source but commented out
(`main.cpp:105-108`), with the code instead iterating the candidate array
**backwards**, from `cand.size()-1` down to `0`. This works only because of an
invariant carried from §1/§2: the *global* vertex array is pre-sorted once by
descending ratio, and every `C_cand`/`C_next` built during the search preserves
elements in that same relative order (ascending ratio front-to-back, since the
initial candidate list is assembled by scanning indices high-to-low — see
`main.cpp:200-203`). Iterating a `C_cand` from back to front therefore visits
candidates in descending ratio order *for free*, with no per-node sort. This is the
same reason the branching loop in §2 pops from `C_cand.back()` — it always takes the
best remaining ratio first, both for the actual search order and for this bound.

For each candidate visited (highest ratio first): if it fits entirely within what's
left of `remaining_budget`, take it whole (`curr_cost += c(v)`, `bound += p(v)`);
otherwise take the fractional remainder — `bound += ratio(v) * (remaining_budget -
curr_cost)` — and stop immediately, since nothing lower-ratio could improve the
bound further.

**Pruning condition** (`main.cpp:139-141`), evaluated only if the coloring bound
did *not* already prune:
```cpp
int U_knap = fractKnpsackBound(C_cand, B - curr_cost);
if (curr_profit + U_knap <= global_max_profit)
    return;
```
A branch survives only if it passes *both* independent tests — neither the
structural (coloring) nor the resource (budget) relaxation can rule it out.

---

## 5. MPI Distribution

### 5.1 Three adaptive strategies

`main()` (`main.cpp:376-407`) selects a strategy from rank count *and* measured
graph properties (`N`, and `density = 2E / (N(N-1))`):

```cpp
if (size == 1 || density == 1.0 || N <= 100 ||
    (density < 0.55 && N <= 200) || (density < 0.25 && N <= 1000))
    singleRank(...);
else if (size < 4)
    roundRobin(...);
else
    masterWorker(...);
```

- **`singleRank`** (`main.cpp:183-209`): rank 0 alone runs the sequential B&B over
  all `N` root vertices. Used for `np == 1`, for complete graphs (`density == 1.0`,
  where the first clique found is already provably optimal — there's nothing left
  to prune around), and for graphs small/sparse enough that the search tree
  collapses almost immediately, making MPI overhead not worth paying.
- **`roundRobin`** (`main.cpp:211-279`, `2 ≤ size ≤ 3`): *every* rank does compute
  — nothing is spent on a pure dispatcher, which matters when only 2-3 ranks exist.
  Root vertices are statically striped: rank `r` takes vertices `r, r+size,
  r+2·size, ...`, each seeding an independent `findClique` subtree.
- **`masterWorker`** (`main.cpp:281-374`, `size ≥ 4`): rank 0 becomes a pure
  dispatcher; ranks `1..size-1` are workers. A worker sends its rank as a request
  (`MPI_Send(..., TAG_REQUEST, ...)`) and blocks on `MPI_Recv(..., TAG_TASK, ...)`
  for the next unassigned root-vertex index, or `STOP_SIGNAL` (`-1`) once the
  master has exhausted `N`. This is **dynamic load balancing**: a worker whose
  subtree prunes out fast immediately asks for another vertex instead of sitting
  idle on a fixed static share, unlike `roundRobin`'s stripe.

### 5.2 Bound sharing — one-sided RMA, not `Isend`/`Irecv`

Both `roundRobin` and `masterWorker` create an **MPI one-sided RMA window**
(`MPI_Win_create`) exposing a single `int` on rank 0 (`shared_global_max`). Before
processing each root vertex, a rank fetches the current global best inside a
passive-target lock epoch:

```cpp
MPI_Win_lock(MPI_LOCK_SHARED, 0, 0, win);
MPI_Get(&updated_max, 1, MPI_INT, 0, 0, 1, MPI_INT, win);
MPI_Win_unlock(0, win);
```

and, whenever its own subtree improves the bound, pushes that improvement back with
an atomic max-reduction:

```cpp
MPI_Win_lock(MPI_LOCK_SHARED, 0, 0, win);
MPI_Accumulate(&local_max, 1, MPI_INT, 0, 0, 1, MPI_INT, MPI_MAX, win);
MPI_Win_unlock(0, win);
```

This is worth stating precisely, because it corrects the external one-line project
summary ("non-blocking bound sharing"), which reads as if it were built on
`MPI_Isend`/`MPI_Irecv`. **It is not.** There is no send/receive pair for the bound
at all, blocking or non-blocking, and rank 0 never posts a matching call or takes
any active step to service these updates. The mechanism is **one-sided passive-
target RMA**: any rank can `MPI_Get`/`MPI_Accumulate` against rank 0's exposed
window at any time, and rank 0 doesn't need to be inside a matching MPI call for
that access to complete — it can be off computing its own subtree. That's precisely
what makes the propagation "non-blocking" in the sense the summary intends: a
tightened bound reaches every other rank's *next* `MPI_Get` without any rank ever
stopping to wait on a synchronizing barrier or a paired message. `MPI_LOCK_SHARED`
also permits concurrent access from multiple ranks (`MPI_Accumulate` with
`MPI_MAX` is used specifically because it's safe under that concurrency), whereas
`Isend`/`Irecv` would additionally require rank 0 to loop polling/testing incoming
requests to actually update a shared value — machinery this code doesn't have.

At the end of a run, `MPI_Allreduce(..., MPI_MAX)` combines every rank's local best
into the true global maximum, and a second `MPI_Allreduce(..., MPI_MIN)` over a
"candidate winner rank" value (a rank's own id if its local max equals the absolute
max and it holds a non-empty clique, else `size` as a sentinel) deterministically
picks one rank to call `writeOutput`, avoiding duplicate or conflicting file writes
(`main.cpp:267-278`, `365-373`).

---

## 6. Measured Results (summary)

`Report.pdf` in this folder benchmarks the master-worker/round-robin modes on a
provided N=500, E=74,743 (density ≈ 0.60), B=90 test graph against a 13.50 s
sequential baseline, reporting a peak of **6.87× speedup at 12 ranks** (1.96 s),
with efficiency falling off at higher rank counts (57.3% at 12 ranks, down to 41.5%
at 16, where speedup actually regresses to 6.64× due to load imbalance and
dispatcher overhead in `masterWorker`). That 12-rank figure is the source of the
externally quoted 6.87× number. No other graph sizes or raw logs are present in this
folder beyond that one table.

---

## 7. Build & Run

```bash
mpic++ -O3 -std=c++17 main.cpp -o main      # or: make
mpirun -np <num_processes> ./main <input_file> <output_file>
```

`make clean` removes the built binary. Input format: `N E B`, then `N` lines of
`p(v) c(v)`, then `E` lines of `u v` edges. Output: max profit on line 1, sorted
vertex ids of the optimal clique on line 2.

---

## 8. Usage

A sequential walkthrough from a clean checkout to a finished run, filling in the
exact mechanics behind §7's summary command.

### 8.1 Prerequisites

- A C++17-capable compiler and an MPI implementation that provides the `mpic++`
  compiler wrapper and `mpirun` launcher (`Makefile:1`). The Makefile invokes
  `mpic++` generically — it does not pin a specific MPI distribution, so either
  **OpenMPI** or **MPICH** works as long as their `mpic++`/`mpirun` are on `PATH`;
  nothing in `main.cpp` or the Makefile favors one over the other. This is the one
  point in this section that isn't pinned down by the code itself.
- The MPI calls used are all part of the MPI-2+ standard one-sided RMA API
  (`MPI_Win_create`, `MPI_Get`, `MPI_Accumulate`, `MPI_Win_lock`/`unlock`, §5.2), so
  the MPI implementation must support one-sided communication — true of any
  reasonably current OpenMPI or MPICH build.

### 8.2 Build

From this folder:

```bash
make
```

which runs exactly `mpic++ -O3 -std=c++17 -o main main.cpp` (`Makefile:5-6`),
producing a single executable named `main`. Equivalently, invoke that compile line
by hand (as already shown in §7). `make clean` deletes the `main` binary
(`Makefile:8-9`).

### 8.3 Preparing an input file

The reader is `constructGraph` (`main.cpp:26-61`); it pulls tokens with `>>`, so
whitespace/newline layout is flexible, but the **token order** is fixed:

1. Three integers `N E B` — vertex count, edge count, budget (`main.cpp:34`).
2. `N` pairs `p(v) c(v)` — integer profit and integer cost, read in order for
   vertex ids `0, 1, ..., N-1` (`main.cpp:37-42`; the id is assigned positionally,
   not read from the file). **Cost must be a positive integer**: `ratio` is
   computed as `p / c` (`main.cpp:41`) with no zero-cost guard, so `c(v) = 0` is a
   division by zero.
3. `E` pairs `u v` — an undirected edge between the two 0-indexed vertex ids from
   step 2 (`main.cpp:53-58`). Self-loops or duplicate edges aren't rejected but
   also aren't meaningful to the algorithm (a self-loop is never consulted since a
   vertex is never checked for adjacency to itself).

Example — a 4-vertex graph, budget 10, with vertices 0-1-2 forming a triangle and
vertex 3 attached only to vertex 0:

```
4 4 10
6 3
5 2
4 4
3 5
0 1
0 2
1 2
0 3
```

Read as: `N=4, E=4, B=10`; vertex 0 has profit 6/cost 3, vertex 1 has profit
5/cost 2, vertex 2 has profit 4/cost 4, vertex 3 has profit 3/cost 5; edges
0-1, 0-2, 1-2, 0-3. (This example is constructed from the parsing logic to
illustrate the format — it is not a file shipped in this repo. No sample input
file or generator script was found alongside `main.cpp`, `Makefile`, or
`Report.pdf` in this folder, so there is no ready-made instance to point at
directly.)

### 8.4 Running the solver

```bash
mpirun -np <num_processes> ./main <input_file> <output_file>
```

- `<num_processes>` is required and passed to `mpirun`/`mpiexec`'s `-np` (or `-n`)
  flag — it is what `MPI_Comm_size` returns as `size` and is the sole input to the
  strategy selection in `main()` (`main.cpp:398-403`, §5.1). It is not passed as a
  program argument to `./main` itself.
- `<input_file>` (required, `argv[1]`) and `<output_file>` (required, `argv[2]`)
  are the only two arguments the program itself reads. If fewer than two are given,
  rank 0 prints `Use: mpirun -np <N> ./main <input> <output>` to `stderr` and every
  rank exits with status 1 (`main.cpp:384-390`).
- There are no optional flags or additional arguments: `argv[3]` and beyond are
  never inspected, so nothing lets you force a particular strategy (`singleRank`
  vs `roundRobin` vs `masterWorker`) from the command line — the choice in
  `main.cpp:398-403` is automatic, driven only by `<num_processes>` and the
  loaded graph's `N`/`density`. To exercise a specific strategy deliberately, pick
  `<num_processes>` and an input graph combination that lands in the branch you
  want (e.g. `-np 1` always takes `singleRank`; `-np 2` or `-np 3` takes
  `roundRobin` unless the graph itself is small/sparse/complete enough to trigger
  `singleRank` first; `-np 4` or more takes `masterWorker` under the same
  caveat).

### 8.5 Expected output

On success, the program writes nothing to `stdout`; the result lands entirely in
`<output_file>`, written once by exactly one rank (`writeOutput`, `main.cpp:172-181`,
§5.2's winner-selection reduction):

```
<total profit of the best clique found>
<original vertex ids in the clique, ascending, space-separated>
```

For the example in §8.3, the optimal budget-feasible clique is `{0, 1}`
(cost 3+2=5 ≤ 10, profit 6+5=11) — adding vertex 2 would cost 3+2+4=9 (still
≤ budget) for profit 15, which is in fact better, so the true optimum there is
`{0, 1, 2}` with profit 15 and cost 9; the output file would read:

```
15
0 1 2
```

The program has **no built-in timing or speedup instrumentation** — no
`MPI_Wtime` call appears anywhere in `main.cpp`, and no per-run performance
numbers are printed. Any timing must be measured externally, e.g.:

```bash
time mpirun -np <num_processes> ./main <input_file> <output_file>
```

### 8.6 Reproducing the §6 speedup comparison

The 6.87× @ 12 ranks figure (§6) comes from `Report.pdf`'s external benchmarking,
not from anything the program prints itself. Reproducing it means running the same
`./main <input> <output>` command at a series of `-np` values against one fixed
input graph and timing each run externally (e.g. with `time`, as above, or any
wall-clock wrapper around `mpirun`):

1. Run at `-np 1` (forces `singleRank`, `main.cpp:398`) to obtain the sequential
   baseline time — Report.pdf's baseline was 13.50 s on its N=500, E=74,743
   (density ≈ 0.60), B=90 graph.
2. Re-run the identical input/output arguments at each rank count of interest
   (e.g. 2, 4, 8, 12, 16 — `-np ≥ 4` takes `masterWorker`, `main.cpp:402-403`),
   recording wall-clock time for each.
3. Compute `speedup(np) = time(-np 1) / time(-np)` and, if wanted,
   `efficiency(np) = speedup(np) / np` to match Report.pdf's reported 57.3% at 12
   ranks and 41.5% at 16.

**Gap**: the specific N=500/E=74,743/B=90 graph behind that 13.50 s baseline and
6.87× figure is not present in this folder — only the summary table in
`Report.pdf` is (§6). Reproducing the exact numbers requires that exact graph
instance (or its generator), neither of which ships here; only the *procedure*
above can be replicated on a similarly-sized/dense graph built per §8.3's format.
