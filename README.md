# Budgeted Maximum Weight Clique — MPI


Distributed Branch-and-Bound solver for the Budgeted Maximum Weight Clique problem using MPI. Given an undirected graph where each vertex has a profit and a cost, the program finds the clique with maximum total profit subject to a global budget constraint, parallelizing the search tree across MPI ranks.

---

## Project Structure

```
Maximum-Weight-Clique/
├── main.cpp        # MPI-based distributed branch-and-bound solver
└── Makefile
```

---

## Build & Run

> **Requirements:** MPI implementation (e.g. OpenMPI), C++17

```bash
mpic++ -O3 -std=c++17 main.cpp -o main

mpirun -np <num_processes> ./main <input_file> <output_file>
```

---

## Input Format

```
N E B
p(0) c(0)
p(1) c(1)
...
p(N-1) c(N-1)
u1 v1
u2 v2
...
```

- `N` — number of vertices, `E` — number of edges, `B` — total budget
- Each of the next `N` lines: `profit cost` for vertex `v ∈ {0…N-1}`
- Each of the next `E` lines: an undirected edge `(u, v)`

### Example

```
4 5 10
4 3
5 4
6 5
7 5
0 1
0 2
1 2
1 3
2 3
```

---

## Output Format

Two lines written to the output file:

```
<max_profit>
<v1> <v2> ... <vk>
```

- Line 1: maximum profit found
- Line 2: space-separated vertex IDs forming the optimal clique, sorted ascending

### Example Output

```
13
2 3
```

---

## Implementation Details

### Branch and Bound (Sequential Baseline)
- **Structural bound (greedy graph coloring):** partitions candidates into independent sets; bounds max additional profit by taking the best vertex from each color class
- **Resource bound (fractional knapsack):** sorts remaining candidates by `profit/cost` ratio; greedily fills remaining budget fractionally to compute an upper bound
- Both bounds must hold; either failing causes the branch to be pruned

### MPI Parallelization
- Rank 0 distributes subproblems from the top of the search tree to worker ranks
- Workers solve subtrees independently and report their local best clique
- Global best is reduced across all ranks at the end

---

## Results

Benchmarks run on the provided test graph: **N = 500, E = 74,743, density ≈ 0.60, B = 90**.
Sequential baseline: **13.50 s**. All parallel runs use the master-worker mode (≥ 4 ranks) or round-robin (2 ranks).

| Ranks | Time (s) | Speedup | Efficiency |
|------:|--------:|--------:|-----------:|
| 1 (sequential) | 13.50 | 1.00× | 100.0% |
| 2  | 7.43 | 1.82× | 90.9% |
| 4  | 4.86 | 2.78× | 69.5% |
| 8  | 2.58 | 5.24× | 65.5% |
| 12 | 1.96 | **6.87×** | 57.3% |
| 16 | 2.03 | 6.64× | 41.5% |

Peak speedup is **6.87× at 12 ranks** (1.96 s vs 13.50 s sequential). At 16 ranks performance slightly regresses — load imbalance and master-dispatcher overhead begin to outweigh added compute.

### Observations

- **Good scaling on dense graphs:** the 0.60-density graph has a hard enough search tree that 12 ranks achieves near-7× speedup with still-reasonable efficiency (57%).
- **Efficiency degrades with more ranks:** drops from 90.9% at 2 ranks to 41.5% at 16, driven by increasing load imbalance (B&B subtree sizes vary wildly) and the master rank spending more time dispatching than computing.
- **Low-density graphs show minimal gain:** sparse graphs prune to completion almost instantly; MPI startup and communication cost dominates, so `singleRank` is used for those cases.
- **RMA bound sharing accelerates pruning across ranks:** when any rank improves the global best, all others immediately get a tighter pruning threshold on their next `MPI_Get` — reducing wasted search without any blocking barrier.

---
