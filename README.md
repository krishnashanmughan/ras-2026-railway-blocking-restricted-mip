# Zero-Based Railway Blocking — INFORMS RAS 2026

A restricted mixed-integer programming approach to the **Railroad Blocking
Problem**, built for the INFORMS RAS 2026 Problem Solving Competition.

**Team Railytics** · Indian Institute of Technology Kanpur

| | |
|---|---|
| **Final rank** | 27 of 130 teams |
| **Final score** | 0.217570 |
| **Cases solved** | 9 / 9, all validator checks passing |
| **Makespan** | 7,643.6 s (2 h 07 min) on a single 10-core workstation |
| **Solver** | Gurobi 13.0.2 |

🔗 [Competition page](https://www.kaggle.com/competitions/informs-ras-2026-problem-solving-competition)

> **Code release note:** The full solver implementation is withheld until the
> competition concludes at the INFORMS Annual Meeting (November 2026). This
> repository currently documents the problem, formulation, and architecture.

---

## The Problem

Railroads consolidate cars into **blocks** at classification yards; each block
travels intact between two yards. A zero-based blocking plan decides which
blocks to operate, how each shipment traverses a sequence of them, and which
physical track route each block follows.

The tension: opening a block costs a fixed charge regardless of how full it is,
pushing toward few heavy blocks — but consolidation forces cars through
intermediate yards, costing handling, mileage, and finite yard capacity.

What makes it combinatorially hard is the **minimum block volume rule (C4)**: a
block may only operate carrying at least 350 / 700 / 1,050 cars depending on its
length. A commodity below its own floor cannot move directly at all — it must
find partners, and whether partners exist depends on every other commodity's
choices. Feasibility of one shipment is a function of the entire plan, which is
exactly the structure that defeats methods reasoning about commodities one at a
time.

**Scale:** 1,477 yards, 106,570 links, ~2,000 demand bundles. The full
formulation carries a binary per ordered yard-pair and commodity type —
several million binaries before routing variables.

---

## Approach: Restricted MIP for Zero-Based Blocking

Rather than attempt the full formulation, we fix a **restricted candidate block
set** in advance — small enough to solve near-optimally, rich enough to contain
good solutions — and solve that restriction exactly with branch-and-cut.

### Thickness-aware candidate generation
A commodity is **thick** if its volume clears its own C4 floor on a direct
block, **thin** otherwise. Thick commodities have a good default (go direct) and
only benefit from a nearly-on-the-way hub; thin commodities have no feasible
direct option and must search further for partners. Detour bounds are therefore
sized asymmetrically:

```
Δk = max(1.15·σk, σk + 50)    if thick
Δk = max(1.60·σk, σk + 300)   if thin
```

This concentrates modelling effort exactly where consolidation decisions are
contested. Candidates comprise the direct block, two-leg routes through ranked
hubs and through locally convenient non-hub yards, extra mega-hub options for
thin commodities, and three-leg routes between mega-hub pairs.

### Hub selection as a p-median problem
Ranking hubs by capacity alone has a measurable blind spot — L3 carries 383 more
thin bundles that are geographically concentrated where a capacity ranking does
not reach. Hub placement is therefore treated as an **uncapacitated p-median
problem** and solved by deterministic **weighted k-medoids** (PAM-style) over
exactly the sub-floor commodities, using true shortest-path distance as the
metric and volume as the weight.

A **bin-covering** pass then confirms which thin commodities can actually be
covered on shared legs, iterated to a fixpoint (dropping a commodity shrinks its
legs, which can drop more).

### Three-tier constraint architecture
The central design decision — each validator constraint is enforced where it is
cheapest:

| Tier | Constraints | Where |
|------|-------------|-------|
| **1 — in the MIP** | Flow conservation (C1), visit limits, track limits (C2), handling capacity (C3), min block volume (C4) | Explicit rows |
| **2 — structural** | Single-path (C7), one commodity type per block (C8), direct-block rule (C9) | Enforced by the encoding itself |
| **3 — post-solve** | Link capacity (C5), circuity (C6) | Physical router + exporter |

Putting C5 in the MIP would need a variable per block per physical link — on
52,608 links, intractable. Deferring it cost nothing measurable: **zero
commodities stranded by C5 repair** across all nine cases, peak link utilisation
0.986, peak circuity 1.0789 against a 1.3 bound.

### Physical routing & repair
Batched multi-source Dijkstra routes all blocks at once; overloaded links are
resolved by re-running Dijkstra with a prohibitive toll, accepting a detour only
if it violates neither C6 nor another link's capacity. The exporter then
iterates C4/C2/C3 repairs to a fixpoint — a **ruin-and-recreate** loop where
each pass rebuilds infeasible portions by shortest-path insertion — and
self-validates before writing.

---

## Results

| Case | Layer × mult | Binaries | Status | Gap | Served |
|------|-------------|----------|--------|-----|--------|
| 0 | L1 × 0.5 | 234,630 | time limit | 0.758% | 94.13% |
| 1 | L1 × 1.0 | 230,128 | optimal | 0.097% | 97.63% |
| 2 | L1 × 2.0 | 207,084 | optimal | 0.053% | 99.20% |
| 3 | L2 × 0.5 | 230,840 | time limit | 0.471% | 94.13% |
| 4 | L2 × 1.0 | 227,616 | optimal | 0.097% | 97.63% |
| 5 | L2 × 2.0 | 206,016 | optimal | 0.063% | 99.20% |
| 6 | L3 × 0.5 | 368,812 | time limit | 1.613% | 92.13% |
| 7 | L3 × 1.0 | 383,098 | time limit | 0.123% | 97.59% |
| 8 | L3 × 2.0 | 544,196 | optimal | 0.089% | 99.20% |

**The low-multiplier tier is uniformly hardest** — exactly what the formulation
predicts. Halving demand pushes more commodities below their C4 floors, turning
would-be trivial direct assignments into contested consolidation decisions. The
2.0× cases have the largest models yet converge fastest, because abundant volume
makes most floor constraints slack.

Over 97% of the optimality gap closes in the first 40% of wall clock.

---

## Honest findings

The technical report documents two components that measurement showed **did not
help**, and one formulation weakness:

- **The Phase 2.5 MIP polish contributed nothing** — no feasible solution found
  within its 30 s budget in any of the nine cases.
- **The big-M coefficient in the C4 linking row was badly chosen.** Using the
  total commodity-type volume (~2.3M cars) as the upper bound let the LP set
  `y_b ≈ 0.001` and still satisfy the row, making block-opening nearly free.
  The result is visible in the node counts: eight of nine cases never left the
  root node, and the best bound never moved more than 0.0022% off the root LP.
  The aggressive heuristic settings were compensating for a formulation
  weakness rather than exploiting structure. **This is the single
  highest-value improvement available** and is measured but not part of the
  submitted result.
- **L1 and L2 are byte-identical instances** under different demand numbering;
  cases 3–5 could have been remapped rather than re-solved, reclaiming ~4,770 s
  of solver time for the L3 cases that needed it.

---

## Implementation

Pure Python (NumPy, SciPy, pandas) with Gurobi via `gurobipy`. Performance
paths avoid per-row iteration: vectorised CSV ingestion, CSR edge arrays
extracted once and shared across phases, dense OD distance matrix, single
batched multi-source Dijkstra.

**Concurrency.** All nine cases run as concurrent processes at
`max(2, cpu_count/9)` threads each. A MIP of this shape does not scale well to
high thread counts, so nine concurrent two-thread solves extract far more
throughput from a ten-core box than nine sequential twenty-thread solves —
turning a ~7-hour sequential run into a 2-hour concurrent one. Memory is
co-binding: nine simultaneous MIPs share 32 GB, which the restricted candidate
pool makes feasible.

**Determinism.** `Seed=42` on every model; candidate generation, hub selection,
and bin covering are deterministic by construction (sorted iteration orders, no
sampling).

```
ras_solver/
├── config.py               # Constants, commodity logic, Class-I handling
├── data_loader.py          # GMNS ingestion, CSR graph, OD distances
├── candidate_engine.py     # k-medoids hub selection, bin covering
├── primal_builder.py       # ServiceNetwork: routing, volumes, C4/C6
├── physical_router.py      # Physical routing + C5 repair
├── exporter.py             # Feasibility repair, JSON export, self-validation
├── run_zbb_pipeline.py     # Restricted MIP solver (submission path)
├── run_benders_pipeline.py # Benders–Lagrangian warm start
└── run_batch_and_score.py  # Concurrent 9-case batch + official scoring
```

## Setup

```bash
pip install -r requirements.txt
```

Requires a [Gurobi licence](https://www.gurobi.com/academia/) (free for
academics). Competition datasets are distributed via the Kaggle competition
page and are not redistributed here.

## Report

The full technical report — formulation, methodology, computational study, and
references — is in [`technical_report.pdf`](technical_report.pdf).
