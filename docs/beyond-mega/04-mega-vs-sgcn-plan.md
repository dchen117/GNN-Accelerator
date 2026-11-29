# MEGA vs SGCN: experiment plan (for review)

Status: **proposal, 2026-11-29. Nothing below has been run.** Once reviewed, the results go in
`04-mega-vs-sgcn.md` and the tooling in `sgcnsim/` / `megasim/` as noted per experiment.

Two groups:
- **Part 1 (C1–C7)** compares MEGA and SGCN in general: performance, memory, energy, area,
  sensitivity.
- **Part 2 (R1–R6)** focuses on residual connections: what the skip path costs each design,
  and whether MEGA's advantage holds on residual models.

## 0. Ground rules (fairness)

| Rule | Why |
|---|---|
| **Same model, graph and node features on both designs.** MEGA runs the QAT model of a run; SGCN runs the FP32 checkpoint the QAT was fine-tuned from (G-02). | SGCN is a 32-bit design (MEGA Tab.V, SGCN §VI-A), so it cannot use MEGA's quantization. Using the run's own FP32 parent makes it the same network. |
| **Operating point = minimum bits within 1 point of FP32** (`megasim.residual_study.operating_points`). Report accuracy next to every cost: MEGA's 3-seed QAT and SGCN's 3-seed FP32. | Cost comparisons only mean something at comparable accuracy. |
| **Same system:** 1 GHz, 392 KB on chip, Ramulator HBM1 256 GB/s with the same configuration and address mapping, CACTI 7.0 28 nm, 7 pJ/bit DRAM. | MEGA §VI-A-3. Already true of both simulators. |
| **MEGA as baseline is unchanged** (expander counted, S-15). **MEGA + R3** counts every added unit, stream and table (`03-residual-hw.md`). | The user's no-free-hardware rule. |
| **SGCN's residual as SGCN describes it:** S initializes the systolic registers, and S is read through the cache with the strip's other reads (G-08). No added SGCN hardware. | SGCN Eq.(2), §V-F. It takes the **pre** form, ReLU(ÃXW + S), which is the form of all our residual operating points. |
| **Hardware numbers from seed 0; accuracies are 3-seed means.** | As in `03-residual-hw.md`. Seed spread of hardware cost is checked once (C1). |

## 1. Prerequisites

| # | What | Why | Size |
|---|---|---|---|
| P0 | **Fix a regression in `sgcnsim/workload.py`.** Commit 9dd41bd (2026-11-25, pre/post residual forms) moved `hidden.append(...)` inside the `post` branch. Since then `load_workload` returns no hidden features for plain and pre-residual models, so sgcnsim cannot simulate them. Checked: Cora returns 0 hidden layers. `runs/hw/sgcn.json` dates from 2026-11-23, before the bug. Add a test that fails on it. | Blocks every SGCN run. | One line plus a test. |
| P1 | **Regression check:** rerun SGCN on the four paper datasets and compare with `runs/hw/sgcn.json`. Rerun MEGA too, since `megasim_m3.json` predates R3 (R3 code with `res_hw` off should change nothing). | Confirms both simulators still reproduce the 2026-11-23 table before anything new is built on them. | Minutes. |
| P2 | **(Decision D1) GraphSage in sgcnsim.** Our GraphSage is single-weight mean aggregation over A+I with 25 sampled neighbours (`mega_pt/model.py`), the same dataflow as GCN with different Ã values. sgcnsim needs the same fixed evaluation sample megasim uses, and the 1/d weights. | Half the residual study's models are GraphSage. MEGA's paper compares with SGCN on GCN only, so this goes beyond the paper. | Small: workload loader plus a test. |
| P3 | **A common results script**, `sgcnsim/study.py` (or extend `megasim/residual_study.py`). It runs both designs at the same operating points and writes one JSON with matching fields: cycles, DRAM bytes per stream, energy split, area, hit rates and densities. | One source for every table below. | Small. |

## 2. Workloads

| Set | Models | Datasets | Configurations |
|---|---|---|---|
| **Paper** | GCN | Cora, CiteSeer, PubMed, NELL (`runs/hw/gcn_*`) | 2 layers |
| **Residual** | GCN (+ GraphSage if D1) | Minesweeper, Tolokers, Questions, Roman-Empire | 2L, 4L plain, 4L pre-residual at their min-bits points (all 24 checkpoints exist, FP32 parents included) |
| **Depth** | GCN (+ GraphSage) | Minesweeper, Questions, … (whichever `runs/minbits8` covers) | 8L plain / residual |

Not included (decision D4): Amazon-Ratings and City-Networks Paris (no min-bits operating
points; they would need new QAT sweeps), and Reddit (does not fit the container,
`docs/sgcn/00-design.md`).

## 3. Part 1: MEGA vs SGCN in general

| # | Question | Setup | Metrics and output |
|---|---|---|---|
| **C1** | Does the 2026-11-23 comparison still hold with the current simulators? | Paper set, 2L GCN, both designs. Seeds 1 and 2 on Cora and PubMed to measure how much hardware cost varies with the seed. | MEGA ÷ SGCN speedup, DRAM reduction and energy saving, against the paper's ratios (`sgcnsim.compare`). Seed spread. |
| **C2** | Does MEGA's advantage carry over to other kinds of graph (heterophilic, larger, different degree and feature sparsity)? | Residual set, **2L** models. | Same ratios per dataset, plus geomeans. Graph statistics next to them: N, E, mean degree, X⁽⁰⁾ density, hidden density (FP32 and quantized). |
| **C3** | Where do time, traffic and energy go on each design? | C1 + C2 runs (no new simulation). | **Time:** per phase or sweep, with unit utilization (MEGA BSE/AU/Encoder; SGCN SIMD engines/MACs) and the DRAM stall share. **DRAM:** bytes per stream (input features, hidden features, topology, weights, partial sums or B̄, outputs). **Energy:** DRAM / SRAM / compute / leakage. **On chip:** MEGA per-buffer accesses; SGCN hit rate. |
| **C4** | How much memory does each design need? | C1 + C2 runs, plus a small offline script. | **DRAM footprint** per inference: stored features per layer (MEGA packed X̄ + bitmaps vs SGCN BEICSR FP32, dense T), topology, weights. **Bits per feature value** stored. **Traffic ÷ footprint** (re-read factor). **Bandwidth:** average and peak (per 1k-cycle window) against 256 GB/s. |
| **C5** | What do you pay in silicon, and what is the efficiency? | No new simulation; needs SGCN's compute area (decision D3). | Area (MEGA Tab.IV + expander [+ R3]; SGCN cache + engines), energy per inference, energy-delay product, inferences/s per mm². |
| **C6** | Are the conclusions robust to the system parameters? | Subset: Cora, PubMed, Roman-Empire, Questions (GCN, 2L). DRAM 128 / 256 / 512 GB/s. On-chip memory 196 / 392 / 784 KB, scaled on **both** designs. MEGA: all buffers scaled ×0.5/×2, which changes the subgraph capacity and the partition; SGCN: cache size. | Ratios against the parameter. Shows whether MEGA's lead comes from compute (stable when bandwidth changes) or from traffic. |
| **C7** | Accuracy against cost. | Existing MEGA QAT runs at several bit levels (`runs/minbits`, `runs/res5q`): one MEGA simulation per level. One SGCN point per model (FP32). | Pareto plot of accuracy against energy and time per dataset: MEGA's bit sweep against SGCN's single point. Shows how much of MEGA's advantage needs low bits. |

## 4. Part 2: residual connections

| # | Question | Setup | Metrics and output |
|---|---|---|---|
| **R1** | **What does the skip path itself cost each design?** | 4L pre-residual models. MEGA: R3 vs the same model with the skip free (already in `runs/r3/residual_study.json`). SGCN: `--residual` vs the same workload without the S reads. | Δtime, ΔDRAM (per stream), Δenergy, Δarea, extra on-chip storage, absolute and in %. MEGA's rejected designs (dedicated 64/256 KB buffer, host fallback) as reference rows. |
| **R2** | **Do residuals make features sparser, as SGCN claims (Fig.1–2), on our models?** | Hidden features of 4L plain vs 4L residual, per layer. FP32 (what SGCN sees) and quantized (what MEGA sees). | Per-layer density (FP32 non-zero; quantized non-zero), MEGA bits/nz and packed bytes per node, SGCN BEICSR bytes per node. Then how this feeds each design's feature traffic. This is SGCN's own argument for residual models, so it may narrow MEGA's lead. |
| **R3** | **Does MEGA's advantage hold on residual models?** | Residual set: 2L, 4L plain, 4L residual on both designs. | MEGA ÷ SGCN speedup, DRAM and energy for each configuration, next to accuracy. Main question: is the ratio at 4L residual larger or smaller than at 2L? Also each design's 4L-res ÷ 2L cost (price of depth). |
| **R4** | **How does the residual cost scale with depth?** | Depth set: 2 / 4 / 8 layers, residual (plain for reference). | Cost per layer, skip-path share of time / DRAM / energy against depth, both designs. MEGA keeps two DRAM regions for X̄ at any depth; SGCN keeps each layer's X in DRAM anyway. |
| **R5** | **Memory cost of residuals.** | R1 + R3 runs plus the offline footprint script (C4). | **DRAM capacity:** MEGA's two X̄ regions vs SGCN's (none extra: X⁽ˡ⁾ is already stored). **Traffic:** residual bytes as a share of total traffic, and against the layer's own feature traffic. **On chip:** MEGA's staging (≤ 12.3 KB of the idle Input Buffer half) vs SGCN's cache pressure (extra misses from S reads). |
| **R6** | **Does the residual overhead stay hidden when bandwidth is scarce?** | 4L residual on the C6 subset (Roman-Empire, Questions, Minesweeper; GCN). DRAM 64 / 128 / 256 GB/s. Skip on vs free on both designs. | Δtime against bandwidth. MEGA's R3 overhead is about 0 at 256 GB/s because MEGA's DRAM is mostly idle; SGCN is DRAM-bound, so its S reads may cost time directly. Finds the bandwidth at which each overhead becomes visible. |

## 5. Decisions for you

| # | Question | Options | Recommendation |
|---|---|---|---|
| D1 | GraphSage on SGCN? | (a) GCN only, as MEGA's paper does. (b) Add GraphSage to sgcnsim (P2). | **(b).** The change is small, and the GraphSage results differ from GCN in the residual study (Questions GraphSage is the one pair where 2 layers wins). |
| D2 | SGCN precision? | (a) FP32 only (Tab.V). (b) Also an SGCN with 16-bit features as a sensitivity row. | **(a).** That is how MEGA compares. (b) needs our own guess at how SGCN's datapath narrows. |
| D3 | SGCN compute area for C5? | (a) Cache area only (what we have, 1.44 mm²). (b) Estimate engines and MACs with the gate-count method used for R3's units. | **(b)**, labelled as an estimate. Otherwise C5 compares MEGA's full chip against SGCN's memory only. |
| D4 | More datasets? | (a) The two sets above. (b) Add Amazon-Ratings and City-Networks Paris (new QAT min-bits sweeps first). | **(a).** (b) costs several hours of training per dataset and adds nothing new about residuals. |
| D5 | Sensitivity scope (C6, R6)? | (a) As written. (b) Bandwidth only. (c) Skip. | **(a)** for the bandwidth sweep. The on-chip sweep is the more expensive half (repartitioning plus CACTI for each size); drop it if time matters. |

## 6. Order and cost

1. P0 → P1 (gate: the 2026-11-23 table reproduces) → P3, P2 if D1(b).
2. C1, C2, R1, R3 first: these give the headline tables. The MEGA side is already simulated for
   the residual set (`runs/r3/residual_study.json`), so this step is mostly SGCN runs: 4 (paper) +
   12 (GCN residual set) + 12 (GraphSage, if D1) workloads.
3. C3, C4, C5, R2, R5: analysis of the same runs plus the offline footprint script.
4. R4, C7: more simulations of existing checkpoints (8-layer runs; MEGA bit levels).
5. C6, R6: sensitivity sweeps on the subset.

SGCN run time on the residual-set graphs has not been measured. It is about 8 cached line reads
per edge per layer (Tolokers: 0.5 M edges; Questions: 0.15 M), so it fits in memory. It will be
timed on the first runs before the sweeps are scheduled. MEGA's Ramulator runs take 1 s – 4 min
each (`runs/r3/residual_study.log`).
