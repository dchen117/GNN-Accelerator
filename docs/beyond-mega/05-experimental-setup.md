# Experimental setup (residual connections on MEGA; MEGA vs SGCN)

One-page summary for the thesis and slides. The details, and the reason behind each choice, are
in the documents linked from each row.

## 1. Software

| Component | What | Version / source |
|---|---|---|
| Training | `mega_pt/`: PyTorch fake-quant model of MEGA's Degree-Aware quantization (GCN, GIN, GraphSage) | PyTorch 2.15, Python 3.13, NumPy 2.5, SciPy 1.18; CPU training |
| MEGA simulator | `megasim/`: functional model (bit-exact against `mega_pt`'s integer forward pass) + timing model (per-unit closed-form cycles, event model per node and subgraph, checked against a cycle-stepped model of one Combination Tile) | Ours (`docs/simulator/00-design.md`) |
| SGCN simulator | `sgcnsim/`: strip / slice dataflow, BEICSR layout, LRU cache simulation, same timing and DRAM path as megasim | Ours (`docs/sgcn/00-design.md`) |
| DRAM | Ramulator 2.1, HBM1 (HBM1_4Gb, HBM1_2Gbps); request traces replayed by `megasim/dram/replay.cpp`; timing ↔ DRAM fixed point (damped if it oscillates) | CMU-SAFARI/ramulator2 commit 7bead6cb |
| SRAM | CACTI 7.0, 28 nm: per-access energy, leakage, area of each buffer / the cache | `megasim/cacti_28nm.json`, `sgcnsim/cacti_28nm.json` |
| Partitioning | METIS (pymetis), K = ⌈N / capacity⌉, raised until every subgraph fits | `megasim/partition.py` |

Tests: 78 (`pytest tests`).

## 2. Hardware configurations (both designs: 1 GHz, 392 KB on chip, 28 nm)

| | MEGA (baseline) | MEGA + residual (ours) | SGCN (MEGA Tab.V) |
|---|---|---|---|
| Compute | 4 Combination Tiles (8 BSE × 32 C-PE), 256 Aggregation Units, 32 QN units; Tab.IV | + Residual Unpacker, skip multiply-add (X̄·r_d) in the QN units | 4 × SIMD16 aggregation engines, 16 combination MACs (sensitivity: 64, 256), FP32 |
| On chip | Input 64 KB, Weight 48 KB, Combination 96 KB, Sparse 32 KB, Edge 24 KB, Aggregation 128 KB | same (residual staged in the idle 32 KB Input Buffer half, one slot) | one 392 KB, 16-way cache, 64 B lines; slice C = 96, strip 32 |
| Added units, counted | index → bitmap expander (S-15) | + 0.040 mm² residual units | none (skip operand decoder not charged, see `04-mega-vs-sgcn.md`) |
| Area | 1.875 mm² | 1.915 mm² | 2.001 mm² (estimate: cache CACTI + compute gate count) |
| DRAM | HBM1 256 GB/s (sweep: 64–512 GB/s) | same | same |
| Energy | DRAM 7 pJ/bit; SRAM CACTI per 64 B access; PU = Tab.IV power × busy cycles; leakage = CACTI × run time | + added units' power × busy cycles | DRAM 7 pJ/bit; cache CACTI; 32-bit MAC energy scaled to 28 nm; leakage = CACTI × run time |

## 3. Models and training

| | Setting |
|---|---|
| Models | GCN (MEGA vs SGCN, and residual study); GIN-0 and GraphSage (25 sampled neighbours) in the MEGA-only residual study. Single-W layer (Eq. 1) |
| Depth | 2 layers (MEGA's setting), 4 layers plain / residual, 8 layers plain / residual. Hidden 128 (GraphSage 256) |
| Residual | Identity skip on hidden → hidden layers, pre-ReLU form: X⁽ˡ⁺¹⁾ = ReLU(Ã X⁽ˡ⁾ W⁽ˡ⁾ + X⁽ˡ⁾) |
| FP32 pretraining | Adam, lr 0.01, weight decay 5e-4, dropout 0.5, 200 epochs, best-validation epoch kept |
| QAT | MEGA's Degree-Aware quantization: per-degree bit widths b and clip α learned by gradient, loss L_task + λ (M − M_target)², M_target at the 2-bit dense floor; 200 epochs (weights lr 1e-3, α 1e-3, b 2e-2); last epoch reported |
| Operating point | Lowest average bits per non-zero whose QAT accuracy is within 1 point of FP32 (λ swept, `megasim.residual_study.operating_points`) |
| Seeds | Accuracy: mean of 3 seeds. Hardware: seed 0 (seed spread checked on Minesweeper) |

## 4. Datasets

| Set | Dataset | Nodes | Edges (with self-loops) | Features → classes | Split |
|---|---|---|---|---|---|
| Paper (MEGA Tab.II) | Cora | 2,708 | 13,264 | 1,433 → 7 | Planetoid public |
| | CiteSeer | 3,327 | 12,431 | 3,703 → 6 | Planetoid public |
| | PubMed | 19,717 | 108,365 | 500 → 3 | Planetoid public |
| | NELL | 65,755 | 317,305 | 61,278 → 186 | Planetoid public (cost only: QAT accuracy broken) |
| Residual (heterophilic, Platonov et al.) | Minesweeper | 10,000 | 88,804 | 7 → 2 | 10 fixed 50/25/25 splits; seed s uses split s |
| | Tolokers | 11,758 | 1,049,758 | 10 → 2 | same |
| | Questions | 48,921 | 356,001 | 301 → 2 | same |
| | Roman-Empire | 22,662 | 88,516 | 300 → 18 | same |

## 5. Fairness rules for MEGA vs SGCN

- The same network on both designs: MEGA runs the QAT model, SGCN its FP32 parent (SGCN is a
  32-bit design).
- The same system on both: clock, on-chip capacity, Ramulator configuration and address
  mapping, CACTI node, DRAM energy.
- The MEGA baseline is unchanged, with every added unit counted (expander, residual units).
- SGCN's residual is implemented as SGCN describes it: S preloads the systolic registers.
- GCN only, as in MEGA's paper.
- DRAM ratios are computed from bytes (MB = 10⁶ B).

Plan and decisions: `04-mega-vs-sgcn-plan.md`. Results: `04-mega-vs-sgcn.md`. Residual
hardware: `03-residual-hw.md`.
