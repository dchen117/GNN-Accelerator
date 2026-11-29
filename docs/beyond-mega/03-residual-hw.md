# 03 — Residual connections in MEGA: hardware proposal (R3)

**Status (2026-11-29):** design proposed, modelled in `megasim` (timing, Ramulator DRAM, energy,
area) and evaluated on the 8 dataset/model pairs of the minimum-bits study. Background, model
decisions and accuracy studies: `02-residual.md`. Rules (user, 2026-11-25): deviating from MEGA
is allowed for this work, and every added component is counted (no free hardware).

## Summary

**Recommendation: build the skip path into the Encoder.**
- **The design:**
  - add one multiply-add per QN unit;
  - add a small Residual Unpacker;
  - send each residual layer's input X̄⁽ˡ⁾ through DRAM once (write and read), staged in Input
    Buffer space that MEGA's fused sweeps leave idle;
  - no new SRAM.
- **Cost, measured against the same 4-layer model with a free skip path:**
  - time ≈ 0% (the traffic hides under computation);
  - energy +1.8% to +13.5%, all of it DRAM;
  - area +0.040 mm² (+2.1%), from a deliberately pessimistic gate count.
- **What it buys:** the accuracy of the 4-layer residual model, which MEGA cannot run otherwise.
  At the minimum-bits operating points it beats the 2-layer model by +1.7 to +6.0 points on 7 of
  8 pairs, and the 4-layer plain model by +1.1 to +19.5 points on all 8.
- **Without the hardware,** the skip add has to go to the host. Even counting only the extra
  DRAM traffic (no host compute, no host link, no lost fusion), that costs +16% to +132% energy
  and +3% to +8% time over the free skip path. That is 8–14× the proposed design's energy
  overhead on every pair.
- **A dedicated on-chip residual buffer is not worth it.** At 64 KB or 256 KB it costs +0.20 or
  +0.49 mm² (+11% or +26% area), and its leakage cancels the DRAM energy it saves.
- **What the residual does not make cheap is depth itself.** The 4-layer residual model costs
  2.0–3.7× the 2-layer model's energy. Whether that is worth +2 to +6 points is a model choice.
  The hardware question is whether, once a deep model is wanted, the skip path should be on
  chip, and the answer is yes on every metric.

## 1. What the hardware has to compute

Residual layer l (hidden → hidden, `02-residual.md` decisions 1–3) computes:

```
X̄⁽ˡ⁺¹⁾_i = min(round(ReLU(psum_i · e_d · γ_j  +  X̄⁽ˡ⁾_i · r_d)), qmax_d)     r_d = Δ⁽ˡ⁾_d / Δ⁽ˡ⁺¹⁾_d
            └──────── MEGA's Encoder today ───┘   └── skip term ─┘
```

- **The only place this can happen is the Encoder.** It is the one point where a node's
  finished aggregate and a per-node operand meet before quantization. The skip term must be
  added before ReLU and rounding (pre form) or after ReLU and before rounding (post form).
  Either way it is inside the QN unit.
- **The operand is X̄⁽ˡ⁾, the layer's own compressed input.** It is already quantized and
  already counted in Eq.(4)'s memory. No new quantizer or tensor is needed (decision 2).
- **Unmodified MEGA cannot do it at all.**
  - Its datapath has no adder outside aggregation.
  - Aggregation applies Ã to every column, so the skip term cannot be folded into
    X·[W | I]: the I half would be aggregated too.
  - The Encoder never sees X̄⁽ˡ⁾ again after combination.
- **The timing problem.** Under MEGA's Q-28 schedule, X̄⁽ˡ⁾_k is produced by the Encoder in
  sweep l and consumed at once by the fused combination. The skip add for subgraph k happens
  in sweep l+1, after k's aggregation. Between the two, every other subgraph's X̄⁽ˡ⁾ passes
  through the chip (`02-residual.md` §Dataflow). Holding a whole layer needs 0.3–3.1 MB here,
  against MEGA's 392 KB of total SRAM.

## 2. Proposed design

```
                      sweep l (Encoder of layer l−1 → fused combination of layer l)
  Agg. Buffer ──► Encoder (32 QN) ──► X̄⁽ˡ⁾_k ──► Input Buffer half A ──► Decoder ──► BSEs
                                                      │
                                                      └─ DMA ──► DRAM  [x_res_w]   (posted)

                      sweep l+1 (aggregation of layer l → Encoder of layer l)
  DRAM [x_res_r] ──► Input Buffer half B (2 × 16 KB staging, ping-pong over subgraphs)
                                │
                                ▼
                       Residual Unpacker ── 32 values/cycle ──┐
                                                               ▼
  Agg. Buffer ── psum ──► QN unit: psum·e_d·γ_j  +  X̄⁽ˡ⁾·r_d ──► ReLU, round, clip ──► X̄⁽ˡ⁺¹⁾
                                                      ▲
                          r_d table (Weight Buffer) ──┘
```

### Units (all counted in `megasim.energy.ADDED_UNITS`)

| Unit | What | Area | Power (busy) | Busy when |
|---|---|---|---|---|
| **Skip multiply-add** (`res_add`) | Per QN unit: 8 × 16-bit multiply X̄·r_d, binary-point aligner, 24-bit add before ReLU and rounding. 32 units. | 0.031 mm² (≈ 43 k NAND2) | 5.6 mW | Encoder of a residual layer |
| **Residual Unpacker** (`res_unpack`) | Turns staged packages + bitmap into 32 parallel values per cycle: 256-bit package window and barrel shifter, 32-bit prefix-sum popcount, 32 × 8-bit expand network. | 0.0086 mm² (≈ 12 k NAND2) | 2.1 mW | in lockstep with that Encoder |
| **r_d table** | 16-bit per degree per residual layer, next to e_d in the Weight Buffer. | no new SRAM | Weight Buffer energy | loaded with the weights |
| **Staging** | The Input Buffer half that the fused sweeps leave idle (§2.1). | no new SRAM | Input Buffer energy | sweep l+1 |
| **DRAM streams** | `x_res_w` (sweep l, posted) and `x_res_r` (sweep l+1, prefetched with subgraph k's aggregation inputs). | — | 7 pJ/bit | — |
| **Total** | | **+0.040 mm² (+2.1%)** | | |

- **How area and power are estimated:** the S-15 expander method. Gate count × 0.5 µm² per
  NAND2 at 70% utilization; power at the power density of the closest Tab.IV unit (the Encoder
  for the skip add, the Decoder for the unpacker).
- **The skip-add estimate is pessimistic on purpose.** It is 3× the area of MEGA's whole
  Tab.IV Encoder. Scaling that Encoder by its added arithmetic would give about +0.003 mm² and
  +0.5 mW. The conclusions hold either way.
- **The 2-layer baseline pays only area.** The units are clock-gated when idle, so a 2-layer
  model on the extended chip pays the +2.1% area and nothing else.

### 2.1 Design decisions and why

| # | Decision | Why (alternatives with numbers in §3) |
|---|---|---|
| H1 | **Skip add in the QN units, after the per-degree rescale** (r_d table). | The skip operand and the output use different per-degree steps; r_d aligns them with one multiply and no extra rounding. Seeding the Aggregation Buffer with X̄⁽ˡ⁾ (SGCN's way) would need a per-column and per-node rescale of every value plus a second rounding (`02-residual.md` decision 3). |
| H2 | **A new Residual Unpacker; MEGA's Decoder is not reused.** | MEGA's Decoder emits bit-planes for the bit-serial BSEs (§4.1 of the KB), not parallel values. In the fused sweep it is also busy decoding X̄⁽ˡ⁺¹⁾ for combination. Time-sharing it would serialize Encoder and combination, which are what the fusion overlaps. |
| H3 | **X̄⁽ˡ⁾ goes through DRAM, in its compressed form** (packages + bitmap). | The residual operand of a whole layer is 0.3–3.1 MB here and grows with N; the chip has 392 KB. Compressed, the round trip is 1.3–12 MB per inference, and 2–21% of all DRAM traffic. |
| H4 | **Staging in the idle Input Buffer half.** | In fused sweeps, Encoder and combination of a subgraph run node by node out of one Input Buffer half, and the other half is idle (in sweep 0 both halves hold X̄⁽⁰⁾, but no residual is read then). Two 16 KB slots ping-pong over subgraphs. The largest residual block of one subgraph is 12.3 KB on every model here, so staging never stalls (0 wait cycles, 0 spills). If a slot is full, the model delays the prefetch until the oldest subgraph's Encoder drains it. |
| H5 | **Read issued with the aggregation inputs of subgraph k; Encoder waits for it.** | The prefetch has the whole aggregation of subgraph k to arrive. Ramulator shows it always does: time overhead ≈ 0. |
| H6 | **Generalize the add, not the path** (`02-residual.md` Q6). | One per-layer configuration (skip enable, pre/post, source layer, per-degree table, optional per-column table) makes the same unit cover identity, scaled or gated identity, and initial (APPNP-style) residuals. Projection skips (X·W_self) are left out: they double combination, MEGA's dominant cost. |

## 3. Evaluation

**Setup.**
- **Simulator:** `megasim` with the R3 model above, Ramulator 2 HBM1 at 256 GB/s, CACTI 7
  (28 nm) SRAM, 7 pJ/bit DRAM, seed-0 models.
- **Operating points:** the minimum-bits study (`02-residual.md`). Each model runs at the
  lowest bits/nz at which its QAT is within 1 point of its FP32; `*` marks models that never get
  there, which run at their most accurate point.
- **Accuracy:** the 3-seed mean QAT test accuracy from that study.
- **Reproduce:** `python -m megasim.residual_study --dram ramulator --json runs/r3/residual_study.json`.

### 3.1 System view: accuracy vs time and energy

Columns per model: accuracy % / time µs / energy µJ.

| Dataset, model | 2 layers (MEGA) | 4 plain (MEGA) | 4 residual (MEGA + R3) | residual vs 2 layers |
|---|---|---|---|---|
| Minesweeper GCN | 72.07 / 184 / 185 | 69.35 / 605 / 545 | **77.91** / 665 / 635 | +5.8 pts, 3.6× time, 3.4× energy |
| Tolokers GCN | 68.07 / 921 / 2,202 | 66.37* / 2,083 / 5,592 | **71.93** / 2,092 / 5,706 | +3.9 pts, 2.3×, 2.6× |
| Questions GCN | 62.15* / 5,734 / 3,784 | 59.48 / 6,320 / 7,096 | **64.09** / 6,737 / 7,582 | +1.9 pts, 1.2×, 2.0× |
| Roman-Empire GCN | 47.45 / 2,036 / 920 | 33.93 / 2,037 / 1,343 | **53.41** / 3,693 / 1,898 | +6.0 pts, 1.8×, 2.1× |
| Minesweeper GraphSage | 72.17 / 345 / 365 | 69.39 / 1,438 / 1,176 | **77.96** / 1,559 / 1,337 | +5.8 pts, 4.5×, 3.7× |
| Tolokers GraphSage | 71.97 / 590 / 1,738 | 71.45 / 1,186 / 4,685 | **73.71** / 1,333 / 4,842 | +1.7 pts, 2.3×, 2.8× |
| Questions GraphSage | **75.46** / 5,658 / 4,265 | 72.67 / 14,092 / 10,489 | 73.79 / 15,154 / 11,446 | −1.7 pts, 2.7×, 2.7× |
| Roman-Empire GraphSage | 45.81 / 3,570 / 1,492 | 33.06 / 3,803 / 2,427 | **50.08** / 6,864 / 3,372 | +4.3 pts, 1.9×, 2.3× |

- **4 plain is dominated everywhere.** It costs more than 2 layers and is less accurate on every
  pair. So without residual support, a depth-4 MEGA workload has no reason to exist.
- **4 residual is the only way to the higher accuracies** (except Questions GraphSage). The
  2-layer model cannot reach them at any bit width: its FP32 is below the 4-layer residual QAT
  on 7 of 8 pairs. The price is the depth: 2.0–3.7× energy and 1.2–4.5× time.
- **Most of the 4-residual vs 4-plain energy gap is the model, not the skip hardware.**
  Residual models keep more hidden values alive (e.g. Roman-Empire GCN: plain hidden layers are
  nearly dead at 33.9% accuracy). §3.2 isolates the hardware.

### 3.2 Hardware view: cost of the skip path, and the alternatives

All relative to the same residual model, X̄ sizes and schedule with the skip path free (not
buildable; it isolates the hardware cost).

| Dataset, model | residual traffic | **proposed: time** | **DRAM** | **energy** | + 64 KB residual buffer: energy | + 256 KB: energy | host fallback (lower bound): time / DRAM / energy |
|---|---|---|---|---|---|---|---|
| Minesweeper GCN | 1.32 MB | −0.1% | +23.7% | **+13.5%** | +13.6% | +11.6% | +7.7% / +236% / +132% |
| Tolokers GCN | 1.78 MB | +0.0% | +2.5% | **+1.8%** | +2.4% | +3.5% | +2.9% / +22% / +16% |
| Questions GCN | 6.73 MB | +0.0% | +7.3% | **+5.3%** | +7.2% | +11.2% | +3.7% / +69% / +50% |
| Roman-Empire GCN | 3.62 MB | −0.0% | +26.1% | **+12.2%** | +16.3% | +24.4% | +3.2% / +219% / +101% |
| Minesweeper GraphSage | 2.30 MB | −0.1% | +19.6% | **+10.9%** | +12.6% | +15.3% | +6.4% / +216% / +118% |
| Tolokers GraphSage | 2.10 MB | +0.0% | +3.0% | **+2.5%** | +2.9% | +3.3% | +8.3% / +41% / +34% |
| Questions GraphSage | 12.08 MB | −0.0% | +10.2% | **+6.4%** | +9.4% | +16.0% | +3.2% / +106% / +66% |
| Roman-Empire GraphSage | 5.46 MB | −0.0% | +24.0% | **+10.2%** | +14.8% | +24.4% | +3.3% / +253% / +105% |
| Area | | **+0.040 mm² (+2.1%)** | | | +0.24 mm² (+12.8%) | +0.53 mm² (+28.4%) | 0 (but needs a host in the loop) |

- **Time: free.**
  - The residual read is prefetched during subgraph k's aggregation, and the write is posted.
    MEGA's DRAM bandwidth is far from saturated in these sweeps (combination is the
    bottleneck, about 96% busy on the small graphs).
  - The simpler bandwidth-server DRAM model (`--dram m2`) gives +2.0% on Minesweeper GCN, the
    worst case. Ramulator's row-buffer overlap hides even that.
- **Energy: +2% to +14%, all DRAM.** The units themselves are 0.6 µJ on Minesweeper GCN, under
  0.1% of the total.
  - The overhead is largest where the rest of the traffic is small: low-degree graphs
    (Minesweeper, Roman-Empire), where the residual stream is 16–21% of all DRAM bytes.
  - On dense graphs (Tolokers) the Condense/Sparse streams dominate and the residual is 2–3%.
- **The residual traffic is near its floor.**
  - It is the compressed X̄⁽ˡ⁾ written once and read once. Packages are 45–61% of it, and
    bitmaps the rest (hidden density 27–40%, where a bitmap is close to the entropy bound).
  - The only ways to remove it are on-chip storage (next point) or fewer bits on residual
    layers (§4).
- **Dedicated residual buffer: rejected.**
  - It keeps the first S KB of X̄⁽ˡ⁾ on chip and saves 2·S of DRAM per residual layer. But
    CACTI puts 64 KB at 0.20 mm² with 22 mW of leakage. Over a 0.7–15 ms inference, that
    leakage costs as much as or more than the DRAM it saves.
  - Its energy is worse than the proposed design on all 8 pairs at 64 KB, and on 7 of 8 at
    256 KB. It is also +13% or +28% area.
  - It would only win if a whole layer's X̄ fit on chip, which needs MBs.
- **Host fallback: rejected.**
  - Per residual layer, MEGA must export the 16-bit pre-activation aggregate (N·F·2 B, dense)
    and X̄⁽ˡ⁾. The host reads both, adds and re-quantizes, then writes X̄⁽ˡ⁺¹⁾ for MEGA to read
    back.
  - That is 8–14× the proposed design's energy overhead, before charging the host CPU, the
    host link, a synchronization per layer, and the loss of MEGA's Encoder→combination fusion.
  - It also needs the Encoder to have a pass-through mode, which MEGA does not have either.

### 3.3 Other metrics

- **On-chip memory:** no new SRAM. The staging uses ≤ 24.6 KB of the idle 32 KB half (two
  slots of ≤ 12.3 KB).
- **DRAM capacity:** two regions for X̄⁽ˡ⁾ and X̄⁽ˡ⁺¹⁾, used ping-pong because consecutive
  residual layers overlap in one sweep. Here that is 2 × 0.4–3.1 MB.
- **DRAM bandwidth:** peak demand unchanged; the residual streams fill otherwise idle
  bandwidth.
- **Programmability:** the per-layer configuration (H6) covers identity, scaled or gated, and
  initial residuals, pre or post. It is model-agnostic (GCN / GraphSage / GIN differ only in
  e_d and r_d).
- **Correctness:** the integer pipeline is bit-exact against the PyTorch integer reference
  (`megasim.check`, R2). With the skip removed, the check fails, so it does exercise the add.

## 4. Tradeoffs, limitations and next steps

- **Depth is the real cost.** The skip path is cheap, but a 4-layer model is 2–3.7× a 2-layer
  model. For homophilic graphs where 2 layers is already best (Cora, CiteSeer, PubMed in
  `02-residual.md`), the extension only costs +2.1% area. Its value is entirely on workloads
  that need depth: heterophilic and long-range graphs.
- **8 layers is not worth it on these datasets.** It needs the same ~3 bits/nz but scores below
  4 layers (`02-residual.md`, "At 8 layers"). The proposed hardware runs any depth unchanged:
  same streams, same staging.
- **Pessimistic or optimistic modelling:**
  - **Pessimistic:** unit areas (gate counts), and the host fallback is only a lower bound for
    the alternative.
  - **Optimistic:** the Encoder waits for a subgraph's whole residual block instead of
    streaming it; the unpacker's area and power are an estimate, not a synthesis.
  - **Not modelled:** DRAM refresh and the host link.
- **Next steps:**
  - **Residual-aware memory penalty:** fewer bits on X̄ that is read three times. Today
    Eq.(4) weighs every layer input the same, but on residual layers X̄⁽ˡ⁾ also costs DRAM
    traffic (§3.2).
  - **Snake-order sweeps:** alternating subgraph order between sweeps would let the last
    ≤ 32 KB of X̄⁽ˡ⁾ stay in the staging half across the sweep boundary. That saves ≤ 64 KB
    per residual layer, about 1% of energy on the small graphs. Not worth the control yet.
  - **R4:** MEGA + R3 vs SGCN with residual (`sgcnsim --residual`) on the same 4-layer models.
- **Not seed-averaged:** hardware numbers are from seed 0's model; accuracies are 3-seed
  means.

## Files

- `megasim/timing.py`: `HW.res_hw`, `res_stage`, `res_buf`; streams `x_res_w` / `x_res_r`;
  staging model; SRAM accounting.
- `megasim/energy.py`: `ADDED_UNITS` `res_unpack`, `res_add`; CACTI for `res_buf`
  (`megasim/cacti_res_buf.json`).
- `megasim/residual_study.py`: operating-point selection and all variants.
- `megasim/dram/ramulator.py`: region 15 for the residual streams.
- Tests: `tests/test_megasim_timing.py::test_residual_*`.
- Results: `runs/r3/residual_study.json` (not committed; `runs/` is gitignored).
