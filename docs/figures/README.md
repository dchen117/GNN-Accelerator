# Presentation figures

Regenerate: `pip install matplotlib && python docs/figures/make_figures.py` (PNG at 200 dpi for
slides + SVG). Every number comes from `runs/r3/residual_study.json` and `runs/cmp/*.json`; details
in `docs/beyond-mega/03-residual-hw.md` (architecture) and `04-mega-vs-sgcn.md` (comparison).

Suggested order: the two architecture figures, then motivation (1), cost (2–3), comparison (4–8),
and the residual-specific comparison (9–10).

## Architectural changes

### `arch_residual_datapath.png` — the residual path added to MEGA
MEGA's fused sweep (aggregate → Encoder → combine) with the new parts in orange. The Encoder writes
each layer's quantized input X̄⁽ˡ⁾ to DRAM as it produces it (posted DMA write). One sweep later the
same rows come back into the half of the Input Buffer that the baseline leaves idle, a new Residual
Unpacker turns MEGA's packed format back into 32 values per cycle, and each QN unit adds
X̄⁽ˡ⁾ · r_d before ReLU and rounding. r_d = Δ⁽ˡ⁾_d / Δ⁽ˡ⁺¹⁾_d puts the skip value on the output's
per-degree quantization step, so there is only one rounding. Cost: +0.040 mm² (+2.1%), no new SRAM.

### `arch_single_slot_timeline.png` — why one staging slot is enough
One sweep on Minesweeper, three subgraphs, measured per-subgraph cycle counts. The Encoder needs
4–8 cycles per node, combination 25–70, so each subgraph's Encoder finishes long before its
combination does. Subgraph k+1's residual fetch (orange, ≈ 128 cycles) only has to land between
the end of k's Encoder (slot free) and the start of k+1's own Encoder, which here is also when
k's combination ends (≈ 5,200 cycles). Bar lengths are per-subgraph medians from megasim for this sweep. Aggregation
(≈ 1,200 cycles) is the AUs' outer-product rate, 2 edges per cycle at 128 features (Q-25), over the
subgraph's ≈ 2,300 edges. Aggregation of k+1 can start once k's has finished, but k+2 must wait
for k's Encoder to drain its Aggregation Buffer half (ping-pong), so the AUs are idle most of the
time: combination is the bottleneck. The Encoder and combination run fused node by node (each
node is combined as soon as it is encoded), which is why their bars start together. The AU bars
are labelled with the Aggregation Buffer half they fill (ping-pong A / B): subgraph 2 may
aggregate before subgraph 1's Encoder runs because subgraph 1's partial sums sit untouched in the
other half. The whole idle 32 KB half
is therefore used as a single slot: no double buffering, no stall (single vs double slot ≤ 0.08%
time).

## Evaluation: the residual hardware

### 1. `eval_residual_accuracy.png` — why residuals are worth building
Test score of the QAT models at their minimum-bits points: ROC-AUC on Minesweeper, Tolokers and
Questions (binary and class-imbalanced; Platonov et al. report ROC-AUC for them, 50% = chance),
accuracy on Roman-Empire (18 classes), as the footnote says. Going from 2 to 4 layers without a
residual loses accuracy on every pair (Roman-Empire collapses, 47 → 34); with the residual the
4-layer model is the most accurate on 7 of 8 pairs (up to +6 points). The exception is Questions
GraphSage, where 2 layers is best.

### 2. `eval_residual_overhead.png` — what the residual path costs, and the alternatives
Energy over the same model with a free skip path. The proposed design costs +1.8–13.5% energy
(all DRAM traffic for the round trip) and time ~ 0 (within the simulator's resolution). A dedicated 64 or 256 KB
residual buffer costs more energy on almost every pair (its access and leakage energy exceed the
DRAM it saves) and 13–28% more area; letting the host CPU do the skip add costs 8–13× the
proposed design's overhead even as a lower bound. The host bar counts only the extra DRAM traffic
per residual layer at 7 pJ/bit: MEGA writes its 16-bit pre-activation aggregate (N·F·2 B) and
X̄⁽ˡ⁾, the host reads both, adds and re-quantizes, writes X̄⁽ˡ⁺¹⁾, and MEGA reads it back. Host
compute, the host link, a sync per layer and MEGA's lost Encoder→combination fusion are not
charged (`megasim/residual_study.py`).

### 3. `eval_area.png` — silicon
MEGA (Tab.IV, + index expander, + residual units) is 1.92 mm²; SGCN in MEGA's Tab.V configuration
is 2.00 mm² (cache from CACTI, compute from a gate-count estimate). The residual path is the thin
orange sliver: 0.040 mm².

## Evaluation: MEGA vs SGCN (GCN, same networks, same DRAM/SRAM/energy models)

### 4. `eval_mega_vs_sgcn.png` — headline
Geomeans of MEGA's speedup, DRAM reduction and energy saving over SGCN. MEGA wins everywhere:
5.5× / 8.3× / 8.1× on the paper's datasets, 5.1× / 12.7× / 13.0× on the heterophilic ones. With
4-layer residual models the speedup jumps to 19.7× against SGCN as MEGA's paper configured it
(16 combination MACs), but only 7.3× / 4.1× against an SGCN with 64 / 256 combination MACs:
the deep-model speedup is mostly SGCN's narrow combination engine. DRAM and energy savings
(7.5×, 8.4–10.5×) hold regardless. Datasets: the paper group is Cora, CiteSeer, PubMed and NELL;
every other group is Minesweeper, Tolokers, Questions and Roman-Empire. Each dataset has one GCN per depth (2L, 4L + res, 8L + res), run in full precision (FP32) on SGCN and quantized on MEGA. The three 4L + res groups share the same models; only SGCN's number of combination MACs (and its area) differs.
Fairness: at about equal area (MEGA 1.9 mm², SGCN 2.0 mm²) the 16-MAC SGCN is the iso-area
comparison; the 64 / 256-MAC SGCNs get more silicon than MEGA (2.3 / 3.5 mm², area charged), so
their speedups are conservative for MEGA.

### 5. `eval_sgcn_comb_width.png` — the fairness check on SGCN's configuration
Per dataset, 4-layer residual models. MEGA's Tab.V gave SGCN 16 MACs, enough for 2-layer models
whose only combined layer is the small output layer; with hidden 128 × 128 layers those MACs are
98% of SGCN's time. Widening them (area charged: 2.3 / 3.5 mm²) cuts MEGA's speedup from 14–32×
to 2.6–8.5×. This is the comparison to quote for deep models.

### 6. `eval_accuracy_energy.png` — the lead is not bought with accuracy
Accuracy vs energy per inference (log). Each MEGA line is one model at every bit width we trained;
the diamonds are SGCN running the FP32 model. Labels give each line's lowest and highest bit level
(average bits per non-zero, 2.0–4.5 b overall). Every MEGA point, including the most accurate
(within 0–2.2 points of FP32), uses 7–19× less energy than SGCN.

### 7. `eval_bandwidth.png` — sensitivity to DRAM bandwidth
Inference time from 64 to 512 GB/s. MEGA is flat (≤ 0.8% change; ≤ 5.5% on Questions at 64 GB/s);
SGCN slows down sharply where it is DRAM-bound (PubMed 2.7 → 6.7 ms), so MEGA's lead grows when
bandwidth is scarce. Why: SGCN's 2-layer runs gather rows of a dense FP32 intermediate T (PubMed:
N × 128 × 4 B ≈ 10 MB, 26× the cache) in neighbour order, so the aggregation phase hits the cache
only 10% of the time, and every miss is a random 64 B DRAM read; that phase runs at the DRAM's
pace (60% of time stalled at 64 GB/s, 11% at 256). MEGA moves about 7× fewer bytes (low-bit,
compressed), in long sequential streams per METIS subgraph, while its combination array is the
bottleneck. It uses about 17 GB/s on average, which is under half of even 64 GB/s, so its DRAM
never limits it. Deep SGCN runs are combination-bound and flat.

### 8. `eval_sparsity.png` — does the residual make features sparser?
Non-zero density of each hidden layer, plain (dashed) vs residual (solid), as MEGA stores it
(quantized) and as SGCN stores it (FP32). SGCN's case for residual models is that they are
sparser; here the residual makes MEGA's features denser in 10 of 12 layers and SGCN's in 5 of 12,
because ReLU(ÃXW + X) adds a non-negative X.

## Evaluation: residuals on both accelerators

### 9. `eval_skip_cost.png` — cost of the skip path on each design
Increase in DRAM traffic and energy from the skip path, same model with and without it. SGCN's
is ≤ 0.3%: its skip operand is the strip's own rows, which it has just read and still holds in its
cache. MEGA never writes X̄⁽ˡ⁾ to DRAM in the baseline, so its skip path is a round trip:
+2–26% DRAM / +2–14% energy at 4 layers, +3–35% / +3–18% at 8 layers, with no time cost.

### 10. `eval_depth_lead.png` — residual depth narrows MEGA's memory lead
MEGA ÷ SGCN DRAM reduction falls from 12.7× (2 layers) to 7.5× (4 + residual) to 4.5×
(8 + residual); energy saving from 13.0× to 10.5× to 8.5×. Two causes: MEGA pays one round trip per
residual layer, and SGCN's large fixed FP32-input cost is amortized over more layers. Improving
the residual path's traffic (e.g. fewer bits for a residual layer's X̄⁽ˡ⁾, whose bit width is paid three times: in
combination, and in the DRAM write and the DRAM read of the round trip) is the natural next
step.

### (backup) per-workload tables
`docs/beyond-mega/04-mega-vs-sgcn-tables.md`.
