# GNN-Accelerator: residual connections on a quantized GNN accelerator

This repository studies whether **residual (skip) connections** can be added to **MEGA**, a GNN
accelerator built on degree-aware mixed-precision quantization (Zhu et al., HPCA 2024), and how
MEGA then compares with **SGCN** (Yoo et al., HPCA 2023), the accelerator that already supports
residuals.

It contains:
- a PyTorch model of MEGA's quantization-aware training, extended to deeper models with residuals;
- simulators of MEGA (bit-exact functional model plus timing, DRAM, energy and area) and of SGCN;
- design notes that record every decision and the reason for it.

## The two questions

1. **Q1: residuals on MEGA.** Can residual connections keep their accuracy benefit under MEGA's
   quantization, and what hardware do they need?
   - **Accuracy:** on four heterophilic datasets, the 4-layer residual model is the most accurate
     model on 7 of 8 dataset/model pairs, at about one extra bit per value.
   - **Hardware:** a skip multiply-add in MEGA's Encoder, a Residual Unpacker, and a DRAM round trip
     for the skip operand, staged in Input Buffer space MEGA leaves idle.
   - **Cost:** +2.1% area, run time unchanged within the simulator's resolution, +1.8–13.5% energy.
2. **Q2: MEGA vs SGCN on deeper models.** MEGA was only compared with SGCN on 2-layer models
   without residuals. Does it still win on 4- and 8-layer residual models?
   - **It still wins on every workload,** but depth narrows its lead: its DRAM lead falls from
     12.7× at 2 layers to 7.5× at 4 and 4.5× at 8.
   - **The deep-model speedup depends on SGCN's configuration:** it is 4.1–7.3× once SGCN's
     combination engine is sized for hidden layers (19.7× with the configuration MEGA's paper used).

The full results, with the reasoning behind each number, are in
[`docs/beyond-mega/`](docs/beyond-mega/).

## Repository layout

| Path | What it is |
|---|---|
| [`mega_pt/`](mega_pt/README.md) | PyTorch model of MEGA's degree-aware quantization (GCN, GIN, GraphSage): datasets, FP32 pretraining, QAT, integer reference, result tables. Our extensions: `--layers` and `--residual`. |
| [`megasim/`](megasim/README.md) | MEGA simulator: functional model (bit-exact against `mega_pt`), timing model, Ramulator 2 DRAM replay, CACTI-based energy and area, and the residual-hardware study (`residual_study.py`). |
| [`sgcnsim/`](sgcnsim/README.md) | SGCN simulator in MEGA's comparison configuration: blocked dataflow, BEICSR layout, LRU cache simulation, same DRAM and energy models as `megasim`, and the MEGA-vs-SGCN study scripts. |
| [`tests/`](tests/) | Unit tests for the quantization model and both simulators (`pytest tests`). |
| [`docs/mega-kb/`](docs/mega-kb/README.md) | Knowledge base on the MEGA paper: what it states, derivations, and open questions with the decision we took for each (Q-xx). |
| [`docs/simulator/`](docs/simulator/00-design.md) | Design of `megasim` and its decisions (S-xx). |
| [`docs/sgcn/`](docs/sgcn/00-design.md) | Design of `sgcnsim` and its decisions (G-xx). |
| [`docs/beyond-mega/`](docs/beyond-mega/) | Our work beyond the MEGA baseline (see below). |
| [`docs/figures/`](docs/figures/README.md) | Result figures (PNG and SVG), the script that draws them, and an explanation of each. |

### Where to start reading

1. [`docs/beyond-mega/05-experimental-setup.md`](docs/beyond-mega/05-experimental-setup.md):
   one-page summary of the software, hardware configurations, models, datasets and fairness rules.
2. [`docs/beyond-mega/03-residual-hw.md`](docs/beyond-mega/03-residual-hw.md): the residual
   hardware design, the alternatives we rejected, and its cost (Q1).
3. [`docs/beyond-mega/04-mega-vs-sgcn.md`](docs/beyond-mega/04-mega-vs-sgcn.md): MEGA vs SGCN
   results (Q2). Per-workload tables are in `04-mega-vs-sgcn-tables.md`.
4. [`docs/figures/README.md`](docs/figures/README.md): the figures, with a short explanation of each.

The remaining `docs/beyond-mega/` files cover the extra datasets (`01`), the residual accuracy
studies (`02`), and the plan for the comparison (`04-…-plan`).

### Decision IDs

Code comments cite decisions by ID, so a line of code can be traced to its reason:
- `Q-xx`: open questions in the MEGA paper and how we resolved them
  ([`docs/mega-kb/04-open-questions.md`](docs/mega-kb/04-open-questions.md));
- `S-xx`: `megasim` design ([`docs/simulator/00-design.md`](docs/simulator/00-design.md));
- `G-xx`: `sgcnsim` design ([`docs/sgcn/00-design.md`](docs/sgcn/00-design.md));
- `H1`–`H6` and `R1`–`R4`: the residual hardware and its milestones
  ([`docs/beyond-mega/03-residual-hw.md`](docs/beyond-mega/03-residual-hw.md),
  [`02-residual.md`](docs/beyond-mega/02-residual.md)).

## Getting started

Python 3.13 (3.10 or newer should work). Training runs on CPU.

```bash
python3 -m venv .venv
```

```bash
.venv/bin/pip install -r requirements.txt
```

```bash
.venv/bin/python -m pytest -q tests
```

Datasets download on first use into `data/`. Experiment outputs (trained models and result
JSONs) go to `runs/`. Both are gitignored, so a fresh clone has no results until you run the
steps below.

### Typical workflow

1. **Train a model** (`mega_pt`); `--save-model` writes the checkpoint the simulators read. For
   example, a 4-layer residual GCN on Roman-Empire:

   ```bash
   .venv/bin/python -m mega_pt.train --dataset roman-empire --layers 4 --residual --lam 1e-7 --target-dense-bits 2.0 --seeds 3 --save-model --out-dir runs/res4 --fp32-cache runs/res4/fp32_cache
   ```

2. **Check the functional model** against the PyTorch integer reference:

   ```bash
   .venv/bin/python -m megasim.check runs/res4/*
   ```

3. **Simulate.** The DRAM model needs Ramulator 2 and our replay driver built once; see
   [`megasim/README.md`](megasim/README.md). `--dram m2` uses a simpler built-in DRAM model and
   needs no build.

   ```bash
   .venv/bin/python -m megasim.sim runs/res4/* --dram m2 --json runs/res4/megasim.json
   ```

4. **Reproduce the studies.** The residual-hardware study command is in
   [`03-residual-hw.md`](docs/beyond-mega/03-residual-hw.md) §3; the MEGA-vs-SGCN commands are in
   [`04-mega-vs-sgcn.md`](docs/beyond-mega/04-mega-vs-sgcn.md) §13. They expect the trained
   operating-point models described in those documents, and take a few CPU-hours in total.

5. **Redraw the figures** from the result JSONs:

   ```bash
   .venv/bin/python docs/figures/make_figures.py
   ```

Each package README ([`mega_pt`](mega_pt/README.md), [`megasim`](megasim/README.md),
[`sgcnsim`](sgcnsim/README.md)) lists its full set of commands, a code map and debugging tips.

## Ground rules of the project

- **MEGA baseline fidelity.** The MEGA baseline follows the paper. Where the paper is silent or
  inconsistent, the choice is written down as a Q-xx decision, never made silently.
- **No free hardware.** Every component we add is charged its area, energy and cycles, and so is
  every extra component the baseline needs (for example MEGA's index expander).
- **Same system for both designs.** MEGA and SGCN run the same trained network (MEGA its quantized
  version, SGCN the FP32 parent) through the same DRAM, SRAM and energy models.

## References

- Z. Zhu et al., "MEGA: A Memory-Efficient GNN Accelerator Exploiting Degree-Aware Mixed-Precision
  Quantization," HPCA 2024.
- M. Yoo et al., "SGCN: Exploiting Compressed-Sparse Features in Deep Graph Convolutional Network
  Accelerators," HPCA 2023.
- O. Platonov et al., "A Critical Look at the Evaluation of GNNs under Heterophily: Are We Really
  Making Progress?" ICLR 2023 (the heterophilic datasets).
- H. Luo et al., "Ramulator 2.0: A Modern, Modular, and Extensible DRAM Simulator," IEEE CAL 2024.
- R. Balasubramonian et al., "CACTI 7: New Tools for Interconnect Exploration in Innovative
  Off-Chip Memories," ACM TACO 2017.
