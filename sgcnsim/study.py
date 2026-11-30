"""MEGA vs SGCN study (docs/beyond-mega/04-mega-vs-sgcn-plan.md): both designs on the same GCN
runs, written to one JSON so every table of 04-mega-vs-sgcn.md comes from one place.

    python -m sgcnsim.study --set paper    --json runs/cmp/paper.json
    python -m sgcnsim.study --set residual --json runs/cmp/residual.json
    python -m sgcnsim.study --set depth    --json runs/cmp/depth.json
    python -m sgcnsim.study --set paper --seeds 1 2 --only cora pubmed --json runs/cmp/seeds.json
    python -m sgcnsim.study --set residual --bw 128 --only roman-empire --json runs/cmp/bw128.json

--sgcn-comb-macs (sensitivity, added 2026-11-29): SGCN's combination engine width. Tab.V gives
16 32-bit MACs, which is enough for MEGA's 2-layer GCNs (only the small output layer is
combined there) but makes every 128 × 128 hidden layer cost N · 128² / 16 cycles at 4+ layers.
The wider variants are charged their area (sgcnsim.energy.area).

--bw sets the DRAM bandwidth of both designs (GB/s at 1 GHz; 2^k × 32: whole HBM1 channels
are added or removed, megasim.dram.ramulator.channels_for), for the C6/R6 sweep.

Workload sets (GCN only, decision D1):
  paper     MEGA's own datasets, 2-layer GCN (runs/hw/gcn_*), as in the 2026-11-23 comparison
  residual  Minesweeper, Tolokers, Questions, Roman-Empire: 2L, 4L plain, 4L pre-residual, each
            at its minimum-bits operating point (megasim.residual_study.operating_points)
  depth     the same datasets at 8 layers (runs/minbits8), plain and residual

Per workload:
  mega       megasim.sim.simulate_run: the model on MEGA (+ R3 residual hardware if the model
             has residual layers), Ramulator HBM1
  mega_free  residual models only: same model and X̄, skip path removed (R1's reference)
  sgcn       sgcnsim.sim.simulate_run on the run's FP32 parent (G-02), with SGCN's residual
             (S read through the cache into the systolic registers, G-08) if the model has one
  sgcn_free  residual models only: the same FP32 workload (same sparsity) without the S reads

Fairness rules (plan §0): same graph and features, MEGA at its QAT operating point, SGCN on the
FP32 model that QAT was fine-tuned from, same DRAM model / CACTI / pJ per bit / 392 KB on chip.
Hardware numbers come from one seed (default 0); accuracies are the 3-seed means of the run.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import replace

from megasim import energy as mega_energy, functional, partition, timing as mt
from megasim import sim as mega_sim
from megasim.program import load_program
from megasim.residual_study import operating_points
from . import sim as sgcn_sim, timing as st
from .compare import dram_bytes

PAPER = ["cora", "citeseer", "pubmed", "nell"]
RES_DATASETS = ["minesweeper", "tolokers", "questions", "roman-empire"]
DEPTH_DIRS = ["runs/minbits8"]


def workloads(which: str, only=None) -> list[dict]:
    """[{set, dataset, L, form, run, qat, fp32, bits_nz, comparable}] for one workload set."""
    out = []
    if which == "paper":
        for d in PAPER:
            r = f"runs/hw/gcn_{d}"
            s = json.load(open(os.path.join(r, "results.json")))["summary"]
            out.append(dict(set="paper", dataset=d, L=2, form="plain", run=r,
                            qat=100 * s["q_test"]["mean"], fp32=100 * s["fp32_test"]["mean"],
                            bits_nz=None, comparable=None))
    else:
        ops = operating_points() if which == "residual" else operating_points(DEPTH_DIRS)
        cfgs = [(2, "plain"), (4, "plain"), (4, "pre")] if which == "residual" else [(8, "plain"), (8, "pre")]
        for d in RES_DATASETS:
            for L, fm in cfgs:
                k = ("gcn", d, L, fm)
                if k not in ops:
                    print("missing", k)
                    continue
                rd, q, fp, nz, ok = ops[k]
                out.append(dict(set=which, dataset=d, L=L, form=fm, run=rd, qat=q, fp32=fp,
                                bits_nz=nz, comparable=ok))
    return [w for w in out if not only or w["dataset"] in only]


def mega_free(run_dir: str, seed: int, hw: mt.HW) -> dict:
    """MEGA on the same residual model with the skip path removed (no x_res streams, no
    residual units): R1's reference, as `free` in megasim.residual_study."""
    from megasim.dram.ramulator import simulate_ramulator
    prog, _ = load_program(run_dir, seed)
    part = partition.partition(prog)
    prog = partition.relabel(prog, part.order)
    func = functional.run(prog)                      # X̄ of the real (residual) model
    prog_free = replace(prog, layers=[replace(l, res=None) for l in prog.layers])
    rep = simulate_ramulator(prog_free, part.ptr, func, replace(hw, res_hw=False))
    out = rep.summary()
    out["energy"] = mega_energy.energy(rep)
    return out


def run_workload(w: dict, seed: int, mega_hw: mt.HW, sgcn_hw: st.HW, skip_free: bool,
                 mega_from: dict | None = None) -> dict:
    """mega_from: {(run, seed): record} of an earlier study at the same MEGA configuration;
    its MEGA results are reused (SGCN-only sensitivity runs such as --sgcn-comb-macs)."""
    rec = dict(w, seed=seed, bw_GBps=mega_hw.dram_bytes_per_cycle * mega_hw.clock_ghz,
               sgcn_comb_macs=sgcn_hw.comb_macs)
    t0 = time.time()
    has_res = w["form"] != "plain"
    old = (mega_from or {}).get((w["run"], seed))
    if old is not None:
        assert old["bw_GBps"] == rec["bw_GBps"], "reused MEGA results must be at the same bandwidth"
        rec["mega"] = old["mega"]
        if "mega_free" in old:
            rec["mega_free"] = old["mega_free"]
        rec["mega_reused_from"] = True
    else:
        rec["mega"] = mega_sim.simulate_run(w["run"], seed, hw=mega_hw)
        if has_res and not skip_free:
            rec["mega_free"] = mega_free(w["run"], seed, mega_hw)
    rec["sgcn"] = sgcn_sim.simulate_run(w["run"], seed, hw=sgcn_hw, residual=has_res)
    if has_res and not skip_free:
        rec["sgcn_free"] = sgcn_sim.simulate_run(w["run"], seed, hw=sgcn_hw, residual=False)
    rec["wall_s"] = round(time.time() - t0, 1)
    return rec


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--set", choices=["paper", "residual", "depth"], required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--only", nargs="*", default=None, help="dataset names")
    p.add_argument("--no-free", action="store_true", help="skip the skip-free reference runs")
    p.add_argument("--bw", type=float, default=256.0, help="DRAM GB/s for both designs")
    p.add_argument("--sgcn-comb-macs", type=int, default=16, help="SGCN combination MACs (Tab.V: 16)")
    p.add_argument("--mega-from", default=None, help="reuse MEGA results of this study JSON")
    p.add_argument("--json", required=True)
    a = p.parse_args(argv)
    mega_from = ({(r["run"], r["seed"]): r for r in json.load(open(a.mega_from))}
                 if a.mega_from else None)
    mega_hw = mt.HW(dram_bytes_per_cycle=a.bw)
    sgcn_hw = st.HW(dram_bytes_per_cycle=a.bw, comb_macs=a.sgcn_comb_macs)
    out = []
    for seed in a.seeds:
        for w in workloads(a.set, a.only):
            r = run_workload(w, seed, mega_hw, sgcn_hw, a.no_free, mega_from)
            out.append(r)
            m, s = r["mega"], r["sgcn"]
            # megasim's dram_MB is MiB, sgcnsim's MB (compare.dram_bytes): print MB for both
            print(f"{w['dataset']:13s} L{w['L']} {w['form']:5s} s{seed}  MEGA {m['time_us']:9.1f} us "
                  f"{dram_bytes(m) / 1e6:8.2f} MB {m['energy']['total_uJ']:9.1f} uJ | SGCN "
                  f"{s['time_us']:9.1f} us {dram_bytes(s) / 1e6:8.2f} MB {s['energy']['total_uJ']:9.1f} uJ"
                  f" | speedup {s['cycles'] / m['cycles']:.2f}x  [{r['wall_s']:.0f}s]", flush=True)
            with open(a.json, "w") as f:
                json.dump(out, f, indent=1, default=float)


if __name__ == "__main__":
    main()
