"""Residual hardware study (R3; docs/beyond-mega/03-residual-hw.md).

For each dataset/model pair, simulate MEGA at the operating points of the minimum-bits study
(docs/beyond-mega/02-residual.md, "Minimum bits for FP32-comparable accuracy"): the lowest
bits/nz at which each model's QAT is within 1 point of its FP32, for

  2L        2-layer model on unmodified MEGA (the baseline accelerator)
  4L plain  4-layer model without residual on unmodified MEGA
  4L res    4-layer residual model on MEGA + the proposed residual hardware (HW.res_hw):
            X̄⁽ˡ⁾ DRAM round trip, staging in the idle Input Buffer half, Residual Unpacker,
            skip multiply-add in the QN units

and, for the 4L residual model only, the variants that isolate the cost of the residual:

  free      same model and X̄ sizes, residual streams and units removed: what the model
            would cost if the skip path were free (lower bound; not buildable)
  buf<S>    + a dedicated on-chip residual buffer of S KB (alternative design)
  host      unmodified MEGA + host CPU does the skip add: per residual layer MEGA writes the
            16-bit pre-activation aggregate (N · F · 2 B) and X̄⁽ˡ⁾, the host reads both, adds,
            re-quantizes and writes X̄⁽ˡ⁺¹⁾, MEGA reads it back. Estimated as `free` plus that
            DRAM traffic (time at full bandwidth, serialized; energy at 7 pJ/bit). Host
            compute, the host link and the lost Encoder→combination fusion are NOT charged,
            so this is a lower bound on the fallback's cost.

Usage:
    python -m megasim.residual_study [--dram m2|ramulator] [--json out.json] [--only gcn_roman-empire]
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import time
from collections import defaultdict
from dataclasses import replace

import numpy as np

from mega_pt.res_table import bits_nz, form
from . import energy, functional, partition, timing
from .program import load_program

DIRS = ["runs/res5q", "runs/minbits"]
PAIRS = [(m, d) for m in ("gcn", "sage") for d in ("minesweeper", "tolokers", "questions", "roman-empire")]
TOL = 1.0


def operating_points(dirs=DIRS, tol=TOL) -> dict:
    """(model, dataset, L, form) → (run_dir, mean QAT %, FP32 %, bits/nz) at the minimum bits/nz
    within `tol` points of FP32; if no level qualifies, the most accurate level (flagged)."""
    grp = defaultdict(list)
    for d in dirs:
        for p in glob.glob(os.path.join(d, "**", "results.json"), recursive=True):
            r = json.load(open(p))
            a, s = r["args"], r["summary"]
            if "q_test" not in s or a.get("norm") != "fold":
                continue
            if not os.path.exists(os.path.join(os.path.dirname(p), "model_seed0.pt")):
                continue
            k = (a.get("model", "gcn"), a["dataset"], a.get("layers", 2), form(a))
            nz = float(np.mean([bits_nz(x) for x in r["per_seed"]]))
            grp[k].append((os.path.dirname(p), 100 * s["q_test"]["mean"], 100 * s["fp32_test"]["mean"], nz))
    out = {}
    for k, v in grp.items():
        ok = [x for x in v if x[1] >= x[2] - tol]
        out[k] = (min(ok, key=lambda x: x[3]) + (True,)) if ok else (max(v, key=lambda x: x[1]) + (False,))
    return out


def _summ(rep, hw) -> dict:
    e = energy.energy(rep)
    return {"cycles": float(rep.total_cycles), "dram_MB": sum(rep.dram_bytes.values()) / 1e6,
            "dram_bytes": {k: float(v) for k, v in rep.dram_bytes.items()},
            "energy_uJ": e["total_uJ"], "energy_split_uJ": e["uJ"], "area_mm2": e["area_mm2"],
            "added_area_mm2": e.get("added_area_mm2", {}), "pu_uJ": e["pu_uJ"]}


def _sim(prog, ptr, func, hw, dram):
    if dram == "ramulator":
        from .dram.ramulator import simulate_ramulator
        return simulate_ramulator(prog, ptr, func, hw)
    return timing.simulate(prog, ptr, func, hw)


def run_point(run_dir: str, dram: str, res_variants: bool, buf_kb=(64, 256)) -> dict:
    prog, _ = load_program(run_dir, 0)
    part = partition.partition(prog)
    prog = partition.relabel(prog, part.order)
    func = functional.run(prog)
    pred = func[-1].logits_code.argmax(1)
    acc = float((pred[prog.test_idx] == prog.y[prog.test_idx]).mean())
    has_res = any(l.res is not None for l in prog.layers)
    hw = timing.HW(res_hw=has_res)
    rep = _sim(prog, part.ptr, func, hw, dram)
    out = {"run": run_dir, "n": prog.graph.n, "K": int(part.ptr.size - 1), "sim_test_acc_seed0": acc,
           "main": _summ(rep, hw), "layers": rep.info["layers"]}
    if not (has_res and res_variants):
        return out
    # free: same X̄ (func), no residual streams/units
    prog_free = replace(prog, layers=[replace(l, res=None) for l in prog.layers])
    hw_free = timing.HW()
    free = _sim(prog_free, part.ptr, func, hw_free, dram)
    out["free"] = _summ(free, hw_free)
    for kb in buf_kb:
        hwb = timing.HW(res_hw=True, res_buf=kb * 1024)
        out[f"buf{kb}"] = _summ(_sim(prog, part.ptr, func, hwb, dram), hwb)
    # host fallback lower bound
    extra = 0.0
    xs = [prog.x0] + [r.x_out for r in func[:-1]]
    for l, lay in enumerate(prog.layers):
        if lay.res is None:
            continue
        info = rep.info["layers"][l]
        x_l = info["res_bytes_total"]
        pl, pb = timing.package_lines(xs[l + 1], prog.layers[l + 1].bits, part.ptr, hw)
        _, bb = timing.bitmap_lines(xs[l + 1], part.ptr, hw)
        x_next = float((pb.sum() + bb.sum()) / 8)
        psum = prog.graph.n * lay.F_out * 2.0
        extra += 2 * psum + 2 * x_l + 2 * x_next
    f = out["free"]
    out["host"] = {"cycles": f["cycles"] + extra / hw.dram_bytes_per_cycle,
                   "dram_MB": f["dram_MB"] + extra / 1e6,
                   "energy_uJ": f["energy_uJ"] + extra * 8 * energy.DRAM_PJ_PER_BIT * 1e-6,
                   "area_mm2": f["area_mm2"], "extra_dram_MB": extra / 1e6,
                   "note": "lower bound: host compute, link and lost fusion not charged"}
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--dram", choices=["m2", "ramulator"], default="m2")
    p.add_argument("--json", default=None)
    p.add_argument("--only", nargs="*", default=None, help="model_dataset keys, e.g. gcn_roman-empire")
    a = p.parse_args(argv)
    ops = operating_points()
    res = []
    for m, d in PAIRS:
        if a.only and f"{m}_{d}" not in a.only:
            continue
        for L, fm in ((2, "plain"), (4, "plain"), (4, "pre")):
            k = (m, d, L, fm)
            if k not in ops:
                print("missing", k)
                continue
            rd, q, fp, nz, ok = ops[k]
            t0 = time.time()
            r = run_point(rd, a.dram, res_variants=(fm == "pre"))
            r.update(model=m, dataset=d, L=L, form=fm, qat=q, fp32=fp, bits_nz=nz, comparable=ok)
            res.append(r)
            mm = r["main"]
            print(f"{m:4s} {d:13s} L{L} {fm:5s} QAT {q:5.2f} (FP32 {fp:5.2f}) @ {nz:.2f}  "
                  f"{mm['cycles']:>12,.0f} cyc  DRAM {mm['dram_MB']:8.2f} MB  E {mm['energy_uJ']:9.1f} uJ"
                  f"  [{time.time() - t0:.0f}s]", flush=True)
            if a.json:
                with open(a.json, "w") as f:
                    json.dump(res, f, indent=1, default=float)


if __name__ == "__main__":
    main()
