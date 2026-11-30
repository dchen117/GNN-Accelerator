"""Accuracy against cost (plan C7): MEGA at every trained bit level of each residual-set GCN
configuration, to set against SGCN's single FP32 point (from sgcnsim.study).

    python -m sgcnsim.acc_cost --json runs/cmp/acc_cost.json [--only roman-empire]

Bit levels are the QAT runs the minimum-bits study trained (runs/res5q, runs/minbits; the same
filter as megasim.residual_study.operating_points: fold norm, seed-0 checkpoint present). Each
is simulated on MEGA (+ R3 for residual models) with Ramulator, seed 0.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import time

import numpy as np

from mega_pt.res_table import bits_nz, form
from megasim import sim as mega_sim
from megasim.residual_study import DIRS
from .study import RES_DATASETS


def levels(dirs=DIRS, only=None) -> list[dict]:
    out = []
    for d in dirs:
        for p in glob.glob(os.path.join(d, "**", "results.json"), recursive=True):
            r = json.load(open(p))
            a, s = r["args"], r["summary"]
            if a.get("model", "gcn") != "gcn" or a["dataset"] not in RES_DATASETS:
                continue
            if only and a["dataset"] not in only:
                continue
            if "q_test" not in s or a.get("norm") != "fold":
                continue
            if not os.path.exists(os.path.join(os.path.dirname(p), "model_seed0.pt")):
                continue
            out.append(dict(dataset=a["dataset"], L=a.get("layers", 2), form=form(a), run=os.path.dirname(p),
                            qat=100 * s["q_test"]["mean"], qat_std=100 * s["q_test"]["std"],
                            fp32=100 * s["fp32_test"]["mean"],
                            bits_nz=float(np.mean([bits_nz(x) for x in r["per_seed"]]))))
    return sorted(out, key=lambda x: (x["dataset"], x["L"], x["form"], x["bits_nz"]))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--json", required=True)
    p.add_argument("--only", nargs="*", default=None)
    a = p.parse_args(argv)
    out = []
    for lv in levels(only=a.only):
        t0 = time.time()
        m = mega_sim.simulate_run(lv["run"])
        lv.update(cycles=m["cycles"], time_us=m["time_us"], energy_uJ=m["energy"]["total_uJ"],
                  dram_bytes=m["dram_MB_total"] * 2 ** 20, area_mm2=m["energy"]["area_mm2"])
        out.append(lv)
        print(f"{lv['dataset']:13s} L{lv['L']} {lv['form']:5s} {lv['bits_nz']:.2f} b/nz  QAT {lv['qat']:.2f} "
              f"(FP32 {lv['fp32']:.2f})  {lv['time_us']:9.1f} us {lv['energy_uJ']:9.1f} uJ  "
              f"[{time.time() - t0:.0f}s]", flush=True)
        with open(a.json, "w") as f:
            json.dump(out, f, indent=1, default=float)


if __name__ == "__main__":
    main()
