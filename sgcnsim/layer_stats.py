"""Per-layer feature statistics of the same GCN run as each design stores it (plan R2, C4).

    python -m sgcnsim.layer_stats --set residual --json runs/cmp/layer_stats_residual.json

For every hidden layer input X⁽ˡ⁾ (l = 1 .. L−1):
  MEGA  the quantized X̄⁽ˡ⁾ of the QAT model (megasim functional model, seed 0): non-zero
        density, average bits per non-zero value, packed size (packages + bitmaps, exactly as
        megasim's traffic model counts them: timing.package_lines / bitmap_lines), bytes/node.
  SGCN  the FP32 X⁽ˡ⁾ of the run's FP32 parent (sgcnsim workload, G-02): non-zero density,
        BEICSR size (per C = 96 slice: bitmap + 4 B per non-zero, not line-rounded) and the
        dense space SGCN reserves per slice (G-04: slices are stored in place, aligned).
Also the input layer X⁽⁰⁾ (both designs read it compressed) for completeness.
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from megasim import functional, partition, timing as mt
from megasim.program import load_program
from . import timing as st
from .study import workloads
from .workload import load_workload


def mega_stats(run_dir: str, seed: int = 0) -> list[dict]:
    prog, _ = load_program(run_dir, seed)
    part = partition.partition(prog)
    prog = partition.relabel(prog, part.order)
    func = functional.run(prog)
    hw = mt.HW()
    xs = [prog.x0] + [r.x_out for r in func[:-1]]
    out = []
    for l, x in enumerate(xs):
        n, F = prog.graph.n, prog.layers[l].F_in
        _, pb = mt.package_lines(x, prog.layers[l].bits, part.ptr, hw)
        _, bb = mt.bitmap_lines(x, part.ptr, hw)
        bits = np.repeat(np.asarray(prog.layers[l].bits), x.nnz_per_row)
        nnz = int(x.nnz_per_row.sum())
        out.append(dict(layer=l, F=F, density=nnz / (n * F),
                        bits_per_nz=float(bits.mean()) if nnz else 0.0,
                        packed_bytes=float((pb.sum() + bb.sum()) / 8),
                        bytes_per_node=float((pb.sum() + bb.sum()) / 8 / n),
                        has_residual=prog.layers[l].res is not None))
    return out


def sgcn_stats(run_dir: str, seed: int = 0) -> list[dict]:
    w = load_workload(run_dir, seed)
    hw = st.HW()
    out = [dict(layer=0, F=w.dims[0], density=w.x0.nnz / (w.n * w.dims[0]),
                csr_bytes=float(4 * (w.n + 1) + 8 * w.x0.nnz))]
    for l, h in enumerate(w.hidden, start=1):
        lay = st.beicsr_layout(h.shape[1], hw)
        nnz = st.slice_nnz(h, lay)                       # (n, slices)
        beicsr = float((lay.bitmap[None, :] + 4 * nnz).sum())
        out.append(dict(layer=l, F=h.shape[1], density=float((h != 0).mean()),
                        beicsr_bytes=beicsr, bytes_per_node=beicsr / w.n,
                        reserved_bytes=float(lay.stride * w.n), dense_fp32_bytes=float(4 * h.size)))
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--set", choices=["paper", "residual", "depth"], required=True)
    p.add_argument("--only", nargs="*", default=None)
    p.add_argument("--json", required=True)
    a = p.parse_args(argv)
    out = []
    for w in workloads(a.set, a.only):
        r = dict(w, mega=mega_stats(w["run"]), sgcn=sgcn_stats(w["run"]))
        out.append(r)
        print(w["dataset"], w["L"], w["form"],
              " | ".join(f"l{m['layer']} MEGA {m['density']:.2f}@{m['bits_per_nz']:.1f}b {m['bytes_per_node']:.0f}B"
                         f" SGCN {s['density']:.2f} {s.get('bytes_per_node', 0):.0f}B"
                         for m, s in zip(r["mega"][1:], r["sgcn"][1:])), flush=True)
        with open(a.json, "w") as f:
            json.dump(out, f, indent=1, default=float)


if __name__ == "__main__":
    main()
