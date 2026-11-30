"""Markdown tables for docs/beyond-mega/04-mega-vs-sgcn.md from sgcnsim.study / layer_stats JSONs.

    python -m sgcnsim.study_report runs/cmp/paper.json runs/cmp/residual.json \
        [--layers runs/cmp/layer_stats_residual.json] [--bw runs/cmp/bw*.json] > tables.md

Every DRAM figure is computed from bytes (megasim reports MiB, sgcnsim MB; compare.dram_bytes).
Areas: MEGA from megasim.energy (Tab.IV + added units); SGCN from sgcnsim.energy.area (CACTI
cache + gate-count compute estimate, decision D3), recomputed here so older JSONs get it too.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict

from . import energy as sgcn_energy, timing as st
from .compare import dram_bytes

# DRAM stream → category, per design (plan C3)
CAT = {
    "input": {"x0_pkg", "x0_bitmap", "x0_index", "sg_x0"},
    "topology": {"csc", "eid", "meta", "sg_topo"},
    "weights": {"weights", "w_miss", "sg_w", "sg_wl"},
    "intermediate": {"b_int_w", "b_int_r", "sparse_w", "sparse_r", "sg_t_w", "sg_t_r", "sg_x_w", "sg_x_r"},
    "residual": {"x_res_w", "x_res_r"},
    "output": {"logits"},
}


def geo(v):
    v = [x for x in v if x and x > 0]
    return math.exp(sum(map(math.log, v)) / len(v)) if v else float("nan")


def mb(r):
    return dram_bytes(r) / 1e6


def stream_bytes(r):
    unit = 1e6 if r.get("design") == "sgcn" else 2 ** 20
    return {k: v * unit for k, v in r["dram_MB"].items()}


def cats(r):
    out = defaultdict(float)
    for k, v in stream_bytes(r).items():
        c = next((c for c, s in CAT.items() if k in s), "other")
        out[c] += v
    return out


def sgcn_area(r=None):
    from dataclasses import replace
    return sgcn_energy.area(replace(st.HW(), comb_macs=(r or {}).get("sgcn_comb_macs", 16)))["area_mm2"]


def label(r):
    x = f"{r['dataset']} {r['L']}L {'res' if r['form'] != 'plain' else 'plain'}"
    if r.get("seed", 0):
        x += f" s{r['seed']}"
    if r.get("sgcn_comb_macs", 16) != 16:
        x += f" [SGCN {r['sgcn_comb_macs']} MACs]"
    return x


def ratios(r):
    m, s = r["mega"], r["sgcn"]
    return (s["cycles"] / m["cycles"], dram_bytes(s) / dram_bytes(m),
            s["energy"]["total_uJ"] / m["energy"]["total_uJ"])


def t_headline(recs):
    """C1 / C2 / R3: both designs, accuracy next to cost, MEGA ÷ SGCN ratios."""
    rows = ["| workload | MEGA acc (QAT, bits/nz) | SGCN acc (FP32) | MEGA µs | SGCN µs | speedup | "
            "MEGA MB | SGCN MB | DRAM red. | MEGA µJ | SGCN µJ | energy sav. |", "|" + "---|" * 12]
    grp = defaultdict(list)
    for r in recs:
        m, s = r["mega"], r["sgcn"]
        sp, dr, en = ratios(r)
        if r.get("seed", 0) == 0 and r.get("sgcn_comb_macs", 16) == 16:   # geomeans: main runs only
            grp[(r["set"], r["L"], r["form"])].append((sp, dr, en))
        bits = f", {r['bits_nz']:.2f}" if r.get("bits_nz") else ""
        rows.append(f"| {label(r)} | {r['qat']:.2f}{bits} | {r['fp32']:.2f} | {m['time_us']:,.1f} | "
                    f"{s['time_us']:,.1f} | {sp:.2f}× | {mb(m):.2f} | {mb(s):.2f} | {dr:.2f}× | "
                    f"{m['energy']['total_uJ']:,.1f} | {s['energy']['total_uJ']:,.1f} | {en:.2f}× |")
    rows.append("")
    rows.append("| geomean over datasets | speedup | DRAM red. | energy sav. |")
    rows.append("|---|---|---|---|")
    for (sset, L, fm), v in grp.items():
        rows.append(f"| {sset} {L}L {fm} ({len(v)}) | {geo(x[0] for x in v):.2f}× | "
                    f"{geo(x[1] for x in v):.2f}× | {geo(x[2] for x in v):.2f}× |")
    return "\n".join(rows)


def t_skip(recs):
    """R1: cost of the skip path on each design (same model, skip on vs free)."""
    rows = ["| workload | MEGA Δtime | MEGA ΔDRAM | MEGA Δenergy | SGCN Δtime | SGCN ΔDRAM | "
            "SGCN Δenergy | MEGA ΔMB / ΔµJ | SGCN ΔMB / ΔµJ |", "|" + "---|" * 9]
    for r in recs:
        if "mega_free" not in r or "sgcn_free" not in r:     # --no-free / reused-MEGA runs
            continue
        row = [label(r)]
        absd = []
        for d in ("mega", "sgcn"):
            a, b = r[d], r[f"{d}_free"]
            row += [f"{a['cycles'] / b['cycles'] - 1:+.2%}", f"{dram_bytes(a) / dram_bytes(b) - 1:+.1%}",
                    f"{a['energy']['total_uJ'] / b['energy']['total_uJ'] - 1:+.1%}"]
            absd.append(f"{mb(a) - mb(b):+.2f} / {a['energy']['total_uJ'] - b['energy']['total_uJ']:+.1f}")
        rows.append("| " + " | ".join(row + absd) + " |")
    rows.append("\nArea of the skip path: MEGA +0.040 mm² (Residual Unpacker + skip multiply-add, R3); "
                "SGCN 0 (S preloads the systolic registers, G-08).")
    return "\n".join(rows)


def t_breakdown(recs):
    """C3: energy split, DRAM by category, DRAM stall share, on-chip hit rate / utilization."""
    rows = ["| workload | design | energy DRAM / SRAM / PU / leak % | DRAM MB: input / topo / weights / "
            "intermediate / residual / output | DRAM stall | on chip |", "|" + "---|" * 6]
    for r in recs:
        for d in ("mega", "sgcn"):
            x = r[d]
            sh = x["energy"]["share"]
            c = cats(x)
            onchip = (f"hit {x['cache_hit_rate']:.2f}" if d == "sgcn" else
                      "util " + " ".join(f"{k} {v:.2f}" for k, v in x["util"].items() if v > 0.005))
            rows.append(f"| {label(r)} | {d.upper()} | " +
                        " / ".join(f"{100 * sh[k]:.0f}" for k in ("dram", "sram", "pu", "leakage")) +
                        " | " + " / ".join(f"{c.get(k, 0) / 1e6:.2f}" for k in CAT) +
                        f" | {x['dram_stall_share']:.1%} | {onchip} |")
    return "\n".join(rows)


def t_area(recs):
    """C5: area, energy-delay product, throughput per mm²."""
    rows = [f"SGCN area (estimate, D3): {sgcn_area():.3f} mm² with Tab.V's 16 combination MACs. "
            "MEGA: per run (Tab.IV + expander [+ R3 units]).", "",
            "| workload | MEGA mm² | SGCN mm² | MEGA EDP (µJ·ms) | SGCN EDP (µJ·ms) | EDP ratio | MEGA inf/s/mm² | "
            "SGCN inf/s/mm² | ratio |", "|" + "---|" * 9]
    for r in recs:
        m, s = r["mega"], r["sgcn"]
        a_s = sgcn_area(r)
        a_m = m["energy"]["area_mm2"]
        em = m["energy"]["total_uJ"] * m["time_us"] / 1e3
        es = s["energy"]["total_uJ"] * s["time_us"] / 1e3
        tm = 1e6 / m["time_us"] / a_m
        ts = 1e6 / s["time_us"] / a_s
        rows.append(f"| {label(r)} | {a_m:.3f} | {a_s:.3f} | {em:,.1f} | {es:,.1f} | {es / em:.1f}× | {tm:,.0f} | "
                    f"{ts:,.0f} | {tm / ts:.1f}× |")
    return "\n".join(rows)


def t_footprint(recs):
    """C4: DRAM footprint (data that lives in DRAM during one inference) and re-read factor.
    Read-only data = the size of one pass over it; intermediates = everything written."""
    rows = ["| workload | design | inputs MB | topology MB | weights MB | intermediates written MB | "
            "footprint MB | traffic MB | traffic ÷ footprint |", "|" + "---|" * 9]
    for r in recs:
        L = r["L"]
        for d in ("mega", "sgcn"):
            x = r[d]
            b = stream_bytes(x)
            if d == "mega":
                inp = sum(b.get(k, 0) for k in ("x0_pkg", "x0_bitmap", "x0_index"))
                topo = (b.get("csc", 0) + b.get("meta", 0)) / L + b.get("eid", 0)   # CSC per sweep
                wts = b.get("weights", 0)
                inter = sum(b.get(k, 0) for k in ("b_int_w", "sparse_w", "x_res_w", "logits"))
            else:
                J = max(1, r["sgcn"]["dims"][1] // r["sgcn"]["w0_tile"])          # X⁽⁰⁾ re-streamed per W⁽⁰⁾ tile
                inp = b.get("sg_x0", 0) / J
                topo = b.get("sg_topo", 0) / L                                       # one CSR pass per layer
                wts = b.get("sg_wl", 0) + 4.0 * r["sgcn"]["dims"][0] * r["sgcn"]["dims"][1]
                inter = sum(b.get(k, 0) for k in ("sg_t_w", "sg_x_w", "logits"))
            fp = inp + topo + wts + inter
            tot = sum(b.values())
            rows.append(f"| {label(r)} | {d.upper()} | {inp / 1e6:.2f} | {topo / 1e6:.2f} | {wts / 1e6:.2f} | "
                        f"{inter / 1e6:.2f} | {fp / 1e6:.2f} | {tot / 1e6:.2f} | {tot / fp:.2f} |")
    return "\n".join(rows)


def t_layers(ls):
    """R2: hidden-feature density and stored size per layer, plain vs residual."""
    rows = ["| workload | layer | MEGA density | MEGA bits/nz | MEGA B/node | SGCN density (FP32) | "
            "SGCN BEICSR B/node | SGCN ÷ MEGA bytes |", "|" + "---|" * 8]
    for r in ls:
        for m, s in zip(r["mega"][1:], r["sgcn"][1:]):
            rows.append(f"| {label(r)} | {m['layer']} | {m['density']:.3f} | {m['bits_per_nz']:.2f} | "
                        f"{m['bytes_per_node']:.1f} | {s['density']:.3f} | {s['bytes_per_node']:.1f} | "
                        f"{s['bytes_per_node'] / m['bytes_per_node']:.1f}× |")
    return "\n".join(rows)


def t_bw(recs):
    """C6 / R6: time against DRAM bandwidth, both designs; skip overhead for residual models."""
    rows = ["| workload | GB/s | MEGA µs | MEGA stall | SGCN µs | SGCN stall | speedup | MEGA skip Δtime | "
            "SGCN skip Δtime |", "|" + "---|" * 9]
    for r in sorted(recs, key=lambda r: (r["dataset"], r["L"], r["form"], r["bw_GBps"])):
        m, s = r["mega"], r["sgcn"]
        sk = lambda d: (f"{r[d]['cycles'] / r[d + '_free']['cycles'] - 1:+.2%}" if d + "_free" in r else "—")
        rows.append(f"| {label(r)} | {r['bw_GBps']:.0f} | {m['time_us']:,.1f} | {m['dram_stall_share']:.1%} | "
                    f"{s['time_us']:,.1f} | {s['dram_stall_share']:.1%} | {s['cycles'] / m['cycles']:.2f}× | "
                    f"{sk('mega')} | {sk('sgcn')} |")
    return "\n".join(rows)


def t_acc_cost(levels, recs):
    """C7: MEGA at every trained bit level vs SGCN's FP32 point of the same configuration."""
    sg = {(r["dataset"], r["L"], r["form"]): r for r in recs
          if r.get("seed", 0) == 0 and r.get("sgcn_comb_macs", 16) == 16}
    rows = ["| configuration | SGCN (FP32): acc / µs / µJ | MEGA bits/nz | MEGA QAT acc (Δ vs FP32) | MEGA µs | "
            "MEGA µJ | speedup | energy sav. |", "|" + "---|" * 8]
    for lv in levels:
        k = (lv["dataset"], lv["L"], lv["form"])
        if k not in sg:
            continue
        s = sg[k]["sgcn"]
        name = f"{k[0]} {k[1]}L {'res' if k[2] != 'plain' else 'plain'}"
        rows.append(f"| {name} | {sg[k]['fp32']:.2f} / {s['time_us']:,.0f} / {s['energy']['total_uJ']:,.0f} | "
                    f"{lv['bits_nz']:.2f} | {lv['qat']:.2f} ({lv['qat'] - lv['fp32']:+.2f}) | {lv['time_us']:,.1f} | "
                    f"{lv['energy_uJ']:,.1f} | {s['cycles'] / lv['cycles']:.2f}× | "
                    f"{s['energy']['total_uJ'] / lv['energy_uJ']:.2f}× |")
    return "\n".join(rows)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("study", nargs="+")
    p.add_argument("--layers", nargs="*", default=[])
    p.add_argument("--bw", nargs="*", default=[])
    p.add_argument("--acc-cost", default=None)
    a = p.parse_args(argv)
    recs = [r for f in a.study for r in json.load(open(f))]
    print("## Headline (C1, C2, R3)\n\n" + t_headline(recs))
    print("\n## Skip-path cost (R1)\n\n" + t_skip(recs))
    print("\n## Breakdown (C3)\n\n" + t_breakdown(recs))
    print("\n## DRAM footprint (C4)\n\n" + t_footprint(recs))
    print("\n## Area and efficiency (C5)\n\n" + t_area(recs))
    if a.layers:
        print("\n## Hidden features per layer (R2)\n\n" + t_layers([r for f in a.layers for r in json.load(open(f))]))
    if a.acc_cost:
        print("\n## Accuracy against cost (C7)\n\n" + t_acc_cost(json.load(open(a.acc_cost)), recs))
    if a.bw:
        print("\n## Bandwidth (C6, R6)\n\n" + t_bw([r for f in a.bw for r in json.load(open(f))]))


if __name__ == "__main__":
    main()
