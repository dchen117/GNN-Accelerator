"""SGCN energy in MEGA's four Fig.18 categories (G-07), using MEGA's methodology (S-14) where
it applies, so the two designs are charged the same way:

DRAM     7 pJ/bit for every byte moved (as megasim.energy).
SRAM     global cache: every line an engine consumes is one read; every miss also one fill
         (write). CACTI 7.0 per-access energies (sgcnsim/cacti_28nm.json). The engines' small
         staging buffers and the systolic array's registers are not modelled (neither are
         MEGA's pipeline registers).
PU       energy per 32-bit MAC × MACs issued. Aggregation engines issue 16 MACs per line they
         consume (padding lanes included: a SIMD16 op runs on a whole line); the combination
         engine and the phase-A combination count the useful MACs. MAC energy: 32-bit integer
         multiply 3.1 pJ + add 0.1 pJ at 45 nm (Horowitz, ISSCC 2014), scaled to 28 nm by the
         feature-size ratio 28/45 (dynamic energy ∝ C ∝ feature size at equal voltage) =
         1.99 pJ. SGCN's own power numbers are for a different engine count and node (45 nm
         scaled to 32 nm, 8+8 engines), so they cannot be reused for Tab.V's configuration.
Leakage  CACTI leakage of the cache × run time (PU leakage inside PU energy, as for MEGA).

Area (decision D3 of docs/beyond-mega/04-mega-vs-sgcn-plan.md; an ESTIMATE, labelled as such)
  cache    CACTI 7.0 (sgcnsim/cacti_28nm.json): 392 KB, 16-way, 2 banks.
  compute  the gate-count method used for MEGA's added units (megasim/energy.py): NAND2-eq ×
           0.5 µm² / 70 % utilization at 28 nm.
           - 32-bit integer MAC ≈ 9,000 NAND2-eq: radix-4 Booth 32 × 32 multiplier ≈ 7,500
             (17 partial products, Wallace tree, final adder), 48-bit accumulate adder ≈ 500,
             operand/accumulator registers ≈ 1,000. Aggregation: 4 engines × SIMD16 = 64 MACs;
             combination: comb_macs (16 in Tab.V).
           - per aggregation engine ≈ 11,000: BEICSR slice decoder (96-bit bitmap prefix-sum
             popcount ≈ 2,500, 16-lane × 32-bit value gather ≈ 5,500), strip / slice address
             generation and prefetch control ≈ 3,000. The engines' prefetch buffers are not
             counted (not sized by SGCN; MEGA's pipeline registers are not counted either).
           - ReLU + compressor (zero detect, bitmap build, 16-lane compaction) ≈ 10,000.
           - top-level control ≈ 5,000.
  MEGA's Tab.IV areas are measured (synthesis + CACTI); this one is a gate count, so compare
  the totals with that caveat.
"""

from __future__ import annotations

from megasim.energy import DRAM_PJ_PER_BIT

from . import cacti

MAC_PJ = (3.1 + 0.1) * 28 / 45

UM2_PER_NAND2 = 0.5 / 0.7          # 0.5 µm² per NAND2-eq at 70 % utilization (megasim/energy.py)
NAND2 = {"mac32": 9_000, "agg_engine_ctrl": 11_000, "compressor": 10_000, "control": 5_000}


def area(hw) -> dict:
    """Estimated SGCN area in mm² (see the module doc): cache from CACTI, compute by gate count."""
    c = cacti.load()
    g = {"agg_macs": hw.agg_engines * hw.simd * NAND2["mac32"],
         "comb_macs": hw.comb_macs * NAND2["mac32"],
         "agg_engine_ctrl": hw.agg_engines * NAND2["agg_engine_ctrl"],
         "compressor": NAND2["compressor"], "control": NAND2["control"]}
    split = {k: v * UM2_PER_NAND2 * 1e-6 for k, v in g.items()}
    split["cache"] = c["area_mm2"]
    return {"area_mm2": sum(split.values()), "area_split_mm2": split,
            "compute_area_mm2": sum(v for k, v in split.items() if k != "cache"),
            "area_note": "compute area is a gate-count estimate (D3)"}


def energy(rep) -> dict:
    hw = rep.hw
    ns = 1.0 / hw.clock_ghz
    c = cacti.load()
    dram_pJ = sum(rep.dram_bytes.values()) * 8 * DRAM_PJ_PER_BIT
    acc = sum(p["accesses"] for p in rep.phases)
    miss = sum(p["accesses"] - p["hits"] for p in rep.phases)
    sram_pJ = (acc * c["read_nJ"] + miss * c["write_nJ"]) * 1e3
    agg_macs = sum(p["busy"]["agg_engines"] * hw.agg_engines for p in rep.phases) * hw.simd
    comb_macs = rep.info["comb_macs"]
    pu_pJ = (agg_macs + comb_macs) * MAC_PJ
    leak_pJ = c["leak_mW"] * rep.total_cycles * ns
    uJ = {"dram": dram_pJ * 1e-6, "sram": sram_pJ * 1e-6, "pu": pu_pJ * 1e-6,
          "leakage": leak_pJ * 1e-6}
    total = sum(uJ.values())
    return {"total_uJ": total, "uJ": uJ, "share": {k: v / total for k, v in uJ.items()},
            "sram_accesses": {"read": acc, "fill": miss}, "macs": {"agg": agg_macs, "comb": comb_macs},
            "avg_power_mW": total * 1e-6 / (rep.total_cycles * ns * 1e-9) * 1e3,
            "dram_pJ_per_bit": DRAM_PJ_PER_BIT, "mac_pJ": MAC_PJ, "sram_leak_mW": c["leak_mW"],
            **area(hw)}
