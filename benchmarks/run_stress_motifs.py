"""Targeted stress tests comparing Exact Vertex-Box Interval Gate vs Morris UQ & Local Adjoint.

Tests two physically realistic failure modes of sampling/local sensitivity methods:
  1. Series Double-Gate Trap: two hindered rotations in series (A -> B -> C) where
     low-level method overestimates BOTH barriers by +2.5 to +3.5 kcal/mol (still inside
     the +-3.5 kcal/mol box). Flux only opens when BOTH barriers drop together, so
     local derivative is ~0 and uniform Morris trajectories rarely hit the joint corner.
  2. Additive Multi-Bridge Accumulation: 8 parallel/semi-parallel exchange bridges
     between two conformer families where each individual edge has small Morris mu*,
     but simultaneous bias across the bridges shifts selectivity > 2%.
"""

from __future__ import annotations
import sys
from pathlib import Path as _P
sys.path.insert(0, str(_P(__file__).resolve().parent.parent))

import json
from pathlib import Path

import numpy as np

from solver import (
    ChemicalExit,
    ConformerNetwork,
    ExchangeEdge,
    simulate_refinement,
    solve_fast_equilibrium,
    solve_network,
)


def make_series_double_gate_network() -> tuple[ConformerNetwork, np.ndarray]:
    """10-conformer network: Family A (0..2, alpha-selective) -> Bridge B (3..5, non-reactive/neutral)
    -> Family C (6..9, gamma-selective). Two hindered series gates (2-3 and 5-6) have true DFT
    barriers 17.5 kcal/mol (competitive with 17.5 chemical exits), while low-level xTB overestimates
    both by +3.2 kcal/mol (20.7 kcal/mol), plus 12 fast intra-family torsions (6-9 kcal/mol).
    """
    edges = (
        # Fast intra-family A
        ExchangeEdge(0, 1, 6.5, "A_01"),
        ExchangeEdge(1, 2, 7.2, "A_12"),
        ExchangeEdge(0, 2, 8.0, "A_02"),
        # Fast intra-family B
        ExchangeEdge(3, 4, 6.8, "B_34"),
        ExchangeEdge(4, 5, 7.5, "B_45"),
        ExchangeEdge(3, 5, 8.4, "B_35"),
        # Fast intra-family C
        ExchangeEdge(6, 7, 6.2, "C_67"),
        ExchangeEdge(7, 8, 7.1, "C_78"),
        ExchangeEdge(8, 9, 6.9, "C_89"),
        ExchangeEdge(6, 9, 8.2, "C_69"),
        # Two series hindered gates (true DFT = 17.4 kcal/mol -> competitive!)
        ExchangeEdge(2, 3, 17.4, "GATE_AB"),
        ExchangeEdge(5, 6, 17.4, "GATE_BC"),
        # Two ultra-slow locked shortcuts
        ExchangeEdge(0, 6, 29.0, "LOCK_AC1"),
        ExchangeEdge(1, 7, 31.0, "LOCK_AC2"),
    )
    exits = (
        # Family A strongly alpha-selective (~95% alpha)
        ChemicalExit(0, 17.5, True, "A0_a"),
        ChemicalExit(0, 19.3, False, "A0_b"),
        ChemicalExit(1, 18.0, True, "A1_a"),
        ChemicalExit(1, 19.8, False, "A1_b"),
        # Family C strongly gamma-selective (~5% alpha, fast capture)
        ChemicalExit(6, 18.8, True, "C6_a"),
        ChemicalExit(6, 16.5, False, "C6_b"),
        ChemicalExit(7, 19.1, True, "C7_a"),
        ChemicalExit(7, 16.8, False, "C7_b"),
    )
    p0 = np.array([0.8, 0.15, 0.05, 0, 0, 0, 0, 0, 0, 0], dtype=float)
    net = ConformerNetwork(n_states=10, p0=p0, edges=edges, exits=exits, name="SeriesDoubleGate_N10_E14")
    g_true = net.edge_barriers()
    # Low-level systematically overestimates the two series gates by +3.2 kcal/mol
    g_low = g_true.copy()
    g_low[10] += 3.2  # GATE_AB = 20.6
    g_low[11] += 3.2  # GATE_BC = 20.6
    return net, g_low


def make_parallel_additive_network() -> tuple[ConformerNetwork, np.ndarray]:
    """12-conformer network: Family A (0..5) and Family B (6..11) connected by 6 parallel
    moderately high exchange bridges (true DFT = 18.8 kcal/mol, low-level overestimates all 6
    by +2.5 kcal/mol to 21.3 kcal/mol — e.g. systematic DFT vs xTB torsion bias on 6 rotamers).
    Each single bridge looks tiny alone, but all 6 together carry major selectivity shift!
    """
    edges = []
    for base, prefix in ((0, "A"), (6, "B")):
        for i in range(6):
            edges.append(ExchangeEdge(base + i, base + ((i + 1) % 6), 6.5 + 0.3 * i, f"{prefix}_rot_{i}"))
    # 6 parallel inter-family bridges (all systematically biased by +2.5 kcal/mol at low level)
    for i in range(6):
        edges.append(ExchangeEdge(i, 6 + i, 18.6 + 0.1 * i, f"BRIDGE_{i}"))

    exits = (
        ChemicalExit(0, 17.5, True, "A0_a"),
        ChemicalExit(0, 19.5, False, "A0_b"),
        ChemicalExit(6, 19.5, True, "B6_a"),
        ChemicalExit(6, 16.8, False, "B6_b"),
    )
    p0 = np.zeros(12)
    p0[0] = 1.0
    net = ConformerNetwork(n_states=12, p0=p0, edges=tuple(edges), exits=exits, name="ParallelAdditive_N12_E18")
    g_true = net.edge_barriers()
    g_low = g_true.copy()
    g_low[12:] += 2.5  # systematic xTB barrier overestimate across all 6 parallel bridges
    return net, g_low


def run_case(label: str, net: ConformerNetwork, g_low: np.ndarray, delta_box: float = 3.5, tol: float = 0.02) -> dict:
    q_true = solve_network(net).q_alpha
    q_fast = solve_fast_equilibrium(net)
    q_low = solve_network(net, g_low).q_alpha
    print(f"\n=== {label} (N={net.n_states}, E={net.n_edges}) ===")
    print(f"q_true={100*q_true:.2f}%, q_low={100*q_low:.2f}% (init_err={100*abs(q_low-q_true):.2f}%), q_fast={100*q_fast:.2f}% (fast_err={100*abs(q_fast-q_true):.2f}%)")

    out = {"q_true": q_true, "q_low": q_low, "q_fast": q_fast, "strategies": {}}
    for strat in ("interval_gate", "local_adjoint", "morris_uq", "flux_kiea"):
        # Average Morris across 20 random seeds to measure stochastic reliability
        seeds = range(20) if strat == "morris_uq" else [0]
        refs, errs = [], []
        for s in seeds:
            tr = simulate_refinement(net, g_low, delta_box, strategy=strat, tol=tol, seed=s, exact_box_threshold=0)
            if strat == "flux_kiea":
                # Evaluate at interval_gate's budget
                k_ref = int(out["strategies"]["interval_gate"]["mean_refined"])
                refs.append(k_ref)
                errs.append(tr.steps[min(k_ref, len(tr.steps) - 1)].abs_error)
            else:
                refs.append(tr.stopped_at)
                errs.append(tr.final_error)
        res = {
            "mean_refined": float(np.mean(refs)),
            "savings_pct": float(100.0 * (1.0 - np.mean(refs) / net.n_edges)),
            "mean_err": float(np.mean(errs)),
            "max_err": float(np.max(errs)),
            "viol_pct": float(100.0 * np.mean(np.array(errs) > tol + 1e-12)),
        }
        out["strategies"][strat] = res
        print(
            f"  {strat:<15}: refined={res['mean_refined']:5.2f}/{net.n_edges} ({res['savings_pct']:5.1f}% saved) | "
            f"mean_err={100*res['mean_err']:6.2f}% | max_err={100*res['max_err']:6.2f}% | viol>2%={res['viol_pct']:5.1f}%"
        )
    return out


def main() -> None:
    results = {}
    net1, g1 = make_series_double_gate_network()
    results["series_double_gate"] = run_case("Series Double-Gate Trap", net1, g1)

    net2, g2 = make_parallel_additive_network()
    results["parallel_additive"] = run_case("Parallel Additive Systematic-Bias Trap", net2, g2)

    out_path = Path(__file__).resolve().parent / "results" / "stress_vs_morris.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nSaved stress results to {out_path}")


if __name__ == "__main__":
    main()
