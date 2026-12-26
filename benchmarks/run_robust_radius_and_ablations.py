#!/usr/bin/env python3
"""Reproducible KinBound P1 analyses:
  1. Exact certified EMN major-product robustness radii (rho_major) across 8 perturbation models.
  2. Complete Rayleigh-Pinning vs No-Pinning ablation across all 8 curated real molecular networks.
  3. Shallow-well non-statistical branching sweep for 3-int(s-cis) on asymmetric EMN.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import solver as kb
from benchmarks.run_phosphine_and_3int import build_emn_full_precision, RT
from benchmarks import run_real_systems as erc

DATA = ROOT / "data"
OUT = ROOT / "results" / "wave13_p1_analyses.json"


def compute_emn_robustness_radii() -> dict:
    net, _ = build_emn_full_precision()
    w7 = json.loads((DATA / "asymmetric_emn" / "emn_multifunc_and_upstream.json").read_text())
    up = w7["part3_upstream_p0"]["upstream_addition_ts"]
    g_up = np.array([
        float(up["C_00"]["g_rel_vs_C00_kcal"]),
        float(up["C_01"]["g_rel_vs_C00_kcal"]),
        float(up["C_10"]["g_rel_vs_C00_kcal"]),
    ], dtype=float)
    ge0 = net.edge_barriers()
    gx0 = net.exit_barriers()

    def p0_from_up(gu: np.ndarray) -> np.ndarray:
        w = np.exp(-(gu - np.min(gu)) / RT)
        w /= w.sum()
        return np.array([w[0], w[1], w[2], 0.0], dtype=float)

    p0_nom = p0_from_up(g_up)
    q_nom_vec = kb.solve_network(net, ge0, gx0, compute_r_eff=False).q_states
    q_nom = float(p0_nom @ q_nom_vec)

    def min_q_box(d_up: np.ndarray, d_ex: np.ndarray, d_xt: np.ndarray) -> float:
        p_verts = []
        for m in range(8):
            gu = g_up.copy()
            for b in range(3):
                if d_up[b] > 0:
                    gu[b] += d_up[b] if ((m >> b) & 1) else -d_up[b]
            p_verts.append(p0_from_up(gu).tolist())
        uniq = []
        for pv in p_verts:
            if not any(np.allclose(pv, u, atol=1e-12) for u in uniq):
                uniq.append(pv)
        b = kb.box_uncertainty_bound(
            net, ge0 - d_ex, ge0 + d_ex,
            exit_lower=gx0 - d_xt, exit_upper=gx0 + d_xt,
            exact_threshold=10, use_certified_bnb=True, p0_vertices=uniq,
        )
        assert b.certified
        return float(b.q_min_outer)

    def bisect_radius(mask_up: np.ndarray, mask_ex: np.ndarray, mask_xt: np.ndarray, hi_init: float = 3.0) -> float:
        lo, hi = 0.0, hi_init
        while min_q_box(mask_up * hi, mask_ex * hi, mask_xt * hi) > 0.5:
            hi *= 2.0
            if hi > 50.0:
                return float("inf")
        for _ in range(42):
            mid = 0.5 * (lo + hi)
            if min_q_box(mask_up * mid, mask_ex * mid, mask_xt * mid) <= 0.5:
                hi = mid
            else:
                lo = mid
        return 0.5 * (lo + hi)

    z3, z4, z6 = np.zeros(3), np.zeros(4), np.zeros(6)
    o3, o4, o6 = np.ones(3), np.ones(4), np.ones(6)

    m_c00_a = np.zeros(6); m_c00_a[0] = 1.0
    m_c00_pair = np.zeros(6); m_c00_pair[0] = 1.0; m_c00_pair[1] = 1.0

    def q_corr_ag(delta: float) -> float:
        gx = gx0.copy()
        for k, x in enumerate(net.exits):
            if x.is_target:
                gx[k] += delta
        return float(p0_nom @ kb.solve_network(net, ge0, gx, compute_r_eff=False).q_states)

    lo, hi = 0.0, 2.0
    for _ in range(42):
        mid = 0.5 * (lo + hi)
        if q_corr_ag(mid) <= 0.5:
            hi = mid
        else:
            lo = mid
    rho_corr_alpha_vs_gamma = 0.5 * (lo + hi)

    lo, hi = 0.0, 15.0
    for _ in range(42):
        mid = 0.5 * (lo + hi)
        if float(p0_nom @ kb.solve_network(net, ge0 - mid, gx0, compute_r_eff=False).q_states) <= 0.5:
            hi = mid
        else:
            lo = mid
    rho_corr_ex_vs_exit = 0.5 * (lo + hi)

    return {
        "nominal_q_pct": round(q_nom * 100.0, 4),
        "rho_single_C00_alpha_kcal": round(bisect_radius(z3, z4, m_c00_a), 5),
        "rho_C00_pair_indep_kcal": round(bisect_radius(z3, z4, m_c00_pair), 5),
        "rho_upstream_3ts_indep_kcal": round(bisect_radius(o3, z4, z6), 5),
        "rho_downstream_10ts_indep_kcal": round(bisect_radius(z3, o4, o6), 5),
        "rho_joint_13ts_indep_kcal": round(bisect_radius(o3, o4, o6), 5),
        "rho_corr_all_alpha_shift_kcal": round(rho_corr_alpha_vs_gamma, 5),
        "rho_corr_exch_vs_exit_shift_kcal": round(rho_corr_ex_vs_exit, 5),
        "rho_corr_global_shift_kcal": "infinity (exact shift invariance)",
    }


def compute_real_pinning_ablation() -> list[dict]:
    eval_data = json.loads((DATA / "curated_networks" / "clean_real_systems_evaluation.json").read_text())
    audit_rows = eval_data["surrogate_audit"]["rows"]
    mace_all = json.loads((DATA / "curated_networks" / "real_systems_mace_sp.json").read_text())
    manifest = json.loads((DATA / "curated_networks" / "curated_network_manifest.json").read_text())

    built_8 = [
        ("PPh3-Lu (1 M)", erc._build_from_manifest("pph3_lu", manifest, mace_all, "s_trans", electrophile="fumaronitrile", conc_M=1.0)),
        ("PPh3-Lu (5 mM)", erc._build_from_manifest("pph3_lu", manifest, mace_all, "s_trans", electrophile="fumaronitrile", conc_M=0.005)),
        ("PPh3-Lu (acrolein)", erc._build_from_manifest("pph3_lu", manifest, mace_all, "s_trans", electrophile="acrolein", conc_M=1.0)),
        ("Claisen", erc._build_from_manifest("claisen", manifest, mace_all, "E_init")),
        ("L-Proline (16-exit)", erc._build_from_manifest("proline", manifest, mace_all, "Z_init", proline_unified_16exit=True)),
        ("Hayashi (68-atom)", erc._build_from_manifest("hayashi", manifest, mace_all, "Z_init")),
        ("MoC-IMDAF (12-st)", erc._build_from_manifest("moc_imdaf", manifest, mace_all, "P_atrop")),
        ("Germacrene A", erc._build_from_manifest("germacrene", manifest, mace_all, "ctrl")),
    ]
    rows = []
    for label, bsys in built_8:
        sys_name = bsys["system"]
        net = bsys["network"]
        g_e_m = np.array([d["dg_mace_alpb"] for d in bsys["edge_surr"]], dtype=float)
        g_x_m = np.array([d["dg_mace_alpb"] for d in bsys["exit_surr"]], dtype=float)
        de = float(erc._loso_delta(audit_rows, sys_name, "exchange", "err_mace_alpb"))
        dx = float(erc._loso_delta(audit_rows, sys_name, "exit", "err_mace_alpb"))

        b_pin = kb.box_uncertainty_bound(
            net, g_e_m - de, g_e_m + de, exit_lower=g_x_m - dx, exit_upper=g_x_m + dx,
            exact_threshold=10, use_certified_bnb=True, max_bnb_nodes=120, pin_budget=0.005,
        )
        t0 = time.perf_counter()
        tr_pin = kb.simulate_refinement(
            net, g_e_m, de, strategy="interval_gate", tol=0.02,
            exact_box_threshold=10, max_bnb_nodes=120,
            low_exit_barriers=g_x_m, exit_delta_uncertainty=dx,
            use_shared_certified_stopper=True, pin_budget=0.005,
        )
        ms_pin = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        tr_nop = kb.simulate_refinement(
            net, g_e_m, de, strategy="interval_gate", tol=0.02,
            exact_box_threshold=10, max_bnb_nodes=120,
            low_exit_barriers=g_x_m, exit_delta_uncertainty=dx,
            use_shared_certified_stopper=True, pin_budget=0.0,
        )
        ms_nop = (time.perf_counter() - t0) * 1000.0

        n_pinned = 0 if b_pin.exact_enumeration else max(0, net.n_edges - len(b_pin.active_edges))
        rows.append({
            "network": label,
            "n_states": net.n_states,
            "n_edges": net.n_edges,
            "n_exits": net.n_exits,
            "exact_enum_root": bool(b_pin.exact_enumeration),
            "pinned_edges_root": int(n_pinned),
            "queries_pin": int(tr_pin.stopped_at),
            "queries_nopin": int(tr_nop.stopped_at),
            "total_ms_pin": round(ms_pin, 1),
            "total_ms_nopin": round(ms_nop, 1),
        })
    return rows


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    res = {
        "emn_robustness_radii": compute_emn_robustness_radii(),
        "real_pinning_ablation": compute_real_pinning_ablation(),
    }
    OUT.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
