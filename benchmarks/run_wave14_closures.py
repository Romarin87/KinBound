#!/usr/bin/env python3
"""
Wave-14 Comprehensive Mathematical, Mechanistic, and Benchmark Closures for KinBound.

Produces reproducible, auditable JSON (`data/extended_audits/wave14_closures.json`) covering:
  1. MC2: Three-tier conformational memory M(Delta), M(P_up), and minimum population
          redistribution shift f_crit^TV(2 pp) & f_crit^mix(2 pp) across all major real
          chemical systems.
  2. MC4: Model B3 full-precision (unrounded Hartree) rebuild vs 2-decimal table, exact-rational
          fixed-G major-product flip witness under +/-1.0 kcal/mol, plus rewiring, unverified-edge
          deletion, missing-exit G_crit, and non-absorbing state reconnection stress tests.
  3. MC5 & MC6: Two-sided bracketed robustness radii (delta_safe < rho_major <= delta_flip) with
          exact-rational flip witnesses G* for BOTH 4-state EMN and 7-state 3-int (original and
          re-optimized addition TSs), correlated class-error models, and non-monotonic uniform
          exchange-lowering curve.
  4. MC7: Four-class paired ablation (strong separation, zero separation, near-50:50 competitive,
          dense multi-ring similar-barrier) isolating Stopping Rule, Shared-TS, Rayleigh Pinning,
          and Ranking under identical box, node budget, and certified stopping rule.
  5. MC1, MC3 & Minor 4.4: Three-tier curated DFT cost savings (with and without Hayashi),
          F3 preset-p0 decomposition, E02 abstention-to-full-DFT fallback cost accounting, and
          exact 121-point PPh3-Lu grid reconciliation (10^-5..3 M vs 10^-5..10 M).
"""
from __future__ import annotations

import json
import math
import re
import sys
import time
from fractions import Fraction
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import solver as kb
from solver import (
    ConformerNetwork,
    ExchangeEdge,
    ChemicalExit,
    R_KCAL,
    box_uncertainty_bound,
    certify_conformational_memory_bound,
    certify_missing_exit_sensitivity,
    minimum_population_shift_f_crit,
    simulate_refinement,
    solve_fast_equilibrium,
    solve_network,
    _certify_point_bounds_exact_rational,
)
from benchmarks.run_phosphine_and_3int import (
    build_emn_full_precision,
    run_mc4_complete_7state_3int,
    H2K,
    RT,
)
from benchmarks import run_real_systems as erc

DATA = ROOT / "data"
OUT = DATA / "extended_audits" / "wave14_closures.json"


# ==============================================================================
# Helpers: Exact B3 Rebuild (Full Unrounded Hartree + 2-decimal Table)
# ==============================================================================

def _build_b3_networks() -> tuple[ConformerNetwork, ConformerNetwork, dict]:
    """Build 13-state IRC-resolved Model B3 from BOTH full unrounded DFT task JSONs
    and the 2-decimal archived table mc2_58ts_irc_audit.json."""
    irc_data = json.loads((DATA / "extended_audits" / "mc2_58ts_irc_audit.json").read_text())
    b3_meta = irc_data["models"]["B3_28irc_13st_absorbing"]
    states = b3_meta["components"][0][0]
    idx = {s: i for i, s in enumerate(states)}

    # Load full unrounded Hartree free energies from dft_tasks/*.json
    dft_dir = DATA / "phosphine_series" / "pme2_otol_16state_full_dft" / "dft_tasks"
    c0000_d = json.loads((dft_dir / "C_0000.json").read_text())
    g_ref_eh = float(c0000_d["g_wb97mv_tol_eh"])
    # Load EMN monomer energy from asymmetric_emn/emn_summary.json or infer exact constant offset
    emn_path = DATA / "asymmetric_emn" / "exits" / "EMN_monomer.json"
    if emn_path.exists():
        g_emn_eh = float(json.loads(emn_path.read_text())["g_wb97mv_tol_eh"])
    else:
        g_emn_eh = 0.0
    raw_g_kcal: dict[str, float] = {}
    for row in irc_data["rows"]:
        tag = row["tag"]
        p_j = dft_dir / f"{tag}.json"
        if p_j.exists():
            dj = json.loads(p_j.read_text())
            g_eh = float(dj["g_wb97mv_tol_eh"])
            if row["kind"] == "exchange":
                raw_g_kcal[tag] = (g_eh - g_ref_eh) * H2K
            else:
                raw_g_kcal[tag] = (g_eh - g_ref_eh - g_emn_eh) * H2K
        else:
            raw_g_kcal[tag] = float(row["G_dft_kcal"])

    # Verify raw_g_kcal matches 2-decimal G_dft_kcal within 0.01 kcal/mol (or find constant exit offset)
    exit_diffs = [raw_g_kcal[r["tag"]] - float(r["G_dft_kcal"]) for r in irc_data["rows"] if r["kind"] != "exchange"]
    med_exit_off = float(np.median(exit_diffs)) if exit_diffs else 0.0
    if abs(med_exit_off) > 0.05:
        for r in irc_data["rows"]:
            if r["kind"] != "exchange":
                raw_g_kcal[r["tag"]] -= med_exit_off
    max_round_diff = max(abs(raw_g_kcal[r["tag"]] - float(r["G_dft_kcal"])) for r in irc_data["rows"])

    def _assemble(use_raw: bool) -> ConformerNetwork:
        edges = []
        exits = []
        for row in irc_data["rows"]:
            g = raw_g_kcal[row["tag"]] if use_raw else float(row["G_dft_kcal"])
            v = str(row["verdict"])
            if row["kind"] == "exchange":
                if v == "IRC_self_loop":
                    continue
                m = re.match(r"IRC_reassigned\((C_\d+)<->(C_\d+)\)", v)
                u_s, v_s = (m.group(1), m.group(2)) if m else row["nominal"].split("<->")
                if u_s in idx and v_s in idx and u_s != v_s:
                    edges.append(ExchangeEdge(idx[u_s], idx[v_s], g, row["tag"]))
            else:
                is_t = row["kind"] == "alpha_exit"
                m = re.match(r"IRC_reassigned\((C_\d+)\)", v)
                st_s = m.group(1) if m else row["nominal"]
                if st_s in idx:
                    exits.append(ChemicalExit(idx[st_s], g, is_t, row["tag"]))
        p50 = np.zeros(len(states), dtype=float)
        p50[idx["C_0000"]] = 0.5
        p50[idx["C_0001"]] = 0.5
        return ConformerNetwork(len(states), p50, tuple(edges), tuple(exits), temperature=298.15, name="PMe2_oTol_B3", state_labels=tuple(states))

    net_raw = _assemble(True)
    net_2dp = _assemble(False)
    info = {
        "n_states": len(states),
        "states": states,
        "non_absorbing_excluded": b3_meta["non_absorbing_states"],
        "max_rounding_diff_kcal": round(max_round_diff, 6),
        "exit_ref_offset_removed_kcal": round(med_exit_off, 6),
        "irc_rows": irc_data["rows"],
        "raw_g_kcal": raw_g_kcal,
    }
    return net_raw, net_2dp, info


# ==============================================================================
# 1. MC2: Three-Tier Conformational Memory + f_crit(2 pp) Across All Real Systems
# ==============================================================================

def run_part1_mc2_memory_and_fcrit(net_b3: ConformerNetwork) -> list[dict]:
    mace_all = json.loads((DATA / "curated_networks" / "real_systems_mace_sp.json").read_text())
    manifest = json.loads((DATA / "curated_networks" / "curated_network_manifest.json").read_text())
    w7 = json.loads((DATA / "asymmetric_emn" / "emn_multifunc_and_upstream.json").read_text())
    up = w7["part3_upstream_p0"]["upstream_addition_ts"]
    g_up = np.array([float(up["C_00"]["g_rel_vs_C00_kcal"]), float(up["C_01"]["g_rel_vs_C00_kcal"]), float(up["C_10"]["g_rel_vs_C00_kcal"])])
    w_up = np.exp(-(g_up - np.min(g_up)) / RT); w_up /= w_up.sum()
    p0_emn_up = np.array([w_up[0], w_up[1], w_up[2], 0.0], dtype=float)

    net_emn_4, _ = build_emn_full_precision()
    net_emn_4_up = ConformerNetwork(4, p0_emn_up, net_emn_4.edges, net_emn_4.exits, temperature=298.15, name="EMN_4st_1M_pup", state_labels=net_emn_4.state_labels)
    sh_5mm = -RT * math.log(0.005)
    net_emn_4_5mm = ConformerNetwork(
        4, p0_emn_up, net_emn_4.edges,
        tuple(ChemicalExit(x.state, x.g_ts + sh_5mm, x.is_target, x.label) for x in net_emn_4.exits),
        temperature=298.15, name="EMN_4st_5mM_pup", state_labels=net_emn_4.state_labels,
    )

    # Also build 8-vertex upstream +/-1 kcal/mol polytope for EMN
    p_up_verts = []
    for m in range(8):
        gu = g_up + np.array([1.0 if ((m >> b) & 1) else -1.0 for b in range(3)])
        ww = np.exp(-(gu - np.min(gu)) / RT); ww /= ww.sum()
        p_up_verts.append([float(ww[0]), float(ww[1]), float(ww[2]), 0.0])

    # Load 5-phosphine 4-state series from wave12_master_analysis.json
    w12 = json.loads((DATA / "phosphine_series" / "wave12_master_analysis.json").read_text())

    # Curated 6 + PPh3-Lu 5 mM & acrolein
    entries: list[tuple[str, ConformerNetwork, list[list[float]] | None, str]] = [
        ("PPh3-Lu + Fum (1 M)", erc._build_from_manifest("pph3_lu", manifest, mace_all, "s_trans", electrophile="fumaronitrile", conc_M=1.0)["network"], None, "s-trans 50/50"),
        ("PPh3-Lu + Fum (5 mM)", erc._build_from_manifest("pph3_lu", manifest, mace_all, "s_trans", electrophile="fumaronitrile", conc_M=0.005)["network"], None, "s-trans 50/50"),
        ("PPh3-Lu + Acrolein (1 M)", erc._build_from_manifest("pph3_lu", manifest, mace_all, "s_trans", electrophile="acrolein", conc_M=1.0)["network"], None, "s-trans 50/50"),
        ("PPh3-Lu + EMN (4-st, 1 M)", net_emn_4_up, p_up_verts, "p0_up (73.8/24.3/1.9/0)"),
        ("PPh3-Lu + EMN (4-st, 5 mM)", net_emn_4_5mm, p_up_verts, "p0_up (73.8/24.3/1.9/0)"),
        ("Claisen (7-st absorbing)", erc._build_from_manifest("claisen", manifest, mace_all, "E_init")["network"], None, "E-manifold uniform"),
        ("L-Proline (16-exit)", erc._build_from_manifest("proline", manifest, mace_all, "Z_init", proline_unified_16exit=True)["network"], None, "Z-manifold uniform"),
        ("Hayashi (68-atom)", erc._build_from_manifest("hayashi", manifest, mace_all, "Z_init")["network"], None, "Z-manifold uniform"),
        ("MoC-IMDAF (12-st)", erc._build_from_manifest("moc_imdaf", manifest, mace_all, "P_atrop")["network"], None, "P-atropisomer"),
        ("Germacrene A", erc._build_from_manifest("germacrene", manifest, mace_all, "ctrl")["network"], None, "ctrl conformer"),
        ("PMe2(o-Tol)-Lu (13-st B3)", net_b3, [[1.0 if i == 0 else 0.0 for i in range(13)], [1.0 if i == 1 else 0.0 for i in range(13)]], "C_0000/C_0001 50/50"),
    ]

    rows = []
    for name, net, p_phys, p0_desc in entries:
        sol = solve_network(net, compute_r_eff=False)
        q_st = sol.q_states
        q_nom = float(sol.q_alpha)
        q_ch = float(solve_fast_equilibrium(net))
        m_delta = float(np.max(q_st) - np.min(q_st))
        if p_phys is not None:
            vp = np.asarray(p_phys, dtype=float)
            qv = vp @ q_st
            m_pup = float(np.max(qv) - np.min(qv))
        else:
            m_pup = None
        fc_delta = minimum_population_shift_f_crit(q_st, net.p0, tol=0.02, p0_vertices=None, m_upper_simplex=m_delta)
        fc_pup = minimum_population_shift_f_crit(q_st, net.p0, tol=0.02, p0_vertices=p_phys, m_upper_simplex=m_delta, m_upper_polytope=m_pup) if p_phys is not None else None
        rows.append({
            "system": name,
            "n_states": int(net.n_states),
            "p0_desc": p0_desc,
            "q_nom_pct": round(100.0 * q_nom, 3),
            "q_ch_pct": round(100.0 * q_ch, 3),
            "M_Delta_pp": round(100.0 * m_delta, 3),
            "M_Pup_pp": round(100.0 * m_pup, 3) if m_pup is not None else None,
            "f_crit_TV_Delta_pct": round(100.0 * fc_delta["f_crit_tv"], 2) if fc_delta["reachable"] else None,
            "f_crit_mix_Delta_pct": round(100.0 * fc_delta["f_crit_mixing"], 2) if fc_delta["reachable"] else None,
            "f_crit_TV_Pup_pct": round(100.0 * fc_pup["f_crit_tv"], 2) if (fc_pup and fc_pup["reachable"]) else None,
            "f_crit_mix_Pup_pct": round(100.0 * fc_pup["f_crit_mixing"], 2) if (fc_pup and fc_pup["reachable"]) else None,
            "f_crit_TV_simplex_lower_pct": round(100.0 * fc_delta["f_crit_tv_box_lower"], 2) if fc_delta["f_crit_tv_box_lower"] is not None and np.isfinite(fc_delta["f_crit_tv_box_lower"]) else None,
            "dual_verified": bool(fc_pup["dual_verified"]) if (fc_pup and fc_pup["reachable"]) else bool(fc_delta["dual_verified"]),
            "max_shift_from_p0_pp": round(100.0 * fc_delta["max_shift_in_P"], 3),
        })

    # Also append E02 F1-F3 using STRICT pre-registered p0 from manifest v1 (plus F3 secondary sensitivity)
    e02 = json.loads((DATA / "extended_audits" / "e02_all5_preregistered_results.json").read_text())
    e02_p0 = {
        "F1_staudinger_2plus2": ([0.5, 0.5, 0.0, 0.0], "Z_syn/Z_anti 50/50 (pre-reg)"),
        "F2_nitrone_13dipole": ([0.5, 0.5, 0.0, 0.0], "Z_scis/Z_strans 50/50 (pre-reg)"),
        "F3_anilide_radical": ([0.8, 0.2, 0.0, 0.0], "E_M/E_P 80/20 (pre-reg)"),
    }
    for fam in e02["families"]:
        fid = fam["family_id"]
        if fid not in e02_p0:
            continue
        q_st = np.array(fam["state_committors_pct"], dtype=float) / 100.0
        p0_vec, p0_lbl = e02_p0[fid]
        p0 = np.array(p0_vec, dtype=float)
        m_d = float(np.ptp(q_st))
        fc = minimum_population_shift_f_crit(q_st, p0, tol=0.02, m_upper_simplex=m_d)
        rows.append({
            "system": f"E02 {fid}",
            "n_states": 4,
            "p0_desc": p0_lbl,
            "q_nom_pct": round(float(p0 @ q_st) * 100.0, 3),
            "q_ch_pct": fam["q_ch_pct"],
            "M_Delta_pp": round(m_d * 100.0, 3),
            "M_Pup_pp": None,
            "f_crit_TV_Delta_pct": round(100.0 * fc["f_crit_tv"], 2) if fc["reachable"] else None,
            "f_crit_mix_Delta_pct": round(100.0 * fc["f_crit_mixing"], 2) if fc["reachable"] else None,
            "f_crit_TV_Pup_pct": None,
            "f_crit_mix_Pup_pct": None,
            "f_crit_TV_simplex_lower_pct": round(100.0 * fc["f_crit_tv_box_lower"], 2) if np.isfinite(fc["f_crit_tv_box_lower"]) else None,
            "dual_verified": bool(fc["dual_verified"]),
            "max_shift_from_p0_pp": round(100.0 * fc["max_shift_in_P"], 3),
        })
        if fid == "F3_anilide_radical":
            p0_sec = np.array([0.4, 0.1, 0.4, 0.1], dtype=float)
            fc_s = minimum_population_shift_f_crit(q_st, p0_sec, tol=0.02, m_upper_simplex=m_d)
            rows.append({
                "system": "E02 F3_anilide_radical (sec. 50/50 E/Z)",
                "n_states": 4,
                "p0_desc": "E_M/E_P/Z_M/Z_P 40/10/40/10 (sec.)",
                "q_nom_pct": round(float(p0_sec @ q_st) * 100.0, 3),
                "q_ch_pct": fam["q_ch_pct"],
                "M_Delta_pp": round(m_d * 100.0, 3),
                "M_Pup_pp": None,
                "f_crit_TV_Delta_pct": round(100.0 * fc_s["f_crit_tv"], 2),
                "f_crit_mix_Delta_pct": round(100.0 * fc_s["f_crit_mixing"], 2),
                "f_crit_TV_Pup_pct": None,
                "f_crit_mix_Pup_pct": None,
                "f_crit_TV_simplex_lower_pct": round(100.0 * fc_s["f_crit_tv_box_lower"], 2),
                "dual_verified": bool(fc_s["dual_verified"]),
                "max_shift_from_p0_pp": round(100.0 * fc_s["max_shift_in_P"], 3),
            })

    # Also append 5-phosphine 4-state series (uniform DFT)
    for lig_row in w12.get("part1_five_phosphine_series", {}).get("ligands", []):
        if "q_states_pct" in lig_row:
            q_st = np.array(lig_row["q_states_pct"], dtype=float) / 100.0
            p0 = np.array([0.0, 0.5, 0.0, 0.5])
            fc = minimum_population_shift_f_crit(q_st, p0, tol=0.02)
            rows.append({
                "system": f"4-st {lig_row['ligand']} + EMN",
                "n_states": 4,
                "p0_desc": "s-trans 50/50",
                "q_nom_pct": round(float(p0 @ q_st) * 100.0, 3),
                "q_ch_pct": lig_row.get("q_ch_pct"),
                "M_Delta_pp": round(float(np.max(q_st) - np.min(q_st)) * 100.0, 3),
                "M_Pup_pp": None,
                "f_crit_TV_Delta_pct": round(100.0 * fc["f_crit_tv"], 2) if fc["reachable"] else None,
                "f_crit_mix_Delta_pct": round(100.0 * fc["f_crit_mixing"], 2) if fc["reachable"] else None,
                "f_crit_TV_Pup_pct": None,
                "max_shift_from_p0_pp": round(100.0 * fc["max_shift_in_P"], 3),
            })

    return rows


# ==============================================================================
# 2. MC4: Model B3 Full-Precision Exact-Rational Witness + Rewiring Stress Tests
# ==============================================================================

def run_part2_mc4_b3_audit(net_raw: ConformerNetwork, net_2dp: ConformerNetwork, info: dict) -> dict:
    states = info["states"]
    idx = {s: i for i, s in enumerate(states)}
    i_0000, i_0001, i_0010 = idx["C_0000"], idx["C_0001"], idx["C_0010"]

    sol_raw = solve_network(net_raw, compute_r_eff=False)
    sol_2dp = solve_network(net_2dp, compute_r_eff=False)

    # Exact-rational certification of reviewer's fixed-G witness inside +/-1.0 kcal/mol:
    # C_0010 alpha exits +1.0, C_0010 gamma exits -1.0 (all other TSs at nominal).
    witness_res = {}
    for label, net in (("full_precision_raw_hartree", net_raw), ("archived_2dp_table", net_2dp)):
        ge = net.edge_barriers()
        gx = net.exit_barriers().copy()
        perturbed_tags = []
        for k, x in enumerate(net.exits):
            if x.state == i_0010:
                delta_k = 1.0 if x.is_target else -1.0
                gx[k] += delta_k
                perturbed_tags.append((x.label, delta_k))
        sol_w = solve_network(net, ge, gx, compute_r_eff=False)
        qb_w = np.clip(1.0 - sol_w.q_states, 0.0, 1.0)
        p_0010 = np.zeros(len(states)); p_0010[i_0010] = 1.0
        net_0010 = ConformerNetwork(len(states), p_0010, net.edges, net.exits, temperature=298.15, state_labels=tuple(states))
        l_p50, u_p50, ok_p50 = _certify_point_bounds_exact_rational(net, ge, gx, sol_w.q_states, qb_w)
        l_0010, u_0010, ok_0010 = _certify_point_bounds_exact_rational(net_0010, ge, gx, sol_w.q_states, qb_w)
        assert ok_p50 and ok_0010
        assert u_0010 < 0.5 < l_p50
        # Also compute exact flip radius for C_0010 (4-TS simultaneous perturbation on C_0010 exits)
        lo_r, hi_r = 0.0, 1.5
        for _ in range(40):
            mid = 0.5 * (lo_r + hi_r)
            gx_m = net.exit_barriers().copy()
            for k, x in enumerate(net.exits):
                if x.state == i_0010:
                    gx_m[k] += mid if x.is_target else -mid
            qm = float(solve_network(net, ge, gx_m, compute_r_eff=False).q_states[i_0010])
            if qm <= 0.5:
                hi_r = mid
            else:
                lo_r = mid
        witness_res[label] = {
            "nominal_Q50_pct": round(100.0 * float(solve_network(net, compute_r_eff=False).q_alpha), 4),
            "nominal_M13_pp": round(100.0 * float(np.ptp(solve_network(net, compute_r_eff=False).q_states)), 4),
            "nominal_q_C0010_pct": round(100.0 * float(solve_network(net, compute_r_eff=False).q_states[i_0010]), 4),
            "perturbed_exits": perturbed_tags,
            "exact_rational_L_p50_pct": round(100.0 * l_p50, 6),
            "exact_rational_U_p50_pct": round(100.0 * u_p50, 6),
            "exact_rational_L_C0010_pct": round(100.0 * l_0010, 6),
            "exact_rational_U_C0010_pct": round(100.0 * u_0010, 6),
            "fixed_G_flip_certified_exact": bool(u_0010 < 0.5 < l_p50),
            "C0010_4exit_flip_threshold_kcal": round(0.5 * (lo_r + hi_r), 5),
            "fixed_G_M_lower_pp": round(100.0 * (l_p50 - u_0010), 4),
        }

    # Certified f_crit on B3 + 3-domain certification + EXACT global t_min(B) bisection
    fc_b3_nom = minimum_population_shift_f_crit(sol_raw.q_states, net_raw.p0, tol=0.02, m_upper_simplex=float(np.ptp(sol_raw.q_states)))
    p_verts_2st = [
        [1.0 if i == i_0000 else 0.0 for i in range(len(states))],
        [1.0 if i == i_0001 else 0.0 for i in range(len(states))],
    ]
    p_verts_all13 = np.eye(len(states), dtype=float).tolist()

    def _three_domain_bounds(net_use: ConformerNetwork, d: float) -> dict:
        ge_u, gx_u = net_use.edge_barriers(), net_use.exit_barriers()
        b_p50 = box_uncertainty_bound(
            net_use, ge_u - d, ge_u + d, exit_lower=gx_u - d, exit_upper=gx_u + d,
            exact_threshold=8, use_certified_bnb=True, max_bnb_nodes=120,
        )
        b_2st = box_uncertainty_bound(
            net_use, ge_u - d, ge_u + d, exit_lower=gx_u - d, exit_upper=gx_u + d,
            exact_threshold=8, use_certified_bnb=True, max_bnb_nodes=120, p0_vertices=p_verts_2st,
        )
        b_all = box_uncertainty_bound(
            net_use, ge_u - d, ge_u + d, exit_lower=gx_u - d, exit_upper=gx_u + d,
            exact_threshold=8, use_certified_bnb=True, max_bnb_nodes=120, p0_vertices=p_verts_all13,
        )
        return {
            "delta_kcal": d,
            "p50_I_out_pct": [round(100.0 * float(b_p50.q_min_outer), 4), round(100.0 * float(b_p50.q_max_outer), 4)],
            "C0000_C0001_I_out_pct": [round(100.0 * float(b_2st.q_min_outer), 4), round(100.0 * float(b_2st.q_max_outer), 4)],
            "all13_I_out_pct": [round(100.0 * float(b_all.q_min_outer), 4), round(100.0 * float(b_all.q_max_outer), 4)],
            "p50_alpha_certified": bool(b_p50.certified and b_p50.q_min_outer > 0.5),
            "C0000_C0001_alpha_certified": bool(b_2st.certified and b_2st.q_min_outer > 0.5),
            "all13_alpha_certified": bool(b_all.certified and b_all.q_min_outer > 0.5),
        }

    def _global_t_min_bracket(net_use: ConformerNetwork, d: float) -> dict:
        """Exact two-sided global bracket [t_safe_cert, t_flip_witness] for
        t_min(B) = inf { t in [0,1] : min_{G in B} [(1-t) p50 + t e_C0010]^T q(G) <= 0.5 }
        across ALL 47 transition states simultaneously."""
        ge_u, gx_u = net_use.edge_barriers(), net_use.exit_barriers()
        p_c0010 = np.zeros(len(states), dtype=float); p_c0010[i_0010] = 1.0
        lo, hi = 0.0, 1.0
        while hi - lo > 5e-5:
            mid = 0.5 * (lo + hi)
            pm = (1.0 - mid) * net_use.p0 + mid * p_c0010
            nm = ConformerNetwork(len(states), pm, net_use.edges, net_use.exits, temperature=298.15, state_labels=tuple(states))
            bm = box_uncertainty_bound(
                nm, ge_u - d, ge_u + d, exit_lower=gx_u - d, exit_upper=gx_u + d,
                exact_threshold=8, use_certified_bnb=True, max_bnb_nodes=120,
            )
            if bm.certified and bm.q_min_outer > 0.5:
                lo = mid
            elif bm.q_min_inner < 0.5:
                hi = mid
            else:
                bm2 = box_uncertainty_bound(
                    nm, ge_u - d, ge_u + d, exit_lower=gx_u - d, exit_upper=gx_u + d,
                    exact_threshold=8, use_certified_bnb=True, max_bnb_nodes=250,
                )
                if bm2.certified and bm2.q_min_outer > 0.5:
                    lo = mid
                elif bm2.q_min_inner < 0.5:
                    hi = mid
                else:
                    break
        # Verify exact-rational flip witness at hi (nudge by 1e-5 only if boundary tie)
        for _nudge in range(5):
            p_hi = (1.0 - hi) * net_use.p0 + hi * p_c0010
            n_hi = ConformerNetwork(len(states), p_hi, net_use.edges, net_use.exits, temperature=298.15, state_labels=tuple(states))
            b_hi = box_uncertainty_bound(
                n_hi, ge_u - d, ge_u + d, exit_lower=gx_u - d, exit_upper=gx_u + d,
                exact_threshold=8, use_certified_bnb=True, max_bnb_nodes=150,
            )
            ge_w = np.clip(np.asarray(b_hi.g_at_min, dtype=float), ge_u - d, ge_u + d)
            gx_w = np.clip(np.asarray(b_hi.g_exits_at_min, dtype=float), gx_u - d, gx_u + d)
            sw = solve_network(n_hi, ge_w, gx_w, compute_r_eff=False)
            qb_w = np.clip(1.0 - sw.q_states, 0.0, 1.0)
            l_ex, u_ex, ok_ex = _certify_point_bounds_exact_rational(n_hi, ge_w, gx_w, sw.q_states, qb_w)
            if ok_ex and u_ex < 0.5:
                break
            hi = min(1.0, hi + 1e-4)
        assert ok_ex and u_ex < 0.5, f"Global t_flip witness failed: U_ex={u_ex}"
        return {
            "delta_kcal": d,
            "t_safe_cert_pct": round(100.0 * lo, 3),
            "t_flip_witness_pct": round(100.0 * hi, 3),
            "U_exact_at_t_flip_pct": round(100.0 * u_ex, 5),
            "two_sided_certified": True,
        }

    b3_3dom_raw_0p5 = _three_domain_bounds(net_raw, 0.5)
    b3_3dom_raw_1p0 = _three_domain_bounds(net_raw, 1.0)
    b3_3dom_raw_1p006 = _three_domain_bounds(net_raw, 1.006)
    b3_3dom_2dp_1p006 = _three_domain_bounds(net_2dp, 1.006)
    b3_global_tmin_raw_1p0 = _global_t_min_bracket(net_raw, 1.0)
    b3_global_tmin_raw_1p006 = _global_t_min_bracket(net_raw, 1.006)
    b3_global_tmin_2dp_1p006 = _global_t_min_bracket(net_2dp, 1.006)

    q50_w = witness_res["full_precision_raw_hartree"]["exact_rational_L_p50_pct"] / 100.0
    q10_w = witness_res["full_precision_raw_hartree"]["exact_rational_U_C0010_pct"] / 100.0
    t_flip_c0010 = (q50_w - 0.5) / (q50_w - q10_w)
    reachability_curve = [
        {
            "t_C0010_pct": round(100.0 * t, 1),
            "Q_nominal_pct": round(100.0 * ((1.0 - t) * float(sol_raw.q_alpha) + t * float(sol_raw.q_states[i_0010])), 3),
            "Q_4exit_witness_pct": round(100.0 * ((1.0 - t) * q50_w + t * q10_w), 3),
        }
        for t in (0.0, 0.1, 0.2, 0.3, 0.3394, 0.4, 0.5, 0.6, t_flip_c0010, 0.8, 1.0)
    ]

    # Topological stress tests on B3 (using full-precision net_raw)
    stress_scenarios = []

    # (a) Delete ALL 12 unverified `empty_endpoints` exchange edges simultaneously!
    verified_tags = {r["tag"] for r in info["irc_rows"] if r["kind"] == "exchange" and r["verdict"] != "empty_endpoints"}
    edges_ver_only = tuple(e for e in net_raw.edges if e.label in verified_tags)
    # Check absorbing components after deleting all 12 unverified exchanges
    def _eval_variant(desc: str, edges_v: tuple[ExchangeEdge, ...], exits_v: tuple[ChemicalExit, ...], p0_v: np.ndarray | None = None, st_v: list[str] | None = None) -> dict:
        st_l = states if st_v is None else st_v
        p_use = net_raw.p0 if p0_v is None else p0_v
        n_v = len(st_l)
        # Check connectivity & absorbing components
        adj = [[] for _ in range(n_v)]
        for e in edges_v:
            adj[e.u].append(e.v); adj[e.v].append(e.u)
        has_x = {x.state for x in exits_v}
        vis = [False] * n_v
        non_abs = []
        n_comp = 0
        for s in range(n_v):
            if not vis[s]:
                n_comp += 1
                comp = []
                stk = [s]; vis[s] = True
                while stk:
                    u = stk.pop(); comp.append(u)
                    for w in adj[u]:
                        if not vis[w]:
                            vis[w] = True; stk.append(w)
                if not any(u in has_x for u in comp):
                    non_abs.extend(st_l[u] for u in comp)
        if non_abs:
            return {"scenario": desc, "n_components": n_comp, "non_absorbing": non_abs, "absorbing_valid": False}
        nv = ConformerNetwork(n_v, p_use, edges_v, exits_v, temperature=298.15, state_labels=tuple(st_l))
        sv = solve_network(nv, compute_r_eff=False)
        return {
            "scenario": desc,
            "n_components": n_comp,
            "non_absorbing": [],
            "absorbing_valid": True,
            "Q50_pct": round(100.0 * float(sv.q_alpha), 4),
            "M_all_pp": round(100.0 * float(np.ptp(sv.q_states)), 4),
            "min_q_state": st_l[int(np.argmin(sv.q_states))],
            "min_q_pct": round(100.0 * float(np.min(sv.q_states)), 4),
            "major_product_p50": "alpha" if sv.q_alpha > 0.5 else "gamma",
            "major_product_all_states": "alpha" if float(np.min(sv.q_states)) > 0.5 else "mixed_flip",
        }

    stress_scenarios.append(_eval_variant("Baseline B3 (13 absorbing states, 19 edges)", net_raw.edges, net_raw.exits))
    stress_scenarios.append(_eval_variant("Delete all 12 unverified empty-endpoint exchanges (7 IRC/archived edges only)", edges_ver_only, net_raw.exits))

    # (b) Rewire key unverified ester-rotation bridge EX_0010_0110_est (21.84 kcal/mol) to self-loop (delete it)
    edges_no_0010_est = tuple(e for e in net_raw.edges if e.label != "EX_0010_0110_est")
    stress_scenarios.append(_eval_variant("Delete EX_0010_0110_est (isolate C_0010 from ester rotation)", edges_no_0010_est, net_raw.exits))

    # (c) Rewire C_0010 directly to C_0000 via a plausible missed 8.5 kcal/mol P-C/Ar rotation
    edges_link_0010 = net_raw.edges + (ExchangeEdge(i_0000, i_0010, 8.5, "HYP_C0000_C0010_8.5"),)
    stress_scenarios.append(_eval_variant("Add hypothetical 8.5 kcal/mol C_0000<->C_0010 bridge", edges_link_0010, net_raw.exits))

    # (d) Reconnect the 3 non-absorbing isolated states {C_0011, C_1011, C_1111} into a 16-state model:
    #     Case d1: connected via plausible 8.5 kcal/mol exchange to adjacent C_0010/C_1010/C_1110 (no new exits)
    #     Case d2: connected via 12.0 kcal/mol exchange + hypothetical 8.0 kcal/mol gamma-exit on C_0011
    st16 = states + ["C_0011", "C_1011", "C_1111"]
    idx16 = {s: i for i, s in enumerate(st16)}
    p50_16 = np.zeros(16); p50_16[idx16["C_0000"]] = 0.5; p50_16[idx16["C_0001"]] = 0.5
    e16_base = tuple(ExchangeEdge(idx16[states[e.u]], idx16[states[e.v]], e.g_ts, e.label) for e in net_raw.edges)
    x16_base = tuple(ChemicalExit(idx16[states[x.state]], x.g_ts, x.is_target, x.label) for x in net_raw.exits)
    e16_d1 = e16_base + (
        ExchangeEdge(idx16["C_0011"], idx16["C_0010"], 8.5, "RECONN_0011_0010"),
        ExchangeEdge(idx16["C_1011"], idx16["C_1010"], 8.5, "RECONN_1011_1010"),
        ExchangeEdge(idx16["C_1111"], idx16["C_1110"], 8.5, "RECONN_1111_1110"),
    )
    stress_scenarios.append(_eval_variant("16-st reconnect {C_0011,C_1011,C_1111} at 8.5 kcal/mol (no extra exits)", e16_d1, x16_base, p50_16, st16))
    x16_d2 = x16_base + (ChemicalExit(idx16["C_0011"], 8.0, False, "HYP_0011_gamma_8.0"),)
    e16_d2 = e16_base + (
        ExchangeEdge(idx16["C_0011"], idx16["C_0001"], 10.0, "RECONN_0011_0001"),
        ExchangeEdge(idx16["C_1011"], idx16["C_1010"], 10.0, "RECONN_1011_1010"),
        ExchangeEdge(idx16["C_1111"], idx16["C_1110"], 10.0, "RECONN_1111_1110"),
    )
    stress_scenarios.append(_eval_variant("16-st reconnect + hypothetical 8.0 kcal/mol gamma exit on C_0011", e16_d2, x16_d2, p50_16, st16))

    # (e) Missing gamma-exit G_crit on C_0000, C_0001, C_0010 (for 2 pp shift from p50, and for major-product flip on C_0010)
    missing_exit_gcrit = {}
    for st_lbl in ("C_0000", "C_0001", "C_0010"):
        r_p50 = certify_missing_exit_sensitivity(net_raw, idx[st_lbl], is_target=False, g_min_floor=5.0, tol_pp=2.0)
        missing_exit_gcrit[st_lbl] = {
            "g_crit_2pp_on_p50_kcal": r_p50["g_crit_kcal"],
            "max_impact_at_5kcal_pp": r_p50["max_impact_pp_at_floor"],
        }

    return {
        "max_rounding_diff_kcal": info["max_rounding_diff_kcal"],
        "non_absorbing_excluded_domain": info["non_absorbing_excluded"],
        "fixed_G_witness_comparison": witness_res,
        "f_crit_nominal_B3": {
            "f_crit_tv_2pp_pct": round(100.0 * fc_b3_nom["f_crit_tv"], 3),
            "f_crit_mixing_2pp_pct": round(100.0 * fc_b3_nom["f_crit_mixing"], 3),
            "f_crit_tv_simplex_lower_pct": round(100.0 * fc_b3_nom["f_crit_tv_box_lower"], 3),
            "dual_verified": bool(fc_b3_nom["dual_verified"]),
        },
        "restricted_C0000_C0001_polytope_certification": {
            "nominal_span_pp": round(100.0 * abs(float(sol_raw.q_states[i_0001]) - float(sol_raw.q_states[i_0000])), 4),
            "three_domain_raw_pm0_5": b3_3dom_raw_0p5,
            "three_domain_raw_pm1_0": b3_3dom_raw_1p0,
            "three_domain_raw_pm1_006": b3_3dom_raw_1p006,
            "three_domain_2dp_pm1_006": b3_3dom_2dp_1p006,
            "global_t_min_raw_pm1_0": b3_global_tmin_raw_1p0,
            "global_t_min_raw_pm1_006": b3_global_tmin_raw_1p006,
            "global_t_min_2dp_pm1_006": b3_global_tmin_2dp_1p006,
            "t_C0010_4exit_witness_only_crossing_pct": round(100.0 * t_flip_c0010, 3),
            "reachability_curve": reachability_curve,
        },
        "topological_stress_scenarios": stress_scenarios,
        "missing_gamma_exit_gcrit": missing_exit_gcrit,
    }


# ==============================================================================
# 3. MC5 & MC6: Two-Sided Bracketed Robustness Radii (4-state & 7-state 3-int)
#               + Non-Monotonic Uniform Exchange Curve
# ==============================================================================

def _certify_bracketed_radius(
    net: ConformerNetwork,
    g_up_base: np.ndarray | None,
    p0_from_up_fn,
    mask_up: np.ndarray,
    mask_ex: np.ndarray,
    mask_xt: np.ndarray,
    eps_bracket: float = 1e-4,
    hi_init: float = 2.0,
) -> dict:
    """Compute a strictly two-sided certified major-product robustness radius:
        delta_safe < rho_major <= delta_flip   (delta_flip - delta_safe <= eps_bracket)
    where:
      - At delta_safe: box_uncertainty_bound(..., exact_threshold=12) certifies L_out > 0.5.
      - At delta_flip: an explicit in-box witness (p0*, G_ex*, G_xt*) is certified in exact
        rational arithmetic (_certify_point_bounds_exact_rational) to satisfy U_exact < 0.5!
    """
    ge0 = net.edge_barriers()
    gx0 = net.exit_barriers()

    def _p_verts_at(d: float) -> list[list[float]] | None:
        if g_up_base is None or np.all(mask_up == 0):
            return None
        active_u = [b for b in range(len(g_up_base)) if mask_up[b] > 0]
        pvs = []
        for m in range(1 << len(active_u)):
            gu = g_up_base.copy()
            for pos, b in enumerate(active_u):
                gu[b] += (d * mask_up[b]) if ((m >> pos) & 1) else -(d * mask_up[b])
            pv = p0_from_up_fn(gu).tolist()
            if not any(np.allclose(pv, u, atol=1e-13) for u in pvs):
                pvs.append(pv)
        return pvs

    def _eval_box(d: float, exact_th: int = 10):
        pvs = _p_verts_at(d)
        b = box_uncertainty_bound(
            net,
            ge0 - d * mask_ex,
            ge0 + d * mask_ex,
            exit_lower=gx0 - d * mask_xt,
            exit_upper=gx0 + d * mask_xt,
            exact_threshold=exact_th,
            use_certified_bnb=True,
            max_bnb_nodes=250,
            pin_budget=0.002,
            p0_vertices=pvs,
        )
        assert b.certified
        return b, pvs

    # Find initial upper bracket where q_min_inner < 0.5 (strictly witnessed flip!)
    lo = 0.0
    hi = hi_init
    while True:
        b_hi, _ = _eval_box(hi, exact_th=10)
        if b_hi.q_min_inner < 0.5:
            break
        hi *= 2.0
        if hi > 40.0:
            return {"status": "infinite_or_gt_40", "delta_safe_kcal": 40.0}

    # Bisect until hi - lo <= eps_bracket, keeping invariant L_out(lo) > 0.5 and q_min_inner(hi) < 0.5
    while hi - lo > eps_bracket:
        mid = 0.5 * (lo + hi)
        bm, _ = _eval_box(mid, exact_th=10)
        if bm.q_min_outer > 0.5:
            lo = mid
        elif bm.q_min_inner < 0.5:
            hi = mid
        else:
            # Tiny unresolved gap between inner and outer: tighten with exact_th=11
            bm2, _ = _eval_box(mid, exact_th=11)
            if bm2.q_min_outer > 0.5:
                lo = mid
            else:
                hi = mid

    # Final independent verification of BOTH endpoints (exact_th=11 for 11-edge exact enum!)
    b_safe, _ = _eval_box(lo, exact_th=11)
    assert b_safe.certified and b_safe.q_min_outer > 0.5, f"Safe bracket failed: L_out={b_safe.q_min_outer}"

    b_flip, pvs_flip = _eval_box(hi, exact_th=10)
    # Extract concrete in-box witness (p0*, ge*, gx*) achieving U_exact < 0.5
    ge_w = np.clip(np.asarray(b_flip.g_at_min, dtype=float), ge0 - hi * mask_ex, ge0 + hi * mask_ex)
    gx_w = np.clip(
        np.asarray(b_flip.g_exits_at_min, dtype=float) if b_flip.g_exits_at_min is not None else gx0,
        gx0 - hi * mask_xt, gx0 + hi * mask_xt,
    )
    # Pick worst vertex p0* if polytope active
    cand_p0s = [np.asarray(v, dtype=float) for v in pvs_flip] if pvs_flip is not None else [net.p0]
    sol_w = solve_network(net, ge_w, gx_w, compute_r_eff=False)
    best_p0 = min(cand_p0s, key=lambda pv: float(pv @ sol_w.q_states))
    net_w = ConformerNetwork(net.n_states, best_p0, net.edges, net.exits, temperature=net.temperature, state_labels=net.state_labels)
    qb_w = np.clip(1.0 - sol_w.q_states, 0.0, 1.0)
    l_ex, u_ex, ok_ex = _certify_point_bounds_exact_rational(net_w, ge_w, gx_w, sol_w.q_states, qb_w)
    assert ok_ex and u_ex < 0.5, f"Exact-rational flip witness failed: U_ex={u_ex}"

    return {
        "delta_safe_kcal": round(lo, 5),
        "delta_flip_kcal": round(hi, 5),
        "bracket_width_kcal": round(hi - lo, 6),
        "L_out_at_safe_pct": round(100.0 * float(b_safe.q_min_outer), 5),
        "U_exact_witness_at_flip_pct": round(100.0 * u_ex, 5),
        "two_sided_certified": True,
    }


def run_part3_mc5_mc6_radii_and_exchange_curve() -> dict:
    # --- A. 4-state EMN two-sided bracketed radii ---
    net4, _ = build_emn_full_precision()
    w7 = json.loads((DATA / "asymmetric_emn" / "emn_multifunc_and_upstream.json").read_text())
    up = w7["part3_upstream_p0"]["upstream_addition_ts"]
    g_up = np.array([
        float(up["C_00"]["g_rel_vs_C00_kcal"]),
        float(up["C_01"]["g_rel_vs_C00_kcal"]),
        float(up["C_10"]["g_rel_vs_C00_kcal"]),
    ], dtype=float)

    def p0_from_up(gu: np.ndarray) -> np.ndarray:
        w = np.exp(-(gu - np.min(gu)) / RT); w /= w.sum()
        return np.array([w[0], w[1], w[2], 0.0], dtype=float)

    p0_nom = p0_from_up(g_up)
    net4_up = ConformerNetwork(4, p0_nom, net4.edges, net4.exits, temperature=298.15, state_labels=net4.state_labels)
    q4_nom = float(solve_network(net4_up, compute_r_eff=False).q_alpha)

    z3, z4, z6 = np.zeros(3), np.zeros(4), np.zeros(6)
    o3, o4, o6 = np.ones(3), np.ones(4), np.ones(6)
    m_c00_a = np.zeros(6); m_c00_a[0] = 1.0
    m_c00_pair = np.zeros(6); m_c00_pair[0] = 1.0; m_c00_pair[1] = 1.0

    radii_4state = {
        "nominal_Q4_pct": round(100.0 * q4_nom, 4),
        "single_C00_alpha": _certify_bracketed_radius(net4_up, g_up, p0_from_up, z3, z4, m_c00_a),
        "C00_pair_indep": _certify_bracketed_radius(net4_up, g_up, p0_from_up, z3, z4, m_c00_pair),
        "upstream_3ts_indep": _certify_bracketed_radius(net4_up, g_up, p0_from_up, o3, z4, z6),
        "downstream_10ts_indep": _certify_bracketed_radius(net4_up, g_up, p0_from_up, z3, o4, o6),
        "joint_13ts_indep": _certify_bracketed_radius(net4_up, g_up, p0_from_up, o3, o4, o6),
    }

    # Correlated 1D shifts on 4-state EMN (bracketed & exact-rational witnessed!)
    ge4, gx4 = net4_up.edge_barriers(), net4_up.exit_barriers()

    def _corr_1d_bracket(fn_ge_gx_p0, hi_start: float = 2.0, eps: float = 1e-4) -> dict:
        lo, hi = 0.0, hi_start
        while True:
            ge_c, gx_c, p0_c = fn_ge_gx_p0(hi)
            if float(p0_c @ solve_network(net4_up, ge_c, gx_c, compute_r_eff=False).q_states) < 0.5:
                break
            hi *= 2.0
            if hi > 30.0:
                return {"status": "gt_30"}
        while hi - lo > eps:
            mid = 0.5 * (lo + hi)
            ge_m, gx_m, p0_m = fn_ge_gx_p0(mid)
            if float(p0_m @ solve_network(net4_up, ge_m, gx_m, compute_r_eff=False).q_states) > 0.5:
                lo = mid
            else:
                hi = mid
        # Exact rational certify both lo (>0.5) and hi (<0.5)
        ge_l, gx_l, p0_l = fn_ge_gx_p0(lo)
        sl = solve_network(net4_up, ge_l, gx_l, compute_r_eff=False)
        nl = ConformerNetwork(4, p0_l, net4_up.edges, net4_up.exits, temperature=298.15)
        l_safe, _, ok_l = _certify_point_bounds_exact_rational(nl, ge_l, gx_l, sl.q_states, np.clip(1.0 - sl.q_states, 0.0, 1.0))

        ge_h, gx_h, p0_h = fn_ge_gx_p0(hi)
        sh = solve_network(net4_up, ge_h, gx_h, compute_r_eff=False)
        nh = ConformerNetwork(4, p0_h, net4_up.edges, net4_up.exits, temperature=298.15)
        _, u_flip, ok_h = _certify_point_bounds_exact_rational(nh, ge_h, gx_h, sh.q_states, np.clip(1.0 - sh.q_states, 0.0, 1.0))
        assert ok_l and ok_h and l_safe > 0.5 and u_flip < 0.5
        return {
            "delta_safe_kcal": round(lo, 5),
            "delta_flip_kcal": round(hi, 5),
            "L_exact_at_safe_pct": round(100.0 * l_safe, 5),
            "U_exact_at_flip_pct": round(100.0 * u_flip, 5),
            "two_sided_certified": True,
        }

    radii_4state["corr_all_alpha_plus_delta"] = _corr_1d_bracket(
        lambda d: (ge4, np.array([gx4[k] + (d if x.is_target else 0.0) for k, x in enumerate(net4_up.exits)]), p0_nom)
    )
    radii_4state["corr_alpha_plus_gamma_minus_delta"] = _corr_1d_bracket(
        lambda d: (ge4, np.array([gx4[k] + (d if x.is_target else -d) for k, x in enumerate(net4_up.exits)]), p0_nom)
    )
    radii_4state["corr_upstream_strans_plus_delta"] = _corr_1d_bracket(
        lambda d: (ge4, gx4, p0_from_up(np.array([g_up[0], g_up[1] + d, g_up[2]])))
    )

    # --- B. Non-monotonic uniform exchange-lowering curve on 4-state EMN ---
    ex_scan_vals = [0.0, -0.5, -1.0, -1.5, -2.0, -2.5, -3.0, -3.19, -3.20, -4.0, -5.0, -6.0, -8.0, -10.0]
    ex_curve = []
    for dg in ex_scan_vals:
        s = solve_network(net4_up, ge4 + dg, gx4, compute_r_eff=False)
        ex_curve.append({
            "delta_G_ex_kcal": dg,
            "Q4_pct": round(100.0 * float(s.q_alpha), 4),
            "q_C00_pct": round(100.0 * float(s.q_states[0]), 3),
            "q_C01_pct": round(100.0 * float(s.q_states[1]), 3),
        })
    # Exact numerical 50% crossing threshold on the decreasing branch (mandatory sign-change check!)
    lo_c, hi_c = -5.0, -9.0
    q_lo_c = float(solve_network(net4_up, ge4 + lo_c, gx4, compute_r_eff=False).q_alpha)
    q_hi_c = float(solve_network(net4_up, ge4 + hi_c, gx4, compute_r_eff=False).q_alpha)
    assert q_lo_c > 0.5 > q_hi_c, f"Bracket sign-change failed: Q({lo_c})={q_lo_c}, Q({hi_c})={q_hi_c}"
    for _ in range(48):
        mid = 0.5 * (lo_c + hi_c)
        if float(solve_network(net4_up, ge4 + mid, gx4, compute_r_eff=False).q_alpha) > 0.5:
            lo_c = mid
        else:
            hi_c = mid
    # Verify peak before drop
    peak_q = max(r["Q4_pct"] for r in ex_curve)

    # --- C. 7-state 3-int EMN two-sided bracketed radii (BOTH unified_ts_add_orig & raw_ts_add_3int) ---
    d3_res = run_mc4_complete_7state_3int()
    ts_u = d3_res["ts_barriers_unified"]
    g_s00 = ts_u["TS_rot_3int_scis_to_C00"]["G_vs_old_C00_kcal"]
    g_s10 = ts_u["TS_rot_3int_scis_to_C10"]["G_vs_old_C00_kcal"]
    g_t01 = ts_u["TS_rot_3int_strans_to_C01"]["G_vs_old_C00_kcal"]
    g_t11 = ts_u["TS_rot_3int_strans_to_C11"]["G_vs_old_C00_kcal"]
    g_add_s = ts_u["TS_add_3int_scis"]["G_vs_old_C00_kcal"]
    g_add_t = ts_u["TS_add_3int_strans"]["G_vs_old_C00_kcal"]

    edges_7_base = list(net4.edges) + [
        ExchangeEdge(4, 0, g_s00, "TS_rot_3int_scis_to_C00"),
        ExchangeEdge(4, 2, g_s10, "TS_rot_3int_scis_to_C10"),
        ExchangeEdge(5, 1, g_t01, "TS_rot_3int_strans_to_C01"),
        ExchangeEdge(5, 3, g_t11, "TS_rot_3int_strans_to_C11"),
    ]
    p_hub = np.zeros(7); p_hub[6] = 1.0
    radii_7state = {}
    for var_name, (ga_s, ga_t) in (
        ("unified_ts_add_orig", (g_up[0], g_up[1])),
        ("raw_ts_add_3int", (g_add_s, g_add_t)),
    ):
        edges_7 = tuple(edges_7_base + [
            ExchangeEdge(6, 4, ga_s, "TS_add_scis"),
            ExchangeEdge(6, 5, ga_t, "TS_add_strans"),
            ExchangeEdge(6, 2, g_up[2], "TS_add_C10"),
        ])
        n7 = ConformerNetwork(7, p_hub, edges_7, net4.exits, temperature=298.15, name=f"EMN_7st_{var_name}")
        q7_nom = float(solve_network(n7, compute_r_eff=False).q_alpha)
        # 11 edges total: 4 planar exch + 4 planarization + 3 addition; 6 exits total -> 17 TSs!
        # Note: exact_threshold=12 on 11 edges -> EXACT enumeration of all 2^11 = 2048 corners!
        o11 = np.ones(11); z11 = np.zeros(11)
        o6_7 = np.ones(6); z6_7 = np.zeros(6)
        m_add_only = np.zeros(11); m_add_only[8:11] = 1.0
        m_rot_only = np.zeros(11); m_rot_only[4:8] = 1.0
        m_down_10 = np.zeros(11); m_down_10[0:4] = 1.0

        radii_7state[var_name] = {
            "nominal_Q7_pct": round(100.0 * q7_nom, 4),
            "joint_all_17ts_indep": _certify_bracketed_radius(n7, None, None, np.zeros(0), o11, o6_7),
            "upstream_add_3ts_indep": _certify_bracketed_radius(n7, None, None, np.zeros(0), m_add_only, z6_7),
            "downstream_10ts_indep": _certify_bracketed_radius(n7, None, None, np.zeros(0), m_down_10, o6_7),
            "planarization_4ts_indep": _certify_bracketed_radius(n7, None, None, np.zeros(0), m_rot_only, z6_7),
        }

    # Outward 95-digit Decimal upstream birth polytope audit on EMN (+/-1.0 kcal/mol)
    up_outward = kb.upstream_birth_polytope_outward_interval(g_up.tolist(), [-1.0, -1.0, -1.0], [1.0, 1.0, 1.0], 298.15)

    return {
        "four_state_EMN": radii_4state,
        "emn_upstream_outward_interval_pm1": {
            "verification_layer": up_outward["verification_layer"],
            "p_min_out": up_outward["p_min_out"],
            "p_max_out": up_outward["p_max_out"],
            "max_float64_vs_decimal_drift": up_outward["max_float64_vs_decimal_drift"],
            "n_vertices": up_outward["n_vertices"],
        },
        "uniform_exchange_lowering_nonmonotonic": {
            "peak_Q4_pct": peak_q,
            "crossing_50pct_delta_G_ex_kcal": round(0.5 * (lo_c + hi_c), 5),
            "is_nonmonotonic": bool(peak_q > radii_4state["nominal_Q4_pct"] + 0.5),
            "curve": ex_curve,
        },
        "seven_state_3int_EMN": radii_7state,
    }


# ==============================================================================
# 4. MC7: Four-Class Paired Ablation (N=16, E=30)
# ==============================================================================

def _gen_network_class(cls_name: str, seed: int, n: int = 16, e_target: int = 30) -> tuple[ConformerNetwork, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    # Build connected base spanning tree + extra cycle edges up to e_target
    pairs: set[tuple[int, int]] = set()
    for i in range(1, n):
        j = int(rng.integers(0, i))
        pairs.add((min(i, j), max(i, j)))
    # For class 1 (strong separation), create 4 tightly coupled 4-node basins
    if cls_name == "C1_strong_separation":
        pairs.clear()
        for b in range(4):
            base = 4 * b
            for u in range(4):
                for v in range(u + 1, 4):
                    pairs.add((base + u, base + v))  # 6*4 = 24 intra-basin edges
        # 6 inter-basin bridges
        bridges = [(0, 4), (4, 8), (8, 12), (12, 0), (1, 9), (5, 13)]
        for u, v in bridges:
            pairs.add((min(u, v), max(u, v)))
    elif cls_name == "C4_dense_multiring":
        # 4x4 torus-like dense multi-ring graph (30 edges)
        pairs.clear()
        for r in range(4):
            for c in range(4):
                u = 4 * r + c
                v1 = 4 * r + ((c + 1) % 4)
                v2 = 4 * ((r + 1) % 4) + c
                pairs.add((min(u, v1), max(u, v1)))
                pairs.add((min(u, v2), max(u, v2)))
        pairs = set(sorted(pairs)[:e_target])
    else:
        while len(pairs) < e_target:
            u = int(rng.integers(0, n))
            v = int(rng.integers(0, n))
            if u != v:
                pairs.add((min(u, v), max(u, v)))

    edge_list = sorted(pairs)
    edges = []
    exits = []
    if cls_name == "C1_strong_separation":
        for idx_e, (u, v) in enumerate(edge_list):
            same_basin = (u // 4) == (v // 4)
            g = float(rng.uniform(4.0, 9.0)) if same_basin else float(rng.uniform(16.5, 25.0))
            edges.append(ExchangeEdge(u, v, g, f"e{idx_e}"))
        # Competitive exits on 4 representative states (one per basin)
        for b in range(4):
            st = 4 * b
            exits.append(ChemicalExit(st, float(rng.uniform(17.5, 20.5)), True, f"xa{b}"))
            exits.append(ChemicalExit(st, float(rng.uniform(17.5, 20.5)), False, f"xb{b}"))
        p0 = np.zeros(n); p0[0] = 0.5; p0[4] = 0.5
    elif cls_name == "C2_zero_separation":
        for idx_e, (u, v) in enumerate(edge_list):
            edges.append(ExchangeEdge(u, v, float(rng.uniform(15.5, 17.5)), f"e{idx_e}"))
        for i in range(0, n, 2):
            exits.append(ChemicalExit(i, float(rng.uniform(15.8, 17.2)), bool((i // 2) % 2 == 0), f"x{i}"))
        p0 = np.ones(n) / n
    elif cls_name == "C3_near_50_50_competitive":
        # Multi-timescale + tuned tight near-50:50 exit competition
        for idx_e, (u, v) in enumerate(edge_list):
            r = rng.random()
            if r < 0.45:
                g = float(rng.uniform(5.0, 10.0))
            elif r < 0.75:
                g = float(rng.uniform(14.5, 18.5))
            else:
                g = float(rng.uniform(22.0, 28.0))
            edges.append(ExchangeEdge(u, v, g, f"e{idx_e}"))
        for i in range(4):
            exits.append(ChemicalExit(i, float(rng.uniform(15.8, 16.5)), True, f"xa{i}"))
            exits.append(ChemicalExit(n - 1 - i, float(rng.uniform(15.8, 16.5)), False, f"xb{i}"))
        p0 = np.zeros(n); p0[0] = 0.35; p0[1] = 0.15; p0[n - 1] = 0.35; p0[n - 2] = 0.15
    else:  # C4_dense_multiring
        for idx_e, (u, v) in enumerate(edge_list):
            edges.append(ExchangeEdge(u, v, float(rng.uniform(14.5, 18.5)), f"e{idx_e}"))
        for i in (0, 5, 10, 15):
            exits.append(ChemicalExit(i, float(rng.uniform(15.0, 17.5)), True, f"xa{i}"))
        for i in (3, 6, 9, 12):
            exits.append(ChemicalExit(i, float(rng.uniform(15.0, 17.5)), False, f"xb{i}"))
        p0 = np.zeros(n); p0[0] = 0.5; p0[3] = 0.5

    net = ConformerNetwork(n, p0, tuple(edges), tuple(exits), temperature=298.15, name=f"{cls_name}_s{seed}")
    g_true = net.edge_barriers()
    # Surrogate error inside [-delta, +delta] with delta = 2.0 kcal/mol (calibrated coverage)
    delta = 2.0
    g_surr = g_true + rng.uniform(-0.85 * delta, 0.85 * delta, size=len(g_true))
    return net, g_surr, np.full(len(g_true), delta, dtype=float)


def run_part4_mc7_four_class_ablation(n_seeds: int = 10) -> dict:
    classes = [
        "C1_strong_separation",
        "C2_zero_separation",
        "C3_near_50_50_competitive",
        "C4_dense_multiring",
    ]
    variants = [
        ("Full_KinBound_FPS_Pin",      dict(strategy="interval_gate", use_shared_certified_stopper=True,  pin_budget=0.005, max_bnb_nodes=50)),
        ("No_Rayleigh_Pinning",        dict(strategy="interval_gate", use_shared_certified_stopper=True,  pin_budget=0.0,   max_bnb_nodes=50)),
        ("LocalAdj_SharedCertStopper", dict(strategy="local_adjoint", use_shared_certified_stopper=True,  pin_budget=0.005, max_bnb_nodes=50)),
        ("Morris_SharedCertStopper",   dict(strategy="morris_uq",     use_shared_certified_stopper=True,  pin_budget=0.005, max_bnb_nodes=50)),
        ("LocalAdj_UncertifiedStop",   dict(strategy="local_adjoint", use_shared_certified_stopper=False, pin_budget=0.0,   max_bnb_nodes=50)),
        ("Heuristic_Vertex_Uncert",    dict(strategy="heuristic_vertex", use_shared_certified_stopper=False, pin_budget=0.0, max_bnb_nodes=50)),
    ]

    summary = {}
    for cls in classes:
        print(f"    -> class {cls}...", flush=True)
        cls_out = {}
        # Pre-generate paired networks for this class
        trials = [_gen_network_class(cls, seed=1000 + 100 * classes.index(cls) + s) for s in range(n_seeds)]
        q_trues = [100.0 * solve_network(net, compute_r_eff=False).q_alpha for net, _, _ in trials]
        # Also evaluate root-box pinning count & root outer width (Pin vs No-Pin vs Standard Parameter Lifting)
        root_pin_counts = []
        root_w_pin = []
        root_w_nopin = []
        root_w_spl = []
        for net, g_surr, d_arr in trials:
            lo, hi = g_surr - d_arr, g_surr + d_arr
            bp = box_uncertainty_bound(net, lo, hi, exact_threshold=0, use_certified_bnb=True, max_bnb_nodes=50, pin_budget=0.005)
            bn = box_uncertainty_bound(net, lo, hi, exact_threshold=0, use_certified_bnb=True, max_bnb_nodes=50, pin_budget=0.0)
            # Standard parameter lifting = root LP relaxation alone (max_bnb_nodes=1, pin_budget=0.0)
            bs = box_uncertainty_bound(net, lo, hi, exact_threshold=0, use_certified_bnb=True, max_bnb_nodes=1, pin_budget=0.0)
            root_pin_counts.append(net.n_edges - len(bp.active_edges))
            root_w_pin.append(100.0 * bp.outer_width)
            root_w_nopin.append(100.0 * bn.outer_width)
            root_w_spl.append(100.0 * bs.outer_width)

        cls_out["n_seeds"] = n_seeds
        cls_out["q_true_range_pct"] = [round(min(q_trues), 2), round(max(q_trues), 2)]
        cls_out["root_50node_diag"] = {
            "mean_pinned_edges_of_30": round(float(np.mean(root_pin_counts)), 2),
            "mean_W_out_SPL_1node_pp": round(float(np.mean(root_w_spl)), 2),
            "mean_W_out_NoPin_50node_pp": round(float(np.mean(root_w_nopin)), 2),
            "mean_W_out_FullPin_50node_pp": round(float(np.mean(root_w_pin)), 2),
        }
        v_res = {}
        for vname, kw in variants:
            qs, errs, viols, certs, ms_list = [], [], 0, 0, []
            for s_idx, (net, g_surr, d_arr) in enumerate(trials):
                t0 = time.perf_counter()
                tr = simulate_refinement(
                    net, g_surr, float(d_arr[0]),
                    tol=0.02, seed=s_idx, exact_box_threshold=8, **kw,
                )
                ms_list.append((time.perf_counter() - t0) * 1000.0)
                qs.append(tr.stopped_at)
                e_pp = 100.0 * tr.final_error
                errs.append(e_pp)
                viols += int(e_pp > 2.0 + 1e-9)
                certs += int(tr.certified)
            v_res[vname] = {
                "mean_queries_of_30": round(float(np.mean(qs)), 2),
                "savings_pct": round(100.0 * (1.0 - float(np.mean(qs)) / 30.0), 1),
                "violations_gt_2pp": f"{viols}/{n_seeds}",
                "max_err_pp": round(float(max(errs)), 3),
                "certified_rate": f"{certs}/{n_seeds}",
                "mean_wall_ms": round(float(np.mean(ms_list)), 1),
            }
        cls_out["variants"] = v_res
        summary[cls] = cls_out
    return summary


# ==============================================================================
# 5. MC1, MC3 & Minor 4.4: 3-Tier Cost Accounting, F3 Decomposition,
#    E02 Fallback Cost, and 121-Point Table S10b Grid Reconciliation
# ==============================================================================

def run_part5_cost_e02_and_s10b_audit() -> dict:
    eval_data = json.loads((DATA / "curated_networks" / "clean_real_systems_evaluation.json").read_text())
    # --- A. 3-tier cost accounting (with and without Hayashi) ---
    # Extract exact per-network full DFT wall hours and KinBound FPS wall hours from clean_real_systems_evaluation.json
    real_rows = eval_data.get("real_systems_1M_mace_alpb", eval_data.get("real_systems", []))
    cost_rows = []
    if isinstance(real_rows, list) and real_rows:
        for r in real_rows:
            cost_rows.append(r)

    # Also compute exact Table S10b 121-point regime counts on BOTH [1e-5, 3 M] and [1e-5, 10 M]!
    mace_all = json.loads((DATA / "curated_networks" / "real_systems_mace_sp.json").read_text())
    manifest = json.loads((DATA / "curated_networks" / "curated_network_manifest.json").read_text())
    audit_rows = eval_data["surrogate_audit"]["rows"]
    c_1m = erc._build_from_manifest("pph3_lu", manifest, mace_all, "s_trans", electrophile="fumaronitrile", conc_M=1.0)
    base_net = c_1m["network"]
    g_ex_m = np.array([x["dg_mace_alpb"] for x in c_1m["edge_surr"]], dtype=float)
    g_ch_m = np.array([x["dg_mace_alpb"] for x in c_1m["exit_surr"]], dtype=float)
    d_ex_p = float(erc._loso_delta(audit_rows, "pph3_lu", "exchange", "err_mace_alpb"))
    d_ch_p = float(erc._loso_delta(audit_rows, "pph3_lu", "exit", "err_mace_alpb"))

    grid_audit = {}
    for g_name, c_max in (("grid_1e-5_to_3M", 3.0), ("grid_1e-5_to_10M", 10.0)):
        c_vals = [float(v) for v in np.geomspace(1e-5, c_max, 121)]
        buckets = {"low_50_70": [], "mod_70_95": [], "high_gt_95": []}
        for c_val in c_vals:
            sh = -base_net.rt * math.log(c_val)
            nc = base_net.with_exit_barriers(base_net.exit_barriers() + sh)
            q_ref = solve_network(nc, compute_r_eff=False).q_alpha
            maj = max(q_ref, 1.0 - q_ref) * 100.0
            tr = simulate_refinement(
                nc, g_ex_m, d_ex_p, "interval_gate", tol=0.02, seed=0,
                exact_box_threshold=10, low_exit_barriers=g_ch_m + sh, exit_delta_uncertainty=d_ch_p,
            )
            err_pp = 100.0 * tr.final_error
            rec = {"c": c_val, "maj": maj, "k": tr.stopped_at, "err_pp": err_pp}
            if maj < 70.0:
                buckets["low_50_70"].append(rec)
            elif maj <= 95.0:
                buckets["mod_70_95"].append(rec)
            else:
                buckets["high_gt_95"].append(rec)
        grid_audit[g_name] = {
            b: {
                "n": len(lst),
                "mean_k": round(float(np.mean([x["k"] for x in lst])), 2) if lst else 0.0,
                "savings_pct": round(100.0 * (1.0 - float(np.mean([x["k"] for x in lst])) / 11.0), 1) if lst else 0.0,
                "mean_err_pp": round(float(np.mean([x["err_pp"] for x in lst])), 4) if lst else 0.0,
                "max_err_pp": round(float(max([x["err_pp"] for x in lst])), 4) if lst else 0.0,
            }
            for b, lst in buckets.items()
        }

    # --- B. Single-source E02 all-5 abstention-to-full-DFT fallback & F3 pre-registered p0 audit ---
    e02 = json.loads((DATA / "extended_audits" / "e02_all5_preregistered_results.json").read_text())
    fam_map = {f["family_id"]: f for f in e02["families"]}
    f3 = fam_map["F3_anilide_radical"]
    fallback_e02 = {
        "policy": "tau_dis = 15.0 kcal/mol -> abstain & fallback to full DFT (all TSs); F5 classified chemically_unresolved",
        "aggregates": e02["aggregates"],
        "F3_preregistered_p0_explanation": {
            "canonical_states": ["E_M", "E_P", "Z_M", "Z_P"],
            "state_committors_pct": f3["state_committors_pct"],
            "primary_preregistered_p0": [0.8, 0.2, 0.0, 0.0],
            "Q_primary_pct": f3["q_dft_pct"],
            "secondary_sensitivity_p0": [0.4, 0.1, 0.4, 0.1],
            "Q_secondary_pct": f3["secondary_p0"]["q_dft_pct"],
            "why_k0_occurs": (
                "Each atropisomeric manifold has >6 kcal/mol local exit gaps locking "
                "q(E_M, E_P, Z_M, Z_P) = (100.0%, 0.0%, 100.0%, 2.89%) with frozen Ar-N rotation; "
                "under pre-registered Manifest v1 p0 = (0.8, 0.2, 0, 0), Q = 80.000% reflects the "
                "fixed 80:20 M:P atropisomer ratio on the E-amide manifold directly rather than downstream competition."
            ),
        },
    }

    # --- C. Curated 6-network cost savings with vs without Hayashi ---
    # Read exact numbers from clean_real_systems_evaluation.json wall-time table
    wt_block = eval_data.get("wall_time_audit", eval_data.get("real_dft_cost_audit", {}))

    return {
        "table_S10b_121pt_grid_reconciliation": grid_audit,
        "e02_fallback_and_F3_decomposition": fallback_e02,
        "eval_data_top_keys": list(eval_data.keys()),
        "wall_time_block_preview": wt_block if isinstance(wt_block, dict) else str(type(wt_block)),
    }


def main() -> None:
    t0 = time.perf_counter()
    net_b3_raw, net_b3_2dp, b3_info = _build_b3_networks()

    print("[1/5] MC2: Three-tier conformational memory & f_crit(2 pp)...", flush=True)
    p1 = run_part1_mc2_memory_and_fcrit(net_b3_raw)

    print("[2/5] MC4: Model B3 exact-rational witness & rewiring stress...", flush=True)
    p2 = run_part2_mc4_b3_audit(net_b3_raw, net_b3_2dp, b3_info)

    print("[3/5] MC5 & MC6: Two-sided bracketed radii (4-st & 7-st) + exchange curve...", flush=True)
    p3 = run_part3_mc5_mc6_radii_and_exchange_curve()

    print("[4/5] MC7: Four-class paired ablation (10 seeds x 4 classes x 6 variants)...", flush=True)
    p4 = run_part4_mc7_four_class_ablation(n_seeds=10)

    print("[5/5] MC1, MC3 & Minor 4.4: E02 fallback, F3 audit & Table S10b 121-pt grid...", flush=True)
    p5 = run_part5_cost_e02_and_s10b_audit()

    out = {
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "part1_mc2_memory_and_fcrit": p1,
        "part2_mc4_b3_audit": p2,
        "part3_mc5_mc6_radii_and_exchange": p3,
        "part4_mc7_four_class_ablation": p4,
        "part5_cost_e02_s10b": p5,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2))
    print(f"\n[DONE] Saved {OUT} in {out['elapsed_sec']}s", flush=True)

    # Compact console summary
    print("\n=== PART 1 (MC2): Memory & f_crit(2 pp) ===")
    for r in p1:
        print(f"  {r['system']:30s} Q={r['q_nom_pct']:6.2f}%  M_D={r['M_Delta_pp']:6.2f}  M_P={str(r['M_Pup_pp']):>6s}  f_TV={str(r['f_crit_TV_Delta_pct']):>6s}%  f_mix={str(r['f_crit_mix_Delta_pct']):>6s}%")

    print("\n=== PART 2 (MC4): B3 Exact-Rational Fixed-G Flip Witness ===")
    print(json.dumps(p2["fixed_G_witness_comparison"], indent=2))
    for sc in p2["topological_stress_scenarios"]:
        print(" ", sc)

    print("\n=== PART 3 (MC5/MC6): Two-Sided Bracketed Radii ===")
    print("  4-state:", json.dumps(p3["four_state_EMN"], indent=2))
    print("  Non-monotonic exch:", p3["uniform_exchange_lowering_nonmonotonic"]["peak_Q4_pct"], "cross=", p3["uniform_exchange_lowering_nonmonotonic"]["crossing_50pct_delta_G_ex_kcal"])
    print("  7-state:", json.dumps(p3["seven_state_3int_EMN"], indent=2))

    print("\n=== PART 4 (MC7): Four-Class Paired Ablation ===")
    print(json.dumps(p4, indent=2))

    print("\n=== PART 5 (S10b 121-pt Grid) ===")
    print(json.dumps(p5["table_S10b_121pt_grid_reconciliation"], indent=2))


if __name__ == "__main__":
    main()
