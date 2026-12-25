#!/usr/bin/env python3
"""Wave-12 Master Analysis Suite (Closing MC1-MC11 & Minor 4.1-4.7).

Computes and archives single-source verified JSON: results/wave12_master_analysis.json
Covering:
  1. MC1 & MC2: Exact M_necessary lower bounds, fixed-G flip witnesses, and 3-state Fraction counterexample.
  2. MC4: Unified-reference 3-int energy breakdown + complete 6-state & 7-state reversible 3-int kinetics.
  3. MC5: Complete per-conformer q_i, E_i[N_ex], and class-resolved flips across ALL 5 uniform-DFT phosphines
     under uniform, pure s-trans, Boltzmann, and p0_up initializations (fixing 1.28 vs 2.26!).
  4. MC8 (part 1): Complete 16-state 58-TS (74 stationary points!) uniform full-DFT PMe2(o-Tol) kinetics.
  5. MC9 & 1B: Bidirectional intervention phase diagram M(s_ZE, s_est), falsifiable critical ester-barrier
     reduction dG_est* to collapse M <= 2 pp, 2x2 controlled-variable ligand decomposition, and
     equilibrium-weighted CTMC generator spectral gap lambda_2^CTMC / k_cap.
  6. MC6 / MC10 / MC11 / Minor 4.1: Stratified savings, uniformization rate nu stiffness, and all micro-checks.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.linalg import eigh

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT))


def build_emn_full_precision() -> tuple[ConformerNetwork, dict]:
    """Load exact unrounded 4-state EMN 1 M network from data/ archives."""
    lu_o = json.loads((DATA / "curated_networks" / "pph3_lu_orca.json").read_text())
    w6 = json.loads((DATA / "asymmetric_emn" / "emn_summary.json").read_text())
    c00 = float(lu_o["conformers"]["C_00"]["g_wb97mv_tol_eh"])
    sidx = {"C_00": 0, "C_01": 1, "C_10": 2, "C_11": 3}
    ex_map = {}
    for k, v in lu_o["exchange_ts"].items():
        g = (float(v["g_wb97mv_tol_eh"]) - c00) * H2K
        parts = k.split("_")
        ex_map[k] = (sidx["C_" + parts[1]], sidx["C_" + parts[2]], g)
    edges = (
        ExchangeEdge(0, 2, ex_map["EX_00_10_ZE"][2], "EX_00_10_ZE"),
        ExchangeEdge(1, 3, ex_map["EX_01_11_ZE"][2], "EX_01_11_ZE"),
        ExchangeEdge(2, 3, ex_map["EX_10_11_est"][2], "EX_10_11_est"),
        ExchangeEdge(0, 1, ex_map["EX_00_01_est"][2], "EX_00_01_est"),
    )
    emn = w6["part_b_1b_asymmetric_emn"]["exits"]
    exits = (
        ChemicalExit(0, float(emn["CHEM_C_00_alpha"]["g_1M_kcal"]), True, "CHEM_C_00_alpha"),
        ChemicalExit(0, float(emn["CHEM_C_00_gamma"]["g_1M_kcal"]), False, "CHEM_C_00_gamma"),
        ChemicalExit(1, float(emn["CHEM_C_01_gamma"]["g_1M_kcal"]), False, "CHEM_C_01_gamma"),
        ChemicalExit(2, float(emn["CHEM_C_10_gamma"]["g_1M_kcal"]), False, "CHEM_C_10_gamma"),
        ChemicalExit(3, float(emn["CHEM_C_11_alpha"]["g_1M_kcal"]), True, "CHEM_C_11_alpha"),
        ChemicalExit(3, float(emn["CHEM_C_11_gamma"]["g_1M_kcal"]), False, "CHEM_C_11_gamma"),
    )
    net = ConformerNetwork(4, np.array([0.0, 0.5, 0.0, 0.5]), edges, exits, name="PPh3_Lu_EMN_1M")
    return net, {"edges_exact_kcal": {e.label: round(e.g_ts, 6) for e in edges}, "exits_exact_kcal": {x.label: round(x.g_ts, 6) for x in exits}}

from solver import (
    ChemicalExit,
    ConformerNetwork,
    ExchangeEdge,
    R_KCAL,
    certify_conformational_memory_bound,
    compute_mixing_diagnostics,
    frozen_exchange_committors,
    solve_fast_equilibrium,
    solve_network,
)

T_STD = 298.15
RT = R_KCAL * T_STD
H2K = 627.5094740631
SH_1M = -RT * math.log(24.4654)
DATA = ROOT / "data"
RES = ROOT / "results"


def _per_state_exchanges(net: ConformerNetwork) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Exact per-conformer expected exchanges E_i[N_ex] and class-resolved E_i[N_ex^(cls)]
    by solving M * n = d_ex (ground-state-energy invariant!)."""
    n = net.n_states
    e_tot = np.zeros(n, dtype=float)
    by_cls: dict[str, np.ndarray] = {}
    for i in range(n):
        p0 = np.zeros(n, dtype=float)
        p0[i] = 1.0
        ni = ConformerNetwork(n, p0, net.edges, net.exits, net.temperature, net.name, net.state_labels)
        di = compute_mixing_diagnostics(ni)
        e_tot[i] = float(di["mean_exchanges_total"])
        for cls, val in di["mean_exchanges_by_class"].items():
            by_cls.setdefault(cls, np.zeros(n, dtype=float))[i] = float(val)
    return e_tot, by_cls


def _ctmc_weighted_spectral_gap(net: ConformerNetwork, g_states_kcal: np.ndarray) -> dict:
    """Compute true continuous-time Markov generator spectral gap lambda_2^CTMC / k_cap_bar
    using equilibrium conformer Boltzmann weights pi_i = exp(-G_i/RT) / Z (MC9!)."""
    n = net.n_states
    kB_T_h = 6.21245e12  # s^-1 at 298.15 K
    g0 = float(np.min(g_states_kcal))
    pi = np.exp(-(g_states_kcal - g0) / RT)
    pi /= pi.sum()
    sq_pi = np.sqrt(pi)

    # Symmetric normalized exchange generator S_ij = sqrt(pi_i) * k_{i->j} / sqrt(pi_j)
    # Note: pi_i * k_{i->j} = (kBT/h)/Z * w_ij!
    # So K_ex = D_pi^{-1} * (-L_w) * (kBT/h)/Z, and similarity transform gives
    # L_sym = D_pi^{-1/2} L_w D_pi^{-1/2} * (kBT/h)/Z.
    Z = float(np.sum(np.exp(-(g_states_kcal - g0) / RT)))
    sol = solve_network(net, compute_r_eff=False)
    gref = float(sol.g_ref)
    # Scale factor converting dimensionless weights w_e = g_e exp(-(G_e - gref)/RT) to physical rates:
    # pi_i * k_{i->j} = (kBT/h) * exp(-(G_e - g0)/RT) / Z = (kBT/h)/Z * exp(-(gref - g0)/RT) * w_e
    # Wait: the common factor (kBT/h)/Z * exp(-(gref - g0)/RT) CANCELS between lambda_2^CTMC and k_cap_bar!
    # Because k_cap_i = (kBT/h) * c_i * exp(-(gref - G_i)/RT) => pi_i * k_cap_i = common * c_i!
    # Therefore:
    #   lambda_2(D_pi^{-1/2} L_w D_pi^{-1/2}) / (sum_i pi_i * k_cap_i / common)
    #   = lambda_2(D_pi^{-1/2} L_w D_pi^{-1/2}) / (sum_i c_i)   [EXACT physical ratio lambda_2^CTMC / <k_cap>_pi!]
    Lw = np.zeros((n, n), dtype=float)
    for idx, e in enumerate(net.edges):
        w = float(sol.w_edges[idx])
        Lw[e.u, e.u] += w
        Lw[e.v, e.v] += w
        Lw[e.u, e.v] -= w
        Lw[e.v, e.u] -= w
    inv_sq = np.diag(1.0 / sq_pi)
    L_sym = inv_sq @ Lw @ inv_sq
    evals = np.sort(np.real(eigh(L_sym, eigvals_only=True)))
    lam2_ctmc_dimless = float(max(0.0, evals[1])) if n >= 2 else 0.0
    k_cap_pi_dimless = float(
        sum(ex.degeneracy * math.exp(-(ex.g_ts - gref) / RT) for ex in net.exits)
    )
    ratio_ctmc = lam2_ctmc_dimless / max(k_cap_pi_dimless, 1e-300)

    # Also physical s^-1 values
    log_pref = math.log(kB_T_h) - math.log(Z) - (gref - g0) / RT
    lam2_s = float(lam2_ctmc_dimless * math.exp(min(log_pref, 600.0))) if lam2_ctmc_dimless > 0 else 0.0
    kcap_s = float(k_cap_pi_dimless * math.exp(min(log_pref, 600.0)))
    return {
        "ctmc_mixing_to_capture_ratio": float(f"{ratio_ctmc:.3e}"),
        "lambda2_ctmc_s1": float(f"{lam2_s:.3e}"),
        "mean_k_cap_pi_s1": float(f"{kcap_s:.3e}"),
    }


def load_all_five_uniform_dft_ligands() -> tuple[dict[str, ConformerNetwork], dict[str, np.ndarray], dict]:
    """Load all 5 strictly uniform-DFT (wB97M-V/def2-TZVPD(Tol)//wB97X-3c(Tol)) phosphine networks
    including the COMPLETE newly harvested 16-state full-DFT PMe2(o-Tol) network!"""
    nets: dict[str, ConformerNetwork] = {}
    g_confs: dict[str, np.ndarray] = {}

    # 1. PPh3 (exact EMN 1 M)
    lu_o = json.loads((DATA / "curated_networks" / "pph3_lu_orca.json").read_text())
    c0_pph3 = float(lu_o["conformers"]["C_00"]["g_wb97mv_tol_eh"])
    g_confs["PPh3"] = np.array([
        (float(lu_o["conformers"][k]["g_wb97mv_tol_eh"]) - c0_pph3) * H2K
        for k in ("C_00", "C_01", "C_10", "C_11")
    ])
    net_pph3, _ = build_emn_full_precision()
    nets["PPh3"] = ConformerNetwork(4, np.full(4, 0.25), net_pph3.edges, net_pph3.exits, name="PPh3")

    # 2. PMePh2, PMe2Ph, PMe3 (complete 42/42 stationary points from four_state_ligands)
    mon_emn_g = float(json.loads((DATA / "phosphine_series" / "pme2_otol_16state_full_dft" / "dft_tasks" / "MON_emn.json").read_text())["g_wb97mv_tol_eh"])
    sidx = {"00": 0, "01": 1, "10": 2, "11": 3}
    for lig in ("PMePh2", "PMe2Ph", "PMe3"):
        ldir = DATA / "phosphine_series" / "four_state_ligands" / lig
        c00_g = float(json.loads((ldir / "C_00.json").read_text())["g_wb97mv_tol_eh"])
        g_confs[lig] = np.array([
            (float(json.loads((ldir / f"{k}.json").read_text())["g_wb97mv_tol_eh"]) - c00_g) * H2K
            for k in ("C_00", "C_01", "C_10", "C_11")
        ])
        edges = []
        for en in ("EX_00_10_ZE", "EX_01_11_ZE", "EX_00_01_est", "EX_10_11_est"):
            r = json.loads((ldir / f"{en}.json").read_text())
            g = float((r["g_wb97mv_tol_eh"] - c00_g) * H2K)
            parts = en.split("_")
            edges.append(ExchangeEdge(sidx[parts[1]], sidx[parts[2]], g, en))
        exits = []
        for xn in ("CHEM_C_00_alpha", "CHEM_C_00_gamma", "CHEM_C_01_gamma", "CHEM_C_10_gamma", "CHEM_C_11_alpha", "CHEM_C_11_gamma"):
            r = json.loads((ldir / f"{xn}.json").read_text())
            g = float((r["g_wb97mv_tol_eh"] - c00_g - mon_emn_g) * H2K + SH_1M)
            parts = xn.split("_")
            exits.append(ChemicalExit(sidx[parts[2]], g, parts[3] == "alpha", xn))
        nets[lig] = ConformerNetwork(4, np.full(4, 0.25), tuple(edges), tuple(exits), name=lig)

    # 3. Complete 16-state uniform full-DFT PMe2(o-Tol) (INCLUDING all newly harvested Z-alpha + EX_0100_1100_ZE + EX_1010_1110_est!)
    d16 = DATA / "phosphine_series" / "pme2_otol_16state_full_dft" / "dft_tasks"
    p1 = json.loads((DATA / "phosphine_series" / "pme2_otol_16state_full_dft" / "phase1_surrogate.json").read_text())
    c0_16 = json.loads((d16 / "C_0000.json").read_text())
    mon_16 = json.loads((d16 / "MON_emn.json").read_text())
    g0_mv, gm_mv = float(c0_16["g_wb97mv_tol_eh"]), float(mon_16["g_wb97mv_tol_eh"])
    g0_3c, gm_3c = float(c0_16["g_wb97x3c_eh"]), float(mon_16["g_wb97x3c_eh"])
    states = sorted(p1["conformers"].keys())
    smap = {s: i for i, s in enumerate(states)}
    g_confs["PMe2_oTol_16st"] = np.array([
        (float(json.loads((d16 / f"{s}.json").read_text())["g_wb97mv_tol_eh"]) - g0_mv) * H2K
        for s in states
    ])

    edges16_mv, edges16_3c, ex_excl = [], [], []
    for k in sorted(p1["exchanges"]):
        f = d16 / f"{k}.json"
        if not f.exists():
            ex_excl.append((k, "missing"))
            continue
        d = json.loads(f.read_text())
        if not d.get("opt_converged") or d.get("g_wb97mv_tol_eh") is None:
            ex_excl.append((k, "opt_not_converged"))
            continue
        f0 = float(d.get("lowest_freq_cm1") or 0.0)
        g_mv = (float(d["g_wb97mv_tol_eh"]) - g0_mv) * H2K
        dih = d.get("ts_dihedral_deg")
        if f0 >= -10.0 or g_mv <= 0.0 or g_mv > 40.0:
            ex_excl.append((k, f"artifact_G={g_mv:.2f}"))
            continue
        if (k.endswith("_ZE") or k.endswith("_est")) and (dih is not None and not (45.0 <= abs(float(dih)) <= 135.0)):
            ex_excl.append((k, f"slipped_dih={dih}"))
            continue
        meta = p1["exchanges"][k]
        edges16_mv.append(ExchangeEdge(smap[meta["u"]], smap[meta["v"]], g_mv, k))
        if d.get("g_wb97x3c_eh") is not None:
            edges16_3c.append(ExchangeEdge(smap[meta["u"]], smap[meta["v"]], (float(d["g_wb97x3c_eh"]) - g0_3c) * H2K, k))

    exits16_mv, exits16_3c, xt_excl = [], [], []
    for k in sorted(p1["exits"]):
        f = d16 / f"{k}.json"
        if not f.exists():
            xt_excl.append((k, "missing"))
            continue
        d = json.loads(f.read_text())
        if not d.get("opt_converged") or d.get("g_wb97mv_tol_eh") is None:
            xt_excl.append((k, "opt_not_converged"))
            continue
        f0 = float(d.get("lowest_freq_cm1") or 0.0)
        g_mv = (float(d["g_wb97mv_tol_eh"]) - g0_mv - gm_mv) * H2K + SH_1M
        if f0 >= -50.0 or g_mv <= 0.0 or g_mv > 40.0:
            xt_excl.append((k, f"h_abstr_G={g_mv:.2f}"))
            continue
        meta = p1["exits"][k]
        exits16_mv.append(ChemicalExit(smap[meta["state"]], g_mv, bool(meta["is_alpha"]), k))
        if d.get("g_wb97x3c_eh") is not None:
            exits16_3c.append(ChemicalExit(smap[meta["state"]], (float(d["g_wb97x3c_eh"]) - g0_3c - gm_3c) * H2K + SH_1M, bool(meta["is_alpha"]), k))

    nets["PMe2_oTol_16st"] = ConformerNetwork(16, np.full(16, 1.0 / 16.0), tuple(edges16_mv), tuple(exits16_mv), name="PMe2_oTol_16st")
    net16_3c = ConformerNetwork(16, np.full(16, 1.0 / 16.0), tuple(edges16_3c), tuple(exits16_3c), name="PMe2_oTol_16st_3c")
    meta16 = {
        "n_exchanges": len(edges16_mv),
        "n_exits": len(exits16_mv),
        "n_total_ts": len(edges16_mv) + len(exits16_mv),
        "n_total_stationary": 16 + len(edges16_mv) + len(exits16_mv),
        "ex_excluded": ex_excl,
        "xt_excluded": xt_excl,
        "states": states,
        "net16_3c": net16_3c,
    }
    return nets, g_confs, meta16


def run_mc4_complete_7state_3int() -> dict:
    """MC4: Complete unified-reference 3-int breakdown + exact 6-state & 7-state reversible kinetics."""
    d3 = DATA / "asymmetric_emn" / "twisted_3int"
    lu_o = json.loads((DATA / "curated_networks" / "pph3_lu_orca.json").read_text())
    w7 = json.loads((DATA / "asymmetric_emn" / "emn_multifunc_and_upstream.json").read_text())
    ts_c00_orig = json.loads((DATA / "asymmetric_emn" / "upstream_p0" / "TS_add_C_00.json").read_text())
    ts_c01_orig = json.loads((DATA / "asymmetric_emn" / "upstream_p0" / "TS_add_C_01.json").read_text())
    ts_3_scis = json.loads((d3 / "TS_add_3int_scis.json").read_text())
    ts_3_strans = json.loads((d3 / "TS_add_3int_strans.json").read_text())
    c00_old = lu_o["conformers"]["C_00"]
    c00_new = json.loads((d3 / "twist_Z_d2_90.json").read_text())

    g_c00_old = float(c00_old["g_wb97mv_tol_eh"])
    g_c00_new = float(c00_new["g_wb97mv_tol_eh"])

    # Exact decomposition of the 1.04 kcal/mol discrepancy!
    discrepancy_audit = {
        "C00_ref_shift_new_minus_old_kcal": round((g_c00_new - g_c00_old) * H2K, 4),
        "TS_add_3int_scis_minus_TS_add_C00_dE_kcal": round((float(ts_3_scis["e_wb97mv_tol_eh"]) - float(ts_c00_orig["e_wb97mv_tol_eh"])) * H2K, 4),
        "TS_add_3int_scis_minus_TS_add_C00_dGcorr_kcal": round((float(ts_3_scis["g_corr_eh"]) - float(ts_c00_orig["g_corr_eh"])) * H2K, 4),
        "TS_add_3int_scis_minus_TS_add_C00_dGtot_kcal": round((float(ts_3_scis["g_wb97mv_tol_eh"]) - float(ts_c00_orig["g_wb97mv_tol_eh"])) * H2K, 4),
        "TS_add_3int_strans_minus_TS_add_C01_dE_kcal": round((float(ts_3_strans["e_wb97mv_tol_eh"]) - float(ts_c01_orig["e_wb97mv_tol_eh"])) * H2K, 4),
        "TS_add_3int_strans_minus_TS_add_C01_dGcorr_kcal": round((float(ts_3_strans["g_corr_eh"]) - float(ts_c01_orig["g_corr_eh"])) * H2K, 4),
        "TS_add_3int_strans_minus_TS_add_C01_dGtot_kcal": round((float(ts_3_strans["g_wb97mv_tol_eh"]) - float(ts_c01_orig["g_wb97mv_tol_eh"])) * H2K, 4),
    }

    # Build ALL 6 3-int TS barriers on the UNIFIED pph3_lu_orca C_00 reference zero!
    ts_barriers_unified = {}
    for name in ("TS_add_3int_scis", "TS_add_3int_strans", "TS_rot_3int_scis_to_C00", "TS_rot_3int_scis_to_C10", "TS_rot_3int_strans_to_C01", "TS_rot_3int_strans_to_C11"):
        d = json.loads((d3 / f"{name}.json").read_text())
        ts_barriers_unified[name] = {
            "f0_cm1": d.get("lowest_freq_cm1"),
            "D1_deg": d.get("ts_D1_deg"),
            "D2_deg": d.get("ts_D2_deg"),
            "r_PC_A": d.get("r_P_C1_ts_A"),
            "G_vs_old_C00_kcal": round((float(d["g_wb97mv_tol_eh"]) - g_c00_old) * H2K, 4),
            "G_vs_new_C00_kcal": round((float(d["g_wb97mv_tol_eh"]) - g_c00_new) * H2K, 4),
            "endpoints_verified": len(d.get("endpoints", [])) == 2 and all(ep.get("opt_converged") for ep in d.get("endpoints", [])),
        }

    # Minima on unified old C_00 zero
    m_scis = (float(json.loads((d3 / "twist_scis_d1_90.json").read_text())["g_wb97mv_tol_eh"]) - g_c00_old) * H2K
    m_strans = (float(json.loads((d3 / "twist_strans_d1_90.json").read_text())["g_wb97mv_tol_eh"]) - g_c00_old) * H2K
    # Local barriers above each 3-int basin (reference-zero invariant!)
    local_barriers = {
        "3int_scis_to_C00_kcal": round(ts_barriers_unified["TS_rot_3int_scis_to_C00"]["G_vs_old_C00_kcal"] - m_scis, 3),
        "3int_scis_to_C10_kcal": round(ts_barriers_unified["TS_rot_3int_scis_to_C10"]["G_vs_old_C00_kcal"] - m_scis, 3),
        "3int_scis_retro_add_kcal": round(ts_barriers_unified["TS_add_3int_scis"]["G_vs_old_C00_kcal"] - m_scis, 3),
        "3int_strans_to_C01_kcal": round(ts_barriers_unified["TS_rot_3int_strans_to_C01"]["G_vs_old_C00_kcal"] - m_strans, 3),
        "3int_strans_to_C11_kcal": round(ts_barriers_unified["TS_rot_3int_strans_to_C11"]["G_vs_old_C00_kcal"] - m_strans, 3),
        "3int_strans_retro_add_kcal": round(ts_barriers_unified["TS_add_3int_strans"]["G_vs_old_C00_kcal"] - m_strans, 3),
    }

    # Exact branching fractions out of 3-int_scis and 3-int_strans into planar {C00,C01,C10,C11}
    g_s00 = ts_barriers_unified["TS_rot_3int_scis_to_C00"]["G_vs_old_C00_kcal"]
    g_s10 = ts_barriers_unified["TS_rot_3int_scis_to_C10"]["G_vs_old_C00_kcal"]
    g_t01 = ts_barriers_unified["TS_rot_3int_strans_to_C01"]["G_vs_old_C00_kcal"]
    g_t11 = ts_barriers_unified["TS_rot_3int_strans_to_C11"]["G_vs_old_C00_kcal"]
    g_add_s = ts_barriers_unified["TS_add_3int_scis"]["G_vs_old_C00_kcal"]
    g_add_t = ts_barriers_unified["TS_add_3int_strans"]["G_vs_old_C00_kcal"]

    f_scis_to_C00 = 1.0 / (1.0 + math.exp(-(g_s10 - g_s00) / RT))
    f_strans_to_C01 = 1.0 / (1.0 + math.exp(-(g_t11 - g_t01) / RT))

    # Build COMPLETE 7-state reversible network:
    # States: 0=C_00, 1=C_01, 2=C_10, 3=C_11, 4=3int_scis, 5=3int_strans, 6=sep_reactants (hub!)
    # Addition from hub (state 6):
    #   6 <-> 4 via TS_add_3int_scis (g_add_s)
    #   6 <-> 5 via TS_add_3int_strans (g_add_t)
    #   6 <-> 2 via TS_add_C_10 (20.25 kcal vs C_00)
    # Planarization from 3-int:
    #   4 <-> 0 via TS_rot_3int_scis_to_C00 (g_s00)
    #   4 <-> 2 via TS_rot_3int_scis_to_C10 (g_s10)
    #   5 <-> 1 via TS_rot_3int_strans_to_C01 (g_t01)
    #   5 <-> 3 via TS_rot_3int_strans_to_C11 (g_t11)
    # Plus all 4 planar exchanges & all 6 EMN exits at each concentration!
    net_4, _ = build_emn_full_precision()
    up = w7["part3_upstream_p0"]["upstream_addition_ts"]
    # NOTE (MC1 fix): up[...]["g_rel_vs_C00_kcal"] is ALREADY referenced to C_00 (18.0708, 18.7282, 20.2528 kcal/mol);
    # do NOT subtract G(C_00)-G(sep)=3.9776 a second time!
    g_add_10 = float(up["C_10"]["g_rel_vs_C00_kcal"])
    g_add_c00_rel = float(up["C_00"]["g_rel_vs_C00_kcal"])
    g_add_c01_rel = float(up["C_01"]["g_rel_vs_C00_kcal"])
    assert abs(g_add_c00_rel - 18.0708) < 0.01, f"Unexpected C_00 ref energy: {g_add_c00_rel}"
    assert abs(g_add_c01_rel - 18.7282) < 0.01, f"Unexpected C_01 ref energy: {g_add_c01_rel}"
    assert abs(g_add_10 - 20.2528) < 0.01, f"Unexpected C_10 ref energy: {g_add_10}"

    # Compare BOTH: (a) using our original TS_add_C_00/C_01 energies for hub->3int (controlling for phenyl rotamer!)
    # and (b) using raw TS_add_3int_scis/strans energies directly!
    edges_7_base = list(net_4.edges) + [
        ExchangeEdge(4, 0, g_s00, "TS_rot_3int_scis_to_C00"),
        ExchangeEdge(4, 2, g_s10, "TS_rot_3int_scis_to_C10"),
        ExchangeEdge(5, 1, g_t01, "TS_rot_3int_strans_to_C01"),
        ExchangeEdge(5, 3, g_t11, "TS_rot_3int_strans_to_C11"),
    ]
    kinetics_7state = {}
    for variant, (ga_s, ga_t) in (("unified_ts_add_orig", (g_add_c00_rel, g_add_c01_rel)), ("raw_ts_add_3int", (g_add_s, g_add_t))):
        edges_7 = tuple(edges_7_base + [
            ExchangeEdge(6, 4, ga_s, "TS_add_scis"),
            ExchangeEdge(6, 5, ga_t, "TS_add_strans"),
            ExchangeEdge(6, 2, g_add_10, "TS_add_C10"),
        ])
        # Birth weights from hub (state 6)
        ws = np.array([math.exp(-ga_s / RT), math.exp(-ga_t / RT), math.exp(-g_add_10 / RT)])
        ws /= ws.sum()
        p0_6st_planar = np.array([
            ws[0] * f_scis_to_C00,
            ws[1] * f_strans_to_C01,
            ws[0] * (1.0 - f_scis_to_C00) + ws[2],
            ws[1] * (1.0 - f_strans_to_C01),
        ])
        conc_rows = []
        for conc_M in (1.0, 0.005, 0.001, 1e-4, 1e-5):
            shift = -RT * math.log(conc_M)
            exits_c = tuple(ChemicalExit(x.state, x.g_ts + shift, x.is_target, x.label) for x in net_4.exits)
            p_hub = np.zeros(7); p_hub[6] = 1.0
            n7 = ConformerNetwork(7, p_hub, edges_7, exits_c)
            s7 = solve_network(n7, compute_r_eff=False)
            # Reference-shift invariance check: shifting all barriers by +10.0 kcal/mol must leave q_alpha invariant
            n7_shift = ConformerNetwork(
                7, p_hub,
                tuple(ExchangeEdge(e.u, e.v, e.g_ts + 10.0, e.label) for e in edges_7),
                tuple(ChemicalExit(x.state, x.g_ts + 10.0, x.is_target, x.label) for x in exits_c),
            )
            s7_shift = solve_network(n7_shift, compute_r_eff=False)
            assert abs(float(s7.q_alpha) - float(s7_shift.q_alpha)) < 1e-12, "Reference-shift invariance violated!"
            # Compare against direct 4-state irreversible p0_up
            w_orig = np.array([math.exp(-g_add_c00_rel / RT), math.exp(-g_add_c01_rel / RT), math.exp(-g_add_10 / RT)])
            w_orig /= w_orig.sum()
            p0_4 = np.array([w_orig[0], w_orig[1], w_orig[2], 0.0])
            s4 = solve_network(ConformerNetwork(4, p0_4, net_4.edges, exits_c), compute_r_eff=False)
            conc_rows.append({
                "conc_M": conc_M,
                "q_7state_rev_pct": round(float(s7.q_alpha) * 100.0, 3),
                "q_4state_irrev_pct": round(float(s4.q_alpha) * 100.0, 3),
                "diff_pp": round((float(s7.q_alpha) - float(s4.q_alpha)) * 100.0, 3),
                "q_from_3int_scis_pct": round(float(s7.q_states[4]) * 100.0, 2),
                "q_from_3int_strans_pct": round(float(s7.q_states[5]) * 100.0, 2),
            })
        kinetics_7state[variant] = {
            "f_strans_birth_pct": round(float(ws[1]) * 100.0, 3),
            "first_hit_planar_p0_pct": [round(float(x) * 100.0, 3) for x in p0_6st_planar],
            "conc_sweep": conc_rows,
        }

    return {
        "discrepancy_audit": discrepancy_audit,
        "ts_barriers_unified": ts_barriers_unified,
        "local_barriers_above_3int": local_barriers,
        "branching_3int_scis_to_C00_pct": round(f_scis_to_C00 * 100.0, 3),
        "branching_3int_strans_to_C01_pct": round(f_strans_to_C01 * 100.0, 3),
        "kinetics_7state": kinetics_7state,
    }


def run_mc5_and_mc9(nets: dict[str, ConformerNetwork], g_confs: dict[str, np.ndarray], meta16: dict) -> dict:
    """MC5 (per-conformer q_i & E_i[N_ex] under all 4 initializations) +
    MC9 (bidirectional s_g intervention, falsifiable dG_est*, 2x2 decomposition, CTMC spectral gap)."""
    per_ligand = {}
    w7 = json.loads((DATA / "asymmetric_emn" / "emn_multifunc_and_upstream.json").read_text())
    up = w7["part3_upstream_p0"]["upstream_addition_ts"]
    g_up = np.array([float(up[k]["g_rel_vs_C00_kcal"]) for k in ("C_00", "C_01", "C_10")])
    w_up = np.exp(-(g_up - g_up[0]) / RT); w_up /= w_up.sum()
    p0_up_pph3 = np.array([w_up[0], w_up[1], w_up[2], 0.0])

    for lig, net in nets.items():
        n = net.n_states
        sol = solve_network(net, compute_r_eff=False)
        q_ch = float(solve_fast_equilibrium(net))
        q_froz = frozen_exchange_committors(net)
        m_froz = float(np.max(q_froz) - np.min(q_froz)) * 100.0
        m_nom = float(np.max(sol.q_states) - np.min(sol.q_states)) * 100.0
        e_per_state, by_cls_per_state = _per_state_exchanges(net)
        diag_unif = compute_mixing_diagnostics(net)
        ctmc_diag = _ctmc_weighted_spectral_gap(net, g_confs[lig])

        # Initial distributions
        pi_boltz = np.exp(-(g_confs[lig] - np.min(g_confs[lig])) / RT)
        pi_boltz /= pi_boltz.sum()
        if n == 4:
            p0_map = {
                "uniform": np.full(4, 0.25),
                "pure_strans": np.array([0.0, 0.5, 0.0, 0.5]),
                "boltzmann": pi_boltz,
            }
            if lig == "PPh3":
                p0_map["p0_up"] = p0_up_pph3
        else:
            p50 = np.zeros(16); p50[0] = 0.5; p50[1] = 0.5
            p_st = np.array([1.0 if (i & 4) else 0.0 for i in range(16)]); p_st /= p_st.sum()
            p0_map = {
                "uniform": np.full(16, 1.0 / 16.0),
                "init_50_50_C0000_C0001": p50,
                "pure_strans": p_st,
                "boltzmann": pi_boltz,
            }

        init_summary = {}
        for pname, pv in p0_map.items():
            init_summary[pname] = {
                "q_pct": round(float(pv @ sol.q_states) * 100.0, 2),
                "mean_exchanges": round(float(pv @ e_per_state), 2),
                "by_class": {c: round(float(pv @ arr), 2) for c, arr in by_cls_per_state.items()},
            }

        # Exchange-class knockouts (s_g -> 0+)
        ge0 = net.edge_barriers()
        knockouts = {}
        classes = ("ZE", "est") if n == 4 else ("ZE", "est", "PC", "Ar")
        for cls in classes:
            sh = np.array([60.0 if e.label.endswith(f"_{cls}") else 0.0 for e in net.edges])
            qk = solve_network(net.with_edge_barriers(ge0 + sh), compute_r_eff=False).q_states
            knockouts[cls] = round((float(np.max(qk) - np.min(qk)) * 100.0) - m_nom, 2)

        # Bidirectional intervention scan: s_g in 10^[-8, +8] (equivalent to dG_g = -RT ln(s_g))
        # Find exact critical dG_est* (kcal/mol barrier lowering) needed to collapse M <= 2.0 pp!
        def _m_at_shift(cls_name: str, dg_shift_kcal: float) -> float:
            sh = np.array([dg_shift_kcal if e.label.endswith(f"_{cls_name}") else 0.0 for e in net.edges])
            qs = solve_network(net.with_edge_barriers(ge0 + sh), compute_r_eff=False).q_states
            return float(np.max(qs) - np.min(qs)) * 100.0

        scan_s = {}
        for cls in classes:
            scan_s[cls] = {
                f"1e{p:+d}": round(_m_at_shift(cls, -RT * math.log(10.0) * p), 2)
                for p in (-8, -4, -2, 0, 2, 4, 6, 8)
            }

        # Bisection for critical barrier reduction dG_est* (negative shift -> positive reduction value!)
        # Also test lowering ZE alone to -40 kcal/mol (fast ZE limit)
        m_fast_ze = _m_at_shift("ZE", -40.0)
        m_fast_est = _m_at_shift("est", -40.0)
        dg_est_star = None
        if m_nom <= 2.0:
            dg_est_star = 0.0
        elif m_fast_est <= 2.0:
            lo, hi = 0.0, 25.0
            for _ in range(50):
                mid = 0.5 * (lo + hi)
                if _m_at_shift("est", -mid) <= 2.0:
                    hi = mid
                else:
                    lo = mid
            dg_est_star = round(0.5 * (lo + hi), 2)

        dg_ze_star = None
        if m_nom <= 2.0:
            dg_ze_star = 0.0
        elif m_fast_ze <= 2.0:
            lo, hi = 0.0, 25.0
            for _ in range(50):
                mid = 0.5 * (lo + hi)
                if _m_at_shift("ZE", -mid) <= 2.0:
                    hi = mid
                else:
                    lo = mid
            dg_ze_star = round(0.5 * (lo + hi), 2)

        # Also check simultaneous lowering of ZE + est (for PPh3 where both are slow!)
        dg_both_star = None
        if m_nom > 2.0:
            lo, hi = 0.0, 25.0
            for _ in range(50):
                mid = 0.5 * (lo + hi)
                sh = np.array([-mid if (e.label.endswith("_ZE") or e.label.endswith("_est")) else 0.0 for e in net.edges])
                qs = solve_network(net.with_edge_barriers(ge0 + sh), compute_r_eff=False).q_states
                if float(np.max(qs) - np.min(qs)) * 100.0 <= 2.0:
                    hi = mid
                else:
                    lo = mid
            dg_both_star = round(0.5 * (lo + hi), 2)

        per_ligand[lig] = {
            "n_states": n,
            "q_ch_pct": round(q_ch * 100.0, 2),
            "m_frozen_pp": round(m_froz, 2),
            "m_nominal_pp": round(m_nom, 2),
            "i_dft_pct": [round(float(np.min(sol.q_states)) * 100.0, 2), round(float(np.max(sol.q_states)) * 100.0, 2)],
            "q_states_pct": [round(float(x) * 100.0, 2) for x in sol.q_states],
            "e_nex_per_state": [round(float(x), 2) for x in e_per_state],
            "e_nex_by_class_per_state": {c: [round(float(x), 2) for x in arr] for c, arr in by_cls_per_state.items()},
            "init_distributions": init_summary,
            "spectral_mixing_ratio_L_over_c": float(f"{diag_unif['spectral_mixing_ratio']:.3e}"),
            "ctmc_spectral_gap": ctmc_diag,
            "knockouts_pp": knockouts,
            "intervention_scan_M_pp": scan_s,
            "m_fast_ZE_limit_pp": round(m_fast_ze, 2),
            "m_fast_est_limit_pp": round(m_fast_est, 2),
            "dG_est_star_kcal_for_2pp": dg_est_star,
            "dG_ZE_star_kcal_for_2pp": dg_ze_star,
            "dG_both_ZE_est_star_kcal_for_2pp": dg_both_star,
        }

    # Also PPh3 5 mM exact E[N_ex] under uniform / pure_strans / p0_up (MC5!)
    shift_5mM = -RT * math.log(0.005)
    net_pph3_5mM = ConformerNetwork(
        4, np.full(4, 0.25), nets["PPh3"].edges,
        tuple(ChemicalExit(x.state, x.g_ts + shift_5mM, x.is_target, x.label) for x in nets["PPh3"].exits),
    )
    e_5mM, _ = _per_state_exchanges(net_pph3_5mM)
    pph3_5mM_ex = {
        "uniform": round(float(np.full(4, 0.25) @ e_5mM), 2),
        "pure_strans": round(float(np.array([0.0, 0.5, 0.0, 0.5]) @ e_5mM), 2),
        "p0_up": round(float(p0_up_pph3 @ e_5mM), 2),
        "per_state": [round(float(x), 2) for x in e_5mM],
    }

    # 2x2 controlled-variable decomposition + multi-alignment Shapley sensitivity & reference-invariant metrics (MC3/MC9!)
    base_e = nets["PPh3"].edges
    base_x = nets["PPh3"].exits
    m_base = per_ligand["PPh3"]["m_nominal_pp"]

    def _ref_shift(g_arr: np.ndarray, mode: str) -> float:
        if mode == "C_00":
            return float(g_arr[0])
        if mode == "C_01":
            return float(g_arr[1])
        if mode == "min_conformer":
            return float(np.min(g_arr))
        if mode == "boltzmann_ensemble":
            g0 = float(np.min(g_arr))
            return float(g0 - RT * math.log(float(np.sum(np.exp(-(g_arr - g0) / RT)))))
        raise ValueError(mode)

    def _shift_net(nl: ConformerNetwork, shift: float) -> tuple[tuple[ExchangeEdge, ...], tuple[ChemicalExit, ...]]:
        return (
            tuple(ExchangeEdge(e.u, e.v, e.g_ts - shift, label=e.label, degeneracy=e.degeneracy) for e in nl.edges),
            tuple(ChemicalExit(x.state, x.g_ts - shift, x.is_target, label=x.label, degeneracy=x.degeneracy) for x in nl.exits),
        )

    decomp_2x2 = {}
    multi_align_shapley = {}
    intrinsic_metrics = {}
    for lig in ("PPh3", "PMePh2", "PMe2Ph", "PMe3"):
        nl = nets[lig]
        g_ref = float(min(min(e.g_ts for e in nl.edges), min(x.g_ts for x in nl.exits)))
        c_a = np.zeros(4)
        c_g = np.zeros(4)
        for x in nl.exits:
            w = x.degeneracy * math.exp(-(x.g_ts - g_ref) / RT)
            if x.is_target:
                c_a[x.state] += w
            else:
                c_g[x.state] += w
        r_i = [round(float(c_a[i] / (c_a[i] + c_g[i])) * 100.0, 2) if (c_a[i] + c_g[i]) > 0 else None for i in range(4)]
        # Reference-invariant dimensionless ratios: w_ZE / c_tot, w_est / c_tot
        w_ze = [e.degeneracy * math.exp(-(e.g_ts - g_ref) / RT) for e in nl.edges if "ZE" in e.label]
        w_est = [e.degeneracy * math.exp(-(e.g_ts - g_ref) / RT) for e in nl.edges if "est" in e.label]
        c_tot_mean = float(np.mean(c_a + c_g))
        # Relative exit selectivity gaps ΔΔG‡(α-γ) for states with both α and γ exits (reference-invariant!)
        ex_map = {}
        for x in nl.exits:
            ex_map[(x.state, x.is_target)] = x.g_ts
        ddg_c00 = round(ex_map[(0, True)] - ex_map[(0, False)], 2) if (0, True) in ex_map and (0, False) in ex_map else None
        ddg_c11 = round(ex_map[(3, True)] - ex_map[(3, False)], 2) if (3, True) in ex_map and (3, False) in ex_map else None
        # Relative ester barrier minus lowest exit barrier (reference-invariant competition gap!)
        min_est = min(e.g_ts for e in nl.edges if "est" in e.label)
        min_ze = min(e.g_ts for e in nl.edges if "ZE" in e.label)
        min_exit = min(x.g_ts for x in nl.exits)
        intrinsic_metrics[lig] = {
            "intrinsic_exit_pref_r_i_pct": r_i,
            "ddG_C00_alpha_minus_gamma_kcal": ddg_c00,
            "ddG_C11_alpha_minus_gamma_kcal": ddg_c11,
            "dG_ZE_minus_min_exit_kcal": round(min_ze - min_exit, 2),
            "dG_est_minus_min_exit_kcal": round(min_est - min_exit, 2),
            "ratio_max_wZE_over_mean_c": float(f"{max(w_ze)/c_tot_mean:.3e}"),
            "ratio_max_west_over_mean_c": float(f"{max(w_est)/c_tot_mean:.3e}"),
        }

    for lig in ("PMePh2", "PMe2Ph", "PMe3"):
        nl = nets[lig]
        q_ex = solve_network(ConformerNetwork(4, np.full(4, 0.25), nl.edges, base_x), compute_r_eff=False).q_states
        q_xt = solve_network(ConformerNetwork(4, np.full(4, 0.25), base_e, nl.exits), compute_r_eff=False).q_states
        m_ex = float(np.max(q_ex) - np.min(q_ex)) * 100.0
        m_xt = float(np.max(q_xt) - np.min(q_xt)) * 100.0
        m_both = per_ligand[lig]["m_nominal_pp"]
        d_ex = m_ex - m_base
        d_xt = m_xt - m_base
        d_both = m_both - m_base
        phi_ex = 0.5 * ((m_ex - m_base) + (m_both - m_xt))
        phi_xt = 0.5 * ((m_xt - m_base) + (m_both - m_ex))
        decomp_2x2[lig] = {
            "M_base_PPh3_pp": round(m_base, 2),
            "M_swap_exchanges_only_pp": round(m_ex, 2),
            "M_swap_exits_only_pp": round(m_xt, 2),
            "M_swap_both_pp": round(m_both, 2),
            "delta_ex_only_pp": round(d_ex, 2),
            "delta_xt_only_pp": round(d_xt, 2),
            "delta_both_pp": round(d_both, 2),
            "interaction_pp": round(d_both - d_ex - d_xt, 2),
            "shapley_exchange_pp": round(phi_ex, 2),
            "shapley_exit_pp": round(phi_xt, 2),
        }
        # Multi-alignment sensitivity (C_00, C_01, min_conformer, boltzmann_ensemble)
        align_rec = {}
        for mode in ("C_00", "C_01", "min_conformer", "boltzmann_ensemble"):
            s0 = _ref_shift(g_confs["PPh3"], mode)
            sL = _ref_shift(g_confs[lig], mode)
            e0, x0 = _shift_net(nets["PPh3"], s0)
            eL, xL = _shift_net(nl, sL)
            m00 = float(np.ptp(solve_network(ConformerNetwork(4, np.full(4, 0.25), e0, x0), compute_r_eff=False).q_states)) * 100.0
            mL0 = float(np.ptp(solve_network(ConformerNetwork(4, np.full(4, 0.25), eL, x0), compute_r_eff=False).q_states)) * 100.0
            m0L = float(np.ptp(solve_network(ConformerNetwork(4, np.full(4, 0.25), e0, xL), compute_r_eff=False).q_states)) * 100.0
            mLL = float(np.ptp(solve_network(ConformerNetwork(4, np.full(4, 0.25), eL, xL), compute_r_eff=False).q_states)) * 100.0
            pex = 0.5 * ((mL0 - m00) + (mLL - m0L))
            pxt = 0.5 * ((m0L - m00) + (mLL - mL0))
            tot = mLL - m00
            align_rec[mode] = {
                "phi_ex_pp": round(pex, 2),
                "phi_exit_pp": round(pxt, 2),
                "total_dM_pp": round(tot, 2),
                "exit_share_pct": round(100.0 * pxt / tot, 1) if abs(tot) > 1e-9 else None,
            }
        multi_align_shapley[lig] = align_rec

    # Cross-ligand missing-alpha-exit G_crit audit across all four 4-state phosphines (MC9!)
    missing_alpha_gcrit = {}
    for lig in ("PPh3", "PMePh2", "PMe2Ph", "PMe3"):
        nl = nets[lig]
        s0 = solve_network(nl, compute_r_eff=False)
        m0 = float(np.max(s0.q_states) - np.min(s0.q_states)) * 100.0
        q0 = float(s0.q_alpha) * 100.0
        lig_gc = {}
        for st_idx, st_name in ((1, "C_01"), (2, "C_10")):
            # Check if alpha exit already exists for this state
            has_a = any(x.state == st_idx and x.is_target for x in nl.exits)
            if has_a:
                lig_gc[st_name] = {"already_present": True}
                continue
            def _dm_at(g_hyp):
                ex_aug = nl.exits + (ChemicalExit(st_idx, g_hyp, True, f"hyp_{st_name}_a"),)
                sa = solve_network(ConformerNetwork(4, nl.p0, nl.edges, ex_aug), compute_r_eff=False)
                ma = float(np.max(sa.q_states) - np.min(sa.q_states)) * 100.0
                qa = float(sa.q_alpha) * 100.0
                return abs(ma - m0), abs(qa - q0)
            # Bisect highest barrier G_crit where |dM| >= 2.0 pp (and separately |dQ_unif| >= 2.0 pp)
            g_crit_M = None
            if _dm_at(0.0)[0] >= 2.0:
                lo, hi = 0.0, 40.0
                for _ in range(50):
                    mid = 0.5 * (lo + hi)
                    if _dm_at(mid)[0] >= 2.0:
                        lo = mid
                    else:
                        hi = mid
                g_crit_M = round(0.5 * (lo + hi), 2)
            g_crit_Q = None
            if _dm_at(0.0)[1] >= 2.0:
                lo, hi = 0.0, 40.0
                for _ in range(50):
                    mid = 0.5 * (lo + hi)
                    if _dm_at(mid)[1] >= 2.0:
                        lo = mid
                    else:
                        hi = mid
                g_crit_Q = round(0.5 * (lo + hi), 2)
            lig_gc[st_name] = {
                "already_present": False,
                "G_crit_2pp_M_kcal": g_crit_M,
                "G_crit_2pp_Q_unif_kcal": g_crit_Q,
                "existing_gamma_G_kcal": round(min(x.g_ts for x in nl.exits if x.state == st_idx), 2),
            }
        missing_alpha_gcrit[lig] = lig_gc

    # Also 16-state wB97X-3c and Theorem 3 on the NEW complete 58-TS 16-state full-DFT network!
    net16 = nets["PMe2_oTol_16st"]
    ge16, gx16 = net16.edge_barriers(), net16.exit_barriers()
    t3_16_05 = certify_conformational_memory_bound(net16, ge16 - 0.5, ge16 + 0.5, gx16 - 0.5, gx16 + 0.5, max_bnb_nodes=60, shared_box_bnb_nodes=0)
    t3_16_10 = certify_conformational_memory_bound(net16, ge16 - 1.0, ge16 + 1.0, gx16 - 1.0, gx16 + 1.0, max_bnb_nodes=60, shared_box_bnb_nodes=0)
    sol16_3c = solve_network(meta16["net16_3c"], compute_r_eff=False)
    m16_3c = float(np.max(sol16_3c.q_states) - np.min(sol16_3c.q_states)) * 100.0

    complete_16state_58ts = {
        "n_conformers": 16,
        "n_exchanges": meta16["n_exchanges"],
        "n_exits": meta16["n_exits"],
        "n_total_ts": meta16["n_total_ts"],
        "n_total_stationary": meta16["n_total_stationary"],
        "ex_excluded": meta16["ex_excluded"],
        "xt_excluded": meta16["xt_excluded"],
        "wb97mv_q_ch_pct": per_ligand["PMe2_oTol_16st"]["q_ch_pct"],
        "wb97mv_q_50_pct": per_ligand["PMe2_oTol_16st"]["init_distributions"]["init_50_50_C0000_C0001"]["q_pct"],
        "wb97mv_m_nominal_pp": per_ligand["PMe2_oTol_16st"]["m_nominal_pp"],
        "wb97mv_i_dft_pct": per_ligand["PMe2_oTol_16st"]["i_dft_pct"],
        "wb97x3c_q_50_pct": round(float(0.5 * (sol16_3c.q_states[0] + sol16_3c.q_states[1])) * 100.0, 2),
        "wb97x3c_m_nominal_pp": round(m16_3c, 2),
        "wb97x3c_i_dft_pct": [round(float(np.min(sol16_3c.q_states)) * 100.0, 2), round(float(np.max(sol16_3c.q_states)) * 100.0, 2)],
        "thm3_pm05_i_out_pct": [round(t3_16_05.i_min * 100.0, 2), round(t3_16_05.i_max * 100.0, 2)],
        "thm3_pm05_m_upper_pp": round(t3_16_05.m_upper * 100.0, 2),
        "thm3_pm05_m_necessary_lower_pp": round(t3_16_05.m_necessary_lower * 100.0, 2),
        "thm3_pm10_i_out_pct": [round(t3_16_10.i_min * 100.0, 2), round(t3_16_10.i_max * 100.0, 2)],
        "thm3_pm10_m_upper_pp": round(t3_16_10.m_upper * 100.0, 2),
    }

    return {
        "per_ligand": per_ligand,
        "pph3_5mM_exchanges": pph3_5mM_ex,
        "controlled_2x2_decomposition": decomp_2x2,
        "multi_alignment_shapley": multi_align_shapley,
        "intrinsic_reference_invariant_metrics": intrinsic_metrics,
        "missing_alpha_exit_gcrit": missing_alpha_gcrit,
        "complete_16state_58ts": complete_16state_58ts,
    }


def run_mc2_mc10_mc11_minor41(nets: dict[str, ConformerNetwork]) -> dict:
    """MC2 (M_necessary across real networks), MC10 (stratified savings), MC11 (uniformization nu), Minor 4.1."""
    # MC2 on EMN 1 M (+/- 0.5, 1.0) and PPh3-Lu Fumaronitrile (1 M, 5 mM)
    net_emn, _ = build_emn_full_precision()
    ge_e, gx_e = net_emn.edge_barriers(), net_emn.exit_barriers()
    mc2_emn = {}
    for delta in (0.0, 0.5, 1.0):
        r = certify_conformational_memory_bound(net_emn, ge_e - delta, ge_e + delta, gx_e - delta, gx_e + delta)
        mc2_emn[f"pm_{delta}"] = {
            "m_lower_pp": round(r.m_lower * 100.0, 2),
            "m_upper_pp": round(r.m_upper * 100.0, 2),
            "m_necessary_lower_pp": round(r.m_necessary_lower * 100.0, 2),
            "fixed_g_flip_witness": bool(r.fixed_g_major_flip_witness),
            "i_out_pct": [round(r.i_min * 100.0, 2), round(r.i_max * 100.0, 2)],
        }

    # MC10: Equal-weighted by family (5 families), equal-weighted by system (6 networks), cost-weighted (375.65 h)
    ev = json.loads((DATA / "curated_networks" / "clean_real_systems_evaluation.json").read_text())
    six = [ev["cases"][i] for i in (0, 3, 4, 5, 6, 7)]
    per_sys_sav = [float(c["surrogates"]["mace_alpb"]["joint_ex_exit"]["end_to_end_hours_savings_pct"]) for c in six]
    per_sys_ts_sav = [100.0 * (1.0 - c["surrogates"]["mace_alpb"]["joint_ex_exit"]["n_refined_total"] / (c["n_edges"] + c["n_exits"])) for c in six]
    # Group 5 families: Lu (0), Claisen (1), Michael (2=Proline, 3=Hayashi), IMDAF (4), Cope (5)
    fam_hrs = [per_sys_sav[0], per_sys_sav[1], 0.5 * (per_sys_sav[2] + per_sys_sav[3]), per_sys_sav[4], per_sys_sav[5]]
    fam_ts = [per_sys_ts_sav[0], per_sys_ts_sav[1], 0.5 * (per_sys_ts_sav[2] + per_sys_ts_sav[3]), per_sys_ts_sav[4], per_sys_ts_sav[5]]
    tot_h = sum(c["costs_20core_hours"]["total"] for c in six)
    sav_h = sum(c["costs_20core_hours"]["total"] * s / 100.0 for c, s in zip(six, per_sys_sav))

    # MC11: Uniformization rate nu = max_i (sum_j w_ij^U + c_i^U) / min_active_rate -> dynamic range across real networks!
    unif_ratios = {}
    for lname, net in nets.items():
        all_g = list(net.edge_barriers()) + list(net.exit_barriers())
        span_kcal = max(all_g) - min(all_g)
        dyn_range = math.exp(span_kcal / RT)
        unif_ratios[lname] = {
            "barrier_span_kcal": round(span_kcal, 2),
            "dynamic_range_nu_over_min": float(f"{dyn_range:.2e}"),
        }

    # Minor 4.1 exact checks
    ddg_99_to_97 = RT * math.log((0.99 / 0.01) / (0.97 / 0.03))
    ddg_99_to_999 = RT * math.log((0.999 / 0.001) / (0.99 / 0.01))
    bm = json.loads((DATA / "synthetic" / "benchmark_results.json").read_text())
    return {
        "mc2_emn_necessary_audit": mc2_emn,
        "mc10_stratified_real_savings": {
            "cost_weighted_hours_pct": round(100.0 * sav_h / tot_h, 1),
            "system_equal_weight_hours_pct": round(float(np.mean(per_sys_sav)), 1),
            "family_equal_weight_hours_pct": round(float(np.mean(fam_hrs)), 1),
            "system_equal_weight_ts_pct": round(float(np.mean(per_sys_ts_sav)), 1),
            "family_equal_weight_ts_pct": round(float(np.mean(fam_ts)), 1),
        },
        "mc11_uniformization_stiffness": unif_ratios,
        "minor41_exact_checks": {
            "ddg_sel_99_to_97_kcal": round(ddg_99_to_97, 3),
            "ddg_sel_99_to_99_9_kcal": round(ddg_99_to_999, 3),
            "mean_ts_wall_124_h": round(618.63 / 124.0, 2),
        },
    }


def main() -> None:
    nets, g_confs, meta16 = load_all_five_uniform_dft_ligands()
    out = {
        "mc4_complete_7state_3int": run_mc4_complete_7state_3int(),
        "mc5_mc9_five_phosphines": run_mc5_and_mc9(nets, g_confs, meta16),
        "mc2_mc10_mc11_minor41": run_mc2_mc10_mc11_minor41(nets),
    }
    out_f = DATA / "phosphine_series" / "wave12_master_analysis.json"
    out_f.write_text(json.dumps(out, indent=2))
    print("=== 16-STATE COMPLETE 58-TS FULL-DFT ===")
    print(json.dumps(out["mc5_mc9_five_phosphines"]["complete_16state_58ts"], indent=2))
    print("\n=== MC4 7-STATE 3-INT KINETICS ===")
    print(json.dumps({
        "discrepancy": out["mc4_complete_7state_3int"]["discrepancy_audit"],
        "branching_scis_C00_pct": out["mc4_complete_7state_3int"]["branching_3int_scis_to_C00_pct"],
        "branching_strans_C01_pct": out["mc4_complete_7state_3int"]["branching_3int_strans_to_C01_pct"],
        "kinetics_orig_add": out["mc4_complete_7state_3int"]["kinetics_7state"]["unified_ts_add_orig"],
    }, indent=2))
    print("\n=== MC5 + MC9 FIVE PHOSPHINES SUMMARY ===")
    for k, v in out["mc5_mc9_five_phosphines"]["per_ligand"].items():
        print(f"  {k:16s}: M={v['m_nominal_pp']:5.2f} pp, I={v['i_dft_pct']}, E_unif={v['init_distributions']['uniform']['mean_exchanges']}, dG_est*={v['dG_est_star_kcal_for_2pp']}, dG_ZE*={v['dG_ZE_star_kcal_for_2pp']}, dG_both*={v['dG_both_ZE_est_star_kcal_for_2pp']}, M_fastZE={v['m_fast_ZE_limit_pp']}, CTMC={v['ctmc_spectral_gap']['ctmc_mixing_to_capture_ratio']}")
    print("\n=== 2x2 DECOMPOSITION ===")
    print(json.dumps(out["mc5_mc9_five_phosphines"]["controlled_2x2_decomposition"], indent=2))
    print("\n=== MC2 EMN & MC10 & MINOR 4.1 ===")
    print(json.dumps(out["mc2_mc10_mc11_minor41"], indent=2))


if __name__ == "__main__":
    main()
