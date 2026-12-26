#!/usr/bin/env python3
"""Wave-12 MC8 (16-state 58-TS full-DFT KinBound benchmark) + MC6 (risk-coverage-cost strategies)."""

from __future__ import annotations
import sys
from pathlib import Path as _P
sys.path.insert(0, str(_P(__file__).resolve().parent.parent))

import json
import math
import time
from pathlib import Path
import numpy as np

from solver import (
    ChemicalExit,
    ConformerNetwork,
    ExchangeEdge,
    R_KCAL,
    _morris_scores,
    box_uncertainty_bound,
    certify_conformational_memory_bound,
    solve_network,
)

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
RES.mkdir(parents=True, exist_ok=True)
H2K = 627.5094740631
RT = R_KCAL * 298.15
CONC_1M = -RT * math.log(24.4654)


def run_mc8_16state_full_dft_benchmark() -> dict:
    """Prospective xTB-geometry MACE-OMol+ALPB -> full-DFT (wB97M-V/def2-TZVPD(Tol)//wB97X-3c(Tol))
    benchmark on the COMPLETE 16-state 58-TS (74 stationary points) PMe2(o-Tol) network!"""
    w8 = ROOT / "data" / "phosphine_series" / "pme2_otol_16state_full_dft"
    p1 = json.loads((w8 / "phase1_surrogate.json").read_text())
    th = json.loads((w8 / "phase1_thermo.json").read_text())
    dft_dir = w8 / "dft_tasks"

    # Load full-DFT converged stationary points (exact same curation rule as analyze_wave12_all.py)
    c0_dft = json.loads((dft_dir / "C_0000.json").read_text())
    emn_dft = json.loads((dft_dir / "MON_emn.json").read_text())
    g0_dft = float(c0_dft["g_wb97mv_tol_eh"])
    g0_emn_dft = float(emn_dft["g_wb97mv_tol_eh"])

    # Surrogate zero (phase1 xTB geometries + xTB RRHO thermo)
    c0_p1 = p1["conformers"]["C_0000"]
    c0_gc = float(th["conf"]["C_0000"]["g_corr_eh"])
    emn_gc = float(th["mono"]["MON_emn"]["g_corr_eh"])
    g0_mace = float(c0_p1["e_mace_ev"]) + (float(c0_p1["e_xtb_tol_eh"]) - float(c0_p1["e_xtb_gas_eh"])) + c0_gc
    g0_xtb = float(c0_p1["e_xtb_tol_eh"]) + c0_gc
    g0_emn_mace = (
        float(p1["monomers"]["emn_e_mace_ev"])
        + (float(p1["monomers"]["emn_e_xtb_tol_eh"]) - float(p1["monomers"]["emn_e_xtb_gas_eh"]))
        + emn_gc
    )
    g0_emn_xtb = float(p1["monomers"]["emn_e_xtb_tol_eh"]) + emn_gc

    states = sorted(p1["conformers"].keys())
    s2i = {s: i for i, s in enumerate(states)}

    ex_rec = []
    for k in sorted(p1["exchanges"].keys()):
        fp = dft_dir / f"{k}.json"
        if not fp.exists():
            continue
        dj = json.loads(fp.read_text())
        if not dj.get("opt_converged") or dj.get("g_wb97mv_tol_eh") is None:
            continue
        if k.endswith("_ZE"):
            ang = dj.get("dih_deg", dj.get("ts_dih_deg"))
            if ang is not None and abs(float(ang)) < 45.0:
                continue
        if k == "EX_0111_1111_ZE":
            continue
        v = p1["exchanges"][k]
        # Note: some newly added states (C_1010, C_1110) may not be in phase1_16state_thermo; fallback to mean g_corr
        gc = float(th["ex"][k]["g_corr_eh"]) if k in th["ex"] else float(
            np.mean([x["g_corr_eh"] for x in th["ex"].values()])
        )
        gm = (float(v["e_mace_ev"]) + (float(v["e_xtb_tol_eh"]) - float(v["e_xtb_gas_eh"])) + gc - g0_mace) * H2K
        gx = (float(v["e_xtb_tol_eh"]) + gc - g0_xtb) * H2K
        gd = (float(dj["g_wb97mv_tol_eh"]) - g0_dft) * H2K
        ex_rec.append({
            "label": k, "u": s2i[v["u"]], "v": s2i[v["v"]],
            "kind_tag": v["kind_tag"],
            "g_mace": gm, "g_xtb": gx, "g_dft": gd,
            "err_mace": abs(gm - gd), "err_xtb": abs(gx - gd),
        })

    exit_rec = []
    for k in sorted(p1["exits"].keys()):
        fp = dft_dir / f"{k}.json"
        if not fp.exists():
            continue
        dj = json.loads(fp.read_text())
        if not dj.get("opt_converged") or dj.get("g_wb97mv_tol_eh") is None:
            continue
        gd = (float(dj["g_wb97mv_tol_eh"]) - g0_dft - g0_emn_dft) * H2K + CONC_1M
        if gd > 50.0:
            continue
        v = p1["exits"][k]
        gc = float(th["exit"][k]["g_corr_eh"]) if k in th["exit"] else float(
            np.mean([x["g_corr_eh"] for x in th["exit"].values()])
        )
        gm = (float(v["e_mace_ev"]) + (float(v["e_xtb_tol_eh"]) - float(v["e_xtb_gas_eh"])) + gc - g0_mace - g0_emn_mace) * H2K + CONC_1M
        gx = (float(v["e_xtb_tol_eh"]) + gc - g0_xtb - g0_emn_xtb) * H2K + CONC_1M
        exit_rec.append({
            "label": k, "state": s2i[v["state"]], "is_alpha": bool(v["is_alpha"]),
            "g_mace": gm, "g_xtb": gx, "g_dft": gd,
            "err_mace": abs(gm - gd), "err_xtb": abs(gx - gd),
        })

    n_ex, n_xt = len(ex_rec), len(exit_rec)
    n_tot = n_ex + n_xt

    # True full-DFT network
    p0_unif = np.full(len(states), 1.0 / len(states))
    p0_50 = np.zeros(len(states))
    p0_50[s2i["C_0000"]] = 0.5
    p0_50[s2i["C_0001"]] = 0.5
    net_dft_unif = ConformerNetwork(
        len(states), p0_unif,
        tuple(ExchangeEdge(r["u"], r["v"], r["g_dft"], r["label"]) for r in ex_rec),
        tuple(ChemicalExit(r["state"], r["g_dft"], r["is_alpha"], r["label"]) for r in exit_rec),
        state_labels=tuple(states),
    )
    sol_dft = solve_network(net_dft_unif, compute_r_eff=False)
    q_dft_50 = float(p0_50 @ sol_dft.q_states)
    q_dft_unif = float(p0_unif @ sol_dft.q_states)
    m_dft = float(np.max(sol_dft.q_states) - np.min(sol_dft.q_states))

    # Surrogate parity (xTB-geometry prospective MACE+ALPB vs full-DFT)
    errs_mace_ex = [r["err_mace"] for r in ex_rec]
    errs_mace_xt = [r["err_mace"] for r in exit_rec]
    errs_mace_all = errs_mace_ex + errs_mace_xt
    errs_xtb_all = [r["err_xtb"] for r in ex_rec] + [r["err_xtb"] for r in exit_rec]

    # Surrogate baseline selectivity
    net_sur = ConformerNetwork(
        len(states), p0_unif,
        tuple(ExchangeEdge(r["u"], r["v"], r["g_mace"], r["label"]) for r in ex_rec),
        tuple(ChemicalExit(r["state"], r["g_mace"], r["is_alpha"], r["label"]) for r in exit_rec),
        state_labels=tuple(states),
    )
    sol_sur = solve_network(net_sur, compute_r_eff=False)

    # Also test same-geometry MACE if bw-kb-w12-mace16 already wrote mace_scores_dft_geom.json
    same_geom_path = dft_dir / "mace_scores_dft_geom.json"
    same_geom_available = same_geom_path.exists()

    def run_adaptive(p0_vec: np.ndarray, ranker: str, pin_budget: float,
                     use_dual_adaptive: bool = True, de0: float = 2.5, dx0: float = 2.5,
                     tol: float = 0.02, max_steps: int = 40) -> dict:
        g_e = [r["g_mace"] for r in ex_rec]
        g_x = [r["g_mace"] for r in exit_rec]
        g_e_x = [r["g_xtb"] for r in ex_rec]
        g_x_x = [r["g_xtb"] for r in exit_rec]
        t_e = [r["g_dft"] for r in ex_rec]
        t_x = [r["g_dft"] for r in exit_rec]

        if use_dual_adaptive:
            de = [min(12.0, max(de0, 1.15 * abs(g_e[i] - g_e_x[i]))) for i in range(n_ex)]
            dx = [min(12.0, max(dx0, 1.15 * abs(g_x[i] - g_x_x[i]))) for i in range(n_xt)]
        else:
            de = [de0] * n_ex
            dx = [dx0] * n_xt

        ref_e: set[int] = set()
        ref_x: set[int] = set()
        max_obs_err = 0.0
        t0 = time.perf_counter()
        certified = False
        q_true = float(p0_vec @ sol_dft.q_states)
        b_last = None
        q_est = 0.0

        for step in range(max_steps + 1):
            edges = tuple(ExchangeEdge(ex_rec[i]["u"], ex_rec[i]["v"], g_e[i], ex_rec[i]["label"]) for i in range(n_ex))
            exits = tuple(ChemicalExit(exit_rec[i]["state"], g_x[i], exit_rec[i]["is_alpha"], exit_rec[i]["label"]) for i in range(n_xt))
            net = ConformerNetwork(len(states), p0_vec, edges, exits, state_labels=tuple(states))
            sol = solve_network(net, compute_r_eff=False)
            q_est = float(sol.q_alpha)

            lo_e = [g_e[i] if i in ref_e else g_e[i] - de[i] for i in range(n_ex)]
            hi_e = [g_e[i] if i in ref_e else g_e[i] + de[i] for i in range(n_ex)]
            lo_x = [g_x[i] if i in ref_x else g_x[i] - dx[i] for i in range(n_xt)]
            hi_x = [g_x[i] if i in ref_x else g_x[i] + dx[i] for i in range(n_xt)]

            b = box_uncertainty_bound(
                net, lo_e, hi_e, exit_lower=lo_x, exit_upper=hi_x,
                max_bnb_nodes=120, pin_budget=pin_budget, target_width=tol,
            )
            b_last = b
            if b.width <= tol:
                certified = True
                break
            if step == max_steps or len(ref_e) + len(ref_x) >= n_tot:
                break

            # Select next unrefined parameter
            if ranker == "kinbound_fps":
                scores = []
                for i in range(n_ex):
                    if i in ref_e:
                        continue
                    # Finite-perturbation score at +/- de[i]
                    e_lo = list(edges)
                    e_lo[i] = ExchangeEdge(ex_rec[i]["u"], ex_rec[i]["v"], g_e[i] - de[i], ex_rec[i]["label"])
                    e_hi = list(edges)
                    e_hi[i] = ExchangeEdge(ex_rec[i]["u"], ex_rec[i]["v"], g_e[i] + de[i], ex_rec[i]["label"])
                    q1 = solve_network(ConformerNetwork(len(states), p0_vec, tuple(e_lo), exits), compute_r_eff=False).q_alpha
                    q2 = solve_network(ConformerNetwork(len(states), p0_vec, tuple(e_hi), exits), compute_r_eff=False).q_alpha
                    scores.append((abs(q2 - q1), "e", i))
                for i in range(n_xt):
                    if i in ref_x:
                        continue
                    x_lo = list(exits)
                    x_lo[i] = ChemicalExit(exit_rec[i]["state"], g_x[i] - dx[i], exit_rec[i]["is_alpha"], exit_rec[i]["label"])
                    x_hi = list(exits)
                    x_hi[i] = ChemicalExit(exit_rec[i]["state"], g_x[i] + dx[i], exit_rec[i]["is_alpha"], exit_rec[i]["label"])
                    q1 = solve_network(ConformerNetwork(len(states), p0_vec, edges, tuple(x_lo)), compute_r_eff=False).q_alpha
                    q2 = solve_network(ConformerNetwork(len(states), p0_vec, edges, tuple(x_hi)), compute_r_eff=False).q_alpha
                    scores.append((abs(q2 - q1), "x", i))
                scores.sort(key=lambda z: -z[0])
                _, kind, idx = scores[0]
            elif ranker == "local_adjoint":
                scores = []
                for i in range(n_ex):
                    if i not in ref_e:
                        scores.append((abs(sol.dq_dg[i]) * de[i], "e", i))
                for i in range(n_xt):
                    if i not in ref_x:
                        scores.append((abs(sol.dq_dg_exits[i]) * dx[i], "x", i))
                scores.sort(key=lambda z: -z[0])
                _, kind, idx = scores[0]
            elif ranker == "morris":
                u_e = [i for i in range(n_ex) if i not in ref_e]
                u_x = [i for i in range(n_xt) if i not in ref_x]
                mscores = _morris_scores(
                    net, np.asarray(lo_e), np.asarray(hi_e), u_e,
                    n_trajectories=16, seed=42 + step,
                    g_exits=np.asarray(g_x), exit_lower=np.asarray(lo_x), exit_upper=np.asarray(hi_x),
                    unrefined_exits=u_x,
                )
                scores = [
                    (float(v), "e" if k[0] == "edge" else "x", int(k[1]))
                    for k, v in mscores.items()
                ]
                scores.sort(key=lambda z: -z[0])
                _, kind, idx = scores[0]
            else:
                raise ValueError(ranker)

            if kind == "e":
                err = abs(g_e[idx] - t_e[idx])
                g_e[idx] = t_e[idx]
                ref_e.add(idx)
            else:
                err = abs(g_x[idx] - t_x[idx])
                g_x[idx] = t_x[idx]
                ref_x.add(idx)

            if use_dual_adaptive and err > max_obs_err:
                max_obs_err = err
                infl = min(12.0, 1.5 * max_obs_err)
                for j in range(n_ex):
                    if j not in ref_e:
                        de[j] = max(de[j], infl)
                for j in range(n_xt):
                    if j not in ref_x:
                        dx[j] = max(dx[j], infl)

        # Coverage audit at stopping
        unrefined_covered = all(
            (g_e[i] - de[i] <= t_e[i] <= g_e[i] + de[i]) for i in range(n_ex) if i not in ref_e
        ) and all(
            (g_x[i] - dx[i] <= t_x[i] <= g_x[i] + dx[i]) for i in range(n_xt) if i not in ref_x
        )
        enclosed = bool(b_last.q_min - 1e-9 <= q_true <= b_last.q_max + 1e-9)
        return {
            "ranker": ranker,
            "pin_budget": pin_budget,
            "n_queries": len(ref_e) + len(ref_x),
            "n_total": n_tot,
            "savings_pct": round(100.0 * (1.0 - (len(ref_e) + len(ref_x)) / n_tot), 1),
            "n_ex_queried": len(ref_e),
            "n_xt_queried": len(ref_x),
            "certified": certified,
            "q_est_pct": round(100.0 * q_est, 2),
            "q_dft_pct": round(100.0 * q_true, 2),
            "abs_err_pp": round(100.0 * abs(q_est - q_true), 3),
            "outer_interval_pct": [round(100.0 * b_last.q_min, 2), round(100.0 * b_last.q_max, 2)],
            "outer_width_pp": round(100.0 * b_last.width, 2),
            "bnb_nodes_at_stop": int(b_last.bnb_nodes),
            "stop_param_covered": unrefined_covered,
            "ref_enclosed": enclosed,
            "major_product_alpha_certified": bool(b_last.q_min > 0.5),
            "wall_sec": round(time.perf_counter() - t0, 3),
            "queried_labels": [ex_rec[i]["label"] for i in sorted(ref_e)] + [exit_rec[i]["label"] for i in sorted(ref_x)],
        }

    print("  [MC8] Running exact 58-TS p0_50 & p0_unif (static ±2.5 kcal/mol & dual+online)...", flush=True)
    methods_static25_50 = {}
    for label, rnk, pb in [
        ("KinBound_FPS", "kinbound_fps", 0.005),
        ("NoPinning_BnB", "kinbound_fps", 0.0),
        ("Morris_Certified", "morris", 0.005),
        ("LocalAdjoint_Certified", "local_adjoint", 0.005),
    ]:
        res_m = run_adaptive(p0_50, rnk, pb, False, 2.5, 2.5, max_steps=35)
        methods_static25_50[label] = res_m
        print(f"    static25 p0_50 {label}: k={res_m['n_queries']}/{n_tot}, cert={res_m['certified']}, err={res_m['abs_err_pp']} pp, W={res_m['outer_width_pp']} pp, alpha_cert={res_m['major_product_alpha_certified']}", flush=True)

    methods_p0_50 = {
        "KinBound_FPS_dual": run_adaptive(p0_50, "kinbound_fps", 0.005, True, max_steps=25),
    }
    methods_p0_unif = {
        "KinBound_FPS_static25": run_adaptive(p0_unif, "kinbound_fps", 0.005, False, 2.5, 2.5, max_steps=35),
    }
    methods_static25 = methods_static25_50

    return {
        "n_states": len(states),
        "n_ex": n_ex,
        "n_xt": n_xt,
        "n_tot": n_tot,
        "same_geom_mace_available": same_geom_available,
        "dft_reference": {
            "q_50_pct": round(100.0 * q_dft_50, 2),
            "q_unif_pct": round(100.0 * q_dft_unif, 2),
            "m_dft_pp": round(100.0 * m_dft, 2),
            "i_dft_pct": [round(100.0 * float(np.min(sol_dft.q_states)), 2), round(100.0 * float(np.max(sol_dft.q_states)), 2)],
        },
        "prospective_surrogate_parity": {
            "mace_alpb_mae_all_kcal": round(float(np.mean(errs_mace_all)), 2),
            "mace_alpb_mae_ex_kcal": round(float(np.mean(errs_mace_ex)), 2),
            "mace_alpb_mae_xt_kcal": round(float(np.mean(errs_mace_xt)), 2),
            "mace_alpb_max_err_kcal": round(float(np.max(errs_mace_all)), 2),
            "xtb_mae_all_kcal": round(float(np.mean(errs_xtb_all)), 2),
            "surrogate_q_50_pct": round(100.0 * float(p0_50 @ sol_sur.q_states), 2),
            "surrogate_q_unif_pct": round(100.0 * float(p0_unif @ sol_sur.q_states), 2),
            "surrogate_m_pp": round(100.0 * float(np.max(sol_sur.q_states) - np.min(sol_sur.q_states)), 2),
        },
        "methods_p0_50_dual_adaptive": methods_p0_50,
        "methods_p0_unif_dual_adaptive": methods_p0_unif,
        "methods_static25": methods_static25,
    }


def run_mc6_risk_coverage_cost_audit() -> dict:
    """Compare calibration strategies (Static LOSO, Split-Conformal alpha=0.10/0.05,
    Online Residual Inflation, Dual-Surrogate Consensus, and Combined Dual+Online)
    across the 6 curated 1 M real molecular networks (91 TSs, 375.65 h)."""
    from benchmarks import run_real_systems as erc

    eval_data = json.loads((ROOT / "data" / "curated_networks" / "clean_real_systems_evaluation.json").read_text())
    audit_rows = eval_data["surrogate_audit"]["rows"]
    mace_all = json.loads((ROOT / "data" / "curated_networks" / "real_systems_mace_sp.json").read_text())
    manifest = json.loads((ROOT / "data" / "curated_networks" / "curated_network_manifest.json").read_text())

    built_6 = [
        erc._build_from_manifest("pph3_lu", manifest, mace_all, "s_trans", electrophile="fumaronitrile", conc_M=1.0),
        erc._build_from_manifest("claisen", manifest, mace_all, "E_init"),
        erc._build_from_manifest("proline", manifest, mace_all, "Z_init", proline_unified_16exit=True),
        erc._build_from_manifest("hayashi", manifest, mace_all, "Z_init"),
        erc._build_from_manifest("moc_imdaf", manifest, mace_all, "P_atrop"),
        erc._build_from_manifest("germacrene", manifest, mace_all, "ctrl"),
    ]

    def split_conformal_delta(held_out: str, kind: str, alpha: float) -> float:
        base_sys = "pph3_lu" if held_out.startswith("pph3_lu") else held_out
        errs = sorted(
            abs(r["err_mace_alpb"]) for r in audit_rows
            if r["system"] != base_sys and r["kind"] == kind and r["err_mace_alpb"] is not None
        )
        n = len(errs)
        k = min(n, int(math.ceil((n + 1) * (1.0 - alpha))))
        return round(float(errs[k - 1]), 2)

    strategies = [
        "static_loso",
        "split_conformal_a10",
        "split_conformal_a05",
        "online_inflation",
        "dual_surrogate",
        "dual_plus_online",
    ]
    out_summary = {}
    for strat in strategies:
        tot_q = 0
        tot_p = 0
        tot_h_all = 0.0
        tot_h_used = 0.0
        n_init_cov = 0
        n_stop_cov = 0
        n_ref_enc = 0
        n_viol = 0
        max_err_pp = 0.0
        mean_de_list = []
        mean_dx_list = []
        per_sys = []

        for bsys in built_6:
            sys_name = bsys["system"]
            net = bsys["network"]
            g_e_true = net.edge_barriers()
            g_x_true = net.exit_barriers()
            g_e_m = np.array([d["dg_mace_alpb"] for d in bsys["edge_surr"]], dtype=float)
            g_x_m = np.array([d["dg_mace_alpb"] for d in bsys["exit_surr"]], dtype=float)
            g_e_x = np.array([d["dg_xtb"] for d in bsys["edge_surr"]], dtype=float)
            g_x_x = np.array([d["dg_xtb"] for d in bsys["exit_surr"]], dtype=float)
            c_e = np.array([float(d.get("cost_h", 1.0)) for d in bsys["edge_surr"]], dtype=float)
            c_x = np.array([float(d.get("cost_h", 1.0)) for d in bsys["exit_surr"]], dtype=float)
            conf_h = float(bsys.get("conformer_hours", 0.0))

            if strat == "static_loso":
                de0 = erc._loso_delta(audit_rows, sys_name, "exchange", "err_mace_alpb")
                dx0 = erc._loso_delta(audit_rows, sys_name, "exit", "err_mace_alpb")
                de = np.full(len(g_e_m), de0)
                dx = np.full(len(g_x_m), dx0)
                online = False
            elif strat == "split_conformal_a10":
                de0 = split_conformal_delta(sys_name, "exchange", 0.10)
                dx0 = split_conformal_delta(sys_name, "exit", 0.10)
                de = np.full(len(g_e_m), de0)
                dx = np.full(len(g_x_m), dx0)
                online = False
            elif strat == "split_conformal_a05":
                de0 = split_conformal_delta(sys_name, "exchange", 0.05)
                dx0 = split_conformal_delta(sys_name, "exit", 0.05)
                de = np.full(len(g_e_m), de0)
                dx = np.full(len(g_x_m), dx0)
                online = False
            elif strat == "online_inflation":
                de0 = erc._loso_delta(audit_rows, sys_name, "exchange", "err_mace_alpb")
                dx0 = erc._loso_delta(audit_rows, sys_name, "exit", "err_mace_alpb")
                de = np.full(len(g_e_m), de0)
                dx = np.full(len(g_x_m), dx0)
                online = True
            elif strat == "dual_surrogate":
                de0 = erc._loso_delta(audit_rows, sys_name, "exchange", "err_mace_alpb")
                dx0 = erc._loso_delta(audit_rows, sys_name, "exit", "err_mace_alpb")
                de = np.minimum(12.0, np.maximum(de0, 1.15 * np.abs(g_e_m - g_e_x)))
                dx = np.minimum(12.0, np.maximum(dx0, 1.15 * np.abs(g_x_m - g_x_x)))
                online = False
            elif strat == "dual_plus_online":
                de0 = erc._loso_delta(audit_rows, sys_name, "exchange", "err_mace_alpb")
                dx0 = erc._loso_delta(audit_rows, sys_name, "exit", "err_mace_alpb")
                de = np.minimum(12.0, np.maximum(de0, 1.15 * np.abs(g_e_m - g_e_x)))
                dx = np.minimum(12.0, np.maximum(dx0, 1.15 * np.abs(g_x_m - g_x_x)))
                online = True

            mean_de_list.extend(de.tolist())
            mean_dx_list.extend(dx.tolist())
            init_cov = bool(
                np.all(g_e_m - de <= g_e_true + 1e-12) and np.all(g_e_true <= g_e_m + de + 1e-12)
                and np.all(g_x_m - dx <= g_x_true + 1e-12) and np.all(g_x_true <= g_x_m + dx + 1e-12)
            )
            q_true = float(solve_network(net, compute_r_eff=False).q_alpha)

            ge = g_e_m.copy()
            gx = g_x_m.copy()
            de_cur = de.copy()
            dx_cur = dx.copy()
            ref_e, ref_x = set(), set()
            max_obs = 0.0
            while True:
                edges_c = tuple(ExchangeEdge(net.edges[i].u, net.edges[i].v, float(ge[i]), net.edges[i].label, net.edges[i].degeneracy) for i in range(net.n_edges))
                exits_c = tuple(ChemicalExit(net.exits[i].state, float(gx[i]), net.exits[i].is_target, net.exits[i].label, net.exits[i].degeneracy) for i in range(net.n_exits))
                nc = ConformerNetwork(net.n_states, net.p0, edges_c, exits_c, net.temperature, net.name, net.state_labels)
                sol_c = solve_network(nc, compute_r_eff=False)
                lo_e = np.array([ge[i] if i in ref_e else ge[i] - de_cur[i] for i in range(net.n_edges)])
                hi_e = np.array([ge[i] if i in ref_e else ge[i] + de_cur[i] for i in range(net.n_edges)])
                lo_x = np.array([gx[i] if i in ref_x else gx[i] - dx_cur[i] for i in range(net.n_exits)])
                hi_x = np.array([gx[i] if i in ref_x else gx[i] + dx_cur[i] for i in range(net.n_exits)])
                b = box_uncertainty_bound(nc, lo_e, hi_e, exit_lower=lo_x, exit_upper=hi_x, target_width=0.02)
                if b.width <= 0.02 or (len(ref_e) + len(ref_x) == net.n_edges + net.n_exits):
                    break
                best = (-1.0, "e", 0)
                for i in range(net.n_edges):
                    if i in ref_e:
                        continue
                    el1 = list(edges_c); el1[i] = ExchangeEdge(net.edges[i].u, net.edges[i].v, float(lo_e[i]), net.edges[i].label, net.edges[i].degeneracy)
                    el2 = list(edges_c); el2[i] = ExchangeEdge(net.edges[i].u, net.edges[i].v, float(hi_e[i]), net.edges[i].label, net.edges[i].degeneracy)
                    sc = abs(solve_network(ConformerNetwork(net.n_states, net.p0, tuple(el2), exits_c, net.temperature), compute_r_eff=False).q_alpha
                             - solve_network(ConformerNetwork(net.n_states, net.p0, tuple(el1), exits_c, net.temperature), compute_r_eff=False).q_alpha)
                    if sc > best[0]:
                        best = (sc, "e", i)
                for i in range(net.n_exits):
                    if i in ref_x:
                        continue
                    xl1 = list(exits_c); xl1[i] = ChemicalExit(net.exits[i].state, float(lo_x[i]), net.exits[i].is_target, net.exits[i].label, net.exits[i].degeneracy)
                    xl2 = list(exits_c); xl2[i] = ChemicalExit(net.exits[i].state, float(hi_x[i]), net.exits[i].is_target, net.exits[i].label, net.exits[i].degeneracy)
                    sc = abs(solve_network(ConformerNetwork(net.n_states, net.p0, edges_c, tuple(xl2), net.temperature), compute_r_eff=False).q_alpha
                             - solve_network(ConformerNetwork(net.n_states, net.p0, edges_c, tuple(xl1), net.temperature), compute_r_eff=False).q_alpha)
                    if sc > best[0]:
                        best = (sc, "x", i)
                _, kind, idx = best
                if kind == "e":
                    obs = abs(ge[idx] - g_e_true[idx])
                    ge[idx] = g_e_true[idx]
                    ref_e.add(idx)
                else:
                    obs = abs(gx[idx] - g_x_true[idx])
                    gx[idx] = g_x_true[idx]
                    ref_x.add(idx)
                if online and obs > max_obs:
                    max_obs = obs
                    infl = min(12.0, 1.5 * max_obs)
                    for j in range(net.n_edges):
                        if j not in ref_e:
                            de_cur[j] = max(de_cur[j], infl)
                    for j in range(net.n_exits):
                        if j not in ref_x:
                            dx_cur[j] = max(dx_cur[j], infl)

            stop_cov = all(lo_e[i] <= g_e_true[i] + 1e-12 and g_e_true[i] <= hi_e[i] + 1e-12 for i in range(net.n_edges) if i not in ref_e) and all(
                lo_x[i] <= g_x_true[i] + 1e-12 and g_x_true[i] <= hi_x[i] + 1e-12 for i in range(net.n_exits) if i not in ref_x
            )
            enc = bool(b.q_min - 1e-9 <= q_true <= b.q_max + 1e-9)
            err_pp = 100.0 * abs(sol_c.q_alpha - q_true)
            h_all = conf_h + float(np.sum(c_e) + np.sum(c_x))
            h_used = conf_h + float(sum(c_e[i] for i in ref_e) + sum(c_x[i] for i in ref_x))

            tot_q += len(ref_e) + len(ref_x)
            tot_p += net.n_edges + net.n_exits
            tot_h_all += h_all
            tot_h_used += h_used
            n_init_cov += int(init_cov)
            n_stop_cov += int(stop_cov)
            n_ref_enc += int(enc)
            n_viol += int(err_pp > 2.0)
            max_err_pp = max(max_err_pp, err_pp)
            per_sys.append({"system": sys_name, "k": len(ref_e) + len(ref_x), "n": net.n_edges + net.n_exits,
                            "err_pp": round(err_pp, 3), "S": stop_cov, "Q": enc})

        out_summary[strat] = {
            "mean_delta_ex_kcal": round(float(np.mean(mean_de_list)), 2),
            "mean_delta_xt_kcal": round(float(np.mean(mean_dx_list)), 2),
            "init_cov_n_of_6": n_init_cov,
            "stop_cov_n_of_6": n_stop_cov,
            "ref_enc_n_of_6": n_ref_enc,
            "viol_gt_2pp": n_viol,
            "max_err_pp": round(max_err_pp, 3),
            "total_queries": tot_q,
            "total_params": tot_p,
            "ts_savings_pct": round(100.0 * (1.0 - tot_q / tot_p), 1),
            "hours_saved_pct": round(100.0 * (1.0 - tot_h_used / tot_h_all), 1),
            "per_sys": per_sys,
        }
        print(f"  [MC6] {strat}: I={n_init_cov}/6, S={n_stop_cov}/6, Q={n_ref_enc}/6, viol={n_viol}, max={max_err_pp:.2f} pp, k={tot_q}/{tot_p}, saved={out_summary[strat]['hours_saved_pct']}%", flush=True)
    return out_summary


if __name__ == "__main__":
    mc8 = run_mc8_16state_full_dft_benchmark()
    print("=== MC8 16-STATE 58-TS FULL-DFT BENCHMARK ===")
    print(json.dumps(mc8, indent=2))
    mc6 = run_mc6_risk_coverage_cost_audit()
    print("\n=== MC6 CHECK ===")
    print(json.dumps(mc6, indent=2))
    out = RES / "wave12_mc6_mc8_analysis.json"
    out.write_text(json.dumps({"mc8": mc8, "mc6_check": mc6}, indent=2))
    print(f"Saved {out}")
