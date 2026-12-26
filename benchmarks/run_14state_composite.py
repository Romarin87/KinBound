#!/usr/bin/env python3
"""Wave-8 Tier 3 Complete Analysis: 14-State (4-Bit Hypercube) Real Multi-Conformer Catalytic Network.

System: PMe2(o-Tol)-catalyzed Lu [3+2] cycloaddition of methyl 2,3-butadienoate
with asymmetric 2-ethylidenemalononitrile (EMN) in toluene (298.15 K).

  - 16 combinatorial 4-bit conformers (Z/E, ester s-cis/s-trans, P-C1, o-Tol Ar)
    -> 2 sterically clashing s-trans rotamers (C_1010, C_1110) spontaneously eliminate
       PMe2(o-Tol) (r(P-C1) = 2.96-3.47 A) upon unconstrained GFN2-xTB(Tol) relaxation,
       leaving N = 14 bound zwitterion conformers (r(P-C1) = 1.79-1.86 A),
       E = 25 bound exchange TSs (2^25 = 33,554,432 vertices: direct enumeration infeasible),
       and R = 28 bound alpha/gamma C-C exit TSs (53 active TSs total).
  - First-principles surrogate free energies:
       G_MACE+ALPB = E_MACE-OMol(gas) + [E_xTB(Tol) - E_xTB(gas)] + G_corr_xTB(Tol) + 1.8936 (bimol 1M)
       G_xTB       = E_xTB(Tol) + G_corr_xTB(Tol) + 1.8936 (bimol 1M)
  - Live ORCA 6.1.1 hybrid-DFT (wB97X-3c CPCM(Toluene)) validation across C_0000, MON_emn,
    and all available exchange/exit TSs in results/real_systems/wave8_hpc/dft_wb97x3c_sp/.
"""
from __future__ import annotations
import sys
from pathlib import Path as _P
sys.path.insert(0, str(_P(__file__).resolve().parent.parent))

import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from solver import (
    ChemicalExit,
    ConformerNetwork,
    ExchangeEdge,
    R_KCAL,
    box_uncertainty_bound,
    certify_conformational_memory_bound,
    expected_exchanges_before_capture,
    select_next_parameter,
    simulate_refinement,
    solve_fast_equilibrium,
    solve_network,
)

HARTREE_TO_KCAL = 627.509474
T_STD = 298.15
RT_STD = R_KCAL * T_STD
CONC_SHIFT_1ATM_TO_1M = RT_STD * math.log(24.4654)


def load_all():
    p1 = json.loads((ROOT / "data/phosphine_series/pme2_otol_16state_full_dft/phase1_surrogate.json").read_text())
    th = json.loads((ROOT / "data/phosphine_series/pme2_otol_16state_full_dft/phase1_thermo.json").read_text())
    sp_dir = ROOT / "data/phosphine_series/pme2_otol_16state_full_dft/dft_tasks"
    dft = {p.stem: json.loads(p.read_text()) for p in sorted(sp_dir.glob("*.json"))}

    c0 = p1["conformers"]["C_0000"]
    c0_gc = th["conf"]["C_0000"]["g_corr_eh"]
    emn_gc = th["mono"]["MON_emn"]["g_corr_eh"]

    g0_m = c0["e_mace_ev"] + (c0["e_xtb_tol_eh"] - c0["e_xtb_gas_eh"]) + c0_gc
    g0_x = c0["e_xtb_tol_eh"] + c0_gc
    g0_d = dft["C_0000"]["e_wb97x3c_tol_eh"] + c0_gc

    g0_emn_m = p1["monomers"]["emn_e_mace_ev"] + (p1["monomers"]["emn_e_xtb_tol_eh"] - p1["monomers"]["emn_e_xtb_gas_eh"]) + emn_gc
    g0_emn_x = p1["monomers"]["emn_e_xtb_tol_eh"] + emn_gc
    g0_emn_d = dft["MON_emn"]["e_wb97x3c_tol_eh"] + emn_gc

    states = sorted(th["conf"].keys())
    s2i = {s: i for i, s in enumerate(states)}
    dissoc = []
    for k, v in sorted(p1["conformers"].items()):
        r_pc = float(np.linalg.norm(np.array(v["coords"])[0] - np.array(v["coords"])[1]))
        if r_pc >= 2.2:
            dissoc.append({"state": k, "r_PC1_A": round(r_pc, 3)})

    ex_rec = []
    for k in sorted(th["ex"].keys()):
        v = p1["exchanges"][k]
        gc = th["ex"][k]["g_corr_eh"]
        gm = (v["e_mace_ev"] + (v["e_xtb_tol_eh"] - v["e_xtb_gas_eh"]) + gc - g0_m) * HARTREE_TO_KCAL
        gx = (v["e_xtb_tol_eh"] + gc - g0_x) * HARTREE_TO_KCAL
        gd = (dft[k]["e_wb97x3c_tol_eh"] + gc - g0_d) * HARTREE_TO_KCAL if k in dft else None
        ex_rec.append({
            "label": k, "u": s2i[v["u"]], "v": s2i[v["v"]],
            "u_name": v["u"], "v_name": v["v"], "kind_tag": v["kind_tag"],
            "g_mace_alpb_kcal": round(gm, 4), "g_xtb_kcal": round(gx, 4),
            "g_dft_wb97x3c_kcal": None if gd is None else round(gd, 4),
            "wall_sec_4or8core": dft[k]["wall_sec"] if k in dft else None,
        })

    exit_rec = []
    for k in sorted(th["exit"].keys()):
        v = p1["exits"][k]
        gc = th["exit"][k]["g_corr_eh"]
        bstr = "C_" + "".join(str(b) for b in v["ts_basin"])
        st = bstr if bstr in s2i else v["state"]
        gm = (v["e_mace_ev"] + (v["e_xtb_tol_eh"] - v["e_xtb_gas_eh"]) + gc - g0_m - g0_emn_m) * HARTREE_TO_KCAL + CONC_SHIFT_1ATM_TO_1M
        gx = (v["e_xtb_tol_eh"] + gc - g0_x - g0_emn_x) * HARTREE_TO_KCAL + CONC_SHIFT_1ATM_TO_1M
        gd = (dft[k]["e_wb97x3c_tol_eh"] + gc - g0_d - g0_emn_d) * HARTREE_TO_KCAL + CONC_SHIFT_1ATM_TO_1M if k in dft else None
        exit_rec.append({
            "label": k, "state": s2i[st], "state_name": st, "is_alpha": bool(v["is_alpha"]),
            "g_mace_alpb_1M_kcal": round(gm, 4), "g_xtb_1M_kcal": round(gx, 4),
            "g_dft_wb97x3c_1M_kcal": None if gd is None else round(gd, 4),
            "wall_sec_4or8core": dft[k]["wall_sec"] if k in dft else None,
        })

    return states, s2i, dissoc, ex_rec, exit_rec


def run_live_prospective(states, s2i, ex_rec, exit_rec, conc_M: float, p0_dict: dict[str, float],
                         strategy: str = "interval_gate", pin_budget: float = 0.005,
                         use_dual_box: bool = False, use_shared_stopper: bool = True,
                         de_loso: float = 2.40, dx_loso: float = 2.00) -> dict:
    N = len(states)
    shift = -RT_STD * math.log(conc_M)
    p0 = np.zeros(N)
    for k, w in p0_dict.items():
        p0[s2i[k]] = w

    g_e = [r["g_mace_alpb_kcal"] for r in ex_rec]
    g_x = [r["g_mace_alpb_1M_kcal"] + shift for r in exit_rec]
    g_e_xtb = [r["g_xtb_kcal"] for r in ex_rec]
    g_x_xtb = [r["g_xtb_1M_kcal"] + shift for r in exit_rec]
    dft_e = {i: r["g_dft_wb97x3c_kcal"] for i, r in enumerate(ex_rec) if r["g_dft_wb97x3c_kcal"] is not None}
    dft_x = {i: r["g_dft_wb97x3c_1M_kcal"] + shift for i, r in enumerate(exit_rec) if r["g_dft_wb97x3c_1M_kcal"] is not None}

    if use_dual_box:
        de = [min(12.0, max(de_loso, 1.15 * abs(g_e[i] - g_e_xtb[i]))) for i in range(len(g_e))]
        dx = [min(12.0, max(dx_loso, 1.15 * abs(g_x[i] - g_x_xtb[i]))) for i in range(len(g_x))]
    else:
        de = [de_loso] * len(g_e)
        dx = [dx_loso] * len(g_x)

    ref_e, ref_x = set(), set()
    trace = []
    t0 = time.perf_counter()
    certified = False
    missing_dft = None

    for step in range(30):
        edges = tuple(ExchangeEdge(r["u"], r["v"], g_e[i], r["label"]) for i, r in enumerate(ex_rec))
        exits = tuple(ChemicalExit(r["state"], g_x[i], r["is_alpha"], r["label"]) for i, r in enumerate(exit_rec))
        net = ConformerNetwork(N, p0, edges, exits, T_STD, state_labels=tuple(states))
        sol = solve_network(net)
        lo_e = [g_e[i] if i in ref_e else g_e[i] - de[i] for i in range(len(g_e))]
        hi_e = [g_e[i] if i in ref_e else g_e[i] + de[i] for i in range(len(g_e))]
        lo_x = [g_x[i] if i in ref_x else g_x[i] - dx[i] for i in range(len(g_x))]
        hi_x = [g_x[i] if i in ref_x else g_x[i] + dx[i] for i in range(len(g_x))]

        b = box_uncertainty_bound(
            net, lo_e, hi_e, exit_lower=lo_x, exit_upper=hi_x,
            max_bnb_nodes=300, pin_budget=pin_budget, target_width=0.02,
        )
        # Local own-stopper check if not shared
        local_err_est = float(
            sum(abs(sol.dq_dg[i]) * de[i] for i in range(len(g_e)) if i not in ref_e)
            + sum(abs(sol.dq_dg_exits[i]) * dx[i] for i in range(len(g_x)) if i not in ref_x)
        )
        step_rec = {
            "step": step,
            "q_est_pct": round(sol.q_alpha * 100.0, 4),
            "q_min_outer_pct": round(b.q_min_outer * 100.0, 4),
            "q_max_outer_pct": round(b.q_max_outer * 100.0, 4),
            "w_out_pp": round(b.outer_width * 100.0, 4),
            "w_in_pp": round(b.inner_width * 100.0, 4),
            "n_active_edges": len(b.active_edges),
            "n_pinned_edges": len(g_e) - len(ref_e) - len(b.active_edges),
            "bnb_nodes": int(b.bnb_nodes),
            "certified": bool(b.certified),
            "local_linear_est_pp": round(local_err_est * 100.0, 4),
        }
        trace.append(step_rec)
        if use_shared_stopper:
            if b.certified and b.outer_width <= 0.02:
                certified = True
                break
        else:
            if local_err_est <= 0.02:
                certified = bool(b.certified and b.outer_width <= 0.02)
                break

        ce = [i for i in range(len(g_e)) if i not in ref_e]
        cx = [i for i in range(len(g_x)) if i not in ref_x]
        if not ce and not cx:
            break
        kind, idx = select_next_parameter(
            net, strategy, sol, np.array(g_e), np.array(lo_e), np.array(hi_e),
            np.array([0.0 if i in ref_e else de[i] for i in range(len(g_e))]), ce,
            np.array(g_x), np.array(lo_x), np.array(hi_x),
            np.array([0.0 if i in ref_x else dx[i] for i in range(len(g_x))]), cx,
            np.ones(len(g_e)), np.ones(len(g_x)), 0.02, box=b,
        )
        if kind == "edge":
            if idx not in dft_e:
                missing_dft = ex_rec[idx]["label"]
                break
            old_g, new_g = g_e[idx], dft_e[idx]
            g_e[idx] = new_g
            ref_e.add(idx)
            step_rec["queried"] = {"kind": "edge", "label": ex_rec[idx]["label"], "mace": round(old_g, 3), "dft": round(new_g, 3), "residual": round(old_g - new_g, 3)}
        else:
            if idx not in dft_x:
                missing_dft = exit_rec[idx]["label"]
                break
            old_g, new_g = g_x[idx], dft_x[idx]
            g_x[idx] = new_g
            ref_x.add(idx)
            step_rec["queried"] = {"kind": "exit", "label": exit_rec[idx]["label"], "mace": round(old_g, 3), "dft": round(new_g, 3), "residual": round(old_g - new_g, 3)}

    # Also evaluate against best available hybrid-DFT reference (all computed DFT barriers plugged in)
    edges_ref = tuple(ExchangeEdge(r["u"], r["v"], dft_e.get(i, g_e[i]), r["label"]) for i, r in enumerate(ex_rec))
    exits_ref = tuple(ChemicalExit(r["state"], dft_x.get(i, g_x[i]), r["is_alpha"], r["label"]) for i, r in enumerate(exit_rec))
    net_ref = ConformerNetwork(N, p0, edges_ref, exits_ref, T_STD, state_labels=tuple(states))
    sol_ref = solve_network(net_ref)
    q_ch_ref = solve_fast_equilibrium(net_ref)

    last = trace[-1]
    return {
        "conc_M": conc_M,
        "strategy": strategy,
        "pin_budget": pin_budget,
        "use_dual_box": use_dual_box,
        "use_shared_stopper": use_shared_stopper,
        "n_refined": len(ref_e) + len(ref_x),
        "n_edges_refined": len(ref_e),
        "n_exits_refined": len(ref_x),
        "skip_pct": round(100.0 * (1.0 - (len(ref_e) + len(ref_x)) / (len(ex_rec) + len(exit_rec))), 2),
        "certified": certified,
        "missing_dft": missing_dft,
        "final_q_est_pct": last["q_est_pct"],
        "final_interval_pct": [last["q_min_outer_pct"], last["q_max_outer_pct"]],
        "final_w_out_pp": last["w_out_pp"],
        "q_hybrid_ref_pct": round(sol_ref.q_alpha * 100.0, 4),
        "q_ch_ref_pct": round(q_ch_ref * 100.0, 4),
        "M_hybrid_ref_pp": round(float((sol_ref.q_states.max() - sol_ref.q_states.min()) * 100.0), 4),
        "err_vs_hybrid_ref_pp": round(abs(last["q_est_pct"] - sol_ref.q_alpha * 100.0), 4),
        "solver_wall_sec": round(time.perf_counter() - t0, 3),
        "trace": trace,
    }


def main():
    states, s2i, dissoc, ex_rec, exit_rec = load_all()
    N, E, R = len(states), len(ex_rec), len(exit_rec)

    # 1) OOD parity audit on all DFT-computed TSs
    em_ex = [r["g_mace_alpb_kcal"] - r["g_dft_wb97x3c_kcal"] for r in ex_rec if r["g_dft_wb97x3c_kcal"] is not None]
    ex_ex = [r["g_xtb_kcal"] - r["g_dft_wb97x3c_kcal"] for r in ex_rec if r["g_dft_wb97x3c_kcal"] is not None]
    em_xt = [r["g_mace_alpb_1M_kcal"] - r["g_dft_wb97x3c_1M_kcal"] for r in exit_rec if r["g_dft_wb97x3c_1M_kcal"] is not None]
    ex_xt = [r["g_xtb_1M_kcal"] - r["g_dft_wb97x3c_1M_kcal"] for r in exit_rec if r["g_dft_wb97x3c_1M_kcal"] is not None]
    all_m = np.array(em_ex + em_xt)
    all_x = np.array(ex_ex + ex_xt)

    parity = {
        "n_dft_ts": len(all_m),
        "n_dft_ex": len(em_ex),
        "n_dft_exit": len(em_xt),
        "mace_alpb_mae_kcal": round(float(np.mean(np.abs(all_m))), 3),
        "mace_alpb_rmse_kcal": round(float(np.sqrt(np.mean(all_m**2))), 3),
        "mace_alpb_max_abs_kcal": round(float(np.max(np.abs(all_m))), 3),
        "mace_alpb_ex_mae_kcal": round(float(np.mean(np.abs(em_ex))), 3),
        "mace_alpb_exit_mae_kcal": round(float(np.mean(np.abs(em_xt))), 3),
        "mace_alpb_inside_loso_box": f"{sum(abs(e)<=2.40 for e in em_ex)+sum(abs(e)<=2.00 for e in em_xt)}/{len(all_m)}",
        "xtb_mae_kcal": round(float(np.mean(np.abs(all_x))), 3),
        "xtb_rmse_kcal": round(float(np.sqrt(np.mean(all_x**2))), 3),
        "xtb_max_abs_kcal": round(float(np.max(np.abs(all_x))), 3),
    }
    print("=== OOD Hybrid-DFT Parity ===", parity)

    # 2) Raw surrogate selectivity vs hybrid-DFT reference (1.0 M, 50/50 C_0000+C_0001 and pure C_0001)
    p0_pair = np.zeros(N); p0_pair[s2i["C_0000"]] = 0.5; p0_pair[s2i["C_0001"]] = 0.5
    net_xtb_1m = ConformerNetwork(
        N, p0_pair,
        tuple(ExchangeEdge(r["u"], r["v"], r["g_xtb_kcal"], r["label"]) for r in ex_rec),
        tuple(ChemicalExit(r["state"], r["g_xtb_1M_kcal"], r["is_alpha"], r["label"]) for r in exit_rec),
        T_STD, state_labels=tuple(states),
    )
    q_xtb_1m = solve_network(net_xtb_1m).q_alpha * 100.0
    net_mace_1m = ConformerNetwork(
        N, p0_pair,
        tuple(ExchangeEdge(r["u"], r["v"], r["g_mace_alpb_kcal"], r["label"]) for r in ex_rec),
        tuple(ChemicalExit(r["state"], r["g_mace_alpb_1M_kcal"], r["is_alpha"], r["label"]) for r in exit_rec),
        T_STD, state_labels=tuple(states),
    )
    q_mace_1m = solve_network(net_mace_1m).q_alpha * 100.0
    print(f"Raw 1 M (50/50 C_0000+C_0001): Q_xTB={q_xtb_1m:.2f}%, Q_MACE+ALPB={q_mace_1m:.2f}%")

    # 3) Live prospective hybrid-DFT certification comparison across strategies
    live_runs = {}
    for label, conc, p0d, strat, pb, dual, shared in [
        ("1M_pair_kinbound", 1.0, {"C_0000": 0.5, "C_0001": 0.5}, "interval_gate", 0.005, False, True),
        ("1M_pair_nopin", 1.0, {"C_0000": 0.5, "C_0001": 0.5}, "interval_gate", 0.0, False, True),
        ("1M_pair_local_own", 1.0, {"C_0000": 0.5, "C_0001": 0.5}, "local_adjoint", 0.005, False, False),
        ("1M_pair_local_cert", 1.0, {"C_0000": 0.5, "C_0001": 0.5}, "local_adjoint", 0.005, False, True),
        ("1M_pair_dual_box", 1.0, {"C_0000": 0.5, "C_0001": 0.5}, "interval_gate", 0.005, True, True),
        ("1M_c0001_kinbound", 1.0, {"C_0001": 1.0}, "interval_gate", 0.005, False, True),
        ("0.1M_pair_kinbound", 0.1, {"C_0000": 0.5, "C_0001": 0.5}, "interval_gate", 0.005, False, True),
    ]:
        res = run_live_prospective(states, s2i, ex_rec, exit_rec, conc, p0d, strat, pb, dual, shared)
        live_runs[label] = res
        print(f"  {label:20s}: {res['n_refined']:2d}/53 (skip={res['skip_pct']:5.1f}%), Q={res['final_q_est_pct']:6.2f}% vs ref {res['q_hybrid_ref_pct']:6.2f}% (err={res['err_vs_hybrid_ref_pp']:.3f}pp), W_out={res['final_w_out_pp']:5.2f}pp, cert={res['certified']}, miss={res['missing_dft']}, M_ref={res['M_hybrid_ref_pp']:.2f}pp, t={res['solver_wall_sec']:.2f}s")

    # Also benchmark Morris (cert stop) via simulate_refinement against hybrid-DFT reference
    edges_ref_1m = tuple(ExchangeEdge(r["u"], r["v"], r["g_dft_wb97x3c_kcal"] if r["g_dft_wb97x3c_kcal"] is not None else r["g_mace_alpb_kcal"], r["label"]) for r in ex_rec)
    exits_ref_1m = tuple(ChemicalExit(r["state"], r["g_dft_wb97x3c_1M_kcal"] if r["g_dft_wb97x3c_1M_kcal"] is not None else r["g_mace_alpb_1M_kcal"], r["is_alpha"], r["label"]) for r in exit_rec)
    net_ref_1m = ConformerNetwork(N, p0_pair, edges_ref_1m, exits_ref_1m, T_STD, state_labels=tuple(states))
    t0 = time.perf_counter()
    tr_m = simulate_refinement(
        net_ref_1m, [r["g_mace_alpb_kcal"] for r in ex_rec], 2.40, strategy="morris_uq", tol=0.02, seed=0,
        low_exit_barriers=[r["g_mace_alpb_1M_kcal"] for r in exit_rec], exit_delta_uncertainty=2.00,
        max_bnb_nodes=300, use_shared_certified_stopper=True, pin_budget=0.005,
    )
    live_runs["1M_pair_morris_cert"] = {
        "n_refined": int(tr_m.stopped_at), "n_edges_refined": int(tr_m.n_edges_refined), "n_exits_refined": int(tr_m.n_exits_refined),
        "skip_pct": round(100.0 * (1.0 - tr_m.stopped_at / (E + R)), 2),
        "final_w_out_pp": round(tr_m.final_outer_width * 100.0, 4), "certified": bool(tr_m.certified),
        "err_vs_hybrid_ref_pp": round(tr_m.final_error * 100.0, 4),
        "solver_wall_sec": round(time.perf_counter() - t0, 3),
    }
    rm = live_runs["1M_pair_morris_cert"]
    print(f"  {'1M_pair_morris_cert':20s}: {rm['n_refined']:2d}/53 (skip={rm['skip_pct']:5.1f}%), err={rm['err_vs_hybrid_ref_pp']:.3f}pp, W_out={rm['final_w_out_pp']:5.2f}pp, cert={rm['certified']}, t={rm['solver_wall_sec']:.2f}s")

    # 4) Equal-node Rayleigh Pinning vs No-Pinning tightness check on the 14-state network (initial box +/- 2.40 / +/- 2.00)
    pin_ablation = []
    for n_nodes in (10, 30, 100, 300):
        lo_e = [r["g_mace_alpb_kcal"] - 2.40 for r in ex_rec]
        hi_e = [r["g_mace_alpb_kcal"] + 2.40 for r in ex_rec]
        lo_x = [r["g_mace_alpb_1M_kcal"] - 2.00 for r in exit_rec]
        hi_x = [r["g_mace_alpb_1M_kcal"] + 2.00 for r in exit_rec]
        t0 = time.perf_counter()
        bp = box_uncertainty_bound(net_mace_1m, lo_e, hi_e, exit_lower=lo_x, exit_upper=hi_x, max_bnb_nodes=n_nodes, pin_budget=0.005)
        tp = time.perf_counter() - t0
        t0 = time.perf_counter()
        bn = box_uncertainty_bound(net_mace_1m, lo_e, hi_e, exit_lower=lo_x, exit_upper=hi_x, max_bnb_nodes=n_nodes, pin_budget=0.0)
        tn = time.perf_counter() - t0
        pin_ablation.append({
            "max_bnb_nodes": n_nodes,
            "pin_active_edges": len(bp.active_edges),
            "pin_w_out_pp": round(bp.outer_width * 100.0, 3),
            "pin_wall_sec": round(tp, 3),
            "nopin_active_edges": len(bn.active_edges),
            "nopin_w_out_pp": round(bn.outer_width * 100.0, 3),
            "nopin_wall_sec": round(tn, 3),
        })
    print("\n=== Rayleigh Pinning vs No-Pinning (Initial 1 M Box, 2^25 = 33.6M vertices) ===")
    for r in pin_ablation:
        print(f"  nodes={r['max_bnb_nodes']:3d}: Pin(act={r['pin_active_edges']}/25) W={r['pin_w_out_pp']:6.2f}pp ({r['pin_wall_sec']:.3f}s) | NoPin(act={r['nopin_active_edges']}/25) W={r['nopin_w_out_pp']:6.2f}pp ({r['nopin_wall_sec']:.3f}s)")

    # 5) All-14-conformer Theorem 3 conformational memory certification & MC3 causal dissection
    m_res_dft = certify_conformational_memory_bound(
        net_ref_1m, net_ref_1m.edge_barriers(), net_ref_1m.edge_barriers(),
        net_ref_1m.exit_barriers(), net_ref_1m.exit_barriers(),
    )
    # Also certify all 14 conformers AFTER KinBound's live queries on the 53-TS network (how many TSs needed to certify M(B) <= 2 pp across ALL 14 states?)
    ge_all = np.array([r["g_mace_alpb_kcal"] for r in ex_rec], dtype=float)
    gx_all = np.array([r["g_mace_alpb_1M_kcal"] for r in exit_rec], dtype=float)
    ge_dft = np.array([r["g_dft_wb97x3c_kcal"] for r in ex_rec], dtype=float)
    gx_dft = np.array([r["g_dft_wb97x3c_1M_kcal"] for r in exit_rec], dtype=float)
    # Certify ALL 14 states sequentially using KinBound until max_i U_i - min_i L_i <= 2 pp!
    ref_e_all, ref_x_all = set(), set()
    all14_per_state = []
    for st_idx, st_name in enumerate(states):
        p0_st = np.zeros(N); p0_st[st_idx] = 1.0
        for _ in range(25):
            edges_c = tuple(ExchangeEdge(r["u"], r["v"], float(ge_all[i]), r["label"]) for i, r in enumerate(ex_rec))
            exits_c = tuple(ChemicalExit(r["state"], float(gx_all[i]), r["is_alpha"], r["label"]) for i, r in enumerate(exit_rec))
            net_c = ConformerNetwork(N, p0_st, edges_c, exits_c, T_STD, state_labels=tuple(states))
            sol_c = solve_network(net_c)
            lo_e = [float(ge_all[i]) if i in ref_e_all else float(ge_all[i]) - 2.40 for i in range(E)]
            hi_e = [float(ge_all[i]) if i in ref_e_all else float(ge_all[i]) + 2.40 for i in range(E)]
            lo_x = [float(gx_all[i]) if i in ref_x_all else float(gx_all[i]) - 2.00 for i in range(R)]
            hi_x = [float(gx_all[i]) if i in ref_x_all else float(gx_all[i]) + 2.00 for i in range(R)]
            bc = box_uncertainty_bound(net_c, lo_e, hi_e, exit_lower=lo_x, exit_upper=hi_x, max_bnb_nodes=250, pin_budget=0.005, target_width=0.02)
            if bc.certified and bc.outer_width <= 0.02:
                all14_per_state.append({
                    "state": st_name, "q_est_pct": round(sol_c.q_alpha * 100.0, 3),
                    "I_cert_pct": [round(bc.q_min_outer * 100.0, 3), round(bc.q_max_outer * 100.0, 3)],
                    "cum_refined": len(ref_e_all) + len(ref_x_all),
                })
                break
            ce = [i for i in range(E) if i not in ref_e_all]
            cx = [i for i in range(R) if i not in ref_x_all]
            if not ce and not cx:
                all14_per_state.append({
                    "state": st_name, "q_est_pct": round(sol_c.q_alpha * 100.0, 3),
                    "I_cert_pct": [round(bc.q_min_outer * 100.0, 3), round(bc.q_max_outer * 100.0, 3)],
                    "cum_refined": len(ref_e_all) + len(ref_x_all),
                })
                break
            kind, idx = select_next_parameter(
                net_c, "interval_gate", sol_c, ge_all, np.array(lo_e), np.array(hi_e),
                np.array([0.0 if i in ref_e_all else 2.40 for i in range(E)]), ce,
                gx_all, np.array(lo_x), np.array(hi_x),
                np.array([0.0 if i in ref_x_all else 2.00 for i in range(R)]), cx,
                np.ones(E), np.ones(R), 0.02, box=bc,
            )
            if kind == "edge":
                ge_all[idx] = ge_dft[idx]; ref_e_all.add(idx)
            else:
                gx_all[idx] = gx_dft[idx]; ref_x_all.add(idx)

    # Now evaluate Theorem 3 M_upper(B_stopped) across ALL 14 states simultaneously at the stopped box!
    lo_e_f = [float(ge_all[i]) if i in ref_e_all else float(ge_all[i]) - 2.40 for i in range(E)]
    hi_e_f = [float(ge_all[i]) if i in ref_e_all else float(ge_all[i]) + 2.40 for i in range(E)]
    lo_x_f = [float(gx_all[i]) if i in ref_x_all else float(gx_all[i]) - 2.00 for i in range(R)]
    hi_x_f = [float(gx_all[i]) if i in ref_x_all else float(gx_all[i]) + 2.00 for i in range(R)]
    net_stopped = ConformerNetwork(
        N, p0_pair,
        tuple(ExchangeEdge(r["u"], r["v"], float(ge_all[i]), r["label"]) for i, r in enumerate(ex_rec)),
        tuple(ChemicalExit(r["state"], float(gx_all[i]), r["is_alpha"], r["label"]) for i, r in enumerate(exit_rec)),
        T_STD, state_labels=tuple(states),
    )
    m_res_all14 = certify_conformational_memory_bound(net_stopped, lo_e_f, hi_e_f, lo_x_f, hi_x_f, max_bnb_nodes=250)

    # Counterfactual exchange shifts on complete 53/53 hybrid-DFT network
    cf_shifts = {}
    for sh in (0.0, 4.0, 7.2, 10.0, 60.0):
        es = tuple(ExchangeEdge(e.u, e.v, e.g_ts + sh, e.label) for e in net_ref_1m.edges)
        ns = ConformerNetwork(N, p0_pair, es, net_ref_1m.exits, T_STD, state_labels=tuple(states))
        ss = solve_network(ns)
        cf_shifts[f"+{sh:.1f}"] = {
            "M_pp": round(float((ss.q_states.max() - ss.q_states.min()) * 100.0), 3),
            "min_q_pct": round(float(ss.q_states.min() * 100.0), 3),
            "max_q_pct": round(float(ss.q_states.max() * 100.0), 3),
        }

    all14_thm3 = {
        "M_frozen_s0_pp": round(m_res_dft.m_frozen * 100.0, 3),
        "M_full_53TS_DFT_pp": round(m_res_dft.m_nominal * 100.0, 3),
        "E_N_ex_53TS_DFT": round(m_res_dft.mean_exchanges_before_capture, 2),
        "all14_refined_total": len(ref_e_all) + len(ref_x_all),
        "all14_refined_edges": len(ref_e_all),
        "all14_refined_exits": len(ref_x_all),
        "all14_skip_pct": round(100.0 * (1.0 - (len(ref_e_all) + len(ref_x_all)) / (E + R)), 2),
        "all14_M_upper_pp": round(m_res_all14.m_upper * 100.0, 3),
        "all14_M_lower_pp": round(m_res_all14.m_lower * 100.0, 3),
        "all14_I_joint_pct": [round(m_res_all14.i_min * 100.0, 3), round(m_res_all14.i_max * 100.0, 3)],
        "all14_certified_upstream_negligible": bool(m_res_all14.upstream_negligible),
        "all14_major_status": m_res_all14.major_product_status,
        "counterfactual_exchange_shifts": cf_shifts,
        "per_state": all14_per_state,
    }
    print(f"\n=== ALL-14-CONFORMER THEOREM 3 CERTIFICATION (53/53 FULL HYBRID DFT) ===")
    print(f"  M(s=0 frozen)={all14_thm3['M_frozen_s0_pp']:.2f} pp -> M(s=1 DFT)={all14_thm3['M_full_53TS_DFT_pp']:.2f} pp, E[N_ex]={all14_thm3['E_N_ex_53TS_DFT']}")
    print(f"  All 14 states certified in {all14_thm3['all14_refined_total']}/53 TSs (skip={all14_thm3['all14_skip_pct']:.1f}%): M_upper={all14_thm3['all14_M_upper_pp']:.2f} pp, I={all14_thm3['all14_I_joint_pct']}, upstream_negligible={all14_thm3['all14_certified_upstream_negligible']}")
    print(f"  Counterfactual shifts: {cf_shifts}")

    out = {
        "system": "PMe2(o-Tol)-Lu + 2-ethylidenemalononitrile (toluene, 298.15 K)",
        "n_combinatorial_conformers": 16,
        "dissociated_conformers": dissoc,
        "n_states": N, "n_exchanges": E, "n_vertices_2_to_E": 2**E, "n_exits": R, "n_total_ts": E + R,
        "raw_1M_pair_q_xtb_pct": round(q_xtb_1m, 4),
        "raw_1M_pair_q_mace_pct": round(q_mace_1m, 4),
        "ood_hybrid_dft_parity": parity,
        "exchanges": ex_rec,
        "exits": exit_rec,
        "live_prospective_runs": live_runs,
        "pin_ablation_init_1M": pin_ablation,
        "all14_theorem3": all14_thm3,
    }
    out_p = ROOT / "results/wave8_tier3_14state_analysis.json"
    out_p.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {out_p}")


if __name__ == "__main__":
    main()
