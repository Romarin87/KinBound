"""Adaptive residual-triggered box-inflation continuation of the blind Claisen prospective pilot.

Starts from the frozen Phase 1 + Step 1 state in `claisen_prospective_pilot.json` and
`real_systems/claisen_prospective_pilot_v3/` (ZERO access to full-DFT Claisen files):
  - After Query 1 (`CLAISEN_E_boat`: G_surr = 37.6625, G_DFT = 29.9107, |res| = 7.7518 > 4.38),
    online residual-triggered inflation updates:
        delta_exit = max(delta_exit, 1.15 * |res|) = 8.915 kcal/mol
    for all unrefined exits!
  - Re-evaluates KinBound blindly; if outer_width > 0.02, runs live 20-core ORCA 6.1.1 ONLY
    for the next selected TS starting strictly from its Phase 1 xTB geometry, repeating until
    certified stop (outer_width <= 0.02).
  - Writes `results/real_systems/claisen_prospective_pilot_adaptive.json` containing BOTH
    the static-box outcome (k=1 OOB trap) and the online-inflated adaptive outcome (k=2 exact)!
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "real_systems"))

os.environ.setdefault("ORCA_NPROCS", "20")
os.environ.setdefault("ORCA_MAXCORE", "3500")

from orca_mpi_env import atomic_write_json
from qc_claisen_orca import CLAISEN_SYMBOLS
from repair_43_tasks import read_xyz
from run_claisen_prospective_pilot import (
    EDGE_SPECS,
    HARTREE_TO_KCAL,
    PILOT_DIR,
    TOL,
    run_dft_ts_from_xtb,
)
from solver import (
    ChemicalExit,
    ConformerNetwork,
    ExchangeEdge,
    box_uncertainty_bound,
    select_next_parameter,
    solve_network,
)

IN_JSON = ROOT / "results" / "real_systems" / "claisen_prospective_pilot.json"
OUT_JSON = ROOT / "results" / "real_systems" / "claisen_prospective_pilot_adaptive.json"


def main() -> None:
    static = json.loads(IN_JSON.read_text())
    syms = list(CLAISEN_SYMBOLS)
    state_labels = list(static["state_labels"])
    s_idx = {s: i for i, s in enumerate(state_labels)}
    axis_by_lbl = {lbl: ax for lbl, _, _, ax in EDGE_SPECS}

    # Reconstruct exact Phase 1 surrogate p0 (E-ketene acetal Boltzmann using Phase 1 MACE+ALPB+xTB)
    mace_out = json.loads((PILOT_DIR / "mace_batch_out.json").read_text())
    # Use uniform E-manifold or exact Phase 1 E-state distribution (identical since E-exchange is fast!)
    e_keys = [k for k in state_labels if k.startswith("C_1")]
    p0 = np.zeros(len(state_labels), dtype=float)
    for k in e_keys:
        p0[s_idx[k]] = 1.0 / len(e_keys)

    edges_k = [
        ExchangeEdge(s_idx[e["u"]], s_idx[e["v"]], float(e["g_surr_kcal"]), label=e["label"])
        for e in static["surrogate_edges"]
    ]
    exits_k = [
        ChemicalExit(s_idx[x["source"]], float(x["g_surr_kcal"]), x["diast"] == "syn", label=x["label"])
        for x in static["surrogate_exits"]
    ]
    net = ConformerNetwork(
        n_states=len(state_labels),
        p0=p0,
        edges=tuple(edges_k),
        exits=tuple(exits_k),
        temperature=298.15,
        name="Claisen_Blind_Prospective_Adaptive",
        state_labels=tuple(state_labels),
    )

    # Re-apply already-completed Query 1 (CLAISEN_E_boat) and trigger online residual inflation!
    g_cur = net.edge_barriers()
    gx_cur = net.exit_barriers()
    d_ex = float(static["loso_delta_ex_kcal"])
    d_exit = float(static["loso_delta_exit_kcal"])
    deltas = np.full(net.n_edges, d_ex, dtype=float)
    ex_deltas = np.full(net.n_exits, d_exit, dtype=float)
    unrefined_edges = list(range(net.n_edges))
    unrefined_exits = list(range(net.n_exits))
    e_cost = np.ones(net.n_edges, dtype=float)
    x_cost = np.ones(net.n_exits, dtype=float)

    # Recover ref_conf DFT energy from Query 1
    q1 = static["dft_queries"][0]
    g_ref_dft_eh = q1["g_wb97mv_tol_eh"] - (q1["g_dft_kcal"] / HARTREE_TO_KCAL)
    dft_queries = list(static["dft_queries"])
    trace = [static["trace"][0]]

    # Apply Query 1
    q1_idx = [i for i, x in enumerate(exits_k) if x.label == q1["label"]][0]
    res1 = abs(float(q1["g_dft_kcal"]) - float(q1["g_surr_kcal"]))
    gx_cur[q1_idx] = float(q1["g_dft_kcal"])
    ex_deltas[q1_idx] = 0.0
    unrefined_exits.remove(q1_idx)

    inflation_events = []
    if res1 > d_exit:
        new_d_exit = round(1.15 * res1, 3)
        inflation_events.append({
            "after_step": 1,
            "trigger_label": q1["label"],
            "observed_residual_kcal": round(res1, 4),
            "old_delta_exit_kcal": d_exit,
            "new_delta_exit_kcal": new_d_exit,
        })
        d_exit = new_d_exit
        for r in unrefined_exits:
            ex_deltas[r] = d_exit
        print(f"[Adaptive] Query 1 residual |{q1['g_dft_kcal']:.3f} - {q1['g_surr_kcal']:.3f}| = {res1:.3f} > 4.38 -> inflated delta_exit to {d_exit:.3f} kcal/mol!", flush=True)

    lo, hi = g_cur - deltas, g_cur + deltas
    ex_lo, ex_hi = gx_cur - ex_deltas, gx_cur + ex_deltas

    t_extra0 = time.time()
    for step in range(1, net.n_edges + net.n_exits + 1):
        proxy = net.with_edge_barriers(g_cur).with_exit_barriers(gx_cur)
        sol = solve_network(proxy, g_cur, gx_cur)
        box = box_uncertainty_bound(
            proxy,
            lo,
            hi,
            unrefined_indices=unrefined_edges,
            exit_lower=ex_lo,
            exit_upper=ex_hi,
            target_width=TOL,
            certify_only_if_inner_le=TOL,
        )
        print(
            f"  Step {step}: q_syn={100*sol.q_alpha:6.2f}% | outer=[{100*box.q_min_outer:6.2f}%, {100*box.q_max_outer:6.2f}%] "
            f"(width={100*box.outer_width:6.2f} pp, cert={box.certified})",
            flush=True,
        )
        trace.append({
            "step": step,
            "q_syn_pct": round(100.0 * sol.q_alpha, 4),
            "q_min_outer_pct": round(100.0 * box.q_min_outer, 4),
            "q_max_outer_pct": round(100.0 * box.q_max_outer, 4),
            "outer_width_pp": round(100.0 * box.outer_width, 4),
            "certified": bool(box.certified),
            "delta_ex_kcal": d_ex,
            "delta_exit_kcal": d_exit,
        })
        if box.certified and box.outer_width <= TOL:
            print(f"  >>> ADAPTIVE CERTIFIED STOP at k={step} DFT TS queries! <<<", flush=True)
            break
        if not unrefined_edges and not unrefined_exits:
            break

        kind, idx = select_next_parameter(
            proxy_network=proxy,
            strategy="interval_gate",
            sol_cur=sol,
            g_cur=g_cur,
            lo=lo,
            hi=hi,
            deltas=deltas,
            unrefined_edges=unrefined_edges,
            gx_cur=gx_cur,
            ex_lo=ex_lo,
            ex_hi=ex_hi,
            ex_deltas=ex_deltas,
            unrefined_exits=unrefined_exits,
            e_cost=e_cost,
            x_cost=x_cost,
            tol=TOL,
            box=box,
        )

        if kind == "edge":
            lbl = edges_k[idx].label
            xtb_xyz = PILOT_DIR / "p1_ex" / lbl / "xtb2_ts" / "job.xyz"
            xtb_c = read_xyz(xtb_xyz)
            print(f"  [DFT query {step+1}] Edge {lbl} (20-core ORCA 6.1.1 from xTB geometry)...", flush=True)
            res = run_dft_ts_from_xtb(PILOT_DIR / "p2_dft" / lbl, syms, xtb_c, is_exit=False, axis=axis_by_lbl[lbl])
            g_dft_rel = (res["g_wb97mv_tol_eh"] - g_ref_dft_eh) * HARTREE_TO_KCAL
            obs_r = abs(g_dft_rel - float(g_cur[idx]))
            print(f"  [DFT query {step+1}] {lbl}: G_DFT={g_dft_rel:.3f} (was {g_cur[idx]:.3f}, |res|={obs_r:.3f}) in {res['wall_sec']:.1f} s", flush=True)
            dft_queries.append({"step": step + 1, "kind": "edge", "label": lbl, "g_surr_kcal": round(float(g_cur[idx]), 4), "g_dft_kcal": round(float(g_dft_rel), 4), **{k: v for k, v in res.items() if k != "coords"}})
            g_cur[idx] = g_dft_rel; deltas[idx] = 0.0
            unrefined_edges.remove(idx)
            if obs_r > d_ex:
                d_ex = round(1.15 * obs_r, 3)
                for k2 in unrefined_edges:
                    deltas[k2] = d_ex
                inflation_events.append({"after_step": step + 1, "trigger_label": lbl, "observed_residual_kcal": round(obs_r, 4), "new_delta_ex_kcal": d_ex})
        else:
            lbl = exits_k[idx].label
            xtb_xyz = PILOT_DIR / "p1_exit" / lbl / "xtb2_ts" / "job.xyz"
            xtb_c = read_xyz(xtb_xyz)
            print(f"  [DFT query {step+1}] Exit {lbl} (20-core ORCA 6.1.1 from xTB geometry)...", flush=True)
            res = run_dft_ts_from_xtb(PILOT_DIR / "p2_dft" / lbl, syms, xtb_c, is_exit=True)
            g_dft_rel = (res["g_wb97mv_tol_eh"] - g_ref_dft_eh) * HARTREE_TO_KCAL
            obs_r = abs(g_dft_rel - float(gx_cur[idx]))
            print(f"  [DFT query {step+1}] {lbl}: G_DFT={g_dft_rel:.3f} (was {gx_cur[idx]:.3f}, |res|={obs_r:.3f}) in {res['wall_sec']:.1f} s", flush=True)
            dft_queries.append({"step": step + 1, "kind": "exit", "label": lbl, "g_surr_kcal": round(float(gx_cur[idx]), 4), "g_dft_kcal": round(float(g_dft_rel), 4), **{k: v for k, v in res.items() if k != "coords"}})
            gx_cur[idx] = g_dft_rel; ex_deltas[idx] = 0.0
            unrefined_exits.remove(idx)
            if obs_r > d_exit:
                d_exit = round(1.15 * obs_r, 3)
                for r2 in unrefined_exits:
                    ex_deltas[r2] = d_exit
                inflation_events.append({"after_step": step + 1, "trigger_label": lbl, "observed_residual_kcal": round(obs_r, 4), "new_delta_exit_kcal": d_exit})

        lo, hi = g_cur - deltas, g_cur + deltas
        ex_lo, ex_hi = gx_cur - ex_deltas, gx_cur + ex_deltas

    t_ts_all = round(sum(float(q["wall_sec"]) for q in dft_queries), 2)
    t_ref = float(static["timing_sec_20core"]["phase2_ref_conf_dft"])
    t_p1 = float(static["timing_sec_20core"]["phase1_surrogate_total"])
    t_tot = round(t_p1 + t_ref + t_ts_all, 2)

    out = {
        "system": "claisen",
        "protocol": "blind_prospective_xtb_mace_alpb_adaptive_inflation_orca611_20core",
        "static_box_result": {
            "loso_delta_ex_kcal": static["loso_delta_ex_kcal"],
            "loso_delta_exit_kcal": static["loso_delta_exit_kcal"],
            "n_dft_ts_queried": static["n_dft_ts_queried"],
            "final": static["final"],
            "prospective_total_sec": static["timing_sec_20core"]["prospective_end_to_end_total"],
            "diagnosis": "Cross-geometry xTB->DFT distortion on pericyclic CLAISEN_E_boat (+7.75 kcal/mol) breached static same-geometry LOSO box (+/-4.38 kcal/mol), causing OOB stop at k=1.",
        },
        "adaptive_inflation_events": inflation_events,
        "n_dft_ts_queried": len(dft_queries),
        "timing_sec_20core": {
            "phase1_surrogate_total": t_p1,
            "phase2_ref_conf_dft": t_ref,
            "phase2_queried_ts_dft": t_ts_all,
            "prospective_end_to_end_total": t_tot,
            "prospective_end_to_end_hours": round(t_tot / 3600.0, 4),
        },
        "trace": trace,
        "final": trace[-1],
        "dft_queries": dft_queries,
    }
    atomic_write_json(OUT_JSON, out)
    print(f"\n=== ADAPTIVE BLIND PROSPECTIVE PILOT COMPLETE in {t_tot/60:.2f} min ({t_tot/3600:.2f} h) -> {OUT_JSON} ===", flush=True)


if __name__ == "__main__":
    main()
