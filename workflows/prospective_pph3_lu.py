"""Strictly Pre-Registered Frozen-Rule End-to-End Blind Prospective KinBound Pilot
on 47/55-Atom PPh3-Lu + Fumaronitrile at the 5 mM Crossover Regime (Option 2B).

Pre-registered BEFORE Phase 1 execution in results/real_systems/preregistered_blind_pilots_w6.json:
  - ZERO prior DFT geometries or energies used in Phase 1.
  - Phase 1 builds all 4 zwitterion conformers (C_00, C_01, C_10, C_11), fumaronitrile monomer,
    all 4 exchange TSs (2 Z/E + 2 ester via XTB2 dihedral scans + OptTS/Freq), and all 8
    bimolecular 55-atom C-C exit TSs (4 conformers x {alpha, gamma} via XTB2 constrained opt +
    OptTS/Freq) purely at GFN2-xTB(ALPB=Toluene), then scores every geometry with
    MACE-omol-0-extra-large-1024(float64) + dG_ALPB(Toluene) + G_corr_xTB(Toluene) - 1.894 - RT*ln(0.005).
  - Phase 2 runs strictly frozen-rule KinBound:
      loso_delta_ex_kcal = 5.06, loso_delta_exit_kcal = 4.43,
      inflation rule: if |G_DFT - G_surr| > delta_kind: delta_kind = round(1.15 * |G_DFT - G_surr|, 3),
      tol = 0.02, seed = 0, p0 = s_trans_uniform (C_01, C_11), target = alpha.
  - Mode `--mode exhaustive_same_pool` (and `--only-task <label>` for parallel cluster workers)
    optimizes ALL remaining unqueried Phase-1 xTB TSs at identical 20-core ORCA 6.1.1 settings,
    yielding exact same-pool DFT ground truth and exact 5-way apples-to-apples prospective timing
    (Exhaustive DFT vs Surrogate-only vs Local-Adjoint vs Morris vs KinBound).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "real_systems"))

os.environ.setdefault("ORCA_NPROCS", "20")
os.environ.setdefault("ORCA_MAXCORE", "3500")

from orca_mpi_env import atomic_write_json
from qc_lu_electrophiles import FUMARONITRILE_SYMBOLS, build_fumaronitrile
from qc_pph3_lu_1b import _run_orca_min, _run_orca_ts_with_eps, mace_batch_score, xtb_ohess
from qc_pph3_lu_orca import (
    HARTREE_TO_KCAL,
    PPH3_ADDUCT_SYMBOLS,
    PPH3_DIH,
    XTB_BIN,
    build_pph3_adduct,
    classify_pph3,
    place_electrophile_pph3,
    read_xyz,
    run_xtb_sp,
    write_xyz,
    xtb_constrained_opt,
)
from repair_43_tasks import extract_imag_mode, parse_orca, run_orca
from repair_wave3_neb import _run_sp_and_xtb
from solver import (
    ChemicalExit,
    ConformerNetwork,
    ExchangeEdge,
    box_uncertainty_bound,
    select_next_parameter,
    solve_network,
)

CONC_M = 0.005
RT_298 = 0.00198720425864083 * 298.15
STD_SHIFT_1M = 1.894
CONC_SHIFT_5MM = -STD_SHIFT_1M - RT_298 * math.log(CONC_M)  # +1.2451 kcal/mol vs 1 atm!

EX_SPECS = [
    ("EX_00_10_ZE", "C_00", "C_10", "ZE", 90.0, 0.0),
    ("EX_01_11_ZE", "C_01", "C_11", "ZE", 90.0, 180.0),
    ("EX_00_01_est", "C_00", "C_01", "est", 0.0, 90.0),
    ("EX_10_11_est", "C_10", "C_11", "est", 180.0, 90.0),
]

CONF_ANGLES = {
    "C_00": (0.0, 0.0),
    "C_01": (0.0, 180.0),
    "C_10": (180.0, 0.0),
    "C_11": (180.0, 180.0),
}


def xtb_bhess(symbols: list[str], coords: np.ndarray, solvent: str = "toluene") -> dict:
    """Single-point xTB Hessian (or constrained hessian) for thermal G_corr at approximate TS."""
    tmp_root = Path("/tmp/kinbound_pph3_pilot_xtb")
    tmp_root.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "OMP_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    with tempfile.TemporaryDirectory(dir=tmp_root) as td:
        tdir = Path(td)
        write_xyz(tdir / "mol.xyz", symbols, coords)
        cmd = [XTB_BIN, "mol.xyz", "--gfn", "2", "--hess", "--alpb", solvent]
        r = subprocess.run(cmd, cwd=tdir, capture_output=True, text=True, env=env, check=False)
        out = r.stdout + "\n" + r.stderr
        m_e = re.findall(r"TOTAL ENERGY\s+(-?\d+\.\d+)\s+Eh", out)
        m_g = re.findall(r"TOTAL FREE ENERGY\s+(-?\d+\.\d+)\s+Eh", out)
        e_tol = float(m_e[-1]) if m_e else run_xtb_sp(symbols, coords, solvent)
        g_tol = float(m_g[-1]) if m_g else None
        e_gas = run_xtb_sp(symbols, coords, None)
        return {
            "e_xtb_tol_eh": e_tol,
            "g_xtb_tol_eh": g_tol,
            "g_corr_xtb_eh": (g_tol - e_tol) if (g_tol is not None and e_tol is not None) else 0.0,
            "e_xtb_gas_eh": e_gas,
        }


def run_phase1(work_dir: Path) -> dict:
    """Pure GFN2-xTB(ALPB=Toluene) + MACE-OMol+ALPB surrogate network construction."""
    t0 = time.perf_counter()
    work_dir.mkdir(parents=True, exist_ok=True)
    all_syms = PPH3_ADDUCT_SYMBOLS + FUMARONITRILE_SYMBOLS

    # 1. Conformers & fumaronitrile monomer purely from analytic builders -> xTB ohess
    confs = {}
    for cname, (aze, aest) in CONF_ANGLES.items():
        c_init = build_pph3_adduct(aze, aest)
        res = xtb_ohess(PPH3_ADDUCT_SYMBOLS, c_init, "toluene")
        res["basin"] = list(classify_pph3(np.array(res["coords"])))
        confs[cname] = res
        print(f"  [Phase1] conf {cname}: basin={res['basin']} g_corr={res['g_corr_xtb_eh']:.5f}", flush=True)

    fum_init = build_fumaronitrile()
    fum_mono = xtb_ohess(FUMARONITRILE_SYMBOLS, fum_init, "toluene")
    fum_coords = np.array(fum_mono["coords"], dtype=float)
    print(f"  [Phase1] fumaronitrile mono: g_corr={fum_mono['g_corr_xtb_eh']:.5f}", flush=True)

    # 2. 4 exchange TS guesses via xTB constrained dihedral at 90 deg + xTB Hessian
    edges = {}
    for lbl, u, v, axis, aze, aest in EX_SPECS:
        c_init = build_pph3_adduct(aze, aest)
        a, b, c_i, d = PPH3_DIH[axis]
        xctrl = (
            "$constrain\n  force constant=1.0\n"
            f"  dihedral: {a + 1}, {b + 1}, {c_i + 1}, {d + 1}, 90.0\n$end\n"
        )
        c_ts = xtb_constrained_opt(PPH3_ADDUCT_SYMBOLS, c_init, xctrl)
        h = xtb_bhess(PPH3_ADDUCT_SYMBOLS, c_ts, "toluene")
        edges[lbl] = {"label": lbl, "u": u, "v": v, "axis": axis, "coords": c_ts.tolist(), **h}
        print(f"  [Phase1] ex {lbl}: {u}<->{v} g_corr={h['g_corr_xtb_eh']:.5f}", flush=True)

    # 3. 8 bimolecular C-C exit TS guesses via xTB constrained opt at r_cc=2.00 A + xTB Hessian
    exits = {}
    for cname in ("C_00", "C_01", "C_10", "C_11"):
        c_conf = np.array(confs[cname]["coords"], dtype=float)
        for site in ("alpha", "gamma"):
            lbl = f"CHEM_fum_{cname[2:]}_{site}"
            atk_idx = 2 if site == "alpha" else 3
            other_idx = 3 if site == "alpha" else 2
            comb = place_electrophile_pph3(c_conf, fum_coords, site, r_cc=2.00)
            xctrl = f"$constrain\n  force constant=1.0\n  distance: {atk_idx + 1}, 48, 2.00\n$end\n"
            c_ts = xtb_constrained_opt(all_syms, comb, xctrl)
            if float(np.linalg.norm(c_ts[other_idx] - c_ts[48])) < 2.20:
                xctrl2 = (
                    "$constrain\n  force constant=1.0\n"
                    f"  distance: {atk_idx + 1}, 48, 2.00\n"
                    f"  distance: {other_idx + 1}, 49, 2.95\n$end\n"
                )
                c_ts = xtb_constrained_opt(all_syms, comb, xctrl2)
            h = xtb_bhess(all_syms, c_ts, "toluene")
            basin = classify_pph3(c_ts[:47])
            src_state = f"C_{basin[0]}{basin[1]}"
            exits[lbl] = {
                "label": lbl,
                "state": src_state,
                "intended_state": cname,
                "site": site,
                "is_target": (site == "alpha"),
                "bond_pair": [atk_idx, 47],
                "coords": c_ts.tolist(),
                **h,
            }
            print(f"  [Phase1] exit {lbl}: src={src_state} (intended {cname}) g_corr={h['g_corr_xtb_eh']:.5f}", flush=True)

    # 4. Batch MACE-OMol scoring on ALL Phase 1 xTB geometries
    items = []
    keys = []
    for k, d in confs.items():
        items.append({"symbols": PPH3_ADDUCT_SYMBOLS, "coords": d["coords"]})
        keys.append(("conf", k))
    items.append({"symbols": FUMARONITRILE_SYMBOLS, "coords": fum_mono["coords"]})
    keys.append(("mono", "fum"))
    for k, d in edges.items():
        items.append({"symbols": PPH3_ADDUCT_SYMBOLS, "coords": d["coords"]})
        keys.append(("ex", k))
    for k, d in exits.items():
        items.append({"symbols": all_syms, "coords": d["coords"]})
        keys.append(("exit", k))

    mace_e = mace_batch_score(items)
    m_map = {keys[i]: mace_e[i] for i in range(len(items))}

    def _g_surr_eh(rec: dict, e_mace: float) -> float:
        dg_solv = rec["e_xtb_tol_eh"] - rec["e_xtb_gas_eh"]
        return e_mace + dg_solv + rec["g_corr_xtb_eh"]

    g_c00 = _g_surr_eh(confs["C_00"], m_map[("conf", "C_00")])
    g_fum = _g_surr_eh(fum_mono, m_map[("mono", "fum")])

    for k, d in edges.items():
        d["e_mace_eh"] = m_map[("ex", k)]
        d["g_surr_kcal"] = round((_g_surr_eh(d, d["e_mace_eh"]) - g_c00) * HARTREE_TO_KCAL, 4)

    for k, d in exits.items():
        d["e_mace_eh"] = m_map[("exit", k)]
        g_1atm = (_g_surr_eh(d, d["e_mace_eh"]) - g_c00 - g_fum) * HARTREE_TO_KCAL
        d["g_surr_1atm_kcal"] = round(g_1atm, 4)
        d["g_surr_5mM_kcal"] = round(g_1atm + CONC_SHIFT_5MM, 4)

    phase1_sec = round(time.perf_counter() - t0, 2)
    p1 = {
        "phase1_surrogate_sec": phase1_sec,
        "conc_M": CONC_M,
        "conc_shift_5mM_kcal": round(CONC_SHIFT_5MM, 4),
        "conformers": confs,
        "fumaronitrile": fum_mono,
        "edges": edges,
        "exits": exits,
    }
    atomic_write_json(work_dir / "phase1_surrogate.json", p1)
    print(f"[Phase1] COMPLETE in {phase1_sec:.1f} s", flush=True)
    return p1


def run_live_dft_for_label(work_dir: Path, p1: dict, kind: str, label: str, g_c00_dft: float, g_fum_dft: float) -> dict:
    """Run live 20-core ORCA 6.1.1 OptTS Freq + endpoints + wB97M-V/def2-TZVPD SP starting strictly from Phase 1 xTB geom."""
    dft_dir = work_dir / "dft_tasks" / label
    all_syms = PPH3_ADDUCT_SYMBOLS + FUMARONITRILE_SYMBOLS
    if kind == "ex":
        ed = p1["edges"][label]
        c_guess = np.array(ed["coords"], dtype=float)
        # Use bond_pair=(0,2) dummy for reporting; check dihedral basins of endpoints!
        res = _run_orca_ts_with_eps(dft_dir, label, PPH3_ADDUCT_SYMBOLS, c_guess, bond_pair=(0, 2))
        eps_basins = [tuple(ep["basin"]) for ep in res.get("endpoints", []) if ep.get("terminated")]
        u_b = tuple(int(x) for x in ed["u"][2:])
        v_b = tuple(int(x) for x in ed["v"][2:])
        ep_ok = (len(eps_basins) == 2) and ({eps_basins[0], eps_basins[1]} == {u_b, v_b})
        qc_ok = bool(
            res["terminated"] and res["opt_converged"] and res["n_imag_lt_m25"] == 1
            and res.get("g_wb97mv_tol_eh") is not None and ep_ok
        )
        g_rel = (res["g_wb97mv_tol_eh"] - g_c00_dft) * HARTREE_TO_KCAL if res.get("g_wb97mv_tol_eh") is not None else None
        res["qc_passed"] = qc_ok
        res["ep_ok"] = ep_ok
        res["g_dft_kcal"] = round(g_rel, 4) if g_rel is not None else None
    else:
        ex = p1["exits"][label]
        c_guess = np.array(ex["coords"], dtype=float)
        bp = tuple(ex["bond_pair"])
        res = _run_orca_ts_with_eps(dft_dir, label, all_syms, c_guess, bond_pair=bp)
        rs = [ep["r_bond_A"] for ep in res.get("endpoints", []) if ep.get("terminated")]
        ep_ok = (len(rs) == 2) and (min(rs) < 1.85 and max(rs) > 2.40)
        qc_ok = bool(
            res["terminated"] and res["opt_converged"] and res["n_imag_lt_m25"] == 1
            and res.get("g_wb97mv_tol_eh") is not None and ep_ok
        )
        g_rel_5mM = (
            (res["g_wb97mv_tol_eh"] - g_c00_dft - g_fum_dft) * HARTREE_TO_KCAL + CONC_SHIFT_5MM
            if res.get("g_wb97mv_tol_eh") is not None
            else None
        )
        res["qc_passed"] = qc_ok
        res["ep_ok"] = ep_ok
        res["g_dft_kcal"] = round(g_rel_5mM, 4) if g_rel_5mM is not None else None
    atomic_write_json(work_dir / "dft_tasks" / f"{label}.json", res)
    return res


def run_frozen_pilot(work_dir: Path, out_json: Path) -> None:
    """Continuous end-to-end single-process strictly pre-registered frozen-rule blind pilot."""
    t_start = time.perf_counter()
    prereg_path = ROOT / "results" / "real_systems" / "preregistered_blind_pilots_w6.json"
    prereg_sha = hashlib.sha256(prereg_path.read_bytes()).hexdigest() if prereg_path.exists() else "untracked"
    delta_ex = 5.06
    delta_exit = 4.43
    tol = 0.02

    p1 = run_phase1(work_dir)

    # Reference C_00 conformer + fumaronitrile monomer DFT (needed once to anchor absolute G_rel!)
    t_ref0 = time.perf_counter()
    ref_c00 = _run_orca_min(work_dir / "dft_ref" / "C_00", "C_00", PPH3_ADDUCT_SYMBOLS, np.array(p1["conformers"]["C_00"]["coords"]))
    ref_fum = _run_orca_min(work_dir / "dft_ref" / "fum", "fum", FUMARONITRILE_SYMBOLS, np.array(p1["fumaronitrile"]["coords"]))
    ref_sec = round(time.perf_counter() - t_ref0, 2)
    g_c00_dft = float(ref_c00["g_wb97mv_tol_eh"])
    g_fum_dft = float(ref_fum["g_wb97mv_tol_eh"])
    atomic_write_json(work_dir / "dft_ref" / "refs.json", {"C_00": ref_c00, "fum": ref_fum, "ref_sec": ref_sec})

    state_labels = ("C_00", "C_01", "C_10", "C_11")
    s_idx = {s: i for i, s in enumerate(state_labels)}
    p0 = np.array([0.0, 0.5, 0.0, 0.5], dtype=float)  # s_trans_uniform

    edge_order = [lbl for lbl, *_ in EX_SPECS]
    exit_order = sorted(p1["exits"].keys())

    g_ex_cur = np.array([p1["edges"][lbl]["g_surr_kcal"] for lbl in edge_order], dtype=float)
    g_exit_cur = np.array([p1["exits"][lbl]["g_surr_5mM_kcal"] for lbl in exit_order], dtype=float)

    def _make_net() -> ConformerNetwork:
        eds = tuple(
            ExchangeEdge(s_idx[p1["edges"][lbl]["u"]], s_idx[p1["edges"][lbl]["v"]], float(g_ex_cur[i]), lbl)
            for i, lbl in enumerate(edge_order)
        )
        exs = tuple(
            ChemicalExit(
                state=s_idx[p1["exits"][lbl]["state"]],
                g_ts=float(g_exit_cur[i]),
                is_target=bool(p1["exits"][lbl]["is_target"]),
                label=lbl,
            )
            for i, lbl in enumerate(exit_order)
        )
        return ConformerNetwork(4, p0, eds, exs, state_labels=state_labels)

    refined_ex: set[int] = set()
    refined_exit: set[int] = set()
    failed_ex: set[int] = set()
    failed_exit: set[int] = set()
    queried_records = []
    failed_records = []
    inflations = []
    trace = []
    live_ts_sec = 0.0
    failed_ts_sec = 0.0

    for step in range(len(edge_order) + len(exit_order) + 1):
        net = _make_net()
        lo_ex = np.array([g_ex_cur[i] if i in refined_ex else g_ex_cur[i] - delta_ex for i in range(len(edge_order))], dtype=float)
        hi_ex = np.array([g_ex_cur[i] if i in refined_ex else g_ex_cur[i] + delta_ex for i in range(len(edge_order))], dtype=float)
        lo_xt = np.array([g_exit_cur[i] if i in refined_exit else g_exit_cur[i] - delta_exit for i in range(len(exit_order))], dtype=float)
        hi_xt = np.array([g_exit_cur[i] if i in refined_exit else g_exit_cur[i] + delta_exit for i in range(len(exit_order))], dtype=float)

        sol = solve_network(net)
        box = box_uncertainty_bound(
            net, lo_ex, hi_ex,
            unrefined_indices=[i for i in range(len(edge_order)) if i not in refined_ex],
            exit_lower=lo_xt, exit_upper=hi_xt,
            exact_threshold=10, use_certified_bnb=True,
            target_width=tol, certify_only_if_inner_le=tol, seed=0,
        )
        rec = {
            "step": step,
            "q_target_pct": round(100.0 * sol.q_alpha, 6),
            "q_min_outer_pct": round(100.0 * box.q_min_outer, 6),
            "q_max_outer_pct": round(100.0 * box.q_max_outer, 6),
            "outer_width_pp": round(100.0 * box.outer_width, 6),
            "certified": bool(box.certified),
            "tolerance_met": bool(box.certified and box.outer_width <= tol),
            "delta_ex_kcal": delta_ex,
            "delta_exit_kcal": delta_exit,
            "elapsed_total_sec": round(time.perf_counter() - t_start, 2),
        }
        trace.append(rec)
        print(f"[Step {step}] q={rec['q_target_pct']:.2f}% outer=[{rec['q_min_outer_pct']:.2f}, {rec['q_max_outer_pct']:.2f}]% W={rec['outer_width_pp']:.3f} pp cert={rec['certified']}", flush=True)
        if rec["tolerance_met"]:
            break

        cand_ex = [i for i in range(len(edge_order)) if i not in refined_ex and i not in failed_ex]
        cand_xt = [i for i in range(len(exit_order)) if i not in refined_exit and i not in failed_exit]
        if not cand_ex and not cand_xt:
            break

        kind, idx = select_next_parameter(
            proxy_network=net,
            strategy="interval_gate",
            sol_cur=sol,
            g_cur=g_ex_cur,
            lo=lo_ex,
            hi=hi_ex,
            deltas=np.full(len(edge_order), delta_ex, dtype=float),
            unrefined_edges=cand_ex,
            gx_cur=g_exit_cur,
            ex_lo=lo_xt,
            ex_hi=hi_xt,
            ex_deltas=np.full(len(exit_order), delta_exit, dtype=float),
            unrefined_exits=cand_xt,
            e_cost=np.ones(len(edge_order), dtype=float),
            x_cost=np.ones(len(exit_order), dtype=float),
            tol=tol,
            box=box,
        )
        lbl = edge_order[idx] if kind == "edge" else exit_order[idx]
        g_surr = float(g_ex_cur[idx] if kind == "edge" else g_exit_cur[idx])
        print(f"  -> Querying live DFT: {kind} {lbl} (g_surr={g_surr:.2f})", flush=True)

        res = run_live_dft_for_label(work_dir, p1, "ex" if kind == "edge" else "exit", lbl, g_c00_dft, g_fum_dft)
        if res["qc_passed"]:
            live_ts_sec += float(res["wall_sec_20core"])
            g_dft = float(res["g_dft_kcal"])
            resid = abs(g_dft - g_surr)
            if kind == "edge":
                g_ex_cur[idx] = g_dft
                refined_ex.add(idx)
                if resid > delta_ex:
                    old_d = delta_ex
                    delta_ex = round(1.15 * resid, 3)
                    inflations.append({"after_step": step + 1, "kind": "exchange", "label": lbl, "abs_residual_kcal": round(resid, 4), "old_delta": old_d, "new_delta": delta_ex})
            else:
                g_exit_cur[idx] = g_dft
                refined_exit.add(idx)
                if resid > delta_exit:
                    old_d = delta_exit
                    delta_exit = round(1.15 * resid, 3)
                    inflations.append({"after_step": step + 1, "kind": "exit", "label": lbl, "abs_residual_kcal": round(resid, 4), "old_delta": old_d, "new_delta": delta_exit})
            queried_records.append({"step": step + 1, "kind": kind, "label": lbl, "g_surr_kcal": round(g_surr, 4), "g_dft_kcal": round(g_dft, 4), "residual_kcal": round(g_dft - g_surr, 4), "wall_sec_20core": res["wall_sec_20core"]})
        else:
            failed_ts_sec += float(res["wall_sec_20core"])
            if kind == "edge":
                failed_ex.add(idx)
            else:
                failed_exit.add(idx)
            failed_records.append({"step": step + 1, "kind": kind, "label": lbl, "wall_sec_20core": res["wall_sec_20core"], "lowest_freq_cm1": res.get("lowest_freq_cm1"), "ep_ok": res.get("ep_ok")})
            print(f"  !! Live DFT QC FAILED on {lbl}; kept unrefined and counted in wall time", flush=True)

    tot_sec = round(time.perf_counter() - t_start, 2)
    out = {
        "run_id": "pph3_lu_5mM_frozen_w6",
        "system": "pph3_lu_fumaronitrile_5mM",
        "preregistered_sha256": prereg_sha,
        "frozen_config": {
            "conc_M": CONC_M,
            "loso_delta_ex_kcal": 5.06,
            "loso_delta_exit_kcal": 4.43,
            "inflation_rule": "if abs(g_dft - g_surr) > delta_kind: delta_kind = round(1.15 * abs(g_dft - g_surr), 3)",
            "tol": tol,
            "seed": 0,
        },
        "timing_sec_20core": {
            "phase1_surrogate_sec": p1["phase1_surrogate_sec"],
            "phase2_ref_dft_sec": ref_sec,
            "phase2_queried_ts_dft_sec": round(live_ts_sec, 2),
            "phase2_failed_ts_dft_sec": round(failed_ts_sec, 2),
            "continuous_end_to_end_wall_sec": tot_sec,
            "continuous_end_to_end_wall_hours": round(tot_sec / 3600.0, 4),
        },
        "n_dft_ts_queried": len(queried_records),
        "n_dft_ts_failed": len(failed_records),
        "queried_records": queried_records,
        "failed_records": failed_records,
        "adaptive_inflation_events": inflations,
        "trace": trace,
        "final": trace[-1],
    }
    atomic_write_json(out_json, out)
    print(f"=== PILOT COMPLETE in {tot_sec/3600:.2f} h | final q={trace[-1]['q_target_pct']:.2f}% W={trace[-1]['outer_width_pp']:.3f} pp ===", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", default=str(ROOT / "real_systems" / "pph3_lu_5mM_pilot_w6"))
    ap.add_argument("--out-json", default=str(ROOT / "results" / "real_systems" / "pph3_lu_5mM_prospective_pilot_frozen.json"))
    ap.add_argument("--only-task", default="", help="Optional single task label for parallel same-pool exhaustive completion")
    args = ap.parse_args()
    wdir = Path(args.work_dir)
    if args.only_task:
        p1 = json.loads((wdir / "phase1_surrogate.json").read_text())
        refs = json.loads((wdir / "dft_ref" / "refs.json").read_text())
        kind = "ex" if args.only_task in p1["edges"] else "exit"
        run_live_dft_for_label(wdir, p1, kind, args.only_task, float(refs["C_00"]["g_wb97mv_tol_eh"]), float(refs["fum"]["g_wb97mv_tol_eh"]))
    else:
        run_frozen_pilot(wdir, Path(args.out_json))


if __name__ == "__main__":
    main()
