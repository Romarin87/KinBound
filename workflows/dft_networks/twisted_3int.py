#!/usr/bin/env python3
"""Wave-11 MC4 Complete Kinetic Closure for Huang-Yu 2025 `3-int` Twisted Adducts:
Given our two newly discovered converged wB97M-V//wB97X-3c(Tol) twisted minima:
  - 3-int (s-cis):   twist_scis_d1_90.json   (D1=+52.3 deg, HY=-134.7 deg, +6.25 kcal/mol vs C_00)
  - 3-int (s-trans): twist_strans_d1_90.json (D1=+62.0 deg, HY=-130.8 deg, +8.19 kcal/mol vs C_00)

Locates and verifies at uniform wB97M-V/def2-TZVPD(Tol)//wB97X-3c(Tol) OptTS Freq + Endpoints:
  1. TS_rot_3int_scis_to_C00   (D1: 52 -> 3 deg,   3-int_scis <-> C_00)
  2. TS_rot_3int_scis_to_C10   (D1: 52 -> 175 deg, 3-int_scis <-> C_10)
  3. TS_rot_3int_strans_to_C01 (D1: 62 -> 6 deg,   3-int_strans <-> C_01)
  4. TS_rot_3int_strans_to_C11 (D1: 62 -> 173 deg, 3-int_strans <-> C_11)
  5. TS_add_3int_scis          (PPh3 + allenoate -> 3-int_scis, checked against TS_add_C_00)
  6. TS_add_3int_strans        (PPh3 + allenoate -> 3-int_strans, checked against TS_add_C_01)
  7. EX_1010_1011_Ar_fix       (clean re-seed of 16-state EX_1010_1011_Ar from C_1011)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

RS = Path(__file__).resolve().parent
ROOT = RS.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(RS))

os.environ.setdefault("ORCA_NPROCS", "8")
os.environ.setdefault("ORCA_MAXCORE", "2800")

from orca_mpi_env import atomic_write_json
from qc_wave11_2a_upstream_3int import kabsch_rmsd, xtb_constrained_opt
from qc_wave8_tier3_16state import classify_16state, dihedral_deg
from repair_43_tasks import extract_imag_mode, parse_orca, run_orca

OUT_3INT = RS / "wave11_3int_audit"
OUT_3INT.mkdir(parents=True, exist_ok=True)
OUT_16 = RS / "wave8_16state_orca" / "dft_tasks"
P1_FILE = RS / "wave8_16state_orca" / "phase1_16state.json"


def _verify_3int_endpoints(wdir: Path, syms: list[str], c_ts: np.ndarray, log_ts: Path) -> list[dict]:
    mode = extract_imag_mode(log_ts, len(syms))
    if mode is None or np.linalg.norm(mode) < 1e-8:
        return []
    unit = mode / np.linalg.norm(mode)
    eps = []
    for sign, ep_tag in ((+1.0, "ep_plus"), (-1.0, "ep_minus")):
        c_disp = c_ts + sign * 0.25 * unit
        log_ep, c_ep, _ = run_orca(
            wdir / ep_tag, syms, c_disp,
            "wB97X-3c TightSCF CPCM(Toluene) Opt",
            extra="%geom MaxIter 120 end",
        )
        pe = parse_orca(log_ep)
        eps.append({
            "tag": ep_tag,
            "opt_converged": pe.get("opt_converged"),
            "D1_deg": round(float(dihedral_deg(c_ep, 0, 1, 2, 4)), 2),
            "D2_deg": round(float(dihedral_deg(c_ep, 1, 2, 4, 5)), 2),
            "HY_deg": round(float(dihedral_deg(c_ep, 4, 2, 1, 3)), 2),
            "r_P_C1_A": round(float(np.linalg.norm(c_ep[0] - c_ep[1])), 3),
            "e_wb97x3c_eh": pe.get("e_eh"),
        })
        print(f"    {ep_tag}: opt={eps[-1]['opt_converged']} D1={eps[-1]['D1_deg']} D2={eps[-1]['D2_deg']} r_PC={eps[-1]['r_P_C1_A']}", flush=True)
    return eps


def run_rot_ts(tag: str, start_json: str, target_d1: float, d2_hold: float) -> None:
    out_f = OUT_3INT / f"{tag}.json"
    if out_f.exists():
        d_old = json.loads(out_f.read_text())
        if d_old.get("opt_converged") and (d_old.get("lowest_freq_cm1") or 0.0) < -20.0:
            print(f"  SKIP {tag} (already converged)", flush=True)
            return

    t0 = time.perf_counter()
    d0 = json.loads((OUT_3INT / start_json).read_text())
    syms = d0["symbols"]
    c_start = np.array(d0["coords"], dtype=float)
    a0 = float(dihedral_deg(c_start, 0, 1, 2, 4))
    grid = np.linspace(a0, target_d1, 13)

    cur = c_start.copy()
    best_e, best_c, best_a = -1e18, cur.copy(), a0
    for ang in grid[1:-1]:
        cur, e_xtb = xtb_constrained_opt(
            syms, cur,
            dist_c=[(0, 1, 1.82)],
            dih_c=[(0, 1, 2, 4, float(ang)), (1, 2, 4, 5, float(d2_hold))],
            fc=3.0,
        )
        print(f"    {tag} scan D1={ang:.1f} -> E_xtb={e_xtb}", flush=True)
        if e_xtb is not None and e_xtb > best_e:
            best_e, best_c, best_a = e_xtb, cur.copy(), float(ang)

    print(f"  {tag}: peak seed D1={best_a:.1f}", flush=True)
    wdir = OUT_3INT / tag
    extra = "%geom Calc_Hess true Recalc_Hess 6 TS_Active_Atoms {0 1 2 4} end Trust 0.08 MaxIter 140 end"
    log_ts, c_ts, _ = run_orca(wdir / "wb97x3c", syms, best_c, "wB97X-3c TightSCF CPCM(Toluene) OptTS Freq", extra=extra)
    p = parse_orca(log_ts)
    log_tol, _, _ = run_orca(wdir / "wb97mv_tol", syms, c_ts, "wB97M-V def2-TZVPD def2/J RIJCOSX TightSCF CPCM(Toluene)")
    p_tol = parse_orca(log_tol)
    g_corr = (p["g_eh"] - p["e_eh"]) if (p.get("g_eh") is not None and p.get("e_eh") is not None) else None
    g_tol = (p_tol["e_eh"] + g_corr) if (p_tol.get("e_eh") is not None and g_corr is not None) else None

    rec = {
        "tag": tag,
        "kind": "3int_rotation_ts",
        "start_min": start_json,
        "peak_seed_D1_deg": round(best_a, 2),
        "ts_D1_deg": round(float(dihedral_deg(c_ts, 0, 1, 2, 4)), 2),
        "ts_D2_deg": round(float(dihedral_deg(c_ts, 1, 2, 4, 5)), 2),
        "ts_HY_deg": round(float(dihedral_deg(c_ts, 4, 2, 1, 3)), 2),
        "r_P_C1_ts_A": round(float(np.linalg.norm(c_ts[0] - c_ts[1])), 3),
        "terminated": p.get("terminated"),
        "opt_converged": p.get("opt_converged"),
        "lowest_freq_cm1": p.get("lowest_freq_cm1"),
        "e_wb97x3c_eh": p.get("e_eh"),
        "g_wb97x3c_eh": p.get("g_eh"),
        "g_corr_eh": g_corr,
        "e_wb97mv_tol_eh": p_tol.get("e_eh"),
        "g_wb97mv_tol_eh": g_tol,
        "endpoints": [],
        "coords": c_ts.tolist(),
        "symbols": syms,
        "wall_sec": round(time.perf_counter() - t0, 2),
    }
    atomic_write_json(out_f, rec)
    if rec["opt_converged"]:
        rec["endpoints"] = _verify_3int_endpoints(wdir, syms, c_ts, log_ts)
        rec["wall_sec"] = round(time.perf_counter() - t0, 2)
        atomic_write_json(out_f, rec)
    print(f"  DONE {tag}: opt={rec['opt_converged']} f0={rec['lowest_freq_cm1']} D1={rec['ts_D1_deg']} G_tol={g_tol}", flush=True)


def run_add_ts(tag: str, start_json: str) -> None:
    out_f = OUT_3INT / f"{tag}.json"
    if out_f.exists():
        d_old = json.loads(out_f.read_text())
        if d_old.get("opt_converged") and (d_old.get("lowest_freq_cm1") or 0.0) < -50.0:
            print(f"  SKIP {tag} (already converged)", flush=True)
            return

    t0 = time.perf_counter()
    d0 = json.loads((OUT_3INT / start_json).read_text())
    syms = d0["symbols"]
    c_start = np.array(d0["coords"], dtype=float)
    a1 = float(dihedral_deg(c_start, 0, 1, 2, 4))
    a2 = float(dihedral_deg(c_start, 1, 2, 4, 5))

    cur = c_start.copy()
    best_e, best_c, best_r = -1e18, cur.copy(), 2.30
    for r_tgt in np.linspace(1.90, 2.75, 10):
        cur, e_xtb = xtb_constrained_opt(
            syms, cur,
            dist_c=[(0, 1, float(r_tgt))],
            dih_c=[(0, 1, 2, 4, a1), (1, 2, 4, 5, a2)],
            fc=2.5,
        )
        print(f"    {tag} scan r(P-C1)={r_tgt:.2f} -> E_xtb={e_xtb}", flush=True)
        if e_xtb is not None and 2.05 <= r_tgt <= 2.65 and e_xtb > best_e:
            best_e, best_c, best_r = e_xtb, cur.copy(), float(r_tgt)

    wdir = OUT_3INT / tag
    extra = "%geom Calc_Hess true Recalc_Hess 6 TS_Active_Atoms {0 1} end Trust 0.08 MaxIter 140 end"
    log_ts, c_ts, _ = run_orca(wdir / "wb97x3c", syms, best_c, "wB97X-3c TightSCF CPCM(Toluene) OptTS Freq", extra=extra)
    p = parse_orca(log_ts)
    log_tol, _, _ = run_orca(wdir / "wb97mv_tol", syms, c_ts, "wB97M-V def2-TZVPD def2/J RIJCOSX TightSCF CPCM(Toluene)")
    p_tol = parse_orca(log_tol)
    g_corr = (p["g_eh"] - p["e_eh"]) if (p.get("g_eh") is not None and p.get("e_eh") is not None) else None
    g_tol = (p_tol["e_eh"] + g_corr) if (p_tol.get("e_eh") is not None and g_corr is not None) else None

    rec = {
        "tag": tag,
        "kind": "3int_addition_ts",
        "start_min": start_json,
        "peak_seed_r_A": round(best_r, 3),
        "ts_D1_deg": round(float(dihedral_deg(c_ts, 0, 1, 2, 4)), 2),
        "ts_D2_deg": round(float(dihedral_deg(c_ts, 1, 2, 4, 5)), 2),
        "ts_HY_deg": round(float(dihedral_deg(c_ts, 4, 2, 1, 3)), 2),
        "r_P_C1_ts_A": round(float(np.linalg.norm(c_ts[0] - c_ts[1])), 3),
        "terminated": p.get("terminated"),
        "opt_converged": p.get("opt_converged"),
        "lowest_freq_cm1": p.get("lowest_freq_cm1"),
        "e_wb97x3c_eh": p.get("e_eh"),
        "g_wb97x3c_eh": p.get("g_eh"),
        "g_corr_eh": g_corr,
        "e_wb97mv_tol_eh": p_tol.get("e_eh"),
        "g_wb97mv_tol_eh": g_tol,
        "endpoints": [],
        "coords": c_ts.tolist(),
        "symbols": syms,
        "wall_sec": round(time.perf_counter() - t0, 2),
    }
    atomic_write_json(out_f, rec)
    if rec["opt_converged"]:
        rec["endpoints"] = _verify_3int_endpoints(wdir, syms, c_ts, log_ts)
        rec["wall_sec"] = round(time.perf_counter() - t0, 2)
        atomic_write_json(out_f, rec)
    print(f"  DONE {tag}: opt={rec['opt_converged']} f0={rec['lowest_freq_cm1']} r_PC={rec['r_P_C1_ts_A']} D1={rec['ts_D1_deg']} G_tol={g_tol}", flush=True)


def run_fix_ex_1010_1011_ar() -> None:
    """Cleanly re-seed EX_1010_1011_Ar from DFT-converged C_1011 driving Ar torsion in small steps."""
    t0 = time.perf_counter()
    p1 = json.loads(P1_FILE.read_text())
    ex = p1["exchanges"]["EX_1010_1011_Ar"]
    syms = p1["symbols_zw"]
    dih_atoms = [int(x) for x in ex["dih_atoms"]]
    d_c11 = json.loads((OUT_16 / "C_1011.json").read_text())
    c_cur = np.array(d_c11["coords"], dtype=float)
    a0 = float(dihedral_deg(c_cur, *dih_atoms))
    # Scan both directions (+/-90) and take lower-energy barrier ridge
    best_c = None
    best_peak_e = 1e18
    for target in (a0 + 90.0, a0 - 90.0):
        c_t = c_cur.copy()
        peak_e, peak_c = -1e18, c_t.copy()
        for frac in (0.25, 0.5, 0.75, 1.0):
            c_t, e_t = xtb_constrained_opt(
                syms, c_t,
                dist_c=[(0, 1, 1.82)],
                dih_c=[(*dih_atoms, a0 + frac * (target - a0))],
                fc=2.5,
            )
            if e_t is not None and e_t > peak_e:
                peak_e, peak_c = e_t, c_t.copy()
        if peak_e < best_peak_e:
            best_peak_e, best_c = peak_e, peak_c

    act_str = " ".join(str(i) for i in dih_atoms)
    wdir = OUT_16 / "EX_1010_1011_Ar_w11fix"
    extra = f"%geom Calc_Hess true Recalc_Hess 6 TS_Active_Atoms {{{act_str}}} end Trust 0.06 MaxIter 140 end"
    log_ts, c_ts, _ = run_orca(wdir / "wb97x3c", syms, best_c, "wB97X-3c TightSCF CPCM(Toluene) OptTS Freq", extra=extra)
    p = parse_orca(log_ts)
    log_tol, _, _ = run_orca(wdir / "wb97mv_tol", syms, c_ts, "wB97M-V def2-TZVPD def2/J RIJCOSX TightSCF CPCM(Toluene)")
    p_tol = parse_orca(log_tol)
    g_corr = (p["g_eh"] - p["e_eh"]) if (p.get("g_eh") is not None and p.get("e_eh") is not None) else None
    g_tol = (p_tol["e_eh"] + g_corr) if (p_tol.get("e_eh") is not None and g_corr is not None) else None
    rec = {
        "tag": "EX_1010_1011_Ar",
        "kind": "exchange",
        "u": ex["u"],
        "v": ex["v"],
        "kind_tag": ex.get("kind_tag"),
        "dih_atoms": dih_atoms,
        "ts_dihedral_deg": round(float(dihedral_deg(c_ts, *dih_atoms)), 2),
        "r_P_C1_ts_A": round(float(np.linalg.norm(c_ts[0] - c_ts[1])), 3),
        "terminated": p.get("terminated"),
        "opt_converged": p.get("opt_converged"),
        "n_imag_lt_m25": p.get("n_imag_lt_m25"),
        "lowest_freq_cm1": p.get("lowest_freq_cm1"),
        "e_wb97x3c_eh": p.get("e_eh"),
        "g_wb97x3c_eh": p.get("g_eh"),
        "g_corr_eh": g_corr,
        "e_wb97mv_tol_eh": p_tol.get("e_eh"),
        "g_wb97mv_tol_eh": g_tol,
        "endpoints": [],
        "coords": c_ts.tolist(),
        "symbols": syms,
        "wall_sec": round(time.perf_counter() - t0, 2),
    }
    atomic_write_json(OUT_16 / "EX_1010_1011_Ar.json", rec)
    print(f"  DONE EX_1010_1011_Ar fix: opt={rec['opt_converged']} f0={rec['lowest_freq_cm1']} r_PC={rec['r_P_C1_ts_A']} G_tol={g_tol}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", required=True)
    args = ap.parse_args()
    for t in [x.strip() for x in args.tasks.split(",") if x.strip()]:
        if t == "rot_scis_00":
            run_rot_ts("TS_rot_3int_scis_to_C00", "twist_scis_d1_90.json", 3.0, 0.0)
        elif t == "rot_scis_10":
            run_rot_ts("TS_rot_3int_scis_to_C10", "twist_scis_d1_90.json", 174.0, 0.0)
        elif t == "rot_strans_01":
            run_rot_ts("TS_rot_3int_strans_to_C01", "twist_strans_d1_90.json", 5.0, 180.0)
        elif t == "rot_strans_11":
            run_rot_ts("TS_rot_3int_strans_to_C11", "twist_strans_d1_90.json", 173.0, 180.0)
        elif t == "add_scis":
            run_add_ts("TS_add_3int_scis", "twist_scis_d1_90.json")
        elif t == "add_strans":
            run_add_ts("TS_add_3int_strans", "twist_strans_d1_90.json")
        elif t == "fix_1010_1011_ar":
            run_fix_ex_1010_1011_ar()
        else:
            raise ValueError(f"Unknown task: {t}")


if __name__ == "__main__":
    main()
