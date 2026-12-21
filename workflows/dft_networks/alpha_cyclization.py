#!/usr/bin/env python3
"""Wave-10 Plan B (MC2): EMN alpha-Channel 5-exo-trig Cyclization Commitment TSs
(TS_cyc_C_00_alpha & TS_cyc_C_11_alpha) at wB97M-V/def2-TZVPD(Tol)//wB97X-3c(Tol).

From converged open alpha-adduct intermediates INT_C_00_alpha / INT_C_11_alpha
(PPh3+-C1(=C3H2)-C2(CO2Me)-C47(Me)-C48-(CN)2), scans the ring-closing distance
r(C3-C48) from ~4.7 A down to 1.55 A at GFN2-xTB(ALPB Toluene) to obtain:
  1. Intact 5-membered cyclic phosphorus ylide minimum (CYC_YLIDE_C_xx_alpha),
  2. True 5-exo-trig cyclization TS (TS_cyc_C_xx_alpha) via OptTS Freq (with
     ORCA NEB-TS fallback if OptTS misses the ring-closing mode),
  3. Bidirectional wB97X-3c(Tol) endpoint optimization confirming one side opens
     to INT (r(C3-C48) > 2.6 A) and the other closes to CYC_YLIDE (r < 1.70 A).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

RS = Path(__file__).resolve().parent
ROOT = RS.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(RS))

os.environ.setdefault("ORCA_NPROCS", "20")
os.environ.setdefault("ORCA_MAXCORE", "3500")

from orca_mpi_env import atomic_write_json
from qc_pph3_lu_1b import _run_orca_min
from qc_pph3_lu_orca import XTB_BIN, run_xtb_sp, write_xyz
from qc_wave8_tier3_16state import read_xyz
from repair_43_tasks import extract_imag_mode, parse_orca, run_orca

OUT_DIR = RS / "wave10_alpha_cyc"
OUT_DIR.mkdir(parents=True, exist_ok=True)
W7_CYC_DIR = RS / "wave7_1b_orca" / "emn_alpha_cyc"
EMN_DIR = RS / "pph3_lu_1b_orca" / "asym_ethylidene_malononitrile"

RING_PAIR = (3, 48)   # C3 (=CH2) <-> C48 (-C(CN)2)
BOND_PC = (0, 1)      # P0-C1
BOND_CC1 = (2, 47)    # First alpha C-C bond


def xtb_constrained_opt(
    syms: list[str],
    coords: np.ndarray,
    dist_constraints: list[tuple[int, int, float]],
    fc: float = 1.5,
) -> tuple[np.ndarray, float | None]:
    with tempfile.TemporaryDirectory(prefix="xtb_acyc_") as td:
        tdir = Path(td)
        write_xyz(tdir / "in.xyz", syms, coords)
        lines = ["$constrain", f"  force constant={fc:.2f}"]
        for i, j, r in dist_constraints:
            lines.append(f"  distance: {i+1}, {j+1}, {r:.3f}")
        lines.append("$end")
        (tdir / "xcontrol").write_text("\n".join(lines) + "\n")
        cmd = [XTB_BIN, "in.xyz", "--opt", "normal", "--gfn", "2", "--alpb", "toluene", "--input", "xcontrol"]
        env = dict(os.environ, OMP_NUM_THREADS="4", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
        subprocess.run(cmd, cwd=tdir, env=env, capture_output=True, text=True, check=False)
        ox = tdir / "xtbopt.xyz"
        c_out = read_xyz(ox)[1] if ox.exists() else coords.copy()
        e_out = run_xtb_sp(syms, c_out, solvent="toluene")
        return c_out, (float(e_out) if e_out is not None else None)


def scan_ring_closure(syms: list[str], coords_int: np.ndarray) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    """Stepwise GFN2-xTB(Tol) scan of r(C3-C48) from open intermediate down to 1.55 A."""
    r0 = float(np.linalg.norm(coords_int[RING_PAIR[0]] - coords_int[RING_PAIR[1]]))
    r_pc = float(np.linalg.norm(coords_int[BOND_PC[0]] - coords_int[BOND_PC[1]]))
    r_cc1 = float(np.linalg.norm(coords_int[BOND_CC1[0]] - coords_int[BOND_CC1[1]]))
    grid = np.linspace(min(r0, 4.4), 1.55, 18)

    cur = coords_int.copy()
    scan_pts: list[dict] = []
    coords_list: list[np.ndarray] = []
    for r_tgt in grid:
        cur, e_xtb = xtb_constrained_opt(
            syms, cur,
            [(BOND_PC[0], BOND_PC[1], r_pc), (BOND_CC1[0], BOND_CC1[1], r_cc1), (RING_PAIR[0], RING_PAIR[1], float(r_tgt))],
            fc=2.0,
        )
        r_act = float(np.linalg.norm(cur[RING_PAIR[0]] - cur[RING_PAIR[1]]))
        r_c1 = float(np.linalg.norm(cur[BOND_CC1[0]] - cur[BOND_CC1[1]]))
        scan_pts.append({"r_target_A": round(float(r_tgt), 3), "r_C3_C48_A": round(r_act, 3), "r_C2_C47_A": round(r_c1, 3), "e_xtb_tol_eh": e_xtb})
        coords_list.append(cur.copy())
        print(f"    scan r_tgt={r_tgt:.2f} -> r(3-48)={r_act:.2f} r(2-47)={r_c1:.2f} E_xtb={e_xtb}", flush=True)

    # Peak inside the bond-forming window [1.75, 3.00] A
    cands = [i for i, pt in enumerate(scan_pts) if 1.75 <= pt["r_C3_C48_A"] <= 3.00 and pt["e_xtb_tol_eh"] is not None]
    peak_i = max(cands, key=lambda i: scan_pts[i]["e_xtb_tol_eh"]) if cands else len(scan_pts) // 2
    print(f"  Peak scan point idx={peak_i}: r(3-48)={scan_pts[peak_i]['r_C3_C48_A']:.3f} A, E={scan_pts[peak_i]['e_xtb_tol_eh']}", flush=True)
    return coords_list[peak_i], coords_list[-1], scan_pts


def verify_ts_endpoints(wdir: Path, syms: list[str], c_ts: np.ndarray, log_ts: Path) -> list[dict]:
    mode = extract_imag_mode(log_ts, len(syms))
    if mode is None:
        return []
    m_norm = np.linalg.norm(mode)
    if m_norm < 1e-8:
        return []
    unit = mode / m_norm
    eps = []
    for sign, ep_tag in ((+1.0, "ep_plus"), (-1.0, "ep_minus")):
        c_disp = c_ts + sign * 0.25 * unit
        log_ep, c_ep, _ = run_orca(wdir / ep_tag, syms, c_disp, "wB97X-3c TightSCF CPCM(Toluene) Opt", extra="%geom MaxIter 120 end")
        pe = parse_orca(log_ep)
        r_ring = float(np.linalg.norm(c_ep[RING_PAIR[0]] - c_ep[RING_PAIR[1]]))
        r_cc1 = float(np.linalg.norm(c_ep[BOND_CC1[0]] - c_ep[BOND_CC1[1]]))
        r_pc = float(np.linalg.norm(c_ep[BOND_PC[0]] - c_ep[BOND_PC[1]]))
        eps.append({
            "tag": ep_tag,
            "terminated": pe.get("terminated"),
            "opt_converged": pe.get("opt_converged"),
            "r_C3_C48_A": round(r_ring, 3),
            "r_C2_C47_A": round(r_cc1, 3),
            "r_P_C1_A": round(r_pc, 3),
            "e_wb97x3c_eh": pe.get("e_eh"),
        })
        print(f"    {ep_tag}: opt={pe.get('opt_converged')} r(3-48)={r_ring:.3f} r(2-47)={r_cc1:.3f} r(P-C1)={r_pc:.3f}", flush=True)
    return eps


def run_channel(ch: str) -> None:
    print(f"=== MC2 EMN alpha cyclization channel: {ch} ===", flush=True)
    # 1. Load or build open intermediate INT_C_xx_alpha
    int_f = OUT_DIR / f"INT_{ch}_alpha.json"
    if ch == "C_00" and (W7_CYC_DIR / "INT_C_00_alpha.json").exists() and not int_f.exists():
        d0 = json.loads((W7_CYC_DIR / "INT_C_00_alpha.json").read_text())
        atomic_write_json(int_f, d0)
        print("  Reused converged INT_C_00_alpha from wave7_1b_orca", flush=True)
    elif not int_f.exists():
        # Build INT_C_11_alpha from CHEM_C_11_alpha ep_plus (r(2-47) = 1.556 A)
        ep_xyz = EMN_DIR / "CHEM_C_11_alpha" / "ep_plus" / "job.xyz"
        if ep_xyz.exists():
            s0, c0 = read_xyz(ep_xyz)
        else:
            d11 = json.loads((EMN_DIR / "CHEM_C_11_alpha.json").read_text())
            s0, c0 = d11["symbols"], np.array(d11["coords"], dtype=float)
            c0, _ = xtb_constrained_opt(s0, c0, [(BOND_PC[0], BOND_PC[1], 1.82), (BOND_CC1[0], BOND_CC1[1], 1.55)], fc=2.0)
        rec_int = _run_orca_min(OUT_DIR / f"INT_{ch}_alpha", f"INT_{ch}_alpha", s0, c0)
        rec_int["symbols"] = s0
        c_opt = np.array(rec_int["coords"])
        rec_int["r_C2_C47_A"] = round(float(np.linalg.norm(c_opt[BOND_CC1[0]] - c_opt[BOND_CC1[1]])), 3)
        rec_int["r_C3_C48_A"] = round(float(np.linalg.norm(c_opt[RING_PAIR[0]] - c_opt[RING_PAIR[1]])), 3)
        atomic_write_json(int_f, rec_int)
        print(f"  DONE INT_{ch}_alpha: opt={rec_int.get('opt_converged')} r(2-47)={rec_int['r_C2_C47_A']} r(3-48)={rec_int['r_C3_C48_A']}", flush=True)

    d_int = json.loads(int_f.read_text())
    syms = d_int["symbols"]
    c_int = np.array(d_int["coords"], dtype=float)

    # 2. Scan r(C3-C48) to seed TS and closed 5-ring ylide
    c_ts_seed, c_cyc_seed, scan_pts = scan_ring_closure(syms, c_int)

    # 3. Optimize true 5-ring cyclic phosphorus ylide CYC_YLIDE_C_xx_alpha
    cyc_f = OUT_DIR / f"CYC_YLIDE_{ch}_alpha.json"
    if not cyc_f.exists():
        rec_cyc = _run_orca_min(OUT_DIR / f"CYC_YLIDE_{ch}_alpha", f"CYC_YLIDE_{ch}_alpha", syms, c_cyc_seed)
        rec_cyc["symbols"] = syms
        c_opt = np.array(rec_cyc["coords"])
        rec_cyc["r_C2_C47_A"] = round(float(np.linalg.norm(c_opt[BOND_CC1[0]] - c_opt[BOND_CC1[1]])), 3)
        rec_cyc["r_C3_C48_A"] = round(float(np.linalg.norm(c_opt[RING_PAIR[0]] - c_opt[RING_PAIR[1]])), 3)
        rec_cyc["r_P_C1_A"] = round(float(np.linalg.norm(c_opt[BOND_PC[0]] - c_opt[BOND_PC[1]])), 3)
        atomic_write_json(cyc_f, rec_cyc)
        print(f"  DONE CYC_YLIDE_{ch}_alpha: opt={rec_cyc.get('opt_converged')} f0={rec_cyc.get('lowest_freq_cm1')} r(3-48)={rec_cyc['r_C3_C48_A']} r(2-47)={rec_cyc['r_C2_C47_A']}", flush=True)
    d_cyc = json.loads(cyc_f.read_text())
    c_cyc = np.array(d_cyc["coords"], dtype=float)

    # 4. Optimize TS_cyc_C_xx_alpha via OptTS Freq with TS_Active_Atoms {1 2 3 47 48}
    ts_f = OUT_DIR / f"TS_cyc_{ch}_alpha.json"
    if ts_f.exists():
        print(f"  SKIP {ts_f.name} (exists)", flush=True)
        return

    t0 = time.perf_counter()
    wdir = OUT_DIR / f"TS_cyc_{ch}_alpha"
    geom_extra = "%geom Calc_Hess true Recalc_Hess 8 TS_Active_Atoms {1 2 3 47 48} end Trust 0.10 MaxIter 120 end"
    log_ts, c_ts, _ = run_orca(wdir / "wb97x3c", syms, c_ts_seed, "wB97X-3c TightSCF CPCM(Toluene) OptTS Freq", extra=geom_extra)
    p = parse_orca(log_ts)
    r_ring_ts = float(np.linalg.norm(c_ts[RING_PAIR[0]] - c_ts[RING_PAIR[1]]))
    r_cc1_ts = float(np.linalg.norm(c_ts[BOND_CC1[0]] - c_ts[BOND_CC1[1]]))
    print(f"  OptTS attempt 1: opt={p.get('opt_converged')} f0={p.get('lowest_freq_cm1')} r(3-48)={r_ring_ts:.3f} r(2-47)={r_cc1_ts:.3f}", flush=True)

    # Fallback to ORCA NEB-TS if OptTS missed ring-closing saddle
    used_neb = False
    if (not p.get("opt_converged")) or (p.get("lowest_freq_cm1") or 0.0) > -40.0 or not (1.70 <= r_ring_ts <= 2.90) or r_cc1_ts > 1.85:
        print("  Triggering ORCA NEB-TS fallback between INT and CYC_YLIDE...", flush=True)
        neb_dir = wdir / "neb_ts"
        neb_dir.mkdir(parents=True, exist_ok=True)
        prod_xyz = neb_dir / "product.xyz"
        write_xyz(prod_xyz, syms, c_cyc)
        neb_extra = (
            f'%neb NEB_End_XYZFile "{prod_xyz}" NImages 6 PreOpt false end\n'
            "%geom Calc_Hess true Recalc_Hess 10 Trust 0.10 MaxIter 120 end"
        )
        log_neb, c_neb, _ = run_orca(neb_dir, syms, c_int, "wB97X-3c TightSCF CPCM(Toluene) NEB-TS Freq", extra=neb_extra)
        p_neb = parse_orca(log_neb)
        r_ring_neb = float(np.linalg.norm(c_neb[RING_PAIR[0]] - c_neb[RING_PAIR[1]]))
        print(f"  NEB-TS result: opt={p_neb.get('opt_converged')} f0={p_neb.get('lowest_freq_cm1')} r(3-48)={r_ring_neb:.3f}", flush=True)
        if p_neb.get("opt_converged") and (p_neb.get("lowest_freq_cm1") or 0.0) < -40.0 and 1.70 <= r_ring_neb <= 2.90:
            log_ts, c_ts, p = log_neb, c_neb, p_neb
            r_ring_ts = r_ring_neb
            r_cc1_ts = float(np.linalg.norm(c_ts[BOND_CC1[0]] - c_ts[BOND_CC1[1]]))
            used_neb = True

    # wB97M-V/def2-TZVPD(Tol) SP + bidirectional endpoints
    log_tol, _, _ = run_orca(wdir / "wb97mv_tol", syms, c_ts, "wB97M-V def2-TZVPD def2/J RIJCOSX TightSCF CPCM(Toluene)")
    p_tol = parse_orca(log_tol)
    g_corr = (p["g_eh"] - p["e_eh"]) if (p.get("g_eh") is not None and p.get("e_eh") is not None) else None
    g_tol = (p_tol["e_eh"] + g_corr) if (p_tol.get("e_eh") is not None and g_corr is not None) else None
    eps = verify_ts_endpoints(wdir, syms, c_ts, log_ts)

    rec = {
        "tag": f"TS_cyc_{ch}_alpha",
        "channel": ch,
        "used_neb_ts": used_neb,
        "ring_pair": list(RING_PAIR),
        "r_C3_C48_ts_A": round(r_ring_ts, 3),
        "r_C2_C47_ts_A": round(r_cc1_ts, 3),
        "terminated": p.get("terminated"),
        "opt_converged": p.get("opt_converged"),
        "n_imag_lt_m25": p.get("n_imag_lt_m25"),
        "lowest_freq_cm1": p.get("lowest_freq_cm1"),
        "e_wb97x3c_eh": p.get("e_eh"),
        "g_wb97x3c_eh": p.get("g_eh"),
        "g_corr_eh": g_corr,
        "e_wb97mv_tol_eh": p_tol.get("e_eh"),
        "g_wb97mv_tol_eh": g_tol,
        "endpoints": eps,
        "scan_summary": scan_pts,
        "coords": c_ts.tolist(),
        "symbols": syms,
        "wall_sec_20core": round(time.perf_counter() - t0, 2),
    }
    atomic_write_json(ts_f, rec)
    print(f"=== DONE TS_cyc_{ch}_alpha: opt={rec['opt_converged']} f0={rec['lowest_freq_cm1']} r(3-48)={rec['r_C3_C48_ts_A']} G_tol={g_tol} ({rec['wall_sec_20core']:.0f}s) ===", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--channel", required=True, choices=["C_00", "C_11"])
    args = ap.parse_args()
    run_channel(args.channel)


if __name__ == "__main__":
    main()
