#!/usr/bin/env python3
"""Wave-11 Plan 1B (Route A — MC1): Complete 16-State Uniform Full-DFT
(wB97M-V/def2-TZVPD(CPCM Toluene)//wB97X-3c(CPCM Toluene) OptTS Freq + Endpoints)
for PMe2(o-Tol)-Lu + EMN, Restoring C_1010 and C_1110.

Handles:
  - All 16 conformers (C_0000..C_1111) including wB97M-V SP on C_1010/C_1110
  - All 32 exchange TSs (rebuilding bound seeds for C_1010/C_1110 edges)
  - All 32 exit TSs (rebuilding bound seeds for C_1010/C_1110 exits via Kabsch
    alignment of EMN onto DFT-optimized C_1010 / C_1110)

Writes JSON immediately after OptTS Freq + wB97M-V SP, then appends bidirectional
DFT endpoint verification so results are never lost if walltime expires during endpoints.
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

os.environ.setdefault("ORCA_NPROCS", "16")
os.environ.setdefault("ORCA_MAXCORE", "3200")

from orca_mpi_env import atomic_write_json
from qc_pph3_lu_orca import XTB_BIN, write_xyz
from qc_wave8_tier3_16state import classify_16state, dihedral_deg, read_xyz
from repair_43_tasks import extract_imag_mode, parse_orca, run_orca

P1_FILE = RS / "wave8_16state_orca" / "phase1_16state.json"
OUT_DIR = RS / "wave8_16state_orca" / "dft_tasks"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _xtb_constrained(
    syms: list[str],
    coords: np.ndarray,
    dist_c: list[tuple[int, int, float]] | None = None,
    dih_c: list[tuple[int, int, int, int, float]] | None = None,
    fc: float = 2.5,
) -> np.ndarray:
    with tempfile.TemporaryDirectory(prefix="xtb_16s_") as td:
        tdir = Path(td)
        write_xyz(tdir / "in.xyz", syms, coords)
        lines = ["$constrain", f"  force constant={fc:.2f}"]
        for i, j, r in (dist_c or []):
            lines.append(f"  distance: {i+1}, {j+1}, {r:.3f}")
        for i, j, k, l, ang in (dih_c or []):
            lines.append(f"  dihedral: {i+1}, {j+1}, {k+1}, {l+1}, {ang:.2f}")
        lines.append("$end")
        (tdir / "xcontrol").write_text("\n".join(lines) + "\n")
        cmd = [XTB_BIN, "in.xyz", "--opt", "normal", "--gfn", "2", "--alpb", "toluene", "--input", "xcontrol"]
        env = dict(os.environ, OMP_NUM_THREADS="4", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
        subprocess.run(cmd, cwd=tdir, env=env, capture_output=True, text=True, check=False)
        ox = tdir / "xtbopt.xyz"
        return read_xyz(ox)[1] if ox.exists() else coords.copy()


def _load_bound_conformer_coords(tag: str, p1: dict) -> np.ndarray:
    """Return bound DFT coordinates for a conformer (falling back to phase1 xTB)."""
    for cand in (
        OUT_DIR / f"{tag}.json",
        OUT_DIR / f"{tag}_dft_check" / "wb97x3c" / "job.xyz",
    ):
        if cand.exists():
            if cand.suffix == ".json":
                d = json.loads(cand.read_text())
                if "coords" in d:
                    return np.array(d["coords"], dtype=float)
            else:
                return read_xyz(cand)[1]
    c = np.array(p1["conformers"][tag]["coords"], dtype=float)
    if float(np.linalg.norm(c[0] - c[1])) > 2.2:
        bits = p1["conformers"][tag]["bits"]
        c = _xtb_constrained(
            p1["symbols_zw"], c,
            dist_c=[(0, 1, 1.83)],
            dih_c=[(0, 1, 2, 4, 180.0 if bits[0] else 0.0), (1, 2, 4, 5, 180.0 if bits[1] else 0.0)],
            fc=3.0,
        )
    return c


def _kabsch_align_emn(c_target_zw: np.ndarray, c_template_exit: np.ndarray) -> np.ndarray:
    """Place EMN fragment from template exit onto target zwitterion by aligning C1-C2-C3-C4."""
    n_zw = len(c_target_zw)
    core = [0, 1, 2, 3, 4]
    P = c_template_exit[core]
    Q = c_target_zw[core]
    p0 = P.mean(axis=0)
    q0 = Q.mean(axis=0)
    H = (P - p0).T @ (Q - q0)
    U, _, Vt = np.linalg.svd(H)
    d = np.linalg.det(Vt.T @ U.T)
    R = Vt.T @ np.diag([1.0, 1.0, 1.0 if d >= 0 else -1.0]) @ U.T
    emn_moved = (c_template_exit[n_zw:] - p0) @ R.T + q0
    return np.vstack([c_target_zw, emn_moved])


def _verify_endpoints(
    wdir: Path,
    syms: list[str],
    c_ts: np.ndarray,
    log_ts: Path,
    bond_pair: tuple[int, int] | None = None,
) -> list[dict]:
    mode = extract_imag_mode(log_ts, len(syms))
    if mode is None:
        return []
    mn = np.linalg.norm(mode)
    if mn < 1e-8:
        return []
    unit = mode / mn
    eps = []
    for sign, ep_tag in ((+1.0, "ep_plus"), (-1.0, "ep_minus")):
        c_disp = c_ts + sign * 0.25 * unit
        log_ep, c_ep, _ = run_orca(
            wdir / ep_tag, syms, c_disp,
            "wB97X-3c TightSCF CPCM(Toluene) Opt",
            extra="%geom MaxIter 100 end",
        )
        pe = parse_orca(log_ep)
        ep_rec = {
            "tag": ep_tag,
            "terminated": pe.get("terminated"),
            "opt_converged": pe.get("opt_converged"),
            "basin": list(classify_16state(c_ep)),
            "r_P_C1_A": round(float(np.linalg.norm(c_ep[0] - c_ep[1])), 3),
            "e_wb97x3c_eh": pe.get("e_eh"),
        }
        if bond_pair is not None:
            ep_rec["r_bond_A"] = round(float(np.linalg.norm(c_ep[bond_pair[0]] - c_ep[bond_pair[1]])), 3)
        eps.append(ep_rec)
        print(f"    {ep_tag}: opt={ep_rec['opt_converged']} basin={ep_rec['basin']} r_PC={ep_rec['r_P_C1_A']} r_bond={ep_rec.get('r_bond_A')}", flush=True)
    return eps


def run_conformer(tag: str, p1: dict) -> None:
    out_f = OUT_DIR / f"{tag}.json"
    if out_f.exists():
        d_old = json.loads(out_f.read_text())
        if d_old.get("opt_converged") and d_old.get("g_wb97mv_tol_eh") is not None:
            print(f"  SKIP {tag} (already converged)", flush=True)
            return

    t0 = time.perf_counter()
    syms = p1["symbols_zw"]
    wdir = OUT_DIR / f"{tag}_w11"
    check_f = OUT_DIR / f"{tag}_dft_check.json"
    check_xyz = OUT_DIR / f"{tag}_dft_check" / "wb97x3c" / "job.xyz"

    if check_f.exists() and check_xyz.exists():
        # Reuse already-converged wB97X-3c Opt Freq for C_1010 / C_1110; just run wB97M-V SP!
        dc = json.loads(check_f.read_text())
        _, c_opt = read_xyz(check_xyz)
        p = {
            "terminated": dc.get("terminated"),
            "opt_converged": dc.get("opt_converged"),
            "lowest_freq_cm1": dc.get("lowest_freq_cm1"),
            "e_eh": dc.get("e_wb97x3c_eh"),
            "g_eh": dc.get("g_wb97x3c_eh"),
        }
        print(f"  Reusing converged wB97X-3c Opt Freq for {tag}, running wB97M-V SP...", flush=True)
    else:
        c_seed = _load_bound_conformer_coords(tag, p1)
        log_opt, c_opt, _ = run_orca(
            wdir / "wb97x3c", syms, c_seed,
            "wB97X-3c TightSCF CPCM(Toluene) Opt Freq",
            extra="%geom MaxIter 150 end",
        )
        p = parse_orca(log_opt)

    log_tol, _, _ = run_orca(
        wdir / "wb97mv_tol", syms, c_opt,
        "wB97M-V def2-TZVPD def2/J RIJCOSX TightSCF CPCM(Toluene)",
    )
    p_tol = parse_orca(log_tol)
    g_corr = (p["g_eh"] - p["e_eh"]) if (p.get("g_eh") is not None and p.get("e_eh") is not None) else None
    g_tol = (p_tol["e_eh"] + g_corr) if (p_tol.get("e_eh") is not None and g_corr is not None) else None
    rec = {
        "tag": tag,
        "kind": "conformer",
        "target_bits": p1["conformers"][tag]["bits"],
        "dft_final_bits": list(classify_16state(c_opt)),
        "r_P_C1_opt_A": round(float(np.linalg.norm(c_opt[0] - c_opt[1])), 3),
        "terminated": p.get("terminated"),
        "opt_converged": p.get("opt_converged"),
        "lowest_freq_cm1": p.get("lowest_freq_cm1"),
        "e_wb97x3c_eh": p.get("e_eh"),
        "g_wb97x3c_eh": p.get("g_eh"),
        "g_corr_eh": g_corr,
        "e_wb97mv_tol_eh": p_tol.get("e_eh"),
        "g_wb97mv_tol_eh": g_tol,
        "coords": c_opt.tolist(),
        "symbols": syms,
        "wall_sec": round(time.perf_counter() - t0, 2),
    }
    atomic_write_json(out_f, rec)
    print(f"  DONE {tag}: opt={rec['opt_converged']} f0={rec['lowest_freq_cm1']} bits={rec['dft_final_bits']} r_PC={rec['r_P_C1_opt_A']} G_tol={g_tol} ({rec['wall_sec']:.0f}s)", flush=True)


def run_exchange_ts(tag: str, p1: dict, do_endpoints: bool = True) -> None:
    out_f = OUT_DIR / f"{tag}.json"
    if out_f.exists():
        d_old = json.loads(out_f.read_text())
        if (
            d_old.get("opt_converged")
            and (d_old.get("lowest_freq_cm1") or 0.0) < -20.0
            and d_old.get("g_wb97mv_tol_eh") is not None
            and (d_old.get("r_P_C1_ts_A") or 9.9) < 2.35
        ):
            print(f"  SKIP {tag} (already converged, f0={d_old.get('lowest_freq_cm1')})", flush=True)
            return

    t0 = time.perf_counter()
    ex = p1["exchanges"][tag]
    syms = p1["symbols_zw"]
    dih_atoms = [int(x) for x in ex["dih_atoms"]]
    c_seed = np.array(ex["coords"], dtype=float)
    r_pc_raw = float(np.linalg.norm(c_seed[0] - c_seed[1]))
    peak_ang = float(ex.get("peak_angle_deg", 90.0))

    if r_pc_raw > 2.25:
        # Rebuild clean bound seed from DFT-converged endpoint conformer (C_1010 / C_1110)
        base_state = ex["u"] if ex["u"] in ("C_1010", "C_1110") else ex["v"]
        print(f"  Rebuilding bound seed for {tag} (raw r_PC={r_pc_raw:.2f} A) from {base_state}...", flush=True)
        c_base = _load_bound_conformer_coords(base_state, p1)
        cur_a = dihedral_deg(c_base, *dih_atoms)
        dd = ((peak_ang - cur_a + 180.0) % 360.0) - 180.0
        c_seed = c_base.copy()
        for frac in (0.5, 1.0):
            c_seed = _xtb_constrained(
                syms, c_seed,
                dist_c=[(0, 1, 1.83)],
                dih_c=[(*dih_atoms, cur_a + frac * dd)],
                fc=3.0,
            )
    else:
        cur_ang = dihedral_deg(c_seed, *dih_atoms)
        c_seed = _xtb_constrained(syms, c_seed, dist_c=[(0, 1, 1.83)], dih_c=[(*dih_atoms, cur_ang)], fc=2.5)

    act_str = " ".join(str(i) for i in dih_atoms)
    wdir = OUT_DIR / f"{tag}_w11"
    extra = f"%geom Calc_Hess true Recalc_Hess 8 TS_Active_Atoms {{{act_str}}} end Trust 0.08 MaxIter 150 end"
    log_ts, c_ts, _ = run_orca(wdir / "wb97x3c", syms, c_seed, "wB97X-3c TightSCF CPCM(Toluene) OptTS Freq", extra=extra)
    p = parse_orca(log_ts)

    # Retry once with tighter step and shifted peak angle if failed
    if (not p.get("opt_converged")) or (p.get("lowest_freq_cm1") or 0.0) > -20.0:
        print(f"  RETRY {tag} (attempt 1: opt={p.get('opt_converged')} f0={p.get('lowest_freq_cm1')})...", flush=True)
        c_retry = _xtb_constrained(syms, c_seed, dist_c=[(0, 1, 1.83)], dih_c=[(*dih_atoms, peak_ang)], fc=3.5)
        extra2 = f"%geom Calc_Hess true Recalc_Hess 5 TS_Active_Atoms {{{act_str}}} end Trust 0.05 MaxIter 150 end"
        log_ts2, c_ts2, _ = run_orca(wdir / "wb97x3c_r2", syms, c_retry, "wB97X-3c TightSCF CPCM(Toluene) OptTS Freq", extra=extra2)
        p2 = parse_orca(log_ts2)
        if p2.get("opt_converged") and (p2.get("lowest_freq_cm1") or 0.0) < -20.0:
            log_ts, c_ts, p = log_ts2, c_ts2, p2

    log_tol, _, _ = run_orca(wdir / "wb97mv_tol", syms, c_ts, "wB97M-V def2-TZVPD def2/J RIJCOSX TightSCF CPCM(Toluene)")
    p_tol = parse_orca(log_tol)
    g_corr = (p["g_eh"] - p["e_eh"]) if (p.get("g_eh") is not None and p.get("e_eh") is not None) else None
    g_tol = (p_tol["e_eh"] + g_corr) if (p_tol.get("e_eh") is not None and g_corr is not None) else None

    rec = {
        "tag": tag,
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
    atomic_write_json(out_f, rec)
    print(f"  SAVED {tag}: opt={rec['opt_converged']} f0={rec['lowest_freq_cm1']} r_PC={rec['r_P_C1_ts_A']} G_tol={g_tol} ({rec['wall_sec']:.0f}s)", flush=True)

    if do_endpoints and rec["opt_converged"]:
        eps = _verify_endpoints(wdir, syms, c_ts, log_ts, bond_pair=None)
        rec["endpoints"] = eps
        rec["wall_sec"] = round(time.perf_counter() - t0, 2)
        atomic_write_json(out_f, rec)


def run_exit_ts(tag: str, p1: dict, do_endpoints: bool = True) -> None:
    out_f = OUT_DIR / f"{tag}.json"
    if out_f.exists():
        d_old = json.loads(out_f.read_text())
        if (
            d_old.get("opt_converged")
            and (d_old.get("lowest_freq_cm1") or 0.0) < -50.0
            and d_old.get("g_wb97mv_tol_eh") is not None
            and (d_old.get("r_P_C1_ts_A") or 1.8) < 2.35
        ):
            print(f"  SKIP {tag} (already converged, f0={d_old.get('lowest_freq_cm1')})", flush=True)
            return

    t0 = time.perf_counter()
    xt = p1["exits"][tag]
    syms = p1["symbols_exit"]
    bp = tuple(int(x) for x in xt["bond_pair"])
    c_seed = np.array(xt["coords"], dtype=float)
    r_pc_raw = float(np.linalg.norm(c_seed[0] - c_seed[1]))

    if r_pc_raw > 2.25:
        st = xt["state"]
        tmpl_tag = "EXIT_1011_alpha" if xt["is_alpha"] else "EXIT_1000_gamma"
        if tmpl_tag not in p1["exits"]:
            tmpl_tag = "EXIT_1000_alpha" if xt["is_alpha"] else "EXIT_0000_gamma"
        print(f"  Rebuilding bound exit seed for {tag} (raw r_PC={r_pc_raw:.2f} A) from {st} + {tmpl_tag}...", flush=True)
        c_zw = _load_bound_conformer_coords(st, p1)
        c_tmpl = np.array(p1["exits"][tmpl_tag]["coords"], dtype=float)
        c_comb = _kabsch_align_emn(c_zw, c_tmpl)
        c_seed = _xtb_constrained(
            syms, c_comb,
            dist_c=[(0, 1, 1.83), (bp[0], bp[1], 2.20)],
            fc=3.0,
        )

    wdir = OUT_DIR / f"{tag}_w11"
    extra = f"%geom Calc_Hess true Recalc_Hess 8 TS_Active_Atoms {{{bp[0]} {bp[1]}}} end Trust 0.10 MaxIter 140 end"
    log_ts, c_ts, _ = run_orca(wdir / "wb97x3c", syms, c_seed, "wB97X-3c TightSCF CPCM(Toluene) OptTS Freq", extra=extra)
    p = parse_orca(log_ts)

    if (not p.get("opt_converged")) or (p.get("lowest_freq_cm1") or 0.0) > -50.0:
        print(f"  RETRY {tag} (attempt 1: opt={p.get('opt_converged')} f0={p.get('lowest_freq_cm1')})...", flush=True)
        c_retry = _xtb_constrained(syms, c_seed, dist_c=[(0, 1, 1.83), (bp[0], bp[1], 2.22)], fc=3.0)
        extra2 = f"%geom Calc_Hess true Recalc_Hess 5 TS_Active_Atoms {{{bp[0]} {bp[1]}}} end Trust 0.06 MaxIter 140 end"
        log_ts2, c_ts2, _ = run_orca(wdir / "wb97x3c_r2", syms, c_retry, "wB97X-3c TightSCF CPCM(Toluene) OptTS Freq", extra=extra2)
        p2 = parse_orca(log_ts2)
        if p2.get("opt_converged") and (p2.get("lowest_freq_cm1") or 0.0) < -50.0:
            log_ts, c_ts, p = log_ts2, c_ts2, p2

    log_tol, _, _ = run_orca(wdir / "wb97mv_tol", syms, c_ts, "wB97M-V def2-TZVPD def2/J RIJCOSX TightSCF CPCM(Toluene)")
    p_tol = parse_orca(log_tol)
    g_corr = (p["g_eh"] - p["e_eh"]) if (p.get("g_eh") is not None and p.get("e_eh") is not None) else None
    g_tol = (p_tol["e_eh"] + g_corr) if (p_tol.get("e_eh") is not None and g_corr is not None) else None

    rec = {
        "tag": tag,
        "kind": "exit",
        "state": xt["state"],
        "is_alpha": xt["is_alpha"],
        "bond_pair": list(bp),
        "r_bond_ts_A": round(float(np.linalg.norm(c_ts[bp[0]] - c_ts[bp[1]])), 3),
        "r_P_C1_ts_A": round(float(np.linalg.norm(c_ts[0] - c_ts[1])), 3),
        "ts_basin": list(classify_16state(c_ts)),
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
    atomic_write_json(out_f, rec)
    print(f"  SAVED {tag}: opt={rec['opt_converged']} f0={rec['lowest_freq_cm1']} r_CC={rec['r_bond_ts_A']} r_PC={rec['r_P_C1_ts_A']} G_tol={g_tol} ({rec['wall_sec']:.0f}s)", flush=True)

    if do_endpoints and rec["opt_converged"]:
        eps = _verify_endpoints(wdir, syms, c_ts, log_ts, bond_pair=bp)
        rec["endpoints"] = eps
        rec["wall_sec"] = round(time.perf_counter() - t0, 2)
        atomic_write_json(out_f, rec)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", required=True, help="Comma-separated list of conformer, EX_*, or EXIT_* tags")
    ap.add_argument("--no-endpoints", action="store_true", help="Skip bidirectional endpoints (faster)")
    args = ap.parse_args()
    p1 = json.loads(P1_FILE.read_text())
    for tag in [x.strip() for x in args.tags.split(",") if x.strip()]:
        if tag.startswith("C_"):
            run_conformer(tag, p1)
        elif tag.startswith("EX_"):
            run_exchange_ts(tag, p1, do_endpoints=not args.no_endpoints)
        elif tag.startswith("EXIT_"):
            run_exit_ts(tag, p1, do_endpoints=not args.no_endpoints)
        else:
            raise ValueError(f"Unknown tag: {tag}")


if __name__ == "__main__":
    main()
