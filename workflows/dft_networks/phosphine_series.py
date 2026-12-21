#!/usr/bin/env python3
"""Wave-9 Plan B (MC3 & MC10): Systematic Phosphine Ligand Causal Series
(PMe3, PMe2Ph, PMePh2) Under Unified wB97M-V/def2-TZVPD(Tol)//wB97X-3c(Tol) Protocol.

Together with existing PPh3 and PMe2(o-Tol), forms a 5-ligand steric/electronic series
on the asymmetric Lu [3+2] cycloaddition with 2-ethylidenemalononitrile (EMN):
  - Grafts Ph -> Me directly onto converged 47-atom PPh3 zwitterion / exchange TSs
    and 58-atom PPh3-Lu + EMN exit TSs (preserving reactive coordinates).
  - Pre-relaxes at GFN2-xTB(ALPB Toluene) with bond/dihedral restraint, scores with
    float64 MACE-OMol+ALPB + GFN2-xTB(Tol) (also enabling blind prospective MC10 test
    on PMe3-Lu + EMN!), then runs full wB97X-3c(Tol) Opt/OptTS Freq + wB97M-V/def2-TZVPD(Tol)
    single points on every conformer, exchange TS, and exit TS.
"""
from __future__ import annotations

import argparse
import json
import math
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
from qc_pph3_lu_1b import _run_orca_min, mace_batch_score
from qc_pph3_lu_orca import XTB_BIN, run_xtb_sp, write_xyz
from qc_wave8_tier3_16state import _add_methyl_at, dihedral_deg, read_xyz
from repair_43_tasks import extract_imag_mode, parse_orca, run_orca

OUT_ROOT = RS / "wave9_ligand_series"
OUT_ROOT.mkdir(parents=True, exist_ok=True)
EMN_DIR = RS / "pph3_lu_1b_orca" / "asym_ethylidene_malononitrile"
PPH3_DIR = RS / "pph3_lu_orca"


def graft_phosphine(
    syms_pph3: list[str],
    coords_pph3: np.ndarray,
    ligand: str,
) -> tuple[list[str], np.ndarray]:
    """Replace 1, 2, or 3 phenyl rings of 47-atom PPh3 zwitterion (or 58-atom EMN TS) with methyls.

    Original PPh3 indexing:
      0..13 : P + allenoate (14 atoms)
      14..24: Ph1 (C14 ipso + 10)
      25..35: Ph2 (C25 ipso + 10)
      36..46: Ph3 (C36 ipso + 10)
      47..57: optional EMN (11 atoms)
    """
    n_tot = len(syms_pph3)
    has_emn = n_tot == 58
    assert n_tot in (47, 58), f"Unexpected atom count: {n_tot}"

    c = np.asarray(coords_pph3, dtype=float)
    s_out = list(syms_pph3[:14])
    c_parts = [c[:14].copy()]

    # Decide which rings stay Ph vs become Me
    keep_rings = {
        "PMePh2": (True, True, False),
        "PMe2Ph": (True, False, False),
        "PMe3": (False, False, False),
    }[ligand]
    ring_slices = [(14, 25), (25, 36), (36, 47)]

    for keep, (a, b) in zip(keep_rings, ring_slices):
        if keep:
            s_out.extend(syms_pph3[a:b])
            c_parts.append(c[a:b].copy())
        else:
            s_out.extend(["C", "H", "H", "H"])
            c_parts.append(_add_methyl_at(c[0], c[a], r_cc=1.82))

    if has_emn:
        s_out.extend(syms_pph3[47:58])
        c_parts.append(c[47:58].copy())

    return s_out, np.vstack(c_parts)


def classify_4state(c: np.ndarray) -> tuple[int, int]:
    """(b0=Z/E, b1=est) matching curated PPh3-Lu convention."""
    d_ze = dihedral_deg(c, 0, 1, 2, 4)
    d_est = dihedral_deg(c, 1, 2, 4, 5)
    return (0 if abs(d_ze) < 90.0 else 1, 0 if abs(d_est) < 90.0 else 1)


def xtb_prerelax(
    syms: list[str],
    coords: np.ndarray,
    dist_constraints: list[tuple[int, int, float]] | None = None,
    dih_constraints: list[tuple[int, int, int, int, float]] | None = None,
    fc: float = 1.5,
) -> tuple[np.ndarray, float | None]:
    with tempfile.TemporaryDirectory(prefix="xtb_lig_") as td:
        tdir = Path(td)
        write_xyz(tdir / "in.xyz", syms, coords)
        cmd = [XTB_BIN, "in.xyz", "--opt", "normal", "--gfn", "2", "--alpb", "toluene"]
        if dist_constraints or dih_constraints:
            lines = ["$constrain", f"  force constant={fc:.2f}"]
            for i, j, r in (dist_constraints or []):
                lines.append(f"  distance: {i+1}, {j+1}, {r:.3f}")
            for i, j, k, l, ang in (dih_constraints or []):
                lines.append(f"  dihedral: {i+1}, {j+1}, {k+1}, {l+1}, {ang:.2f}")
            lines.append("$end")
            (tdir / "xcontrol").write_text("\n".join(lines) + "\n")
            cmd += ["--input", "xcontrol"]
        env = dict(os.environ, OMP_NUM_THREADS="4", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
        subprocess.run(cmd, cwd=tdir, env=env, capture_output=True, text=True, check=False)
        ox = tdir / "xtbopt.xyz"
        c_out = read_xyz(ox)[1] if ox.exists() else coords.copy()
        e_out = run_xtb_sp(syms, c_out, solvent="toluene")
        return c_out, (float(e_out) if e_out is not None else None)


def _find_pph3_xyz(candidates: list[Path]) -> tuple[list[str], np.ndarray]:
    for p in candidates:
        if p.exists():
            return read_xyz(p)
    raise FileNotFoundError(f"None of {candidates} exist")


def _run_ts_full(
    wdir: Path,
    tag: str,
    syms: list[str],
    coords: np.ndarray,
    bond_pair: tuple[int, int] | None = None,
) -> dict:
    t0 = time.perf_counter()
    # Surrogate energies at xTB seed geometry (for blind prospective MC10 evaluation)
    e_xtb_tol_seed = run_xtb_sp(syms, coords, solvent="toluene")
    e_xtb_gas_seed = run_xtb_sp(syms, coords, solvent=None)

    geom_extra = "%geom Calc_Hess true Recalc_Hess 10 Trust 0.12 MaxIter 100 end"
    log_ts, c_ts, _ = run_orca(wdir / "wb97x3c", syms, coords, "wB97X-3c TightSCF CPCM(Toluene) OptTS Freq", extra=geom_extra)
    p = parse_orca(log_ts)
    log_tol, _, _ = run_orca(wdir / "wb97mv_tol", syms, c_ts, "wB97M-V def2-TZVPD def2/J RIJCOSX TightSCF CPCM(Toluene)")
    p_tol = parse_orca(log_tol)
    g_corr = (p["g_eh"] - p["e_eh"]) if (p.get("g_eh") is not None and p.get("e_eh") is not None) else None
    g_tol = (p_tol["e_eh"] + g_corr) if (p_tol.get("e_eh") is not None and g_corr is not None) else None

    e_xtb_tol_dft = run_xtb_sp(syms, c_ts, solvent="toluene")
    e_xtb_gas_dft = run_xtb_sp(syms, c_ts, solvent=None)

    rec = {
        "tag": tag,
        "terminated": p.get("terminated"),
        "opt_converged": p.get("opt_converged"),
        "n_imag_lt_m25": p.get("n_imag_lt_m25"),
        "lowest_freq_cm1": p.get("lowest_freq_cm1"),
        "ts_basin": list(classify_4state(c_ts)),
        "e_wb97x3c_eh": p.get("e_eh"),
        "g_wb97x3c_eh": p.get("g_eh"),
        "g_corr_eh": g_corr,
        "e_wb97mv_tol_eh": p_tol.get("e_eh"),
        "g_wb97mv_tol_eh": g_tol,
        "e_xtb_tol_seed_eh": e_xtb_tol_seed,
        "e_xtb_gas_seed_eh": e_xtb_gas_seed,
        "e_xtb_tol_dft_eh": e_xtb_tol_dft,
        "e_xtb_gas_dft_eh": e_xtb_gas_dft,
        "seed_coords": coords.tolist(),
        "coords": c_ts.tolist(),
        "symbols": syms,
        "wall_sec_20core": round(time.perf_counter() - t0, 2),
    }
    if bond_pair is not None:
        rec["bond_pair"] = list(bond_pair)
        rec["r_bond_ts_A"] = round(float(np.linalg.norm(c_ts[bond_pair[0]] - c_ts[bond_pair[1]])), 3)
    return rec


def run_ligand(ligand: str, only_tags: set[str] | None = None) -> None:
    ldir = OUT_ROOT / ligand
    ldir.mkdir(parents=True, exist_ok=True)
    print(f"=== Starting unified DFT ligand campaign: {ligand} (tags={sorted(only_tags) if only_tags else 'ALL'}) ===", flush=True)

    # Offset for EMN atoms after grafting
    emn_offset = {"PMePh2": 40, "PMe2Ph": 33, "PMe3": 26}[ligand]

    # 1. Conformers C_00 (reference minimum) + C_01, C_10, C_11
    for cname in ("C_00", "C_01", "C_10", "C_11"):
        if only_tags is not None and cname not in only_tags:
            continue
        out_f = ldir / f"{cname}.json"
        if out_f.exists():
            print(f"  SKIP {cname}", flush=True)
            continue
        s0, c0 = _find_pph3_xyz([PPH3_DIR / cname / "wb97x3c" / "job.xyz"])
        sl, cl = graft_phosphine(s0, c0, ligand)
        cl_opt, _ = xtb_prerelax(sl, cl, dist_constraints=[(0, 1, float(np.linalg.norm(cl[0] - cl[1])))], fc=0.5)
        rec = _run_orca_min(ldir / cname, cname, sl, cl_opt)
        rec["basin"] = list(classify_4state(np.array(rec["coords"])))
        rec["symbols"] = sl
        rec["e_xtb_tol_dft_eh"] = run_xtb_sp(sl, np.array(rec["coords"]), solvent="toluene")
        rec["e_xtb_gas_dft_eh"] = run_xtb_sp(sl, np.array(rec["coords"]), solvent=None)
        atomic_write_json(out_f, rec)
        print(f"  DONE {ligand} {cname}: basin={rec['basin']} G={rec.get('g_wb97mv_tol_eh')} ({rec.get('wall_sec_20core', 0):.0f}s)", flush=True)

    # 2. 4 Exchange TSs (EX_00_10_ZE, EX_01_11_ZE, EX_00_01_est, EX_10_11_est)
    ex_specs = [
        ("EX_00_10_ZE", [PPH3_DIR / "EX_00_10_ZE_fix3" / "wb97x3c" / "job.xyz", PPH3_DIR / "EX_00_10_ZE" / "wb97x3c" / "job.xyz"], (0, 1, 2, 4)),
        ("EX_01_11_ZE", [PPH3_DIR / "EX_01_11_ZE_fix3" / "wb97x3c" / "job.xyz", PPH3_DIR / "EX_01_11_ZE" / "wb97x3c" / "job.xyz"], (0, 1, 2, 4)),
        ("EX_00_01_est", [PPH3_DIR / "EX_00_01_est" / "wb97x3c" / "job.xyz"], (1, 2, 4, 5)),
        ("EX_10_11_est", [PPH3_DIR / "EX_10_11_est" / "wb97x3c" / "job.xyz"], (1, 2, 4, 5)),
    ]
    for ename, paths, dih_idx in ex_specs:
        if only_tags is not None and ename not in only_tags:
            continue
        out_f = ldir / f"{ename}.json"
        if out_f.exists():
            print(f"  SKIP {ename}", flush=True)
            continue
        s0, c0 = _find_pph3_xyz(paths)
        sl, cl = graft_phosphine(s0, c0, ligand)
        ang = dihedral_deg(cl, *dih_idx)
        cl_opt, _ = xtb_prerelax(sl, cl, dist_constraints=[(0, 1, float(np.linalg.norm(cl[0] - cl[1])))], dih_constraints=[(*dih_idx, ang)], fc=2.0)
        rec = _run_ts_full(ldir / ename, ename, sl, cl_opt)
        rec["kind"] = "exchange"
        atomic_write_json(out_f, rec)
        print(f"  DONE {ligand} {ename}: f0={rec.get('lowest_freq_cm1')} G={rec.get('g_wb97mv_tol_eh')} ({rec.get('wall_sec_20core', 0):.0f}s)", flush=True)

    # 3. 6 Competing EMN alpha/gamma Exit TSs
    for xname in ("CHEM_C_00_alpha", "CHEM_C_00_gamma", "CHEM_C_01_gamma", "CHEM_C_10_gamma", "CHEM_C_11_alpha", "CHEM_C_11_gamma"):
        if only_tags is not None and xname not in only_tags:
            continue
        out_f = ldir / f"{xname}.json"
        if out_f.exists():
            print(f"  SKIP {xname}", flush=True)
            continue
        d0 = json.loads((EMN_DIR / f"{xname}.json").read_text())
        s0, c0 = d0["symbols"], np.array(d0["coords"], dtype=float)
        bp0 = tuple(int(x) for x in d0["bond_pair"])
        # Remap EMN atom index (>=47 -> emn_offset + (idx-47))
        bp = (bp0[0] if bp0[0] < 47 else emn_offset + (bp0[0] - 47), bp0[1] if bp0[1] < 47 else emn_offset + (bp0[1] - 47))
        sl, cl = graft_phosphine(s0, c0, ligand)
        r_cc = float(np.linalg.norm(cl[bp[0]] - cl[bp[1]]))
        r_pc = float(np.linalg.norm(cl[0] - cl[1]))
        cl_opt, _ = xtb_prerelax(sl, cl, dist_constraints=[(0, 1, r_pc), (bp[0], bp[1], r_cc)], fc=2.0)
        rec = _run_ts_full(ldir / xname, xname, sl, cl_opt, bond_pair=bp)
        rec["kind"] = "exit"
        rec["is_alpha"] = xname.endswith("alpha")
        atomic_write_json(out_f, rec)
        print(f"  DONE {ligand} {xname}: f0={rec.get('lowest_freq_cm1')} r_CC={rec.get('r_bond_ts_A')} G={rec.get('g_wb97mv_tol_eh')} ({rec.get('wall_sec_20core', 0):.0f}s)", flush=True)

    # 4. Batch MACE-OMol scoring on all converged DFT & seed geometries for surrogate/prospective evaluation
    batch = []
    keys = []
    for f in sorted(ldir.glob("*.json")):
        if f.name == "mace_scores.json":
            continue
        rec = json.loads(f.read_text())
        if "coords" in rec and "symbols" in rec:
            keys.append((f.stem, "dft"))
            batch.append((rec["symbols"], np.array(rec["coords"], dtype=float)))
        if "seed_coords" in rec and "symbols" in rec:
            keys.append((f.stem, "seed"))
            batch.append((rec["symbols"], np.array(rec["seed_coords"], dtype=float)))
    if batch:
        m_es = mace_batch_score(batch)
        scores = {}
        for (stem, kind), val in zip(keys, m_es):
            scores.setdefault(stem, {})[kind] = float(val)
        atomic_write_json(ldir / "mace_scores.json", scores)
        print(f"  DONE MACE-OMol batch scoring for {ligand}: {len(batch)} geometries", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ligand", required=True, choices=["PMe3", "PMe2Ph", "PMePh2"])
    ap.add_argument("--tags", default="", help="Optional comma-separated subset of task tags")
    args = ap.parse_args()
    only = {t.strip() for t in args.tags.split(",") if t.strip()} if args.tags else None
    run_ligand(args.ligand, only_tags=only)


if __name__ == "__main__":
    main()
