"""Flagship System #4: Natural-Product 10-Membered Macrocycle — Germacrene A (C15H24, 39 atoms)
Collective Macrocycle Ring-Flipping Network + Thermal [3,3]-Cope Rearrangement to beta-Elemene:
  (1E,5E,8S)-1,5-dimethyl-8-(prop-1-en-2-yl)cyclodeca-1,5-diene (C15 H24, 39 atoms!)

Computes on a single 20-CPU / 100 GB RAM HPC-可上网区资源-2 job:
  Stage 1: All 8 conformers (4 macrocycle ring states {UU, UD, DU, DD} x 2 isopropenyl rotamers)
           at GFN2-xTB pre-opt -> ORCA 6.1.1 wB97M-V/def2-TZVPD//wB97X-3c + GFN2-xTB.
  Stage 2:
    - 4 collective 10-membered macrocycle ring-inversion TSs (UU<->UD, UU<->DU, UD<->DD, DU<->DD)
      located automatically via ORCA wB97X-3c NEB-TS Freq!
    - 4 fast isopropenyl rotation TSs (C7-C8-C12=C13 rotation)
    - 4 competing [3,3]-sigmatropic Cope rearrangement exit TSs (from UU, UD, DU, DD):
      forming C2...C6 (~2.15 A) and breaking C4...C9? Wait: in 1,5-diene C1=C2-C3-C4-C5=C6,
      numbering 0-based: C0(1)=C1(2)-C2(3)-C3(4)-C4(5)=C5(6)-C6(7)-C7(8)-C8(9)-C9(10):
      The 1,5-diene atoms are C1(2)=C0(1)-C9(10)-C8(9)-C7(8)? Wait:
      In cyclodeca-1,5-diene: C0=C1 - C2 - C3 - C4=C5 (that's a 1,5-diene: C0=C1-C2-C3-C4=C5!):
        Forming bond: C0...C5 (1...6) or C1...C4?
        Count atoms in C0=C1-C2-C3-C4=C5:
          1=C0, 2=C1, 3=C2, 4=C3, 5=C4, 6=C5 -> [3,3]-Cope forms C0...C5 (1-6) and breaks C2...C3 (3-4)!!
        Verify:
          Product of breaking C2-C3 and forming C0-C5:
          C0(Me) bonded to C5(H), C1=C2 (vinyl!), C3=C4(Me) (isopropenyl!), and C0-C9-C8-C7(iPr)-C6-C5 is a 6-membered cyclohexane ring!!
          YES!! EXACT BETA-ELEMENE STRUCTURE!!
"""
from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "real_systems"))

from qc_mace_multi_system import _place_atom, dihedral_deg
from qc_pph3_lu_orca import xtb_constrained_opt
from qc_proline_orca import _add_methyl_h, _place_ch2_h

ORCA_BIN = "orca"
XTB_BIN = "xtb"
HARTREE_TO_KCAL = 627.5094740631

# 39 atoms: C15 H24
# 10-membered ring carbons (0..9):
#   0: C1 (C=C with C1, bears C10-Me)  -- forms Cope bond with C5!
#   1: C2 (=CH- with C0)
#   2: C3 (-CH2-)                       -- breaks Cope bond with C3!
#   3: C4 (-CH2-)
#   4: C5 (C=C with C5, bears C11-Me)
#   5: C6 (=CH- with C4)                -- forms Cope bond with C0!
#   6: C7 (-CH2-)
#   7: C8 (-CH(isopropenyl)-, chiral (S) center!)
#   8: C9 (-CH2-)
#   9: C10 (-CH2-)
# Substituent carbons (10..14):
#  10: C_me1 (methyl on C0)
#  11: C_me5 (methyl on C4)
#  12: C_iso (central C= of isopropenyl on C7)
#  13: C_iso_ch2 (=CH2 of isopropenyl on C12)
#  14: C_iso_me  (-CH3 of isopropenyl on C12)
# Hydrogens (15..38, 24 atoms):
#  15: H on C1 (=CH)
#  16,17: H2 on C2
#  18,19: H2 on C3
#  20: H on C5 (=CH)
#  21,22: H2 on C6
#  23: H on C7 (chiral CH)
#  24,25: H2 on C8
#  26,27: H2 on C9
#  28,29,30: H3 on C10 (Me1)
#  31,32,33: H3 on C11 (Me5)
#  34,35: H2 on C13 (=CH2)
#  36,37,38: H3 on C14 (iso-Me)
GERM_SYMBOLS = ["C"] * 15 + ["H"] * 24
assert len(GERM_SYMBOLS) == 39


def classify_germacrene(coords: np.ndarray) -> dict:
    """Classify the 4 macrocycle conformers (UU, UD, DU, DD) by the orientation of
    C10-Me (on C0) and C11-Me (on C4) relative to the C7->C12 isopropenyl reference face (+)."""
    ctr = np.mean(coords[:10], axis=0)
    # Fixed right-hand Newell normal of the 0->1->...->9 ring (+z face of (8S)-Germacrene A)
    n_ring = np.zeros(3)
    for i in range(10):
        a = coords[i] - ctr
        b = coords[(i + 1) % 10] - ctr
        n_ring += np.cross(a, b)
    n_ring /= np.linalg.norm(n_ring)

    dot_m1 = float(np.dot(coords[10] - coords[0], n_ring))
    dot_m5 = float(np.dot(coords[11] - coords[4], n_ring))
    m1 = "U" if dot_m1 >= 0.0 else "D"
    m5 = "U" if dot_m5 >= 0.0 else "D"
    d_iso = dihedral_deg(coords, (6, 7, 12, 13))
    b_iso = 0 if d_iso >= 0.0 else 1
    return {
        "ring": m1 + m5,
        "iso_bit": b_iso,
        "dot_m1": round(dot_m1, 3),
        "dot_m5": round(dot_m5, 3),
        "dih_iso": round(d_iso, 1),
        "r_C0_C5": round(float(np.linalg.norm(coords[0] - coords[5])), 3),
        "r_C2_C3": round(float(np.linalg.norm(coords[2] - coords[3])), 3),
    }


def build_germacrene_conformer(m1_up: bool, m5_up: bool, iso_rot: float) -> np.ndarray:
    """Analytic 3D 10-membered ring builder for (+)-Germacrene A (UU, UD, DU, DD x isopropenyl)."""
    p = np.zeros((39, 3), dtype=float)
    s1 = +1.0 if m1_up else -1.0
    s5 = +1.0 if m5_up else -1.0

    # Slightly elliptical 10-membered ring (R_x=2.45, R_y=2.25) with controlled z-puckering
    # so C0=C1 (trans) tilts Me1 toward s1*z and C4=C5 (trans) tilts Me5 toward s5*z!
    # Ring angles: 0..9 clockwise around z so cross(a,b) is consistent
    angles = np.linspace(0.0, 2.0 * math.pi, 10, endpoint=False)
    # Puckering heights z[0..9]:
    # For C0=C1 trans with C10-Me pointing s1*z: C9 is at -s1*0.55, C0 at +s1*0.25, C1 at -s1*0.25, C2 at +s1*0.55
    # For C4=C5 trans with C11-Me pointing s5*z: C3 is at -s5*0.55, C4 at +s5*0.25, C5 at -s5*0.25, C6 at +s5*0.55
    zs = np.array([
        +0.35 * s1,  # 0: C1
        -0.35 * s1,  # 1: C2
        +0.55 * s1,  # 2: C3
        -0.55 * s5,  # 3: C4
        +0.35 * s5,  # 4: C5
        -0.35 * s5,  # 5: C6
        +0.55 * s5,  # 6: C7
        -0.15,       # 7: C8 (chiral isopropenyl center)
        +0.35,       # 8: C9
        -0.55 * s1,  # 9: C10
    ], dtype=float)
    for i in range(10):
        rx = 2.42 if i in (0, 1, 4, 5) else 2.52
        ry = 2.28
        p[i] = np.array([rx * math.cos(angles[i]), ry * math.sin(angles[i]), zs[i]])

    # C10-Me on C0 (tilted along +s1*z and slightly outward, trans to C2 across C0=C1!)
    u0_out = p[0].copy(); u0_out[2] = 0.0; u0_out /= np.linalg.norm(u0_out)
    u_m1 = 0.65 * u0_out + np.array([0.0, 0.0, 0.76 * s1])
    u_m1 /= np.linalg.norm(u_m1)
    p[10] = p[0] + 1.50 * u_m1
    _add_methyl_h(p, 1, 0, 10, 28)

    # H15 on C1 (=CH, trans to C9 -> opposite z side to Me1!)
    u1_out = p[1].copy(); u1_out[2] = 0.0; u1_out /= np.linalg.norm(u1_out)
    u_h1 = 0.65 * u1_out + np.array([0.0, 0.0, -0.76 * s1])
    u_h1 /= np.linalg.norm(u_h1)
    p[15] = p[1] + 1.09 * u_h1

    # C11-Me on C4 (tilted along +s5*z and outward, trans to C6 across C4=C5!)
    u4_out = p[4].copy(); u4_out[2] = 0.0; u4_out /= np.linalg.norm(u4_out)
    u_m5 = 0.65 * u4_out + np.array([0.0, 0.0, 0.76 * s5])
    u_m5 /= np.linalg.norm(u_m5)
    p[11] = p[4] + 1.50 * u_m5
    _add_methyl_h(p, 5, 4, 11, 31)

    # H20 on C5 (=CH, opposite z side to Me5!)
    u5_out = p[5].copy(); u5_out[2] = 0.0; u5_out /= np.linalg.norm(u5_out)
    u_h5 = 0.65 * u5_out + np.array([0.0, 0.0, -0.76 * s5])
    u_h5 /= np.linalg.norm(u_h5)
    p[20] = p[5] + 1.09 * u_h5

    # Chiral C7 (8S): isopropenyl C12 equatorial/up (+z reference), H23 down (-z)
    u7_out = p[7].copy(); u7_out[2] = 0.0; u7_out /= np.linalg.norm(u7_out)
    u_iso = 0.85 * u7_out + np.array([0.0, 0.0, +0.52])
    u_iso /= np.linalg.norm(u_iso)
    u_h7 = 0.35 * u7_out + np.array([0.0, 0.0, -0.94])
    u_h7 /= np.linalg.norm(u_h7)
    p[12] = p[7] + 1.52 * u_iso
    p[23] = p[7] + 1.09 * u_h7

    # Isopropenyl C13(=CH2) & C14(-Me) via dihedral C6-C7-C12-C13 = iso_rot
    p[13] = _place_atom(p[6], p[7], p[12], 1.34, 121.0, iso_rot)
    p[14] = _place_atom(p[6], p[7], p[12], 1.50, 118.0, iso_rot + 180.0)
    p[34] = _place_atom(p[7], p[12], p[13], 1.09, 121.0, 0.0)
    p[35] = _place_atom(p[7], p[12], p[13], 1.09, 121.0, 180.0)
    _add_methyl_h(p, 7, 12, 14, 36)

    # 5 ring CH2 groups: C2(16,17), C3(18,19), C6(21,22), C8(24,25), C9(26,27)
    for c_idx, a_prev, a_next, h1, h2 in [
        (2, 1, 3, 16, 17),
        (3, 2, 4, 18, 19),
        (6, 5, 7, 21, 22),
        (8, 7, 9, 24, 25),
        (9, 8, 0, 26, 27),
    ]:
        _place_ch2_h(p, a_prev, c_idx, a_next, h1, h2)
    return p


def read_xyz(path: Path) -> np.ndarray:
    lines = path.read_text().strip().splitlines()
    n = int(lines[0].strip())
    return np.array([[float(x) for x in l.split()[1:4]] for l in lines[2 : 2 + n]], dtype=float)


def write_xyz(path: Path, symbols: list[str], coords: np.ndarray) -> None:
    lines = [str(len(symbols)), ""]
    for s, (x, y, z) in zip(symbols, coords):
        lines.append(f"{s:2s} {x:14.8f} {y:14.8f} {z:14.8f}")
    path.write_text("\n".join(lines) + "\n")


def run_xtb_sp(symbols: list[str], coords: np.ndarray, solvent: str | None = None) -> float | None:
    tmp_root = Path("/tmp/kinbound_xtb_germ")
    tmp_root.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    with tempfile.TemporaryDirectory(dir=tmp_root) as td:
        tdir = Path(td)
        write_xyz(tdir / "mol.xyz", symbols, coords)
        cmd = [XTB_BIN, "mol.xyz", "--gfn", "2"]
        if solvent:
            cmd += ["--alpb", solvent]
        r = subprocess.run(cmd, cwd=tdir, capture_output=True, text=True, env=env, check=False)
        m = re.findall(r"TOTAL ENERGY\s+(-?\d+\.\d+)\s+Eh", r.stdout)
        return float(m[-1]) if m else None


def parse_orca(log: str) -> dict:
    m_e = re.findall(r"FINAL SINGLE POINT ENERGY\s+(-?\d+\.\d+)", log)
    m_g = re.findall(r"Final Gibbs free energy\s+\.\.\.\s+(-?\d+\.\d+)\s+Eh", log)
    freqs = []
    if "VIBRATIONAL FREQUENCIES" in log:
        block = log.rsplit("VIBRATIONAL FREQUENCIES", 1)[-1]
        for m in re.finditer(r"^\s*(\d+):\s+(-?[\d.]+)\s+cm\*\*-1", block, re.M):
            if int(m.group(1)) >= 6:
                freqs.append(float(m.group(2)))
    return {
        "terminated": "ORCA TERMINATED NORMALLY" in log,
        "opt_converged": "THE OPTIMIZATION HAS CONVERGED" in log,
        "e_eh": float(m_e[-1]) if m_e else None,
        "g_eh": float(m_g[-1]) if m_g else None,
        "n_imag_lt_m25": sum(1 for f in freqs if f < -25.0),
        "lowest_freq_cm1": min(freqs) if freqs else None,
        "all_imag_cm1": [f for f in freqs if f < -25.0],
    }


def extract_imag_mode(log: str, n_atoms: int) -> np.ndarray | None:
    if "NORMAL MODES" not in log:
        return None
    lines = log.rsplit("NORMAL MODES", 1)[-1].splitlines()
    vec = np.zeros(3 * n_atoms, dtype=float)
    for i, line in enumerate(lines):
        cols = line.split()
        if cols and all(c.isdigit() for c in cols) and "6" in cols:
            pos = cols.index("6") + 1
            for r in range(3 * n_atoms):
                vec[r] = float(lines[i + 1 + r].split()[pos])
            nrm = np.linalg.norm(vec)
            return (vec / nrm).reshape(n_atoms, 3) if nrm > 0 else None
    return None


def _extract_neb_xyz(tdir: Path, fallback: np.ndarray) -> np.ndarray:
    for fname in ("job_NEB-TS_converged.xyz", "job_NEB-CI_converged.xyz", "job_NEB-HEI_converged.xyz", "job.xyz"):
        p = tdir / fname
        if p.exists():
            return read_xyz(p)
    # Fall back to highest-energy image from job_MEP_trj.xyz
    trj = tdir / "job_MEP_trj.xyz"
    if trj.exists():
        lines = trj.read_text().strip().splitlines()
        best_e, best_c = -1e18, None
        i = 0
        while i < len(lines):
            n = int(lines[i].strip())
            hdr = lines[i + 1]
            m = re.search(r"(-?\d+\.\d+)", hdr)
            e = float(m.group(1)) if m else -1e18
            blk = np.array([[float(x) for x in l.split()[1:4]] for l in lines[i + 2 : i + 2 + n]], dtype=float)
            if e > best_e:
                best_e, best_c = e, blk
            i += n + 2
        if best_c is not None:
            return best_c
    return fallback.copy()


def run_orca(
    work_dir: Path,
    symbols: list[str],
    coords: np.ndarray,
    keywords: str,
    extra: str = "",
    aux_files: dict[str, str] | None = None,
    force_serial: bool = False,
) -> tuple[str, np.ndarray]:
    work_dir.mkdir(parents=True, exist_ok=True)
    out_file = work_dir / "job.out"
    xyz_file = work_dir / "job.xyz"
    if out_file.exists():
        old_log = out_file.read_text()
        if "ORCA TERMINATED NORMALLY" in old_log:
            fc = read_xyz(xyz_file) if xyz_file.exists() else coords.copy()
            return old_log, fc

    from orca_mpi_env import orca_env, pal_header

    xyz_block = "\n".join(f"{s:2s} {x:14.8f} {y:14.8f} {z:14.8f}" for s, (x, y, z) in zip(symbols, coords))
    pal = "%maxcore 3500" if force_serial else pal_header()
    inp = f"! {keywords}\n{pal}\n{extra}\n* xyz 0 1\n{xyz_block}\n*\n"
    (work_dir / "job.inp").write_text(inp)
    env = orca_env()
    tmp_root = Path("/tmp/kinbound_orca_germ")
    tmp_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=tmp_root) as td:
        tdir = Path(td)
        (tdir / "job.inp").write_text(inp)
        if aux_files:
            for fname, content in aux_files.items():
                (tdir / fname).write_text(content)
        with (tdir / "job.out").open("w") as out:
            subprocess.run([ORCA_BIN, "job.inp"], cwd=tdir, stdout=out, stderr=subprocess.STDOUT, env=env, check=False)
        log = (tdir / "job.out").read_text()
        out_file.write_text(log)
        final_coords = _extract_neb_xyz(tdir, coords)
        write_xyz(xyz_file, symbols, final_coords)
    return log, final_coords


def worker(args: tuple) -> tuple[str, str, dict]:
    kind, lbl, init_coords, meta, out_root_str = args
    wdir = Path(out_root_str) / lbl
    coords = np.asarray(init_coords, dtype=float)

    if kind == "conf":
        c_pre = xtb_constrained_opt(GERM_SYMBOLS, coords)
        log_opt, opt_coords = run_orca(wdir / "wb97x3c", GERM_SYMBOLS, c_pre, "wB97X-3c TightSCF Opt Freq")
        p_opt = parse_orca(log_opt)
        p_opt["state"] = classify_germacrene(opt_coords)
        log_wb, _ = run_orca(wdir / "wb97mv", GERM_SYMBOLS, opt_coords, "wB97M-V def2-TZVPD def2/J RIJCOSX TightSCF")
        p_wb = parse_orca(log_wb)
        log_tol, _ = run_orca(wdir / "wb97mv_tol", GERM_SYMBOLS, opt_coords, "wB97M-V def2-TZVPD def2/J RIJCOSX TightSCF CPCM(Toluene)")
        p_tol = parse_orca(log_tol)
        g_corr = (p_opt["g_eh"] - p_opt["e_eh"]) if (p_opt["g_eh"] and p_opt["e_eh"]) else None
        g_wb = (p_wb["e_eh"] + g_corr) if (p_wb["e_eh"] and g_corr is not None) else None
        g_tol = (p_tol["e_eh"] + g_corr) if (p_tol["e_eh"] and g_corr is not None) else None
        return kind, lbl, {
            "wb97x3c": p_opt,
            "e_wb97mv_eh": p_wb["e_eh"], "g_wb97mv_eh": g_wb,
            "e_wb97mv_tol_eh": p_tol["e_eh"], "g_wb97mv_tol_eh": g_tol,
            "e_xtb_gas_eh": run_xtb_sp(GERM_SYMBOLS, opt_coords, None),
            "e_xtb_tol_eh": run_xtb_sp(GERM_SYMBOLS, opt_coords, "toluene"),
            "coords": opt_coords.tolist(),
        }

    if kind == "neb_flip":
        # 2-step fast collective macrocycle ring-flip / rotation TS:
        #   Step A: XTB2 NEB-TS (~2 min) to locate exact climbing-image saddle guess
        #   Step B: Full 20-core wB97X-3c TightSCF OptTS Freq at 100% CPU!
        end_coords = np.asarray(meta["end_coords"], dtype=float)
        end_lines = [str(len(GERM_SYMBOLS)), ""] + [
            f"{s:2s} {x:14.8f} {y:14.8f} {z:14.8f}" for s, (x, y, z) in zip(GERM_SYMBOLS, end_coords)
        ]
        neb_extra = (
            '%neb\n  NEB_End_XYZFile "end.xyz"\n  NImages 8\n  MaxIter 180\nend\n'
            '%geom MaxIter 60 end'
        )
        _, ts_guess = run_orca(
            wdir / "xtb2_neb", GERM_SYMBOLS, coords,
            "XTB2 NEB-TS",
            extra=neb_extra,
            aux_files={"end.xyz": "\n".join(end_lines) + "\n"},
            force_serial=True,
        )
        log_opt, ts_coords = run_orca(
            wdir / "wb97x3c", GERM_SYMBOLS, ts_guess,
            "wB97X-3c TightSCF OptTS Freq",
            extra="%geom Calc_Hess true Recalc_Hess 8 Trust 0.10 MaxIter 90 end",
        )
        p_opt = parse_orca(log_opt)
        log_wb, _ = run_orca(wdir / "wb97mv", GERM_SYMBOLS, ts_coords, "wB97M-V def2-TZVPD def2/J RIJCOSX TightSCF")
        p_wb = parse_orca(log_wb)
        log_tol, _ = run_orca(wdir / "wb97mv_tol", GERM_SYMBOLS, ts_coords, "wB97M-V def2-TZVPD def2/J RIJCOSX TightSCF CPCM(Toluene)")
        p_tol = parse_orca(log_tol)
        g_corr = (p_opt["g_eh"] - p_opt["e_eh"]) if (p_opt["g_eh"] and p_opt["e_eh"]) else None
        g_wb = (p_wb["e_eh"] + g_corr) if (p_wb["e_eh"] and g_corr is not None) else None
        g_tol = (p_tol["e_eh"] + g_corr) if (p_tol["e_eh"] and g_corr is not None) else None

        conn = []
        mode = extract_imag_mode(log_opt, len(GERM_SYMBOLS))
        if mode is not None and p_opt["n_imag_lt_m25"] == 1:
            for sign, tag in ((+1.0, "plus"), (-1.0, "minus")):
                _, ep_c = run_orca(
                    wdir / f"ep_{tag}", GERM_SYMBOLS, ts_coords + sign * 0.30 * mode, "wB97X-3c Opt",
                    extra="%geom MaxIter 55 end",
                )
                conn.append(classify_germacrene(ep_c)["ring"])
        p_opt["connected_rings"] = conn
        p_opt["state"] = classify_germacrene(ts_coords)
        return kind, lbl, {
            "from_state": meta["u"], "to_state": meta["v"], "kind": meta["axis"],
            "wb97x3c": p_opt,
            "e_wb97mv_eh": p_wb["e_eh"], "g_wb97mv_eh": g_wb,
            "e_wb97mv_tol_eh": p_tol["e_eh"], "g_wb97mv_tol_eh": g_tol,
            "e_xtb_gas_eh": run_xtb_sp(GERM_SYMBOLS, ts_coords, None),
            "e_xtb_tol_eh": run_xtb_sp(GERM_SYMBOLS, ts_coords, "toluene"),
            "coords": ts_coords.tolist(),
        }

    # Thermal [3,3]-Cope rearrangement TS (forming C0...C5 ~ 2.15 A, breaking C2...C3 ~ 2.15 A!)
    xc1 = "$constrain\n  force constant=1.0\n  distance: 1,6,2.45\n  distance: 3,4,1.90\n$end\n"
    c1 = xtb_constrained_opt(GERM_SYMBOLS, coords, xc1)
    xc2 = "$constrain\n  force constant=1.5\n  distance: 1,6,2.15\n  distance: 3,4,2.15\n$end\n"
    c2 = xtb_constrained_opt(GERM_SYMBOLS, c1, xc2)

    con_extra = "%geom Constraints { B 0 5 2.15 C } { B 2 3 2.15 C } end MaxIter 45 end"
    _, c_con = run_orca(wdir / "con_opt", GERM_SYMBOLS, c2, "wB97X-3c Opt", extra=con_extra)
    log_opt, ts_coords = run_orca(
        wdir / "wb97x3c", GERM_SYMBOLS, c_con, "wB97X-3c TightSCF OptTS Freq",
        extra="%geom Calc_Hess true Recalc_Hess 8 Trust 0.10 MaxIter 85 end",
    )
    p_opt = parse_orca(log_opt)
    r05 = float(np.linalg.norm(ts_coords[0] - ts_coords[5]))
    r23 = float(np.linalg.norm(ts_coords[2] - ts_coords[3]))

    log_wb, _ = run_orca(wdir / "wb97mv", GERM_SYMBOLS, ts_coords, "wB97M-V def2-TZVPD def2/J RIJCOSX TightSCF")
    p_wb = parse_orca(log_wb)
    log_tol, _ = run_orca(wdir / "wb97mv_tol", GERM_SYMBOLS, ts_coords, "wB97M-V def2-TZVPD def2/J RIJCOSX TightSCF CPCM(Toluene)")
    p_tol = parse_orca(log_tol)
    g_corr = (p_opt["g_eh"] - p_opt["e_eh"]) if (p_opt["g_eh"] and p_opt["e_eh"]) else None
    g_wb = (p_wb["e_eh"] + g_corr) if (p_wb["e_eh"] and g_corr is not None) else None
    g_tol = (p_tol["e_eh"] + g_corr) if (p_tol["e_eh"] and g_corr is not None) else None

    ep_info = []
    mode = extract_imag_mode(log_opt, len(GERM_SYMBOLS))
    if mode is not None and p_opt["n_imag_lt_m25"] == 1:
        for sign, tag in ((+1.0, "plus"), (-1.0, "minus")):
            _, ep_c = run_orca(
                wdir / f"ep_{tag}", GERM_SYMBOLS, ts_coords + sign * 0.30 * mode, "wB97X-3c Opt",
                extra="%geom MaxIter 55 end",
            )
            e05 = round(float(np.linalg.norm(ep_c[0] - ep_c[5])), 3)
            e23 = round(float(np.linalg.norm(ep_c[2] - ep_c[3])), 3)
            ep_kind = "elemene" if (e05 < 1.72 and e23 > 2.6) else ("germacrene" if (e23 < 1.72 and e05 > 2.6) else "other")
            rec = {"tag": tag, "r05_A": e05, "r23_A": e23, "kind": ep_kind}
            if ep_kind == "germacrene":
                rec["ring"] = classify_germacrene(ep_c)["ring"]
            ep_info.append(rec)

    p_opt["r05_ts_A"] = round(r05, 3)
    p_opt["r23_ts_A"] = round(r23, 3)
    p_opt["endpoints"] = ep_info
    return kind, lbl, {
        "source_ring": meta["ring"],
        "wb97x3c": p_opt,
        "e_wb97mv_eh": p_wb["e_eh"], "g_wb97mv_eh": g_wb,
        "e_wb97mv_tol_eh": p_tol["e_eh"], "g_wb97mv_tol_eh": g_tol,
        "e_xtb_gas_eh": run_xtb_sp(GERM_SYMBOLS, ts_coords, None),
        "e_xtb_tol_eh": run_xtb_sp(GERM_SYMBOLS, ts_coords, "toluene"),
        "coords": ts_coords.tolist(),
    }


def main() -> None:
    t0 = time.time()
    out_root = ROOT / "real_systems" / "germacrene_orca"
    out_root.mkdir(parents=True, exist_ok=True)
    res_dir = ROOT / "results" / "real_systems"
    res_dir.mkdir(parents=True, exist_ok=True)

    # Stage 1: All 8 conformers (UU, UD, DU, DD x 2 isopropenyl rotamers)
    s1_tasks = []
    ring_specs = [("UU", True, True), ("UD", True, False), ("DU", False, True), ("DD", False, False)]
    for rtag, m1, m5 in ring_specs:
        for b_iso, ang_iso in ((0, 70.0), (1, -110.0)):
            c = build_germacrene_conformer(m1, m5, ang_iso)
            s1_tasks.append(("conf", f"{rtag}_iso{b_iso}", c.tolist(), {"ring": rtag, "iso_bit": b_iso}, str(out_root)))

    results = {"name": "Germacrene_A_Macrocycle_Cope_C15H24", "conformers": {}, "flip_ts": {}, "cope_ts": {}}
    print(f"Stage 1: Launching {len(s1_tasks)} 39-atom Germacrene A conformer ORCA jobs...", flush=True)
    with ProcessPoolExecutor(max_workers=8) as pool:
        futs = [pool.submit(worker, t) for t in s1_tasks]
        for fut in as_completed(futs):
            kind, lbl, data = fut.result()
            results["conformers"][lbl] = data
            p = data["wb97x3c"]
            print(f"[CONF] {lbl}: conv={p['opt_converged']} imag={p['n_imag_lt_m25']} state={p['state']}", flush=True)
            (res_dir / "germacrene_orca.json").write_text(json.dumps(results, indent=2))

    # Pick lowest-energy representative for each of the 4 distinct macrocycle rings (UU, UD, DU, DD)
    ring_rep = {}
    for rtag in ("UU", "UD", "DU", "DD"):
        cands = [(v["g_wb97mv_eh"] or 0.0, k, v) for k, v in results["conformers"].items() if v["wb97x3c"]["state"]["ring"] == rtag]
        if not cands:
            cands = [(v["g_wb97mv_eh"] or 0.0, k, v) for k, v in results["conformers"].items() if k.startswith(rtag)]
        cands.sort(key=lambda x: x[0])
        ring_rep[rtag] = cands[0][2]["coords"]

    # Stage 2: 4 collective macrocycle ring-flip NEB-TSs + 4 isopropenyl rotation NEB-TSs + 4 Cope TSs = 12 parallel jobs!
    s2_tasks = []
    for u, v in (("UU", "UD"), ("UU", "DU"), ("UD", "DD"), ("DU", "DD")):
        s2_tasks.append(("neb_flip", f"FLIP_{u}_to_{v}", ring_rep[u],
                         {"u": u, "v": v, "axis": "macrocycle_flip", "end_coords": ring_rep[v]}, str(out_root)))
    for rtag in ("UU", "UD", "DU", "DD"):
        s2_tasks.append(("neb_flip", f"ISO_{rtag}_0_to_1", results["conformers"][f"{rtag}_iso0"]["coords"],
                         {"u": f"{rtag}_iso0", "v": f"{rtag}_iso1", "axis": "isopropenyl_rot",
                          "end_coords": results["conformers"][f"{rtag}_iso1"]["coords"]}, str(out_root)))
        s2_tasks.append(("cope_ts", f"COPE_{rtag}", ring_rep[rtag], {"ring": rtag}, str(out_root)))

    print(f"Stage 2: Launching {len(s2_tasks)} Germacrene A macrocycle flip NEB-TS & Cope TS jobs...", flush=True)
    with ProcessPoolExecutor(max_workers=12) as pool:
        futs = [pool.submit(worker, t) for t in s2_tasks]
        for fut in as_completed(futs):
            kind, lbl, data = fut.result()
            bucket = "flip_ts" if kind == "neb_flip" else "cope_ts"
            results[bucket][lbl] = data
            p = data["wb97x3c"]
            print(f"[{kind.upper()}] {lbl}: conv={p['opt_converged']} imag={p['n_imag_lt_m25']} ({p['lowest_freq_cm1']})", flush=True)
            (res_dir / "germacrene_orca.json").write_text(json.dumps(results, indent=2))

    g0_gas = min(v["g_wb97mv_eh"] for v in results["conformers"].values() if v["g_wb97mv_eh"] is not None)
    g0_tol = min(v["g_wb97mv_tol_eh"] for v in results["conformers"].values() if v["g_wb97mv_tol_eh"] is not None)
    for bucket in ("conformers", "flip_ts", "cope_ts"):
        for d in results[bucket].values():
            if d["g_wb97mv_eh"] is not None:
                d["g_rel_wb97mv_gas_kcal"] = round((d["g_wb97mv_eh"] - g0_gas) * HARTREE_TO_KCAL, 3)
            if d["g_wb97mv_tol_eh"] is not None:
                d["g_rel_wb97mv_tol_kcal"] = round((d["g_wb97mv_tol_eh"] - g0_tol) * HARTREE_TO_KCAL, 3)

    results["elapsed_sec"] = round(time.time() - t0, 1)
    out_json = res_dir / "germacrene_orca.json"
    out_json.write_text(json.dumps(results, indent=2))
    print(f"\nALL GERMACRENE A MACROCYCLE ORCA DONE in {results['elapsed_sec']}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
