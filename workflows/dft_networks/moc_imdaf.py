"""Flagship System #5: 16-Conformer / 32-Bridge Atropisomeric Memory-of-Chirality (MoC)
Intramolecular Diels-Alder of Furan (IMDAF) (Curran / Padwa / Clayden motif):
  (S)-N-(2-tert-butylphenyl)-N-(1-(furan-2-yl)ethyl)acrylamide (C19 H23 N O2, 45 atoms!)

True 4-axis 16-conformer / 32-bridge network spanning 3 physical barrier regimes:
  b0 (ArN):   C_ortho(tBu)-C_ipso-N-C(=O)  (0 = M ~ +90 deg, 1 = P ~ -90 deg; hindered ~21-24 kcal/mol!)
  b1 (CN):    C_ipso-N-C(=O)-C(vinyl)      (0 = Z reactive ~0 deg, 1 = E unreactive ~180 deg; ~16-19 kcal/mol!)
  b2 (vinyl): O=C-C=CH2                    (0 = s-cis ~0 deg, 1 = s-trans ~180 deg; fast ~5-8 kcal/mol)
  b3 (fur):   C(=O)-N-CH(Me)-C2(furan)     (0 = +75 deg, 1 = -75 deg; fast ~5-9 kcal/mol)

Competing concerted [4+2] IMDAF cycloaddition exit TSs (4 diastereomeric channels from Z-amide):
  - IMDAF_M_exo, IMDAF_M_endo (from M atropisomer b0=0, b1=0)
  - IMDAF_P_exo, IMDAF_P_endo (from P atropisomer b0=1, b1=0)
  Forming bonds: C(vinyl_alpha)...C5(furan) & C(vinyl_beta)...C2(furan) (~2.0-2.3 A).
  Method: GFN2-xTB pre-opt -> ORCA 6.1.1 wB97M-V/def2-TZVPD(Gas & CPCM=Toluene)//wB97X-3c + GFN2-xTB!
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
from qc_proline_orca import _add_methyl_h

ORCA_BIN = "orca"
XTB_BIN = "xtb"
HARTREE_TO_KCAL = 627.5094740631

# 45 atoms: C19 H23 N O2
# Heavy (0..21, 22 atoms):
#   0: N (amide N)
#   1: C_co (amide C=O)
#   2: O_co (amide =O)
#   3: C_va (vinyl =CH- bonded to C1)
#   4: C_vb (vinyl =CH2 bonded to C3)
#   5: C_ch (chiral -CH(Me)-furan carbon bonded to N0)
#   6: C_me (alpha-methyl on C5)
#   7: C_f2 (furan C2 bonded to C5)
#   8: O_f  (furan O1 bonded to C7, C11)
#   9: C_f3 (furan C3 bonded to C7, C10)
#  10: C_f4 (furan C4 bonded to C9, C11)
#  11: C_f5 (furan C5 bonded to C10, O8)
#  12..17: Phenyl ring (12:C_ipso bonded to N0, 13:C_o1 bearing tBu, 14:C_m1, 15:C_p, 16:C_m2, 17:C_o2)
#  18: C_tb (tBu quaternary C bonded to C13)
#  19, 20, 21: 3 tBu methyl carbons bonded to C18
# Hydrogens (22..44, 23 atoms):
#  22: H on C3 (vinyl_alpha)
#  23, 24: 2 H on C4 (vinyl_beta)
#  25: H on C5 (chiral CH)
#  26, 27, 28: 3 H on C6 (alpha-Me)
#  29, 30, 31: 3 H on furan C9(C3), C10(C4), C11(C5)
#  32, 33, 34, 35: 4 H on phenyl C14, C15, C16, C17
#  36..44: 9 H on tBu methyls C19, C20, C21
IMDAF_SYMBOLS = (
    ["N", "C", "O", "C", "C", "C", "C", "C", "O", "C", "C", "C",
     "C", "C", "C", "C", "C", "C", "C", "C", "C", "C"]
    + ["H"] * 23
)
assert len(IMDAF_SYMBOLS) == 45

IMDAF_DIH = {
    "ArN":   (13, 12, 0, 1),  # C_o(tBu)-C_ipso-N0-C1: >0 -> 0 (M), <0 -> 1 (P)
    "CN":    (12, 0, 1, 3),   # C_ipso-N0-C1-C3: |phi|<90 -> 0 (Z, reactive), >=90 -> 1 (E)
    "vinyl": (2, 1, 3, 4),    # O2=C1-C3=C4: |phi|<90 -> 0 (s-cis), >=90 -> 1 (s-trans)
    "fur":   (1, 0, 5, 7),    # C1-N0-C5-C7(furan): >0 -> 0 (+), <0 -> 1 (-)
}


def classify_imdaf(coords: np.ndarray) -> tuple[int, int, int, int]:
    b0 = 0 if dihedral_deg(coords, IMDAF_DIH["ArN"]) >= 0.0 else 1
    b1 = 0 if abs(dihedral_deg(coords, IMDAF_DIH["CN"])) < 90.0 else 1
    b2 = 0 if abs(dihedral_deg(coords, IMDAF_DIH["vinyl"])) < 90.0 else 1
    b3 = 0 if dihedral_deg(coords, IMDAF_DIH["fur"]) >= 0.0 else 1
    return (b0, b1, b2, b3)


def _build_furan_on_bond(p_c5: np.ndarray, p_f2: np.ndarray, ref_vec: np.ndarray, rot_deg: float) -> tuple[np.ndarray, np.ndarray]:
    """Build planar 5-membered furan ring (C_f2=0, O_f=1, C_f3=2, C_f4=3, C_f5=4) + 3 H's on C3, C4, C5."""
    u = p_f2 - p_c5
    u /= np.linalg.norm(u)
    v1 = ref_vec - np.dot(ref_vec, u) * u
    if np.linalg.norm(v1) < 1e-6:
        v1 = np.array([0.0, 0.0, 1.0]) - u[2] * u
    v1 /= np.linalg.norm(v1)
    v2 = np.cross(u, v1)
    rt = math.radians(rot_deg)
    in_p = math.cos(rt) * v1 + math.sin(rt) * v2

    # Regular pentagon radius ~ 1.18 A (side ~ 1.39 A)
    R = 1.18
    ctr = p_f2 + R * u
    # Vertex 0 (C_f2) at 180 deg from +u; then O_f (+108), C_f5 (+36), C_f4 (-36), C_f3 (-108)
    angs = [180.0, 108.0, -108.0, -36.0, 36.0]  # order: C_f2, O_f, C_f3, C_f4, C_f5
    heavy = np.zeros((5, 3), dtype=float)
    hs = np.zeros((3, 3), dtype=float)
    for i, a_deg in enumerate(angs):
        a = math.radians(a_deg)
        rad = math.cos(a) * u + math.sin(a) * in_p
        heavy[i] = ctr + R * rad
        if i >= 2:
            hs[i - 2] = heavy[i] + 1.08 * rad
    return heavy, hs


def build_imdaf_conformer(ang_arn: float, ang_cn: float, ang_vin: float, ang_fur: float) -> np.ndarray:
    """Clash-free 45-atom builder for (S)-N-(2-tert-butylphenyl)-N-(1-(furan-2-yl)ethyl)acrylamide."""
    p = np.zeros((45, 3), dtype=float)
    p[0] = np.array([0.0, 0.0, 0.0])       # N0
    p[1] = np.array([1.37, 0.0, 0.0])      # C1 (amide C=O)
    a120 = math.radians(120.0)
    p[12] = p[0] + 1.43 * np.array([math.cos(a120), math.sin(a120), 0.0])    # C12 (phenyl ipso)
    p[5] = p[0] + 1.47 * np.array([math.cos(a120), -math.sin(a120), 0.0])    # C5 (chiral -CH(Me)fur)

    # Amide C3 (vinyl alpha) & O2 (=O) via CN dihedral C12-N0-C1-C3
    p[3] = _place_atom(p[12], p[0], p[1], 1.49, 117.0, ang_cn)
    p[2] = _place_atom(p[12], p[0], p[1], 1.23, 122.0, ang_cn + 180.0)

    # Vinyl C4 (=CH2) via vinyl dihedral O2-C1-C3-C4
    p[4] = _place_atom(p[2], p[1], p[3], 1.34, 121.0, ang_vin)
    p[22] = _place_atom(p[2], p[1], p[3], 1.09, 118.0, ang_vin + 180.0)
    p[23] = _place_atom(p[1], p[3], p[4], 1.09, 121.0, 0.0)
    p[24] = _place_atom(p[1], p[3], p[4], 1.09, 121.0, 180.0)

    # Chiral C5 (-CH(Me)furan, (S) config): C7(furan) at ang_fur, C6(Me) at ang_fur+120, H25 at ang_fur-120
    p[7] = _place_atom(p[1], p[0], p[5], 1.51, 112.0, ang_fur)
    p[6] = _place_atom(p[1], p[0], p[5], 1.53, 111.0, ang_fur + 120.0)
    p[25] = _place_atom(p[1], p[0], p[5], 1.09, 108.0, ang_fur - 120.0)
    _add_methyl_h(p, 0, 5, 6, 26)
    f_heavy, f_hs = _build_furan_on_bond(p[5], p[7], p[0] - p[5], rot_deg=60.0)
    p[7:12] = f_heavy
    p[29:32] = f_hs

    # Ortho-tert-butylphenyl ring via ArN dihedral C13-C12-N0-C1 = ang_arn
    # Build phenyl hexagon starting from C12(ipso) along u = (C12 - N0)
    u = (p[12] - p[0]) / np.linalg.norm(p[12] - p[0])
    # Reference direction for dihedral=0 is projection of (C1 - N0) perp to u
    v_ref = (p[1] - p[0]) - np.dot(p[1] - p[0], u) * u
    v_ref /= np.linalg.norm(v_ref)
    v_perp = np.cross(u, v_ref)
    # Place C13(ortho-tBu) so dihedral(C13, C12, N0, C1) == ang_arn
    # Note: dihedral(A,B,C,D): sign around B->C = (N0 - C12) = -u!
    a_r = math.radians(ang_arn)
    in_p = math.cos(a_r) * v_ref - math.sin(a_r) * v_perp
    # Verify exact sign via _place_atom on C13 first, then build rest of hexagon in (u, in_p) plane!
    p13_ref = _place_atom(p[1], p[0], p[12], 1.40, 120.0, ang_arn)
    in_p = (p13_ref - p[12]) - np.dot(p13_ref - p[12], u) * u
    in_p /= np.linalg.norm(in_p)

    r_cc = 1.395
    ctr = p[12] + r_cc * u
    for idx_k, a_deg in enumerate([180.0, 120.0, 60.0, 0.0, -60.0, -120.0]):
        a = math.radians(a_deg)
        rad = math.cos(a) * u + math.sin(a) * in_p
        p[12 + idx_k] = ctr + r_cc * rad
        if idx_k >= 2:
            p[30 + idx_k] = p[12 + idx_k] + 1.085 * rad  # 32,33,34,35 on C14,15,16,17

    # Attach tert-butyl group on C13 (ortho): C18 outward along rad(120 deg)
    rad13 = (p[13] - ctr) / np.linalg.norm(p[13] - ctr)
    p[18] = p[13] + 1.54 * rad13
    for k, phi_tb in enumerate((60.0, 180.0, 300.0)):
        c_tb = 19 + k
        p[c_tb] = _place_atom(p[12], p[13], p[18], 1.53, 110.5, phi_tb)
        _add_methyl_h(p, 13, 18, c_tb, 36 + 3 * k)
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
    tmp_root = Path("/tmp/kinbound_xtb_imdaf")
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


def run_orca(work_dir: Path, symbols: list[str], coords: np.ndarray, keywords: str, extra: str = "") -> tuple[str, np.ndarray]:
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
    inp = f"! {keywords}\n{pal_header()}\n{extra}\n* xyz 0 1\n{xyz_block}\n*\n"
    (work_dir / "job.inp").write_text(inp)
    env = orca_env()
    tmp_root = Path("/tmp/kinbound_orca_imdaf")
    tmp_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=tmp_root) as td:
        tdir = Path(td)
        (tdir / "job.inp").write_text(inp)
        with (tdir / "job.out").open("w") as out:
            subprocess.run([ORCA_BIN, "job.inp"], cwd=tdir, stdout=out, stderr=subprocess.STDOUT, env=env, check=False)
        log = (tdir / "job.out").read_text()
        out_file.write_text(log)
        xyz_out = tdir / "job.xyz"
        if xyz_out.exists():
            shutil.copy2(xyz_out, xyz_file)
            final_coords = read_xyz(xyz_out)
        else:
            final_coords = coords.copy()
    return log, final_coords


def worker(args: tuple) -> tuple[str, str, dict]:
    kind, lbl, init_coords, meta, out_root_str = args
    wdir = Path(out_root_str) / lbl
    coords = np.asarray(init_coords, dtype=float)

    if kind == "conf":
        c_pre = xtb_constrained_opt(IMDAF_SYMBOLS, coords)
        log_opt, opt_coords = run_orca(wdir / "wb97x3c", IMDAF_SYMBOLS, c_pre, "wB97X-3c TightSCF Opt Freq")
        p_opt = parse_orca(log_opt)
        p_opt["bits"] = list(classify_imdaf(opt_coords))
        p_opt["dihedrals_deg"] = {k: round(dihedral_deg(opt_coords, v), 2) for k, v in IMDAF_DIH.items()}
        log_wb, _ = run_orca(wdir / "wb97mv", IMDAF_SYMBOLS, opt_coords, "wB97M-V def2-TZVPD def2/J RIJCOSX TightSCF")
        p_wb = parse_orca(log_wb)
        log_tol, _ = run_orca(wdir / "wb97mv_tol", IMDAF_SYMBOLS, opt_coords, "wB97M-V def2-TZVPD def2/J RIJCOSX TightSCF CPCM(Toluene)")
        p_tol = parse_orca(log_tol)
        g_corr = (p_opt["g_eh"] - p_opt["e_eh"]) if (p_opt["g_eh"] and p_opt["e_eh"]) else None
        g_wb = (p_wb["e_eh"] + g_corr) if (p_wb["e_eh"] and g_corr is not None) else None
        g_tol = (p_tol["e_eh"] + g_corr) if (p_tol["e_eh"] and g_corr is not None) else None
        return kind, lbl, {
            "wb97x3c": p_opt,
            "e_wb97mv_eh": p_wb["e_eh"], "g_wb97mv_eh": g_wb,
            "e_wb97mv_tol_eh": p_tol["e_eh"], "g_wb97mv_tol_eh": g_tol,
            "e_xtb_gas_eh": run_xtb_sp(IMDAF_SYMBOLS, opt_coords, None),
            "e_xtb_tol_eh": run_xtb_sp(IMDAF_SYMBOLS, opt_coords, "toluene"),
            "coords": opt_coords.tolist(),
        }

    if kind == "exchange_ts":
        d = IMDAF_DIH[meta["axis"]]
        mid_ang = float(meta["mid_ang"])
        xc = f"$constrain\n  force constant=1.0\n  dihedral: {d[0]+1},{d[1]+1},{d[2]+1},{d[3]+1},{mid_ang:.1f}\n$end\n"
        c_pre = xtb_constrained_opt(IMDAF_SYMBOLS, coords, xc)
        con_extra = f"%geom Constraints {{ D {d[0]} {d[1]} {d[2]} {d[3]} {mid_ang:.1f} C }} end MaxIter 45 end"
        _, c_con = run_orca(wdir / "con_opt", IMDAF_SYMBOLS, c_pre, "wB97X-3c Opt", extra=con_extra)
        log_opt, ts_coords = run_orca(
            wdir / "wb97x3c", IMDAF_SYMBOLS, c_con, "wB97X-3c TightSCF OptTS Freq",
            extra="%geom Calc_Hess true Recalc_Hess 10 Trust 0.12 MaxIter 80 end",
        )
        p_opt = parse_orca(log_opt)
        log_wb, _ = run_orca(wdir / "wb97mv", IMDAF_SYMBOLS, ts_coords, "wB97M-V def2-TZVPD def2/J RIJCOSX TightSCF")
        p_wb = parse_orca(log_wb)
        log_tol, _ = run_orca(wdir / "wb97mv_tol", IMDAF_SYMBOLS, ts_coords, "wB97M-V def2-TZVPD def2/J RIJCOSX TightSCF CPCM(Toluene)")
        p_tol = parse_orca(log_tol)
        g_corr = (p_opt["g_eh"] - p_opt["e_eh"]) if (p_opt["g_eh"] and p_opt["e_eh"]) else None
        g_wb = (p_wb["e_eh"] + g_corr) if (p_wb["e_eh"] and g_corr is not None) else None
        g_tol = (p_tol["e_eh"] + g_corr) if (p_tol["e_eh"] and g_corr is not None) else None

        conn = []
        mode = extract_imag_mode(log_opt, len(IMDAF_SYMBOLS))
        if mode is not None and p_opt["n_imag_lt_m25"] == 1:
            for sign, tag in ((+1.0, "plus"), (-1.0, "minus")):
                _, ep_c = run_orca(
                    wdir / f"ep_{tag}", IMDAF_SYMBOLS, ts_coords + sign * 0.25 * mode, "wB97X-3c Opt",
                    extra="%geom MaxIter 45 end",
                )
                conn.append(list(classify_imdaf(ep_c)))
        p_opt["connected_bits"] = conn
        p_opt["dihedrals_deg"] = {k: round(dihedral_deg(ts_coords, v), 2) for k, v in IMDAF_DIH.items()}
        return kind, lbl, {
            "target_u": meta["u"], "target_v": meta["v"], "axis": meta["axis"],
            "wb97x3c": p_opt,
            "e_wb97mv_eh": p_wb["e_eh"], "g_wb97mv_eh": g_wb,
            "e_wb97mv_tol_eh": p_tol["e_eh"], "g_wb97mv_tol_eh": g_tol,
            "e_xtb_gas_eh": run_xtb_sp(IMDAF_SYMBOLS, ts_coords, None),
            "e_xtb_tol_eh": run_xtb_sp(IMDAF_SYMBOLS, ts_coords, "toluene"),
            "coords": ts_coords.tolist(),
        }

    # Concerted [4+2] IMDAF cycloaddition TS: forming bonds C3(vinyl_alpha)...C7(furan C2) ~ 2.20 A
    # and C4(vinyl_beta)...C11(furan C5) ~ 2.05 A (asynchronous concerted Diels-Alder!)
    # Pull them gently together in two GFN2-xTB constrained steps, then ORCA constrained -> OptTS Freq!
    xc1 = "$constrain\n  force constant=1.0\n  distance: 4,8,2.50\n  distance: 5,12,2.30\n$end\n"
    c1 = xtb_constrained_opt(IMDAF_SYMBOLS, coords, xc1)
    xc2 = "$constrain\n  force constant=1.5\n  distance: 4,8,2.20\n  distance: 5,12,2.05\n$end\n"
    c2 = xtb_constrained_opt(IMDAF_SYMBOLS, c1, xc2)

    con_extra = "%geom Constraints { B 3 7 2.20 C } { B 4 11 2.05 C } end MaxIter 45 end"
    _, c_con = run_orca(wdir / "con_opt", IMDAF_SYMBOLS, c2, "wB97X-3c Opt", extra=con_extra)
    log_opt, ts_coords = run_orca(
        wdir / "wb97x3c", IMDAF_SYMBOLS, c_con, "wB97X-3c TightSCF OptTS Freq",
        extra="%geom Calc_Hess true Recalc_Hess 8 Trust 0.10 MaxIter 85 end",
    )
    p_opt = parse_orca(log_opt)
    r37 = float(np.linalg.norm(ts_coords[3] - ts_coords[7]))
    r411 = float(np.linalg.norm(ts_coords[4] - ts_coords[11]))

    log_wb, _ = run_orca(wdir / "wb97mv", IMDAF_SYMBOLS, ts_coords, "wB97M-V def2-TZVPD def2/J RIJCOSX TightSCF")
    p_wb = parse_orca(log_wb)
    log_tol, _ = run_orca(wdir / "wb97mv_tol", IMDAF_SYMBOLS, ts_coords, "wB97M-V def2-TZVPD def2/J RIJCOSX TightSCF CPCM(Toluene)")
    p_tol = parse_orca(log_tol)
    g_corr = (p_opt["g_eh"] - p_opt["e_eh"]) if (p_opt["g_eh"] and p_opt["e_eh"]) else None
    g_wb = (p_wb["e_eh"] + g_corr) if (p_wb["e_eh"] and g_corr is not None) else None
    g_tol = (p_tol["e_eh"] + g_corr) if (p_tol["e_eh"] and g_corr is not None) else None

    ep_info = []
    mode = extract_imag_mode(log_opt, len(IMDAF_SYMBOLS))
    if mode is not None and p_opt["n_imag_lt_m25"] == 1:
        for sign, tag in ((+1.0, "plus"), (-1.0, "minus")):
            _, ep_c = run_orca(
                wdir / f"ep_{tag}", IMDAF_SYMBOLS, ts_coords + sign * 0.30 * mode, "wB97X-3c Opt",
                extra="%geom MaxIter 55 end",
            )
            e37 = round(float(np.linalg.norm(ep_c[3] - ep_c[7])), 3)
            e411 = round(float(np.linalg.norm(ep_c[4] - ep_c[11])), 3)
            kind_ep = "cycloadduct" if (e37 < 1.75 and e411 < 1.75) else ("reactant" if (e37 > 2.7 and e411 > 2.7) else "other")
            rec = {"tag": tag, "r37_A": e37, "r411_A": e411, "kind": kind_ep}
            if kind_ep == "reactant":
                rec["reactant_bits"] = list(classify_imdaf(ep_c))
            ep_info.append(rec)

    p_opt["r37_ts_A"] = round(r37, 3)
    p_opt["r411_ts_A"] = round(r411, 3)
    p_opt["ts_bits"] = list(classify_imdaf(ts_coords))
    p_opt["endpoints"] = ep_info
    return kind, lbl, {
        "atrop": meta["atrop"], "mode": meta["mode"],
        "wb97x3c": p_opt,
        "e_wb97mv_eh": p_wb["e_eh"], "g_wb97mv_eh": g_wb,
        "e_wb97mv_tol_eh": p_tol["e_eh"], "g_wb97mv_tol_eh": g_tol,
        "e_xtb_gas_eh": run_xtb_sp(IMDAF_SYMBOLS, ts_coords, None),
        "e_xtb_tol_eh": run_xtb_sp(IMDAF_SYMBOLS, ts_coords, "toluene"),
        "coords": ts_coords.tolist(),
    }


def main() -> None:
    t0 = time.time()
    out_root = ROOT / "real_systems" / "moc_imdaf_orca"
    out_root.mkdir(parents=True, exist_ok=True)
    res_dir = ROOT / "results" / "real_systems"
    res_dir.mkdir(parents=True, exist_ok=True)

    arn_vals = (85.0, -85.0)    # 0 = M (+), 1 = P (-)
    cn_vals = (5.0, 175.0)      # 0 = Z (reactive), 1 = E (unreactive)
    vin_vals = (5.0, 175.0)     # 0 = s-cis, 1 = s-trans
    fur_vals = (60.0, -165.0)   # 0 = +, 1 = -

    tasks = []
    # 1. All 16 conformers
    for b0 in (0, 1):
        for b1 in (0, 1):
            for b2 in (0, 1):
                for b3 in (0, 1):
                    c = build_imdaf_conformer(arn_vals[b0], cn_vals[b1], vin_vals[b2], fur_vals[b3])
                    tasks.append(("conf", f"C_{b0}{b1}{b2}{b3}", c.tolist(), {"bits": [b0, b1, b2, b3]}, str(out_root)))

    # 2. All 32 exchange TSs on the 4D hypercube (8 ArN, 8 CN, 8 vinyl, 8 fur)
    for b0 in (0, 1):
        for b1 in (0, 1):
            for b2 in (0, 1):
                for b3 in (0, 1):
                    if b0 == 0:
                        # Pass through ArN = 0 deg (tBu passing carbonyl O — lower-energy path vs furfuryl)
                        c = build_imdaf_conformer(0.0, cn_vals[b1], vin_vals[b2], fur_vals[b3])
                        tasks.append(("exchange_ts", f"TS_0{b1}{b2}{b3}_1{b1}{b2}{b3}_ArN", c.tolist(),
                                      {"u": [0, b1, b2, b3], "v": [1, b1, b2, b3], "axis": "ArN", "mid_ang": 0.0}, str(out_root)))
                    if b1 == 0:
                        c = build_imdaf_conformer(arn_vals[b0], 90.0, vin_vals[b2], fur_vals[b3])
                        tasks.append(("exchange_ts", f"TS_{b0}0{b2}{b3}_{b0}1{b2}{b3}_CN", c.tolist(),
                                      {"u": [b0, 0, b2, b3], "v": [b0, 1, b2, b3], "axis": "CN", "mid_ang": 90.0}, str(out_root)))
                    if b2 == 0:
                        c = build_imdaf_conformer(arn_vals[b0], cn_vals[b1], 90.0, fur_vals[b3])
                        tasks.append(("exchange_ts", f"TS_{b0}{b1}0{b3}_{b0}{b1}1{b3}_vinyl", c.tolist(),
                                      {"u": [b0, b1, 0, b3], "v": [b0, b1, 1, b3], "axis": "vinyl", "mid_ang": 90.0}, str(out_root)))
                    if b3 == 0:
                        c = build_imdaf_conformer(arn_vals[b0], cn_vals[b1], vin_vals[b2], -55.0)
                        tasks.append(("exchange_ts", f"TS_{b0}{b1}{b2}0_{b0}{b1}{b2}1_fur", c.tolist(),
                                      {"u": [b0, b1, b2, 0], "v": [b0, b1, b2, 1], "axis": "fur", "mid_ang": -55.0}, str(out_root)))

    # 3. All 4 competing concerted [4+2] IMDAF exit TSs (M/P x exo/endo from reactive Z-amide b1=0)
    for b0, atag in ((0, "M"), (1, "P")):
        for b3, mtag in ((0, "exo"), (1, "endo")):
            c = build_imdaf_conformer(arn_vals[b0], 0.0, 0.0 if mtag == "exo" else 180.0, fur_vals[b3])
            tasks.append(("imdaf_ts", f"IMDAF_{atag}_{mtag}", c.tolist(), {"atrop": atag, "mode": mtag}, str(out_root)))

    results = {"name": "Atropisomeric_MoC_IMDAF_C19H23NO2_16conf", "conformers": {}, "exchange_ts": {}, "imdaf_ts": {}}
    n_workers = min(20, int(os.environ.get("SLURM_CPUS_PER_TASK", "20")))
    print(f"Launching {len(tasks)} 45-atom Atropisomeric MoC IMDAF ORCA jobs on {n_workers} workers...", flush=True)

    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        futs = [pool.submit(worker, t) for t in tasks]
        for fut in as_completed(futs):
            kind, lbl, data = fut.result()
            bucket = "conformers" if kind == "conf" else ("exchange_ts" if kind == "exchange_ts" else "imdaf_ts")
            results[bucket][lbl] = data
            p = data["wb97x3c"]
            print(f"[{kind.upper()}] {lbl}: conv={p['opt_converged']} imag={p['n_imag_lt_m25']} ({p['lowest_freq_cm1']})", flush=True)
            (res_dir / "moc_imdaf_orca.json").write_text(json.dumps(results, indent=2))

    g0_gas = min(v["g_wb97mv_eh"] for v in results["conformers"].values() if v["g_wb97mv_eh"] is not None)
    g0_tol = min(v["g_wb97mv_tol_eh"] for v in results["conformers"].values() if v["g_wb97mv_tol_eh"] is not None)
    for bucket in ("conformers", "exchange_ts", "imdaf_ts"):
        for d in results[bucket].values():
            if d["g_wb97mv_eh"] is not None:
                d["g_rel_wb97mv_gas_kcal"] = round((d["g_wb97mv_eh"] - g0_gas) * HARTREE_TO_KCAL, 3)
            if d["g_wb97mv_tol_eh"] is not None:
                d["g_rel_wb97mv_tol_kcal"] = round((d["g_wb97mv_tol_eh"] - g0_tol) * HARTREE_TO_KCAL, 3)

    results["elapsed_sec"] = round(time.time() - t0, 1)
    out_json = res_dir / "moc_imdaf_orca.json"
    out_json.write_text(json.dumps(results, indent=2))
    print(f"\nALL ATROPISOMERIC MoC IMDAF ORCA DONE in {results['elapsed_sec']}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
