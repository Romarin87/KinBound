"""Real Unimolecular Stereoselective Eschenmoser-Claisen Rearrangement (Bensberg & Reiher,
JPCA 2024 reaction family):
  (E)-But-2-en-1-yl N,N-dimethylpropionamide ketene N,O-acetal (C9H17NO, 28 atoms):
    CH3(3)-CH(2)=C(1)(N(4)Me2)-O(0)-CH2(7)-CH(8)=CH(9)-CH3(10)

Computes on a single 20-CPU / 100 GB RAM HPC-可上网区资源-2 job:
  1. All 8 conformers across 3 torsional axes:
       b0 (EZ):    O0-C1=C2-C3   (0 = Z, 1 = E; hindered push-pull C=C isomerization!)
       b1 (CO):    C2=C1-O0-C7   (0 = s-cis ~0 deg, 1 = s-trans ~180 deg)
       b2 (allyl): C1-O0-C7-C8   (0 = gauche ~75 deg, 1 = anti ~180 deg)
  2. All 12 conformer-exchange TSs (4 EZ, 4 CO, 4 allyl) with exact Hessians & bidirectional
     connectivity verification.
  3. All 4 competing [3,3]-sigmatropic Claisen rearrangement exit TSs:
       - CLAISEN_Z_chair, CLAISEN_Z_boat (from Z ketene N,O-acetal)
       - CLAISEN_E_chair, CLAISEN_E_boat (from E ketene N,O-acetal)
     each verified with n_imag == 1, concerted C2...C9 forming / O0...C7 breaking stretch,
     and bidirectional descent confirming reactant (ketene acetal) <-> product (syn/anti amide)!
  4. ORCA 6.1.1 wB97M-V/def2-TZVPD(Gas & CPCM=Toluene)//wB97X-3c + GFN2-xTB(Gas & ALPB=Toluene).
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

from qc_mace_multi_system import _place_atom, dihedral_deg

ORCA_BIN = "orca"
XTB_BIN = "xtb"
HARTREE_TO_KCAL = 627.5094740631

# 28 atoms: C9 H17 N O
# Heavy (0..10): 0:O, 1:C(ket), 2:C(=CHMe), 3:C(Me on C2), 4:N, 5:C(NMe1), 6:C(NMe2),
#                7:C(allyl CH2), 8:C(allyl =CH), 9:C(allyl =CHMe), 10:C(crotyl Me)
# H (11..27): 11:H(C2), 12-14:H(C3), 15-17:H(C5), 18-20:H(C6), 21-22:H(C7),
#             23:H(C8), 24:H(C9), 25-27:H(C10)
CLAISEN_SYMBOLS = (
    ["O", "C", "C", "C", "N", "C", "C", "C", "C", "C", "C"]
    + ["H"] * 17
)

CLAISEN_DIH = {
    "EZ": (0, 1, 2, 3),     # O0-C1=C2-C3: |phi|<90 -> 0 (Z), >=90 -> 1 (E)
    "CO": (2, 1, 0, 7),     # C2=C1-O0-C7: |phi|<90 -> 0 (s-cis), >=90 -> 1 (s-trans)
    "allyl": (1, 0, 7, 8),  # C1-O0-C7-C8: |phi|<125 -> 0 (gauche), >=125 -> 1 (anti)
}


def classify_claisen(coords: np.ndarray) -> tuple[int, int, int]:
    b0 = 0 if abs(dihedral_deg(coords, CLAISEN_DIH["EZ"])) < 90.0 else 1
    b1 = 0 if abs(dihedral_deg(coords, CLAISEN_DIH["CO"])) < 90.0 else 1
    b2 = 0 if abs(dihedral_deg(coords, CLAISEN_DIH["allyl"])) < 125.0 else 1
    return (b0, b1, b2)


def _add_methyl_h(p: np.ndarray, a_ref: int, a_parent: int, a_c: int, h_start: int) -> None:
    for k, phi in enumerate((60.0, 180.0, 300.0)):
        p[h_start + k] = _place_atom(p[a_ref], p[a_parent], p[a_c], 1.09, 109.5, phi)


def build_claisen_conformer(ang_ez: float, ang_co: float, ang_allyl: float) -> np.ndarray:
    """Clash-free 3D builder for (E)-crotyl N,N-dimethylpropionamide ketene N,O-acetal (28 atoms)."""
    p = np.zeros((28, 3), dtype=float)
    p[0] = np.array([0.0, 0.0, 0.0])         # O0
    p[1] = np.array([1.37, 0.0, 0.0])        # C1
    a120 = math.radians(120.0)
    p[2] = p[1] + 1.35 * np.array([-math.cos(a120), math.sin(a120), 0.0])   # C2 (=CHMe)
    p[4] = p[1] + 1.40 * np.array([-math.cos(a120), -math.sin(a120), 0.0])  # N4 (-NMe2)

    # C3 (Me on C2) & H11 via EZ dihedral O0-C1-C2-C3
    p[3] = _place_atom(p[0], p[1], p[2], 1.50, 122.0, ang_ez)
    p[11] = _place_atom(p[0], p[1], p[2], 1.09, 118.0, ang_ez + 180.0)
    _add_methyl_h(p, 1, 2, 3, 12)

    # NMe2 carbons C5, C6 (slightly pyramidalized / tilted to avoid clash with C2/O0)
    p[5] = _place_atom(p[0], p[1], p[4], 1.45, 116.0, 35.0)
    p[6] = _place_atom(p[0], p[1], p[4], 1.45, 116.0, -145.0)
    _add_methyl_h(p, 1, 4, 5, 15)
    _add_methyl_h(p, 1, 4, 6, 18)

    # Allylic chain C7 (-CH2-) via CO dihedral C2-C1-O0-C7
    p[7] = _place_atom(p[2], p[1], p[0], 1.43, 115.0, ang_co)
    # C8 (-CH=) via allyl dihedral C1-O0-C7-C8
    p[8] = _place_atom(p[1], p[0], p[7], 1.50, 111.0, ang_allyl)
    p[21] = _place_atom(p[1], p[0], p[7], 1.09, 109.5, ang_allyl + 120.0)
    p[22] = _place_atom(p[1], p[0], p[7], 1.09, 109.5, ang_allyl - 120.0)

    # C9 (=CH-Me) and C10 (trans crotyl Me)
    p[9] = _place_atom(p[0], p[7], p[8], 1.34, 123.0, 120.0)
    p[23] = _place_atom(p[0], p[7], p[8], 1.09, 117.0, -60.0)
    p[10] = _place_atom(p[7], p[8], p[9], 1.50, 123.0, 180.0)   # (E)-crotyl!
    p[24] = _place_atom(p[7], p[8], p[9], 1.09, 118.0, 0.0)
    _add_methyl_h(p, 8, 9, 10, 25)
    return p


def build_claisen_33_ts(is_E: bool, boat: bool) -> np.ndarray:
    """Analytic 6-membered chair or boat [3,3]-Claisen TS guess (28 atoms).
    Ring cycle: O0 - C1 - C2 ... C9 - C8 - C7 (forming C2...C9 ~ 2.18 A, breaking O0...C7 ~ 1.88 A)."""
    p = np.zeros((28, 3), dtype=float)
    # Place 6-ring vertices in clean chair or boat coordinates:
    # Ring order: 0:O0, 1:C1, 2:C2, 9:C9, 8:C8, 7:C7
    if not boat:
        # Chair scaffold with C2-C9 elongated (~2.15 A) and O0-C7 elongated (~1.88 A)
        p[0] = np.array([-0.82,  1.22,  0.22])  # O0
        p[1] = np.array([ 0.48,  1.25, -0.15])  # C1
        p[2] = np.array([ 1.25,  0.15,  0.30])  # C2
        p[9] = np.array([ 0.85, -1.35, -1.15])  # C9 (r(C2,C9) ~ 2.13 A)
        p[8] = np.array([-0.48, -1.38, -0.78])  # C8
        p[7] = np.array([-1.28, -0.25, -1.05])  # C7 (r(O0,C7) ~ 1.99 A)
    else:
        # Boat scaffold: both C1 and C8 flap UP (+z)
        p[0] = np.array([-0.82,  1.15, -0.10])  # O0
        p[1] = np.array([ 0.48,  1.22,  0.32])  # C1 (prow up)
        p[2] = np.array([ 1.28,  0.18, -0.20])  # C2
        p[9] = np.array([ 0.90, -1.35, -1.65])  # C9 (r(C2,C9) ~ 2.14 A)
        p[8] = np.array([-0.45, -1.38, -1.18])  # C8 (stern up)
        p[7] = np.array([-1.25, -0.32, -1.48])  # C7 (r(O0,C7) ~ 2.06 A)

    # Attach N4(-NMe2) on C1 pointing outward in the O0-C1-C2 plane
    p[4] = _place_atom(p[0], p[2], p[1], 1.38, 120.0, 180.0)
    # Better: use angle bisector away from O0 and C2!
    u10 = (p[0] - p[1]) / np.linalg.norm(p[0] - p[1])
    u12 = (p[2] - p[1]) / np.linalg.norm(p[2] - p[1])
    u1n = -(u10 + u12)
    u1n /= np.linalg.norm(u1n)
    p[4] = p[1] + 1.38 * u1n
    p[5] = _place_atom(p[0], p[1], p[4], 1.45, 118.0, 20.0)
    p[6] = _place_atom(p[0], p[1], p[4], 1.45, 118.0, -160.0)
    _add_methyl_h(p, 1, 4, 5, 15)
    _add_methyl_h(p, 1, 4, 6, 18)

    # Substituents on C2 (Me3 and H11): Z means Me3 is syn to O0 (dihedral O0-C1-C2-C3 ~ 0..30 deg),
    # E means Me3 is anti to O0 (dihedral ~ 160..180 deg). Tilt slightly up away from C9!
    phi_me2 = 165.0 if is_E else (50.0 if boat else -25.0)
    phi_h2 = (-25.0 if not boat else 50.0) if is_E else (-145.0 if boat else 165.0)
    p[3] = _place_atom(p[0], p[1], p[2], 1.50, 118.0, phi_me2)
    p[11] = _place_atom(p[0], p[1], p[2], 1.09, 116.0, phi_h2)
    _add_methyl_h(p, 1, 2, 3, 12)

    # Substituents on C7 (-CH2-): two H's pointing outward from O0-C7-C8
    p[21] = _place_atom(p[9], p[8], p[7], 1.09, 117.0, 115.0)
    p[22] = _place_atom(p[9], p[8], p[7], 1.09, 117.0, -125.0)

    # H23 on C8 pointing outward from C7-C8-C9
    u87 = (p[7] - p[8]) / np.linalg.norm(p[7] - p[8])
    u89 = (p[9] - p[8]) / np.linalg.norm(p[9] - p[8])
    u8h = -(u87 + u89)
    u8h /= np.linalg.norm(u8h)
    p[23] = p[8] + 1.09 * u8h

    # Substituents on C9 ((E)-crotyl: C10-Me trans to C7 across C8=C9 -> dihedral C7-C8-C9-C10 ~ 165 deg!)
    p[10] = _place_atom(p[7], p[8], p[9], 1.50, 119.0, 165.0)
    p[24] = _place_atom(p[7], p[8], p[9], 1.09, 116.0, -25.0)
    _add_methyl_h(p, 8, 9, 10, 25)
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

    if str(ROOT / "real_systems") not in sys.path:
        sys.path.insert(0, str(ROOT / "real_systems"))
    from orca_mpi_env import orca_env, pal_header

    xyz_block = "\n".join(f"{s:2s} {x:14.8f} {y:14.8f} {z:14.8f}" for s, (x, y, z) in zip(symbols, coords))
    inp = f"! {keywords}\n{pal_header()}\n{extra}\n* xyz 0 1\n{xyz_block}\n*\n"
    (work_dir / "job.inp").write_text(inp)
    env = orca_env()
    tmp_root = Path("/tmp/kinbound_orca_claisen")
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


def run_xtb_sp(symbols: list[str], coords: np.ndarray, solvent: str | None = None) -> float | None:
    tmp_root = Path("/tmp/kinbound_xtb_claisen")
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


def classify_claisen_product_diast(coords: np.ndarray) -> str:
    """Classify the formed 2,3-dimethylpent-4-enamide product diastereomer (syn vs anti)
    directly from the signed stereochemical volumes at C2 (chiral alpha-C) and C9 (chiral beta-C)."""
    # At C2: neighbors are C1(amide), C9(beta-C), C3(Me), H11
    # At C9: neighbors are C8(vinyl), C2(alpha-C), C10(Me), H24
    # Signed triple products: s2 = det([v(C1), v(C9), v(C3)] - [v(H11)]), s9 = det([v(C8), v(C2), v(C10)] - [v(H24)])
    def chiral_sign(c_idx, a, b, c, d):
        m = np.array([coords[a] - coords[c_idx], coords[b] - coords[c_idx], coords[c] - coords[c_idx]])
        # Orientation relative to d (H)
        v_d = coords[d] - coords[c_idx]
        # Shift so d is reference: (a-d), (b-d), (c-d)
        m2 = np.array([coords[a] - coords[d], coords[b] - coords[d], coords[c] - coords[d]])
        return 1 if np.linalg.det(m2) > 0 else -1

    # Cahn-Ingold-Prelog priority at C2: 1=C1(C=O,N), 2=C9(CH(Me)CH=CH2), 3=C3(CH3), 4=H11
    # Cahn-Ingold-Prelog priority at C9: 1=C2(CH(Me)CONMe2), 2=C8(CH=CH2), 3=C10(CH3), 4=H24
    # In zigzag backbone C1-C2-C9-C8: (2R,3S)/(2S,3R) vs (2R,3R)/(2S,3S) -> opposite vs same CIP sign!
    s2 = chiral_sign(2, 1, 9, 3, 11)
    s9 = chiral_sign(9, 2, 8, 10, 24)
    return "syn" if s2 == s9 else "anti"


def worker(args: tuple) -> tuple[str, str, dict]:
    kind, lbl, init_coords, meta, out_root_str = args
    wdir = Path(out_root_str) / lbl
    coords = np.asarray(init_coords, dtype=float)

    if kind == "conf":
        log_opt, opt_coords = run_orca(wdir / "wb97x3c", CLAISEN_SYMBOLS, coords, "wB97X-3c TightSCF Opt Freq")
        p_opt = parse_orca(log_opt)
        p_opt["bits"] = list(classify_claisen(opt_coords))
        p_opt["dihedrals_deg"] = {k: round(dihedral_deg(opt_coords, v), 2) for k, v in CLAISEN_DIH.items()}
        log_wb, _ = run_orca(wdir / "wb97mv", CLAISEN_SYMBOLS, opt_coords, "wB97M-V def2-TZVPD def2/J RIJCOSX TightSCF")
        p_wb = parse_orca(log_wb)
        log_tol, _ = run_orca(wdir / "wb97mv_tol", CLAISEN_SYMBOLS, opt_coords, "wB97M-V def2-TZVPD def2/J RIJCOSX TightSCF CPCM(Toluene)")
        p_tol = parse_orca(log_tol)
        g_corr = (p_opt["g_eh"] - p_opt["e_eh"]) if (p_opt["g_eh"] and p_opt["e_eh"]) else None
        g_wb = (p_wb["e_eh"] + g_corr) if (p_wb["e_eh"] and g_corr is not None) else None
        g_tol = (p_tol["e_eh"] + g_corr) if (p_tol["e_eh"] and g_corr is not None) else None
        return kind, lbl, {
            "wb97x3c": p_opt,
            "e_wb97mv_eh": p_wb["e_eh"], "g_wb97mv_eh": g_wb,
            "e_wb97mv_tol_eh": p_tol["e_eh"], "g_wb97mv_tol_eh": g_tol,
            "e_xtb_gas_eh": run_xtb_sp(CLAISEN_SYMBOLS, opt_coords, None),
            "e_xtb_tol_eh": run_xtb_sp(CLAISEN_SYMBOLS, opt_coords, "toluene"),
            "coords": opt_coords.tolist(),
        }

    if kind == "exchange_ts":
        # First constrained relaxation holding the rotating dihedral at midpoint, then unrestrained OptTS Freq!
        d_idxs = CLAISEN_DIH[meta["axis"]]
        mid_ang = float(meta["mid_ang"])
        con_extra = f"%geom Constraints {{ D {d_idxs[0]} {d_idxs[1]} {d_idxs[2]} {d_idxs[3]} {mid_ang:.1f} C }} end MaxIter 45 end"
        _, c_con = run_orca(wdir / "con_opt", CLAISEN_SYMBOLS, coords, "wB97X-3c Opt", extra=con_extra)
        ts_extra = "%geom Calc_Hess true Recalc_Hess 10 Trust 0.12 MaxIter 80 end"
        log_opt, ts_coords = run_orca(wdir / "wb97x3c", CLAISEN_SYMBOLS, c_con, "wB97X-3c TightSCF OptTS Freq", extra=ts_extra)
        p_opt = parse_orca(log_opt)
        log_wb, _ = run_orca(wdir / "wb97mv", CLAISEN_SYMBOLS, ts_coords, "wB97M-V def2-TZVPD def2/J RIJCOSX TightSCF")
        p_wb = parse_orca(log_wb)
        log_tol, _ = run_orca(wdir / "wb97mv_tol", CLAISEN_SYMBOLS, ts_coords, "wB97M-V def2-TZVPD def2/J RIJCOSX TightSCF CPCM(Toluene)")
        p_tol = parse_orca(log_tol)
        g_corr = (p_opt["g_eh"] - p_opt["e_eh"]) if (p_opt["g_eh"] and p_opt["e_eh"]) else None
        g_wb = (p_wb["e_eh"] + g_corr) if (p_wb["e_eh"] and g_corr is not None) else None
        g_tol = (p_tol["e_eh"] + g_corr) if (p_tol["e_eh"] and g_corr is not None) else None

        conn = []
        mode = extract_imag_mode(log_opt, len(CLAISEN_SYMBOLS))
        if mode is not None and p_opt["n_imag_lt_m25"] == 1:
            for sign, tag in ((+1.0, "plus"), (-1.0, "minus")):
                _, ep_c = run_orca(
                    wdir / f"ep_{tag}", CLAISEN_SYMBOLS, ts_coords + sign * 0.25 * mode, "wB97X-3c Opt",
                    extra="%geom MaxIter 50 end",
                )
                conn.append(list(classify_claisen(ep_c)))
        p_opt["connected_bits"] = conn
        p_opt["dihedrals_deg"] = {k: round(dihedral_deg(ts_coords, v), 2) for k, v in CLAISEN_DIH.items()}
        return kind, lbl, {
            "target_u": meta["u"], "target_v": meta["v"], "axis": meta["axis"],
            "wb97x3c": p_opt,
            "e_wb97mv_eh": p_wb["e_eh"], "g_wb97mv_eh": g_wb,
            "e_wb97mv_tol_eh": p_tol["e_eh"], "g_wb97mv_tol_eh": g_tol,
            "e_xtb_gas_eh": run_xtb_sp(CLAISEN_SYMBOLS, ts_coords, None),
            "e_xtb_tol_eh": run_xtb_sp(CLAISEN_SYMBOLS, ts_coords, "toluene"),
            "coords": ts_coords.tolist(),
        }

    # [3,3]-Sigmatropic Claisen TS: first constrained opt holding forming C2...C9=2.15 & breaking O0...C7=1.90
    con_extra = "%geom Constraints { B 2 9 2.15 C } { B 0 7 1.90 C } end MaxIter 45 end"
    _, c_con = run_orca(wdir / "con_opt", CLAISEN_SYMBOLS, coords, "wB97X-3c Opt", extra=con_extra)
    ts_extra = "%geom Calc_Hess true Recalc_Hess 6 Trust 0.10 MaxIter 85 end"
    log_opt, ts_coords = run_orca(wdir / "wb97x3c", CLAISEN_SYMBOLS, c_con, "wB97X-3c TightSCF OptTS Freq", extra=ts_extra)
    p_opt = parse_orca(log_opt)
    r_cc = float(np.linalg.norm(ts_coords[2] - ts_coords[9]))
    r_co = float(np.linalg.norm(ts_coords[0] - ts_coords[7]))

    log_wb, _ = run_orca(wdir / "wb97mv", CLAISEN_SYMBOLS, ts_coords, "wB97M-V def2-TZVPD def2/J RIJCOSX TightSCF")
    p_wb = parse_orca(log_wb)
    log_tol, _ = run_orca(wdir / "wb97mv_tol", CLAISEN_SYMBOLS, ts_coords, "wB97M-V def2-TZVPD def2/J RIJCOSX TightSCF CPCM(Toluene)")
    p_tol = parse_orca(log_tol)
    g_corr = (p_opt["g_eh"] - p_opt["e_eh"]) if (p_opt["g_eh"] and p_opt["e_eh"]) else None
    g_wb = (p_wb["e_eh"] + g_corr) if (p_wb["e_eh"] and g_corr is not None) else None
    g_tol = (p_tol["e_eh"] + g_corr) if (p_tol["e_eh"] and g_corr is not None) else None

    # Bidirectional descent: verify one side -> reactant ketene acetal (r_CO < 1.55, r_CC > 2.8)
    # and the other side -> rearranged amide product (r_CC < 1.65, r_CO > 2.8) + classify syn/anti!
    ep_info = []
    mode = extract_imag_mode(log_opt, len(CLAISEN_SYMBOLS))
    if mode is not None and p_opt["n_imag_lt_m25"] == 1:
        for sign, tag in ((+1.0, "plus"), (-1.0, "minus")):
            _, ep_c = run_orca(
                wdir / f"ep_{tag}", CLAISEN_SYMBOLS, ts_coords + sign * 0.30 * mode, "wB97X-3c Opt",
                extra="%geom MaxIter 55 end",
            )
            rcc_ep = round(float(np.linalg.norm(ep_c[2] - ep_c[9])), 3)
            rco_ep = round(float(np.linalg.norm(ep_c[0] - ep_c[7])), 3)
            rec = {"tag": tag, "r_cc_A": rcc_ep, "r_co_A": rco_ep}
            if rcc_ep < 1.75 and rco_ep > 2.5:
                rec["kind"] = "product"
                rec["diastereomer"] = classify_claisen_product_diast(ep_c)
            elif rco_ep < 1.65 and rcc_ep > 2.5:
                rec["kind"] = "reactant"
                rec["reactant_bits"] = list(classify_claisen(ep_c))
            else:
                rec["kind"] = "other"
            ep_info.append(rec)

    p_opt["r_cc_ts_A"] = round(r_cc, 3)
    p_opt["r_co_ts_A"] = round(r_co, 3)
    p_opt["endpoints"] = ep_info
    return kind, lbl, {
        "is_E": meta["is_E"], "boat": meta["boat"],
        "wb97x3c": p_opt,
        "e_wb97mv_eh": p_wb["e_eh"], "g_wb97mv_eh": g_wb,
        "e_wb97mv_tol_eh": p_tol["e_eh"], "g_wb97mv_tol_eh": g_tol,
        "e_xtb_gas_eh": run_xtb_sp(CLAISEN_SYMBOLS, ts_coords, None),
        "e_xtb_tol_eh": run_xtb_sp(CLAISEN_SYMBOLS, ts_coords, "toluene"),
        "coords": ts_coords.tolist(),
    }


def main() -> None:
    t0 = time.time()
    out_root = ROOT / "real_systems" / "claisen_orca"
    out_root.mkdir(parents=True, exist_ok=True)
    res_dir = ROOT / "results" / "real_systems"
    res_dir.mkdir(parents=True, exist_ok=True)

    tasks = []
    # 1. All 8 conformers
    ez_vals = (0.0, 180.0)
    co_vals = (20.0, 175.0)
    al_vals = (75.0, 175.0)
    for b0 in (0, 1):
        for b1 in (0, 1):
            for b2 in (0, 1):
                lbl = f"C_{b0}{b1}{b2}"
                c = build_claisen_conformer(ez_vals[b0], co_vals[b1], al_vals[b2])
                tasks.append(("conf", lbl, c.tolist(), {"bits": [b0, b1, b2]}, str(out_root)))

    # 2. All 12 exchange TSs on the 3D hypercube
    for b0 in (0, 1):
        for b1 in (0, 1):
            for b2 in (0, 1):
                if b0 == 0:
                    c = build_claisen_conformer(90.0, co_vals[b1], al_vals[b2])
                    tasks.append(("exchange_ts", f"TS_0{b1}{b2}_1{b1}{b2}_EZ", c.tolist(),
                                  {"u": [0, b1, b2], "v": [1, b1, b2], "axis": "EZ", "mid_ang": 90.0}, str(out_root)))
                if b1 == 0:
                    c = build_claisen_conformer(ez_vals[b0], 95.0, al_vals[b2])
                    tasks.append(("exchange_ts", f"TS_{b0}0{b2}_{b0}1{b2}_CO", c.tolist(),
                                  {"u": [b0, 0, b2], "v": [b0, 1, b2], "axis": "CO", "mid_ang": 95.0}, str(out_root)))
                if b2 == 0:
                    c = build_claisen_conformer(ez_vals[b0], co_vals[b1], 125.0)
                    tasks.append(("exchange_ts", f"TS_{b0}{b1}0_{b0}{b1}1_allyl", c.tolist(),
                                  {"u": [b0, b1, 0], "v": [b0, b1, 1], "axis": "allyl", "mid_ang": 125.0}, str(out_root)))

    # 3. All 4 competing [3,3]-Claisen exit TSs (Z/E x chair/boat)
    for is_E, tag_ez in ((False, "Z"), (True, "E")):
        for boat, tag_cb in ((False, "chair"), (True, "boat")):
            lbl = f"CLAISEN_{tag_ez}_{tag_cb}"
            c = build_claisen_33_ts(is_E=is_E, boat=boat)
            tasks.append(("claisen_ts", lbl, c.tolist(), {"is_E": is_E, "boat": boat}, str(out_root)))

    results = {"name": "Crotyl_Eschenmoser_Claisen_C9H17NO", "conformers": {}, "exchange_ts": {}, "claisen_ts": {}}
    n_workers = min(20, int(os.environ.get("SLURM_CPUS_PER_TASK", "20")))
    print(f"Launching {len(tasks)} 28-atom Crotyl Eschenmoser-Claisen ORCA jobs on {n_workers} workers...", flush=True)

    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        futs = [pool.submit(worker, t) for t in tasks]
        for fut in as_completed(futs):
            kind, lbl, data = fut.result()
            bucket = "conformers" if kind == "conf" else ("exchange_ts" if kind == "exchange_ts" else "claisen_ts")
            results[bucket][lbl] = data
            p = data["wb97x3c"]
            print(f"[{kind.upper()}] {lbl}: conv={p['opt_converged']} imag={p['n_imag_lt_m25']} ({p['lowest_freq_cm1']})", flush=True)
            (res_dir / "claisen_orca.json").write_text(json.dumps(results, indent=2))

    # Relative free energies wrt lowest conformer
    g0_gas = min(v["g_wb97mv_eh"] for v in results["conformers"].values() if v["g_wb97mv_eh"] is not None)
    g0_tol = min(v["g_wb97mv_tol_eh"] for v in results["conformers"].values() if v["g_wb97mv_tol_eh"] is not None)
    for bucket in ("conformers", "exchange_ts", "claisen_ts"):
        for lbl, d in results[bucket].items():
            if d["g_wb97mv_eh"] is not None:
                d["g_rel_wb97mv_gas_kcal"] = round((d["g_wb97mv_eh"] - g0_gas) * HARTREE_TO_KCAL, 3)
            if d["g_wb97mv_tol_eh"] is not None:
                d["g_rel_wb97mv_tol_kcal"] = round((d["g_wb97mv_tol_eh"] - g0_tol) * HARTREE_TO_KCAL, 3)

    results["elapsed_sec"] = round(time.time() - t0, 1)
    out_json = res_dir / "claisen_orca.json"
    out_json.write_text(json.dumps(results, indent=2))
    print(f"\nALL CROTYL ESCHENMOSER-CLAISEN ORCA DONE in {results['elapsed_sec']}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
