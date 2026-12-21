"""Real Organocatalytic Stereoselective System (Bensberg & Reiher, Isr. J. Chem. 2023, KIEA):
  L-Proline-catalyzed Michael addition of propanal + (E)-beta-nitropropene in DMSO:
    Enamine: (S)-1-(prop-1-en-1-yl)pyrrolidine-2-carboxylic acid (C8H13NO2, 24 atoms)
    Electrophile: (E)-1-nitroprop-1-ene (C3H5NO2, 11 atoms)
    Bimolecular Michael C-C TSs: 35 atoms!

Computes on a single 20-CPU / 100 GB RAM HPC-可上网区资源-2 job:
  1. (E)-1-nitroprop-1-ene monomer (11 atoms)
  2. All 8 enamine conformers across 3 torsional axes:
       b0 (EZ):   N0-C5=C6-C7   (0 = E ~180 deg, 1 = Z ~0 deg; slow C=C isomerization)
       b1 (CN):   C1-N0-C5=C6   (0 = anti ~180 deg, 1 = syn ~0 deg; List-Houk C-N rotation)
       b2 (COOH): N0-C1-C8=O9   (0 = syn ~0 deg, 1 = anti ~180 deg; fast carboxyl rotation)
  3. All 12 enamine conformer-exchange TSs (4 EZ, 4 CN, 4 COOH) with exact Hessians &
     bidirectional endpoint connectivity.
  4. All 8 competing bimolecular 35-atom Michael C-C exit TSs:
       4 core (E/Z x anti/syn) enamine conformers x 2 nitropropene faces (faceA / faceB)
     each verified with n_imag == 1, C6...C24 forming-bond stretch, bidirectional descent
     (reactant complex <-> covalent zwitterion adduct), and exact syn/anti CIP classification!
  5. ORCA 6.1.1 wB97M-V/def2-TZVPD(Gas & CPCM=DMSO)//wB97X-3c + GFN2-xTB(Gas & ALPB=DMSO).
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

# Enamine (24 atoms): C8 H13 N O2
# Heavy (0..10): 0:N, 1:C2(chiral), 2:C3, 3:C4, 4:C5, 5:C_en1(N-CH=), 6:C_en2(=CH-Me), 7:C_me,
#                8:C_carb(COOH), 9:O(=O), 10:O(-OH)
# H (11..23): 11:H(C2), 12-13:H(C3), 14-15:H(C4), 16-17:H(C5), 18:H(C_en1), 19:H(C_en2),
#             20-22:H(C_me), 23:H(OH)
ENAMINE_SYMBOLS = (
    ["N", "C", "C", "C", "C", "C", "C", "C", "C", "O", "O"]
    + ["H"] * 13
)

# (E)-1-Nitroprop-1-ene (11 atoms): C3 H5 N O2
# Heavy (0..5): 0:C_beta(attacked =CH-Me), 1:C_alpha(=CH-NO2), 2:N(NO2), 3:O1, 4:O2, 5:C_me
# H (6..10): 6:H(C0), 7:H(C1), 8-10:H(C5)
NITROPROPENE_SYMBOLS = ["C", "C", "N", "O", "O", "C", "H", "H", "H", "H", "H"]

ENAMINE_DIH = {
    "EZ": (0, 5, 6, 7),    # N0-C5=C6-C7: |phi|>=90 -> 0 (E), <90 -> 1 (Z)
    "CN": (1, 0, 5, 6),    # C1-N0-C5=C6: |phi|>=90 -> 0 (anti), <90 -> 1 (syn)
    "COOH": (0, 1, 8, 9),  # N0-C1-C8=O9: |phi|<90 -> 0 (syn), >=90 -> 1 (anti)
}


def classify_enamine(coords: np.ndarray) -> tuple[int, int, int]:
    b0 = 0 if abs(dihedral_deg(coords, ENAMINE_DIH["EZ"])) >= 90.0 else 1
    b1 = 0 if abs(dihedral_deg(coords, ENAMINE_DIH["CN"])) >= 90.0 else 1
    b2 = 0 if abs(dihedral_deg(coords, ENAMINE_DIH["COOH"])) < 90.0 else 1
    return (b0, b1, b2)


def _add_methyl_h(p: np.ndarray, a_ref: int, a_parent: int, a_c: int, h_start: int) -> None:
    for k, phi in enumerate((60.0, 180.0, 300.0)):
        p[h_start + k] = _place_atom(p[a_ref], p[a_parent], p[a_c], 1.09, 109.5, phi)


def _place_ch2_h(p: np.ndarray, a_prev: int, a_cur: int, a_next: int, h1: int, h2: int) -> None:
    v1 = (p[a_prev] - p[a_cur]) / np.linalg.norm(p[a_prev] - p[a_cur])
    v2 = (p[a_next] - p[a_cur]) / np.linalg.norm(p[a_next] - p[a_cur])
    bis = -(v1 + v2)
    bis /= np.linalg.norm(bis)
    perp = np.cross(v1, v2)
    perp /= np.linalg.norm(perp)
    ang = math.radians(54.5)
    p[h1] = p[a_cur] + 1.09 * (math.cos(ang) * bis + math.sin(ang) * perp)
    p[h2] = p[a_cur] + 1.09 * (math.cos(ang) * bis - math.sin(ang) * perp)


def build_enamine(ang_ez: float, ang_cn: float, ang_cooh: float) -> np.ndarray:
    """Clash-free 3D builder for L-proline + propanal enamine (C8H13NO2, 24 atoms)."""
    p = np.zeros((24, 3), dtype=float)
    # 5-membered pyrrolidine ring (envelope C3 slightly puckered)
    p[0] = np.array([ 0.00,  0.00,  0.00])  # N0
    p[1] = np.array([ 1.46,  0.00,  0.00])  # C1 (chiral alpha-C)
    p[2] = np.array([ 1.92,  1.46,  0.12])  # C2
    p[3] = np.array([ 0.65,  2.28, -0.28])  # C3 (flap)
    p[4] = np.array([-0.46,  1.38,  0.05])  # C4

    # Enamine C5 attached to N0 pointing outward (-y, slightly -x) in ring plane
    u01 = (p[1] - p[0]) / np.linalg.norm(p[1] - p[0])
    u04 = (p[4] - p[0]) / np.linalg.norm(p[4] - p[0])
    u05 = -(u01 + u04)
    u05 /= np.linalg.norm(u05)
    p[5] = p[0] + 1.38 * u05

    # Enamine C6 (=CH-Me) and H18 via CN dihedral C1-N0-C5-C6
    p[6] = _place_atom(p[1], p[0], p[5], 1.35, 124.0, ang_cn)
    p[18] = _place_atom(p[1], p[0], p[5], 1.09, 116.0, ang_cn + 180.0)

    # Enamine Me (C7) and H19 via EZ dihedral N0-C5-C6-C7
    p[7] = _place_atom(p[0], p[5], p[6], 1.50, 123.0, ang_ez)
    p[19] = _place_atom(p[0], p[5], p[6], 1.09, 118.0, ang_ez + 180.0)
    _add_methyl_h(p, 5, 6, 7, 20)

    # Chiral C1 substituents: L-proline (S) -> COOH (C8) on +z face, H11 on -z face
    v10 = (p[0] - p[1]) / np.linalg.norm(p[0] - p[1])
    v12 = (p[2] - p[1]) / np.linalg.norm(p[2] - p[1])
    bis1 = -(v10 + v12)
    bis1 /= np.linalg.norm(bis1)
    n1 = np.cross(v10, v12)  # points -z; -n1 points +z
    n1 /= np.linalg.norm(n1)
    ang = math.radians(54.5)
    p[8] = p[1] + 1.52 * (math.cos(ang) * bis1 - math.sin(ang) * n1)   # C8 (COOH, +z)
    p[11] = p[1] + 1.09 * (math.cos(ang) * bis1 + math.sin(ang) * n1)  # H11 (-z)

    # COOH oxygens O9 (=O) and O10 (-OH) via COOH dihedral N0-C1-C8-O9
    p[9] = _place_atom(p[0], p[1], p[8], 1.22, 123.0, ang_cooh)
    p[10] = _place_atom(p[0], p[1], p[8], 1.35, 114.0, ang_cooh + 180.0)
    p[23] = _place_atom(p[9], p[8], p[10], 0.98, 108.0, 0.0)  # s-cis COOH H

    # Ring CH2 hydrogens
    _place_ch2_h(p, 1, 2, 3, 12, 13)
    _place_ch2_h(p, 2, 3, 4, 14, 15)
    _place_ch2_h(p, 3, 4, 0, 16, 17)
    return p


def build_nitropropene() -> np.ndarray:
    """(E)-1-nitroprop-1-ene CH3(5)-CH(0)=CH(1)-N(2)O2(3,4) (11 atoms) with Cs symmetry broken."""
    p = np.zeros((11, 3), dtype=float)
    p[0] = np.array([0.0, 0.0, 0.0])       # C_beta (attacked)
    p[1] = np.array([1.34, 0.0, 0.0])      # C_alpha
    a = math.radians(121.0)
    p[2] = p[1] + 1.46 * np.array([-math.cos(a), math.sin(a), 0.0])   # N(NO2) (+y)
    p[3] = _place_atom(p[0], p[1], p[2], 1.23, 118.0, 8.0)            # O1 (slightly off-plane)
    p[4] = _place_atom(p[0], p[1], p[2], 1.23, 118.0, 188.0)          # O2
    p[5] = p[0] + 1.50 * np.array([math.cos(a), -math.sin(a), 0.0])   # C_me (-y, trans to N2 -> E!)
    p[6] = p[0] + 1.09 * np.array([math.cos(a), math.sin(a), 0.0])    # H on C0
    p[7] = p[1] + 1.09 * np.array([-math.cos(a), -math.sin(a), 0.0])  # H on C1
    # Staggered methyl H's (60, 180, 300 deg) to avoid planar Cs rotational saddle point
    for k, phi in enumerate((60.0, 180.0, 300.0)):
        p[8 + k] = _place_atom(p[1], p[0], p[5], 1.09, 109.5, phi)
    return p


def place_nitropropene_for_attack(
    enamine_coords: np.ndarray,
    nitro_coords: np.ndarray,
    face_sign: float,
    r_cc: float = 2.15,
) -> np.ndarray:
    """Place (E)-beta-nitropropene C0(beta) at distance r_cc above (+1) or below (-1)
    the enamine C6(beta) pi-face, orienting -NO2 nicely and maximizing steric clearance."""
    atk_idx = 6
    atk_pt = enamine_coords[atk_idx]

    # Local enamine C5=C6 pi-plane normal
    v1 = enamine_coords[5] - enamine_coords[6]
    v2 = enamine_coords[7] - enamine_coords[6]
    n_hat = np.cross(v1, v2)
    n_hat /= np.linalg.norm(n_hat)
    # Orient n_hat consistently toward the +z (COOH) side of the pyrrolidine ring!
    v_cooh = enamine_coords[8] - enamine_coords[1]
    if np.dot(n_hat, v_cooh) < 0:
        n_hat = -n_hat

    com = np.mean(enamine_coords[:11], axis=0)
    out_dir = atk_pt - com
    out_dir = out_dir - np.dot(out_dir, n_hat) * n_hat
    out_dir /= max(np.linalg.norm(out_dir), 1e-8)
    side_dir = np.cross(n_hat, out_dir)

    mono = nitro_coords - nitro_coords[0]
    best_comb, best_score = None, -1e9
    for tilt in (0.39, 0.58, 0.72):
        h_wt = math.sqrt(1.0 - tilt * tilt)
        for az_deg in range(-150, 180, 30):
            az = math.radians(az_deg)
            horiz = math.cos(az) * out_dir + math.sin(az) * side_dir
            perp = -math.sin(az) * out_dir + math.cos(az) * side_dir
            for flip_y in (+1.0, -1.0):
                xn = horiz * h_wt + (face_sign * n_hat) * tilt
                xn /= np.linalg.norm(xn)
                yn = flip_y * perp
                zn = np.cross(xn, yn)
                R = np.column_stack([xn, yn, zn])
                m_pos = (mono @ R.T) + (atk_pt + face_sign * r_cc * n_hat)
                dmat = np.linalg.norm(enamine_coords[:, None, :] - m_pos[None, :, :], axis=-1)
                dmat[atk_idx, 0] = 99.0
                md = float(dmat.min())
                if md < 1.55:
                    continue
                d_hb = min(
                    float(np.linalg.norm(m_pos[3] - enamine_coords[23])),
                    float(np.linalg.norm(m_pos[4] - enamine_coords[23])),
                )
                score = md - (0.12 * abs(d_hb - 2.3) if face_sign > 0 else 0.0)
                if score > best_score:
                    best_score = score
                    best_comb = np.vstack([enamine_coords, m_pos])
    if best_comb is None:
        # Fallback: maximize raw min distance
        best_md = -1.0
        for az_deg in range(0, 360, 20):
            az = math.radians(az_deg)
            horiz = math.cos(az) * out_dir + math.sin(az) * side_dir
            perp = -math.sin(az) * out_dir + math.cos(az) * side_dir
            for flip_y in (+1.0, -1.0):
                xn = horiz * 0.92 + (face_sign * n_hat) * 0.39
                xn /= np.linalg.norm(xn)
                yn = flip_y * perp
                zn = np.cross(xn, yn)
                R = np.column_stack([xn, yn, zn])
                m_pos = (mono @ R.T) + (atk_pt + face_sign * r_cc * n_hat)
                dmat = np.linalg.norm(enamine_coords[:, None, :] - m_pos[None, :, :], axis=-1)
                dmat[atk_idx, 0] = 99.0
                md = float(dmat.min())
                if md > best_md:
                    best_md = md
                    best_comb = np.vstack([enamine_coords, m_pos])
    return best_comb


def classify_michael_diast(coords: np.ndarray) -> str:
    """Classify formed Michael adduct diastereomer (syn vs anti) from chiral volumes
    at C6 (enamine alpha-Me center) and C24 (nitropropene beta-Me center)."""
    def chiral_sign(a, b, c, d):
        m = np.array([coords[a] - coords[d], coords[b] - coords[d], coords[c] - coords[d]])
        return 1 if np.linalg.det(m) > 0 else -1

    # At C6: 1=C5(C=N+), 2=C24(CH(Me)CHNO2-), 3=C7(Me), 4=H19
    # At C24: 1=C25(CHNO2-), 2=C6(CH(Me)CH=N+), 3=C29(Me), 4=H30
    s6 = chiral_sign(5, 24, 7, 19)
    s24 = chiral_sign(25, 6, 29, 30)
    return "syn" if s6 != s24 else "anti"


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
    tmp_root = Path("/tmp/kinbound_orca_proline")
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
    tmp_root = Path("/tmp/kinbound_xtb_proline")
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


def worker(args: tuple) -> tuple[str, str, dict]:
    kind, lbl, symbols, init_coords, meta, out_root_str = args
    wdir = Path(out_root_str) / lbl
    coords = np.asarray(init_coords, dtype=float)

    if kind in ("monomer", "conf"):
        log_opt, opt_coords = run_orca(wdir / "wb97x3c", symbols, coords, "wB97X-3c TightSCF Opt Freq")
        p_opt = parse_orca(log_opt)
        if kind == "conf":
            p_opt["bits"] = list(classify_enamine(opt_coords))
            p_opt["dihedrals_deg"] = {k: round(dihedral_deg(opt_coords, v), 2) for k, v in ENAMINE_DIH.items()}
        log_wb, _ = run_orca(wdir / "wb97mv", symbols, opt_coords, "wB97M-V def2-TZVPD def2/J RIJCOSX TightSCF")
        p_wb = parse_orca(log_wb)
        log_dmso, _ = run_orca(wdir / "wb97mv_dmso", symbols, opt_coords, "wB97M-V def2-TZVPD def2/J RIJCOSX TightSCF CPCM(DMSO)")
        p_dmso = parse_orca(log_dmso)
        g_corr = (p_opt["g_eh"] - p_opt["e_eh"]) if (p_opt["g_eh"] and p_opt["e_eh"]) else None
        g_wb = (p_wb["e_eh"] + g_corr) if (p_wb["e_eh"] and g_corr is not None) else None
        g_dmso = (p_dmso["e_eh"] + g_corr) if (p_dmso["e_eh"] and g_corr is not None) else None
        return kind, lbl, {
            "wb97x3c": p_opt,
            "e_wb97mv_eh": p_wb["e_eh"], "g_wb97mv_eh": g_wb,
            "e_wb97mv_dmso_eh": p_dmso["e_eh"], "g_wb97mv_dmso_eh": g_dmso,
            "e_xtb_gas_eh": run_xtb_sp(symbols, opt_coords, None),
            "e_xtb_dmso_eh": run_xtb_sp(symbols, opt_coords, "dmso"),
            "coords": opt_coords.tolist(),
        }

    if kind == "exchange_ts":
        d_idxs = ENAMINE_DIH[meta["axis"]]
        mid_ang = float(meta["mid_ang"])
        con_extra = f"%geom Constraints {{ D {d_idxs[0]} {d_idxs[1]} {d_idxs[2]} {d_idxs[3]} {mid_ang:.1f} C }} end MaxIter 45 end"
        _, c_con = run_orca(wdir / "con_opt", symbols, coords, "wB97X-3c Opt", extra=con_extra)
        ts_extra = "%geom Calc_Hess true Recalc_Hess 10 Trust 0.12 MaxIter 80 end"
        log_opt, ts_coords = run_orca(wdir / "wb97x3c", symbols, c_con, "wB97X-3c TightSCF OptTS Freq", extra=ts_extra)
        p_opt = parse_orca(log_opt)
        log_wb, _ = run_orca(wdir / "wb97mv", symbols, ts_coords, "wB97M-V def2-TZVPD def2/J RIJCOSX TightSCF")
        p_wb = parse_orca(log_wb)
        log_dmso, _ = run_orca(wdir / "wb97mv_dmso", symbols, ts_coords, "wB97M-V def2-TZVPD def2/J RIJCOSX TightSCF CPCM(DMSO)")
        p_dmso = parse_orca(log_dmso)
        g_corr = (p_opt["g_eh"] - p_opt["e_eh"]) if (p_opt["g_eh"] and p_opt["e_eh"]) else None
        g_wb = (p_wb["e_eh"] + g_corr) if (p_wb["e_eh"] and g_corr is not None) else None
        g_dmso = (p_dmso["e_eh"] + g_corr) if (p_dmso["e_eh"] and g_corr is not None) else None

        conn = []
        mode = extract_imag_mode(log_opt, len(symbols))
        if mode is not None and p_opt["n_imag_lt_m25"] == 1:
            for sign, tag in ((+1.0, "plus"), (-1.0, "minus")):
                _, ep_c = run_orca(
                    wdir / f"ep_{tag}", symbols, ts_coords + sign * 0.25 * mode, "wB97X-3c Opt",
                    extra="%geom MaxIter 50 end",
                )
                conn.append(list(classify_enamine(ep_c)))
        p_opt["connected_bits"] = conn
        p_opt["dihedrals_deg"] = {k: round(dihedral_deg(ts_coords, v), 2) for k, v in ENAMINE_DIH.items()}
        return kind, lbl, {
            "target_u": meta["u"], "target_v": meta["v"], "axis": meta["axis"],
            "wb97x3c": p_opt,
            "e_wb97mv_eh": p_wb["e_eh"], "g_wb97mv_eh": g_wb,
            "e_wb97mv_dmso_eh": p_dmso["e_eh"], "g_wb97mv_dmso_eh": g_dmso,
            "e_xtb_gas_eh": run_xtb_sp(symbols, ts_coords, None),
            "e_xtb_dmso_eh": run_xtb_sp(symbols, ts_coords, "dmso"),
            "coords": ts_coords.tolist(),
        }

    # Bimolecular 35-atom Michael C-C TS (C6 of enamine ... C24 of nitropropene)
    # Use CPCM(DMSO) during OptTS too? Note: zwitterionic nitronate Michael TSs are strongly
    # stabilized by polar DMSO — using wB97X-3c CPCM(DMSO) OptTS ensures the zwitterionic TS
    # doesn't collapse back to reactants in gas phase!
    en_c = np.asarray(meta["enamine_coords"], dtype=float)
    np_c = np.asarray(meta["nitro_coords"], dtype=float)
    face_sign = float(meta["face_sign"])

    best_e, best_c = -1e18, coords.copy()
    for r_try in (2.00, 2.18, 2.35):
        c_init = place_nitropropene_for_attack(en_c, np_c, face_sign, r_cc=r_try)
        scan_extra = f"%geom Constraints {{ B 6 24 {r_try:.2f} C }} end MaxIter 40 end"
        log_s, c_s = run_orca(wdir / f"scan_{int(round(r_try*100))}", symbols, c_init, "wB97X-3c CPCM(DMSO) Opt", extra=scan_extra)
        ps = parse_orca(log_s)
        if ps["e_eh"] is not None and ps["e_eh"] > best_e:
            best_e, best_c = ps["e_eh"], c_s

    ts_extra = "%geom Calc_Hess true Recalc_Hess 8 Trust 0.12 MaxIter 85 end"
    log_opt, ts_coords = run_orca(wdir / "wb97x3c_dmso", symbols, best_c, "wB97X-3c TightSCF CPCM(DMSO) OptTS Freq", extra=ts_extra)
    p_opt = parse_orca(log_opt)
    r_cc = float(np.linalg.norm(ts_coords[6] - ts_coords[24]))

    log_wb, _ = run_orca(wdir / "wb97mv", symbols, ts_coords, "wB97M-V def2-TZVPD def2/J RIJCOSX TightSCF")
    p_wb = parse_orca(log_wb)
    log_dmso, _ = run_orca(wdir / "wb97mv_dmso", symbols, ts_coords, "wB97M-V def2-TZVPD def2/J RIJCOSX TightSCF CPCM(DMSO)")
    p_dmso = parse_orca(log_dmso)
    g_corr = (p_opt["g_eh"] - p_opt["e_eh"]) if (p_opt["g_eh"] and p_opt["e_eh"]) else None
    g_wb = (p_wb["e_eh"] + g_corr) if (p_wb["e_eh"] and g_corr is not None) else None
    g_dmso = (p_dmso["e_eh"] + g_corr) if (p_dmso["e_eh"] and g_corr is not None) else None

    ep_info = []
    mode = extract_imag_mode(log_opt, len(symbols))
    if mode is not None and p_opt["n_imag_lt_m25"] == 1:
        for sign, tag in ((+1.0, "plus"), (-1.0, "minus")):
            _, ep_c = run_orca(
                wdir / f"ep_{tag}", symbols, ts_coords + sign * 0.30 * mode, "wB97X-3c CPCM(DMSO) Opt",
                extra="%geom MaxIter 50 end",
            )
            rcc_ep = round(float(np.linalg.norm(ep_c[6] - ep_c[24])), 3)
            rec = {"tag": tag, "r_cc_A": rcc_ep, "enamine_bits": list(classify_enamine(ep_c[:24]))}
            if rcc_ep < 1.78:
                rec["kind"] = "adduct"
                rec["diastereomer"] = classify_michael_diast(ep_c)
            elif rcc_ep > 2.55:
                rec["kind"] = "reactant"
            else:
                rec["kind"] = "other"
            ep_info.append(rec)

    p_opt["r_cc_ts_A"] = round(r_cc, 3)
    p_opt["ts_enamine_bits"] = list(classify_enamine(ts_coords[:24]))
    p_opt["endpoints"] = ep_info
    return kind, lbl, {
        "source_bits": meta["source_bits"], "face": meta["face"],
        "wb97x3c": p_opt,
        "e_wb97mv_eh": p_wb["e_eh"], "g_wb97mv_eh": g_wb,
        "e_wb97mv_dmso_eh": p_dmso["e_eh"], "g_wb97mv_dmso_eh": g_dmso,
        "e_xtb_gas_eh": run_xtb_sp(symbols, ts_coords, None),
        "e_xtb_dmso_eh": run_xtb_sp(symbols, ts_coords, "dmso"),
        "coords": ts_coords.tolist(),
    }


def main() -> None:
    t0 = time.time()
    out_root = ROOT / "real_systems" / "proline_orca"
    out_root.mkdir(parents=True, exist_ok=True)
    res_dir = ROOT / "results" / "real_systems"
    res_dir.mkdir(parents=True, exist_ok=True)

    # Stage 1: Optimize nitropropene monomer + 8 enamine conformers + 12 exchange TSs in parallel!
    stage1_tasks = []
    stage1_tasks.append(("monomer", "nitropropene", NITROPROPENE_SYMBOLS, build_nitropropene().tolist(), {}, str(out_root)))

    ez_vals = (180.0, 0.0)     # 0 = E, 1 = Z
    cn_vals = (170.0, -15.0)   # 0 = anti, 1 = syn
    ch_vals = (15.0, 175.0)    # 0 = syn-COOH, 1 = anti-COOH
    for b0 in (0, 1):
        for b1 in (0, 1):
            for b2 in (0, 1):
                lbl = f"C_{b0}{b1}{b2}"
                c = build_enamine(ez_vals[b0], cn_vals[b1], ch_vals[b2])
                stage1_tasks.append(("conf", lbl, ENAMINE_SYMBOLS, c.tolist(), {"bits": [b0, b1, b2]}, str(out_root)))
                if b0 == 0:
                    c_ts = build_enamine(90.0, cn_vals[b1], ch_vals[b2])
                    stage1_tasks.append(("exchange_ts", f"TS_0{b1}{b2}_1{b1}{b2}_EZ", ENAMINE_SYMBOLS, c_ts.tolist(),
                                         {"u": [0, b1, b2], "v": [1, b1, b2], "axis": "EZ", "mid_ang": 90.0}, str(out_root)))
                if b1 == 0:
                    c_ts = build_enamine(ez_vals[b0], 85.0, ch_vals[b2])
                    stage1_tasks.append(("exchange_ts", f"TS_{b0}0{b2}_{b0}1{b2}_CN", ENAMINE_SYMBOLS, c_ts.tolist(),
                                         {"u": [b0, 0, b2], "v": [b0, 1, b2], "axis": "CN", "mid_ang": 85.0}, str(out_root)))
                if b2 == 0:
                    c_ts = build_enamine(ez_vals[b0], cn_vals[b1], 95.0)
                    stage1_tasks.append(("exchange_ts", f"TS_{b0}{b1}0_{b0}{b1}1_COOH", ENAMINE_SYMBOLS, c_ts.tolist(),
                                         {"u": [b0, b1, 0], "v": [b0, b1, 1], "axis": "COOH", "mid_ang": 95.0}, str(out_root)))

    results = {"name": "Proline_Propanal_Nitropropene_DMSO", "monomer": {}, "conformers": {}, "exchange_ts": {}, "michael_ts": {}}
    n_workers = min(20, int(os.environ.get("SLURM_CPUS_PER_TASK", "20")))
    print(f"Stage 1: Launching {len(stage1_tasks)} Proline enamine + monomer ORCA jobs on {n_workers} workers...", flush=True)
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        futs = [pool.submit(worker, t) for t in stage1_tasks]
        for fut in as_completed(futs):
            kind, lbl, data = fut.result()
            if kind == "monomer":
                results["monomer"] = data
            elif kind == "conf":
                results["conformers"][lbl] = data
            else:
                results["exchange_ts"][lbl] = data
            p = data["wb97x3c"]
            print(f"[{kind.upper()}] {lbl}: conv={p['opt_converged']} imag={p['n_imag_lt_m25']} ({p['lowest_freq_cm1']})", flush=True)
            (res_dir / "proline_orca.json").write_text(json.dumps(results, indent=2))

    # Stage 2: Launch 8 competing 35-atom bimolecular Michael C-C TSs (4 core E/Z x anti/syn x 2 faces)
    comb_syms = ENAMINE_SYMBOLS + NITROPROPENE_SYMBOLS
    np_coords = np.asarray(results["monomer"]["coords"], dtype=float)
    stage2_tasks = []
    for b0 in (0, 1):
        for b1 in (0, 1):
            # Pick lower-energy COOH rotamer (b2=0 or 1) for each (E/Z, anti/syn) core state
            c0 = results["conformers"][f"C_{b0}{b1}0"]
            c1 = results["conformers"][f"C_{b0}{b1}1"]
            g0 = c0["g_wb97mv_dmso_eh"] if c0["g_wb97mv_dmso_eh"] is not None else 0.0
            g1 = c1["g_wb97mv_dmso_eh"] if c1["g_wb97mv_dmso_eh"] is not None else 0.0
            b2_best = 0 if g0 <= g1 else 1
            en_coords = np.asarray(results["conformers"][f"C_{b0}{b1}{b2_best}"]["coords"], dtype=float)
            for face_sign, ftag in ((+1.0, "cooh_face"), (-1.0, "open_face")):
                lbl = f"MICHAEL_{b0}{b1}{b2_best}_{ftag}"
                init_c = place_nitropropene_for_attack(en_coords, np_coords, face_sign, r_cc=2.15)
                meta = {
                    "source_bits": [b0, b1, b2_best], "face": ftag, "face_sign": face_sign,
                    "enamine_coords": en_coords.tolist(), "nitro_coords": np_coords.tolist(),
                }
                stage2_tasks.append(("michael_ts", lbl, comb_syms, init_c.tolist(), meta, str(out_root)))

    print(f"Stage 2: Launching {len(stage2_tasks)} 35-atom Michael C-C TS jobs on {min(8, n_workers)} workers...", flush=True)
    with ProcessPoolExecutor(max_workers=min(8, n_workers)) as pool:
        futs = [pool.submit(worker, t) for t in stage2_tasks]
        for fut in as_completed(futs):
            kind, lbl, data = fut.result()
            results["michael_ts"][lbl] = data
            p = data["wb97x3c"]
            print(f"[MICHAEL-TS] {lbl}: conv={p['opt_converged']} imag={p['n_imag_lt_m25']} ({p['lowest_freq_cm1']}) rCC={p['r_cc_ts_A']} ep={p['endpoints']}", flush=True)
            (res_dir / "proline_orca.json").write_text(json.dumps(results, indent=2))

    # Relative free energies wrt lowest enamine conformer (+ nitropropene for Michael TSs)
    g0_gas = min(v["g_wb97mv_eh"] for v in results["conformers"].values() if v["g_wb97mv_eh"] is not None)
    g0_dmso = min(v["g_wb97mv_dmso_eh"] for v in results["conformers"].values() if v["g_wb97mv_dmso_eh"] is not None)
    gm_gas = results["monomer"]["g_wb97mv_eh"]
    gm_dmso = results["monomer"]["g_wb97mv_dmso_eh"]
    for bucket in ("conformers", "exchange_ts"):
        for d in results[bucket].values():
            if d["g_wb97mv_eh"] is not None:
                d["g_rel_wb97mv_gas_kcal"] = round((d["g_wb97mv_eh"] - g0_gas) * HARTREE_TO_KCAL, 3)
            if d["g_wb97mv_dmso_eh"] is not None:
                d["g_rel_wb97mv_dmso_kcal"] = round((d["g_wb97mv_dmso_eh"] - g0_dmso) * HARTREE_TO_KCAL, 3)
    for d in results["michael_ts"].values():
        if d["g_wb97mv_eh"] is not None and gm_gas is not None:
            d["g_rel_wb97mv_gas_1atm_kcal"] = round((d["g_wb97mv_eh"] - (g0_gas + gm_gas)) * HARTREE_TO_KCAL, 3)
        if d["g_wb97mv_dmso_eh"] is not None and gm_dmso is not None:
            d["g_rel_wb97mv_dmso_1atm_kcal"] = round((d["g_wb97mv_dmso_eh"] - (g0_dmso + gm_dmso)) * HARTREE_TO_KCAL, 3)
            d["g_rel_wb97mv_dmso_1M_kcal"] = round(d["g_rel_wb97mv_dmso_1atm_kcal"] - 1.894, 3)

    results["elapsed_sec"] = round(time.time() - t0, 1)
    out_json = res_dir / "proline_orca.json"
    out_json.write_text(json.dumps(results, indent=2))
    print(f"\nALL PROLINE MICHAEL ORCA DONE in {results['elapsed_sec']}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
