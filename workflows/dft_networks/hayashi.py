"""Flagship System #3: Full-Scale Hayashi-Jorgensen Diarylprolinol TMS Ether Catalysis
(Hayashi, Angew. Chem. Int. Ed. 2005, 44, 4212; Org. Synth. 2017, 94, 252):
  Enamine: (S)-2-(diphenyl((trimethylsilyl)oxy)methyl)-1-(prop-1-en-1-yl)pyrrolidine
           (C23 H31 N O Si, 57 atoms!)
  Electrophile: (E)-1-nitroprop-1-ene (C3 H5 N O2, 11 atoms)
  Bimolecular Michael C-C TSs: 68 atoms in CH2Cl2 (CPCM=CH2Cl2)!

Runs on a single 20-CPU / 100 GB RAM HPC-可上网区资源-2 job:
  Stage 1: 8 enamine conformers (E/Z x anti/syn C-N x bulky C1-C(Ph2)OTMS rotamer)
           + 12 conformer-exchange TSs (57 atoms) + nitropropene monomer (11 atoms)
  Stage 2: 8 competing 68-atom bimolecular Michael C-C exit TSs (4 core E/Z x anti/syn
           states x 2 prochiral faces -> syn vs anti diastereomers!)
  Method: GFN2-xTB pre-opt -> ORCA 6.1.1 wB97M-V/def2-TZVPD(Gas & CPCM=CH2Cl2)//wB97X-3c
          + GFN2-xTB(Gas & ALPB=CH2Cl2) + bidirectional descent & CIP stereochemistry!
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
from qc_pph3_lu_orca import PHENYL_SYMS, _attach_phenyl, xtb_constrained_opt
from qc_proline_orca import (
    NITROPROPENE_SYMBOLS,
    _add_methyl_h,
    _place_ch2_h,
    build_nitropropene,
)

ORCA_BIN = "orca"
XTB_BIN = "xtb"
HARTREE_TO_KCAL = 627.5094740631

# 57-atom Hayashi-Jorgensen enamine (C23 H31 N O Si):
# 0..7:   N0, C1(chiral), C2, C3, C4, C5(N-CH=), C6(=CH-Me), C7(Me)
# 8..10:  C8(CPh2OTMS), O9, Si10
# 11..13: C11, C12, C13 (3 Si-Me carbons)
# 14..25: 12 core H's (14:H1, 15-16:H2, 17-18:H3, 19-20:H4, 21:H5, 22:H6, 23-25:H7)
# 26..34: 9 Si-Me H's (3 each on C11, C12, C13)
# 35..45: Phenyl 1 (11 atoms: 6 C + 5 H)
# 46..56: Phenyl 2 (11 atoms: 6 C + 5 H)
HAYASHI_SYMBOLS = (
    ["N", "C", "C", "C", "C", "C", "C", "C", "C", "O", "Si", "C", "C", "C"]
    + ["H"] * 21
    + PHENYL_SYMS * 2
)
assert len(HAYASHI_SYMBOLS) == 57

HAYASHI_DIH = {
    "EZ": (0, 5, 6, 7),    # N0-C5=C6-C7: |phi|>=90 -> 0 (E), <90 -> 1 (Z)
    "CN": (1, 0, 5, 6),    # C1-N0-C5=C6: |phi|>=90 -> 0 (anti), <90 -> 1 (syn)
    "C1C8": (0, 1, 8, 9),  # N0-C1-C8-O9: |phi|<110 -> 0 (gauche), >=110 -> 1 (anti)
}


def classify_hayashi(coords: np.ndarray) -> tuple[int, int, int]:
    b0 = 0 if abs(dihedral_deg(coords, HAYASHI_DIH["EZ"])) >= 90.0 else 1
    b1 = 0 if abs(dihedral_deg(coords, HAYASHI_DIH["CN"])) >= 90.0 else 1
    b2 = 0 if abs(dihedral_deg(coords, HAYASHI_DIH["C1C8"])) < 110.0 else 1
    return (b0, b1, b2)


def build_hayashi_enamine(ang_ez: float, ang_cn: float, ang_c1c8: float) -> np.ndarray:
    """Clash-free 57-atom 3D builder for Hayashi-Jorgensen enamine."""
    p = np.zeros((57, 3), dtype=float)
    # Pyrrolidine ring
    p[0] = np.array([ 0.00,  0.00,  0.00])  # N0
    p[1] = np.array([ 1.46,  0.00,  0.00])  # C1 (S-center)
    p[2] = np.array([ 1.92,  1.46,  0.12])  # C2
    p[3] = np.array([ 0.65,  2.28, -0.28])  # C3
    p[4] = np.array([-0.46,  1.38,  0.05])  # C4

    u01 = (p[1] - p[0]) / np.linalg.norm(p[1] - p[0])
    u04 = (p[4] - p[0]) / np.linalg.norm(p[4] - p[0])
    u05 = -(u01 + u04)
    u05 /= np.linalg.norm(u05)
    p[5] = p[0] + 1.38 * u05
    p[6] = _place_atom(p[1], p[0], p[5], 1.35, 124.0, ang_cn)
    p[21] = _place_atom(p[1], p[0], p[5], 1.09, 116.0, ang_cn + 180.0)
    p[7] = _place_atom(p[0], p[5], p[6], 1.50, 123.0, ang_ez)
    p[22] = _place_atom(p[0], p[5], p[6], 1.09, 118.0, ang_ez + 180.0)
    _add_methyl_h(p, 5, 6, 7, 23)

    # Chiral C1: C8 (-CPh2OTMS) on +z face, H14 on -z face
    v10 = (p[0] - p[1]) / np.linalg.norm(p[0] - p[1])
    v12 = (p[2] - p[1]) / np.linalg.norm(p[2] - p[1])
    bis1 = -(v10 + v12)
    bis1 /= np.linalg.norm(bis1)
    n1 = np.cross(v10, v12)
    n1 /= np.linalg.norm(n1)
    ang = math.radians(55.0)
    p[8] = p[1] + 1.56 * (math.cos(ang) * bis1 - math.sin(ang) * n1)   # C8 (+z)
    p[14] = p[1] + 1.09 * (math.cos(ang) * bis1 + math.sin(ang) * n1)  # H14 (-z)

    # Ring CH2 hydrogens
    _place_ch2_h(p, 1, 2, 3, 15, 16)
    _place_ch2_h(p, 2, 3, 4, 17, 18)
    _place_ch2_h(p, 3, 4, 0, 19, 20)

    # Substituents on tetrahedral C8: O9 (-OTMS) at ang_c1c8, Ph1 at +120, Ph2 at -120
    p[9] = _place_atom(p[0], p[1], p[8], 1.43, 108.5, ang_c1c8)
    p[10] = _place_atom(p[1], p[8], p[9], 1.66, 125.0, 180.0)  # Si10 extended away from C1
    for k, phi_si in enumerate((60.0, 180.0, 300.0)):
        c_si = 11 + k
        p[c_si] = _place_atom(p[8], p[9], p[10], 1.87, 110.0, phi_si)
        _add_methyl_h(p, 9, 10, c_si, 26 + 3 * k)

    # Two phenyl rings on C8 (twisted to avoid clash with each other and pyrrolidine)
    p_ipso1 = _place_atom(p[0], p[1], p[8], 1.53, 111.0, ang_c1c8 + 120.0)
    p_ipso2 = _place_atom(p[0], p[1], p[8], 1.53, 111.0, ang_c1c8 - 120.0)
    p[35:46] = _attach_phenyl(p[8], p_ipso1, p[9] - p[8], twist_deg=45.0)
    p[46:57] = _attach_phenyl(p[8], p_ipso2, p[9] - p[8], twist_deg=75.0)
    return p


def place_nitropropene_hayashi(enamine_coords: np.ndarray, nitro_coords: np.ndarray, face_sign: float, r_cc: float = 2.15) -> np.ndarray:
    """Place (E)-beta-nitropropene C0 at r_cc above (+1 = bulky CPh2OTMS face) or
    below (-1 = open Si-face) enamine C6, maximizing steric clearance against all 57 atoms."""
    atk_idx = 6
    atk_pt = enamine_coords[atk_idx]

    v1 = enamine_coords[5] - enamine_coords[6]
    v2 = enamine_coords[7] - enamine_coords[6]
    n_hat = np.cross(v1, v2)
    n_hat /= np.linalg.norm(n_hat)
    if np.dot(n_hat, enamine_coords[8] - enamine_coords[1]) < 0:
        n_hat = -n_hat

    com = np.mean(enamine_coords[:8], axis=0)
    out_dir = atk_pt - com
    out_dir = out_dir - np.dot(out_dir, n_hat) * n_hat
    out_dir /= max(np.linalg.norm(out_dir), 1e-8)
    side_dir = np.cross(n_hat, out_dir)

    mono = nitro_coords - nitro_coords[0]
    best_comb, best_md = None, -1.0
    for tilt in (0.40, 0.58, 0.72):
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
                if md > best_md:
                    best_md = md
                    best_comb = np.vstack([enamine_coords, m_pos])
    return best_comb


def classify_hayashi_michael_diast(coords: np.ndarray) -> str:
    """Classify formed Michael adduct diastereomer (syn vs anti) from C6 and C57 stereocenters."""
    def chiral_sign(a, b, c, d):
        m = np.array([coords[a] - coords[d], coords[b] - coords[d], coords[c] - coords[d]])
        return 1 if np.linalg.det(m) > 0 else -1

    # C6 neighbors: 5(C=N+), 57(C_beta of NP), 7(Me), 22(H)
    # C57 neighbors: 58(CHNO2-), 6(enamine C6), 62(Me), 63(H)
    s6 = chiral_sign(5, 57, 7, 22)
    s57 = chiral_sign(58, 6, 62, 63)
    return "syn" if s6 != s57 else "anti"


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
    tmp_root = Path("/tmp/kinbound_xtb_hayashi")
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
    tmp_root = Path("/tmp/kinbound_orca_hayashi")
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
    kind, lbl, symbols, init_coords, meta, out_root_str = args
    wdir = Path(out_root_str) / lbl
    coords = np.asarray(init_coords, dtype=float)

    if kind in ("monomer", "conf"):
        c_pre = xtb_constrained_opt(symbols, coords) if kind == "conf" else coords
        log_opt, opt_coords = run_orca(wdir / "wb97x3c", symbols, c_pre, "wB97X-3c TightSCF Opt Freq")
        p_opt = parse_orca(log_opt)
        if kind == "conf":
            p_opt["bits"] = list(classify_hayashi(opt_coords))
            p_opt["dihedrals_deg"] = {k: round(dihedral_deg(opt_coords, v), 2) for k, v in HAYASHI_DIH.items()}
        log_wb, _ = run_orca(wdir / "wb97mv", symbols, opt_coords, "wB97M-V def2-TZVPD def2/J RIJCOSX TightSCF")
        p_wb = parse_orca(log_wb)
        log_dcm, _ = run_orca(wdir / "wb97mv_dcm", symbols, opt_coords, "wB97M-V def2-TZVPD def2/J RIJCOSX TightSCF CPCM(CH2Cl2)")
        p_dcm = parse_orca(log_dcm)
        g_corr = (p_opt["g_eh"] - p_opt["e_eh"]) if (p_opt["g_eh"] and p_opt["e_eh"]) else None
        g_wb = (p_wb["e_eh"] + g_corr) if (p_wb["e_eh"] and g_corr is not None) else None
        g_dcm = (p_dcm["e_eh"] + g_corr) if (p_dcm["e_eh"] and g_corr is not None) else None
        return kind, lbl, {
            "wb97x3c": p_opt,
            "e_wb97mv_eh": p_wb["e_eh"], "g_wb97mv_eh": g_wb,
            "e_wb97mv_dcm_eh": p_dcm["e_eh"], "g_wb97mv_dcm_eh": g_dcm,
            "e_xtb_gas_eh": run_xtb_sp(symbols, opt_coords, None),
            "e_xtb_dcm_eh": run_xtb_sp(symbols, opt_coords, "ch2cl2"),
            "coords": opt_coords.tolist(),
        }

    if kind == "exchange_ts":
        d = HAYASHI_DIH[meta["axis"]]
        mid_ang = float(meta["mid_ang"])
        xc = f"$constrain\n  force constant=1.0\n  dihedral: {d[0]+1},{d[1]+1},{d[2]+1},{d[3]+1},{mid_ang:.1f}\n$end\n"
        c_pre = xtb_constrained_opt(symbols, coords, xc)
        con_extra = f"%geom Constraints {{ D {d[0]} {d[1]} {d[2]} {d[3]} {mid_ang:.1f} C }} end MaxIter 45 end"
        _, c_con = run_orca(wdir / "con_opt", symbols, c_pre, "wB97X-3c Opt", extra=con_extra)
        log_opt, ts_coords = run_orca(
            wdir / "wb97x3c", symbols, c_con, "wB97X-3c TightSCF OptTS Freq",
            extra="%geom Calc_Hess true Recalc_Hess 10 Trust 0.12 MaxIter 80 end",
        )
        p_opt = parse_orca(log_opt)
        log_wb, _ = run_orca(wdir / "wb97mv", symbols, ts_coords, "wB97M-V def2-TZVPD def2/J RIJCOSX TightSCF")
        p_wb = parse_orca(log_wb)
        log_dcm, _ = run_orca(wdir / "wb97mv_dcm", symbols, ts_coords, "wB97M-V def2-TZVPD def2/J RIJCOSX TightSCF CPCM(CH2Cl2)")
        p_dcm = parse_orca(log_dcm)
        g_corr = (p_opt["g_eh"] - p_opt["e_eh"]) if (p_opt["g_eh"] and p_opt["e_eh"]) else None
        g_wb = (p_wb["e_eh"] + g_corr) if (p_wb["e_eh"] and g_corr is not None) else None
        g_dcm = (p_dcm["e_eh"] + g_corr) if (p_dcm["e_eh"] and g_corr is not None) else None

        conn = []
        mode = extract_imag_mode(log_opt, len(symbols))
        if mode is not None and p_opt["n_imag_lt_m25"] == 1:
            for sign, tag in ((+1.0, "plus"), (-1.0, "minus")):
                _, ep_c = run_orca(
                    wdir / f"ep_{tag}", symbols, ts_coords + sign * 0.25 * mode, "wB97X-3c Opt",
                    extra="%geom MaxIter 45 end",
                )
                conn.append(list(classify_hayashi(ep_c)))
        p_opt["connected_bits"] = conn
        p_opt["dihedrals_deg"] = {k: round(dihedral_deg(ts_coords, v), 2) for k, v in HAYASHI_DIH.items()}
        return kind, lbl, {
            "target_u": meta["u"], "target_v": meta["v"], "axis": meta["axis"],
            "wb97x3c": p_opt,
            "e_wb97mv_eh": p_wb["e_eh"], "g_wb97mv_eh": g_wb,
            "e_wb97mv_dcm_eh": p_dcm["e_eh"], "g_wb97mv_dcm_eh": g_dcm,
            "e_xtb_gas_eh": run_xtb_sp(symbols, ts_coords, None),
            "e_xtb_dcm_eh": run_xtb_sp(symbols, ts_coords, "ch2cl2"),
            "coords": ts_coords.tolist(),
        }

    # 68-atom bimolecular Michael C-C TS in CH2Cl2 (C6 ... C57)
    en_c = np.asarray(meta["enamine_coords"], dtype=float)
    np_c = np.asarray(meta["nitro_coords"], dtype=float)
    face_sign = float(meta["face_sign"])
    best_e, best_c = -1e18, coords.copy()
    for r_try in (2.05, 2.25):
        c0 = place_nitropropene_hayashi(en_c, np_c, face_sign, r_cc=r_try)
        xc = f"$constrain\n  force constant=1.0\n  distance: 7,58,{r_try:.2f}\n$end\n"
        c_pre = xtb_constrained_opt(symbols, c0, xc)
        scan_extra = f"%geom Constraints {{ B 6 57 {r_try:.2f} C }} end MaxIter 35 end"
        log_s, c_s = run_orca(wdir / f"scan_{int(round(r_try*100))}", symbols, c_pre, "wB97X-3c CPCM(CH2Cl2) Opt", extra=scan_extra)
        ps = parse_orca(log_s)
        if ps["e_eh"] is not None and ps["e_eh"] > best_e:
            best_e, best_c = ps["e_eh"], c_s

    log_opt, ts_coords = run_orca(
        wdir / "wb97x3c_dcm", symbols, best_c, "wB97X-3c TightSCF CPCM(CH2Cl2) OptTS Freq",
        extra="%geom Calc_Hess true Recalc_Hess 8 Trust 0.10 MaxIter 85 end",
    )
    p_opt = parse_orca(log_opt)
    r_cc = float(np.linalg.norm(ts_coords[6] - ts_coords[57]))

    log_wb, _ = run_orca(wdir / "wb97mv", symbols, ts_coords, "wB97M-V def2-TZVPD def2/J RIJCOSX TightSCF")
    p_wb = parse_orca(log_wb)
    log_dcm, _ = run_orca(wdir / "wb97mv_dcm", symbols, ts_coords, "wB97M-V def2-TZVPD def2/J RIJCOSX TightSCF CPCM(CH2Cl2)")
    p_dcm = parse_orca(log_dcm)
    g_corr = (p_opt["g_eh"] - p_opt["e_eh"]) if (p_opt["g_eh"] and p_opt["e_eh"]) else None
    g_wb = (p_wb["e_eh"] + g_corr) if (p_wb["e_eh"] and g_corr is not None) else None
    g_dcm = (p_dcm["e_eh"] + g_corr) if (p_dcm["e_eh"] and g_corr is not None) else None

    ep_info = []
    mode = extract_imag_mode(log_opt, len(symbols))
    if mode is not None and p_opt["n_imag_lt_m25"] == 1:
        for sign, tag in ((+1.0, "plus"), (-1.0, "minus")):
            _, ep_c = run_orca(
                wdir / f"ep_{tag}", symbols, ts_coords + sign * 0.30 * mode, "wB97X-3c CPCM(CH2Cl2) Opt",
                extra="%geom MaxIter 45 end",
            )
            rcc_ep = round(float(np.linalg.norm(ep_c[6] - ep_c[57])), 3)
            rec = {"tag": tag, "r_cc_A": rcc_ep, "enamine_bits": list(classify_hayashi(ep_c[:57]))}
            if rcc_ep < 1.78:
                rec["kind"] = "adduct"
                rec["diastereomer"] = classify_hayashi_michael_diast(ep_c)
            elif rcc_ep > 2.55:
                rec["kind"] = "reactant"
            else:
                rec["kind"] = "other"
            ep_info.append(rec)

    p_opt["r_cc_ts_A"] = round(r_cc, 3)
    p_opt["ts_enamine_bits"] = list(classify_hayashi(ts_coords[:57]))
    p_opt["endpoints"] = ep_info
    return kind, lbl, {
        "source_bits": meta["source_bits"], "face": meta["face"],
        "wb97x3c": p_opt,
        "e_wb97mv_eh": p_wb["e_eh"], "g_wb97mv_eh": g_wb,
        "e_wb97mv_dcm_eh": p_dcm["e_eh"], "g_wb97mv_dcm_eh": g_dcm,
        "e_xtb_gas_eh": run_xtb_sp(symbols, ts_coords, None),
        "e_xtb_dcm_eh": run_xtb_sp(symbols, ts_coords, "ch2cl2"),
        "coords": ts_coords.tolist(),
    }


def main() -> None:
    t0 = time.time()
    out_root = ROOT / "real_systems" / "hayashi_orca"
    out_root.mkdir(parents=True, exist_ok=True)
    res_dir = ROOT / "results" / "real_systems"
    res_dir.mkdir(parents=True, exist_ok=True)

    s1_tasks = [("monomer", "nitropropene", NITROPROPENE_SYMBOLS, build_nitropropene().tolist(), {}, str(out_root))]
    ez_vals = (180.0, 0.0)     # 0=E, 1=Z
    cn_vals = (170.0, -15.0)   # 0=anti, 1=syn
    sc_vals = (55.0, 175.0)    # 0=gauche, 1=anti (N0-C1-C8-O9)
    for b0 in (0, 1):
        for b1 in (0, 1):
            for b2 in (0, 1):
                c = build_hayashi_enamine(ez_vals[b0], cn_vals[b1], sc_vals[b2])
                s1_tasks.append(("conf", f"C_{b0}{b1}{b2}", HAYASHI_SYMBOLS, c.tolist(), {"bits": [b0, b1, b2]}, str(out_root)))
                if b0 == 0:
                    c_ts = build_hayashi_enamine(90.0, cn_vals[b1], sc_vals[b2])
                    s1_tasks.append(("exchange_ts", f"TS_0{b1}{b2}_1{b1}{b2}_EZ", HAYASHI_SYMBOLS, c_ts.tolist(),
                                     {"u": [0, b1, b2], "v": [1, b1, b2], "axis": "EZ", "mid_ang": 90.0}, str(out_root)))
                if b1 == 0:
                    c_ts = build_hayashi_enamine(ez_vals[b0], 85.0, sc_vals[b2])
                    s1_tasks.append(("exchange_ts", f"TS_{b0}0{b2}_{b0}1{b2}_CN", HAYASHI_SYMBOLS, c_ts.tolist(),
                                     {"u": [b0, 0, b2], "v": [b0, 1, b2], "axis": "CN", "mid_ang": 85.0}, str(out_root)))
                if b2 == 0:
                    c_ts = build_hayashi_enamine(ez_vals[b0], cn_vals[b1], 115.0)
                    s1_tasks.append(("exchange_ts", f"TS_{b0}{b1}0_{b0}{b1}1_C1C8", HAYASHI_SYMBOLS, c_ts.tolist(),
                                     {"u": [b0, b1, 0], "v": [b0, b1, 1], "axis": "C1C8", "mid_ang": 115.0}, str(out_root)))

    results = {"name": "Hayashi_Jorgensen_57_68atom_CH2Cl2", "monomer": {}, "conformers": {}, "exchange_ts": {}, "michael_ts": {}}
    n_workers = min(16, int(os.environ.get("SLURM_CPUS_PER_TASK", "16")))
    print(f"Stage 1: Launching {len(s1_tasks)} 57-atom Hayashi-Jorgensen enamine ORCA jobs on {n_workers} workers...", flush=True)
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        futs = [pool.submit(worker, t) for t in s1_tasks]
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
            (res_dir / "hayashi_orca.json").write_text(json.dumps(results, indent=2))

    # Stage 2: 8 competing 68-atom Michael C-C TSs
    comb_syms = HAYASHI_SYMBOLS + NITROPROPENE_SYMBOLS
    np_coords = np.asarray(results["monomer"]["coords"], dtype=float)
    s2_tasks = []
    for b0 in (0, 1):
        for b1 in (0, 1):
            c0 = results["conformers"][f"C_{b0}{b1}0"]
            c1 = results["conformers"][f"C_{b0}{b1}1"]
            g0 = c0["g_wb97mv_dcm_eh"] if c0["g_wb97mv_dcm_eh"] is not None else 0.0
            g1 = c1["g_wb97mv_dcm_eh"] if c1["g_wb97mv_dcm_eh"] is not None else 0.0
            b2_best = 0 if g0 <= g1 else 1
            en_c = np.asarray(results["conformers"][f"C_{b0}{b1}{b2_best}"]["coords"], dtype=float)
            for face_sign, ftag in ((-1.0, "open_Si"), (+1.0, "bulky_Re")):
                lbl = f"MICHAEL_{b0}{b1}{b2_best}_{ftag}"
                init_c = place_nitropropene_hayashi(en_c, np_coords, face_sign, r_cc=2.15)
                meta = {
                    "source_bits": [b0, b1, b2_best], "face": ftag, "face_sign": face_sign,
                    "enamine_coords": en_c.tolist(), "nitro_coords": np_coords.tolist(),
                }
                s2_tasks.append(("michael_ts", lbl, comb_syms, init_c.tolist(), meta, str(out_root)))

    print(f"Stage 2: Launching {len(s2_tasks)} 68-atom Hayashi-Jorgensen Michael TS jobs...", flush=True)
    with ProcessPoolExecutor(max_workers=min(8, n_workers)) as pool:
        futs = [pool.submit(worker, t) for t in s2_tasks]
        for fut in as_completed(futs):
            kind, lbl, data = fut.result()
            results["michael_ts"][lbl] = data
            p = data["wb97x3c"]
            print(f"[MICHAEL-TS] {lbl}: conv={p['opt_converged']} imag={p['n_imag_lt_m25']} ({p['lowest_freq_cm1']}) rCC={p['r_cc_ts_A']} ep={p['endpoints']}", flush=True)
            (res_dir / "hayashi_orca.json").write_text(json.dumps(results, indent=2))

    g0_gas = min(v["g_wb97mv_eh"] for v in results["conformers"].values() if v["g_wb97mv_eh"] is not None)
    g0_dcm = min(v["g_wb97mv_dcm_eh"] for v in results["conformers"].values() if v["g_wb97mv_dcm_eh"] is not None)
    gm_gas = results["monomer"]["g_wb97mv_eh"]
    gm_dcm = results["monomer"]["g_wb97mv_dcm_eh"]
    for bucket in ("conformers", "exchange_ts"):
        for d in results[bucket].values():
            if d["g_wb97mv_eh"] is not None:
                d["g_rel_wb97mv_gas_kcal"] = round((d["g_wb97mv_eh"] - g0_gas) * HARTREE_TO_KCAL, 3)
            if d["g_wb97mv_dcm_eh"] is not None:
                d["g_rel_wb97mv_dcm_kcal"] = round((d["g_wb97mv_dcm_eh"] - g0_dcm) * HARTREE_TO_KCAL, 3)
    for d in results["michael_ts"].values():
        if d["g_wb97mv_eh"] is not None and gm_gas is not None:
            d["g_rel_wb97mv_gas_1atm_kcal"] = round((d["g_wb97mv_eh"] - (g0_gas + gm_gas)) * HARTREE_TO_KCAL, 3)
        if d["g_wb97mv_dcm_eh"] is not None and gm_dcm is not None:
            d["g_rel_wb97mv_dcm_1atm_kcal"] = round((d["g_wb97mv_dcm_eh"] - (g0_dcm + gm_dcm)) * HARTREE_TO_KCAL, 3)
            d["g_rel_wb97mv_dcm_1M_kcal"] = round(d["g_rel_wb97mv_dcm_1atm_kcal"] - 1.894, 3)

    results["elapsed_sec"] = round(time.time() - t0, 1)
    out_json = res_dir / "hayashi_orca.json"
    out_json.write_text(json.dumps(results, indent=2))
    print(f"\nALL HAYASHI-JORGENSEN ORCA DONE in {results['elapsed_sec']}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
