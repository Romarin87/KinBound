"""Flagship System #1: Full-Scale Un-Truncated PPh3 Lu [3+2] Cycloaddition in Toluene
(Lu 1995; Huang & Yu, J. Org. Chem. 2025, 90, 14541):
  Zwitterion: [Ph3P+-C(CH2-)=CH-CO2Me] (C23H21O2P, 47 atoms!)
  Electrophiles:
    1. Acrolein      CH2=CH-CHO        (8 atoms -> 55-atom bimolecular Michael C-C TSs)
    2. Fumaronitrile (E)-NC-CH=CH-CN   (8 atoms -> 55-atom bimolecular Michael C-C TSs)

Runs on a single 20-CPU / 100 GB RAM HPC-可上网区资源-2 job:
  Stage 1: 4 zwitterion conformers (00, 01, 10, 11) + 4 exchange TSs (2 Z/E + 2 Ester)
           at ORCA 6.1.1 wB97M-V/def2-TZVPD(Gas & CPCM=Toluene)//wB97X-3c + GFN2-xTB.
  Stage 2: 16 bimolecular 55-atom Michael C-C exit TSs (8 Acrolein + 8 Fumaronitrile)
           with GFN2-xTB constrained pre-relaxation -> ORCA wB97X-3c OptTS Freq ->
           wB97M-V/def2-TZVPD(Gas & CPCM=Toluene) + bidirectional descent verification!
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

from qc_lu_allenoate_mace import ACROLEIN_SYMBOLS, build_acrolein
from qc_lu_electrophiles import FUMARONITRILE_SYMBOLS, build_fumaronitrile
from qc_mace_multi_system import _place_atom, dihedral_deg

ORCA_BIN = "orca"
XTB_BIN = "xtb"
HARTREE_TO_KCAL = 627.5094740631

# 47-atom PPh3-allenoate zwitterion (C23 H21 O2 P):
# Core (0..13):
#   0:P, 1:C_beta, 2:C_alpha, 3:C_gamma, 4:C_carb, 5:O_carb, 6:O_me, 7:C_ome,
#   8:H_alpha, 9:H_g1, 10:H_g2, 11:H_ome1, 12:H_ome2, 13:H_ome3
# Phenyl ring k in {0, 1, 2} (11 atoms each -> 33 atoms, indices 14..46):
#   base = 14 + 11*k: [C_ipso, C_o1, C_m1, C_p, C_m2, C_o2, H_o1, H_m1, H_p, H_m2, H_o2]
PPH3_CORE_SYMS = ["P", "C", "C", "C", "C", "O", "O", "C", "H", "H", "H", "H", "H", "H"]
PHENYL_SYMS = ["C", "C", "C", "C", "C", "C", "H", "H", "H", "H", "H"]
PPH3_ADDUCT_SYMBOLS = PPH3_CORE_SYMS + PHENYL_SYMS * 3
assert len(PPH3_ADDUCT_SYMBOLS) == 47

PPH3_DIH = {
    "ZE": (0, 1, 2, 4),   # P0-C_beta1=C_alpha2-C_carb4: 0=Z, 180=E
    "est": (1, 2, 4, 5),  # C_beta1=C_alpha2-C_carb4=O5: 0=s-cis, 180=s-trans
}


def classify_pph3(coords: np.ndarray) -> tuple[int, int]:
    b_ze = 0 if abs(dihedral_deg(coords, PPH3_DIH["ZE"])) < 90.0 else 1
    b_est = 0 if abs(dihedral_deg(coords, PPH3_DIH["est"])) < 90.0 else 1
    return (b_ze, b_est)


def _attach_phenyl(p_p: np.ndarray, p_ipso: np.ndarray, ref_vec: np.ndarray, twist_deg: float) -> np.ndarray:
    """Build a crisp 11-atom phenyl group (6 C + 5 H) attached along p_p -> p_ipso with propeller twist."""
    u = p_ipso - p_p
    u /= np.linalg.norm(u)
    v1 = ref_vec - np.dot(ref_vec, u) * u
    if np.linalg.norm(v1) < 1e-6:
        v1 = np.array([0.0, 0.0, 1.0]) - u[2] * u
    v1 /= np.linalg.norm(v1)
    v2 = np.cross(u, v1)
    tw = math.radians(twist_deg)
    in_plane = math.cos(tw) * v1 + math.sin(tw) * v2  # perpendicular to P-C_ipso inside phenyl plane

    r_cc = 1.395
    r_ch = 1.085
    # Regular hexagon with center at p_ipso + r_cc * u
    ctr = p_ipso + r_cc * u
    # Vertex angles relative to -u (ipso is at 180 deg from +u)
    ang_c = [180.0, 120.0, 60.0, 0.0, -60.0, -120.0]
    pts = np.zeros((11, 3), dtype=float)
    for i, a_deg in enumerate(ang_c):
        a = math.radians(a_deg)
        rad_dir = math.cos(a) * u + math.sin(a) * in_plane
        pts[i] = ctr + r_cc * rad_dir
        if i >= 1:
            pts[5 + i] = pts[i] + r_ch * rad_dir
    return pts


def build_pph3_adduct(ang_ze: float, ang_est: float) -> np.ndarray:
    """Clash-free 47-atom PPh3-allenoate zwitterion with C3-propeller phenyl rings."""
    p = np.zeros((47, 3), dtype=float)
    p[0] = np.array([0.0, 0.0, 0.0])       # P0
    p[1] = np.array([1.81, 0.0, 0.0])      # C_beta1
    a_pcc = math.radians(121.0)
    p[2] = p[1] + 1.40 * np.array([-math.cos(a_pcc), math.sin(a_pcc), 0.0])   # C_alpha2
    p[3] = p[1] + 1.38 * np.array([-math.cos(a_pcc), -math.sin(a_pcc), 0.0])  # C_gamma3
    p[4] = _place_atom(p[0], p[1], p[2], 1.43, 123.0, ang_ze)
    p[8] = _place_atom(p[0], p[1], p[2], 1.09, 118.0, ang_ze + 180.0)
    p[5] = _place_atom(p[1], p[2], p[4], 1.24, 125.0, ang_est)
    p[6] = _place_atom(p[1], p[2], p[4], 1.37, 113.0, ang_est + 180.0)
    p[7] = _place_atom(p[5], p[4], p[6], 1.43, 115.0, 0.0)
    p[9] = _place_atom(p[0], p[1], p[3], 1.09, 120.0, 0.0)
    p[10] = _place_atom(p[0], p[1], p[3], 1.09, 120.0, 180.0)
    for k, phi_h in enumerate((60.0, 180.0, 300.0)):
        p[11 + k] = _place_atom(p[4], p[6], p[7], 1.09, 109.5, phi_h)

    # 3 phenyl rings arranged in a clash-free C3 propeller around P-C1 axis
    for k, phi_p in enumerate((60.0, 180.0, 300.0)):
        p_ipso = _place_atom(p[2], p[1], p[0], 1.83, 110.5, phi_p)
        ring_pts = _attach_phenyl(p[0], p_ipso, p[1] - p[0], twist_deg=42.0)
        p[14 + 11 * k : 14 + 11 * (k + 1)] = ring_pts
    return p


def place_electrophile_pph3(adduct_coords: np.ndarray, mono_coords: np.ndarray, site: str, r_cc: float = 2.20) -> np.ndarray:
    """Place 8-atom electrophile C0 above attacking carbon (C_alpha=2 or C_gamma=3) at r_cc,
    maximizing minimum inter-fragment distance against all 47 atoms of PPh3-adduct."""
    atk_idx = 2 if site == "alpha" else 3
    atk_pt = adduct_coords[atk_idx]

    v1 = adduct_coords[2] - adduct_coords[1]
    v2 = adduct_coords[3] - adduct_coords[1]
    n_hat = np.cross(v1, v2)
    n_hat /= np.linalg.norm(n_hat)

    com = np.mean(adduct_coords[:8], axis=0)
    out_dir = atk_pt - com
    out_dir = out_dir - np.dot(out_dir, n_hat) * n_hat
    out_dir /= max(np.linalg.norm(out_dir), 1e-8)
    side_dir = np.cross(n_hat, out_dir)

    mono = mono_coords - mono_coords[0]
    best_comb, best_min_d = None, -1.0
    for face_sign in (+1.0, -1.0):
        for tilt in (0.42, 0.60):
            h_wt = math.sqrt(1.0 - tilt * tilt)
            for az_deg in range(-90, 91, 30):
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
                    dmat = np.linalg.norm(adduct_coords[:, None, :] - m_pos[None, :, :], axis=-1)
                    dmat[atk_idx, 0] = 99.0
                    md = float(dmat.min())
                    if md > best_min_d:
                        best_min_d = md
                        best_comb = np.vstack([adduct_coords, m_pos])
    return best_comb


def read_xyz(path: Path) -> np.ndarray:
    lines = path.read_text().strip().splitlines()
    n = int(lines[0].strip())
    return np.array([[float(x) for x in l.split()[1:4]] for l in lines[2 : 2 + n]], dtype=float)


def write_xyz(path: Path, symbols: list[str], coords: np.ndarray) -> None:
    lines = [str(len(symbols)), ""]
    for s, (x, y, z) in zip(symbols, coords):
        lines.append(f"{s:2s} {x:14.8f} {y:14.8f} {z:14.8f}")
    path.write_text("\n".join(lines) + "\n")


def xtb_constrained_opt(symbols: list[str], coords: np.ndarray, xcontrol: str | None = None) -> np.ndarray:
    """Fast (~2 s) GFN2-xTB pre-relaxation so 47-55 atom ORCA starts from a pristine geometry."""
    tmp_root = Path("/tmp/kinbound_xtb_preopt")
    tmp_root.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    with tempfile.TemporaryDirectory(dir=tmp_root) as td:
        tdir = Path(td)
        write_xyz(tdir / "mol.xyz", symbols, coords)
        cmd = [XTB_BIN, "mol.xyz", "--gfn", "2", "--opt"]
        if xcontrol:
            (tdir / "xcontrol").write_text(xcontrol)
            cmd += ["--input", "xcontrol"]
        subprocess.run(cmd, cwd=tdir, capture_output=True, text=True, env=env, check=False)
        opt_xyz = tdir / "xtbopt.xyz"
        return read_xyz(opt_xyz) if opt_xyz.exists() else coords.copy()


def run_xtb_sp(symbols: list[str], coords: np.ndarray, solvent: str | None = None) -> float | None:
    tmp_root = Path("/tmp/kinbound_xtb_pph3")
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
    tmp_root = Path("/tmp/kinbound_orca_pph3")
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
            p_opt["bits"] = list(classify_pph3(opt_coords))
            p_opt["dihedrals_deg"] = {k: round(dihedral_deg(opt_coords, v), 2) for k, v in PPH3_DIH.items()}
        log_wb, _ = run_orca(wdir / "wb97mv", symbols, opt_coords, "wB97M-V def2-TZVPD def2/J RIJCOSX TightSCF")
        p_wb = parse_orca(log_wb)
        log_tol, _ = run_orca(wdir / "wb97mv_tol", symbols, opt_coords, "wB97M-V def2-TZVPD def2/J RIJCOSX TightSCF CPCM(Toluene)")
        p_tol = parse_orca(log_tol)
        g_corr = (p_opt["g_eh"] - p_opt["e_eh"]) if (p_opt["g_eh"] and p_opt["e_eh"]) else None
        g_wb = (p_wb["e_eh"] + g_corr) if (p_wb["e_eh"] and g_corr is not None) else None
        g_tol = (p_tol["e_eh"] + g_corr) if (p_tol["e_eh"] and g_corr is not None) else None
        return kind, lbl, {
            "wb97x3c": p_opt,
            "e_wb97mv_eh": p_wb["e_eh"], "g_wb97mv_eh": g_wb,
            "e_wb97mv_tol_eh": p_tol["e_eh"], "g_wb97mv_tol_eh": g_tol,
            "e_xtb_gas_eh": run_xtb_sp(symbols, opt_coords, None),
            "e_xtb_tol_eh": run_xtb_sp(symbols, opt_coords, "toluene"),
            "coords": opt_coords.tolist(),
        }

    if kind == "exchange_ts":
        d = PPH3_DIH[meta["axis"]]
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
        log_tol, _ = run_orca(wdir / "wb97mv_tol", symbols, ts_coords, "wB97M-V def2-TZVPD def2/J RIJCOSX TightSCF CPCM(Toluene)")
        p_tol = parse_orca(log_tol)
        g_corr = (p_opt["g_eh"] - p_opt["e_eh"]) if (p_opt["g_eh"] and p_opt["e_eh"]) else None
        g_wb = (p_wb["e_eh"] + g_corr) if (p_wb["e_eh"] and g_corr is not None) else None
        g_tol = (p_tol["e_eh"] + g_corr) if (p_tol["e_eh"] and g_corr is not None) else None

        conn = []
        mode = extract_imag_mode(log_opt, len(symbols))
        if mode is not None and p_opt["n_imag_lt_m25"] == 1:
            for sign, tag in ((+1.0, "plus"), (-1.0, "minus")):
                _, ep_c = run_orca(
                    wdir / f"ep_{tag}", symbols, ts_coords + sign * 0.25 * mode, "wB97X-3c Opt",
                    extra="%geom MaxIter 45 end",
                )
                conn.append(list(classify_pph3(ep_c)))
        p_opt["connected_bits"] = conn
        p_opt["dihedrals_deg"] = {k: round(dihedral_deg(ts_coords, v), 2) for k, v in PPH3_DIH.items()}
        return kind, lbl, {
            "target_u": meta["u"], "target_v": meta["v"], "axis": meta["axis"],
            "wb97x3c": p_opt,
            "e_wb97mv_eh": p_wb["e_eh"], "g_wb97mv_eh": g_wb,
            "e_wb97mv_tol_eh": p_tol["e_eh"], "g_wb97mv_tol_eh": g_tol,
            "e_xtb_gas_eh": run_xtb_sp(symbols, ts_coords, None),
            "e_xtb_tol_eh": run_xtb_sp(symbols, ts_coords, "toluene"),
            "coords": ts_coords.tolist(),
        }

    # 55-atom bimolecular Michael C-C TS: fast GFN2-xTB constrained pre-opt at r_CC = {2.05, 2.25},
    # pick higher wB97X-3c constrained ridge point, then OptTS Freq + wB97M-V(Gas & Tol)!
    atk_idx = int(meta["atk_idx"])
    elec_beta = 47
    adduct_c = np.asarray(meta["adduct_coords"], dtype=float)
    mono_c = np.asarray(meta["mono_coords"], dtype=float)
    best_e, best_c = -1e18, coords.copy()
    for r_try in (2.05, 2.25):
        c0 = place_electrophile_pph3(adduct_c, mono_c, meta["site"], r_cc=r_try)
        xc = f"$constrain\n  force constant=1.0\n  distance: {atk_idx+1},{elec_beta+1},{r_try:.2f}\n$end\n"
        c_pre = xtb_constrained_opt(symbols, c0, xc)
        scan_extra = f"%geom Constraints {{ B {atk_idx} {elec_beta} {r_try:.2f} C }} end MaxIter 35 end"
        log_s, c_s = run_orca(wdir / f"scan_{int(round(r_try*100))}", symbols, c_pre, "wB97X-3c Opt", extra=scan_extra)
        ps = parse_orca(log_s)
        if ps["e_eh"] is not None and ps["e_eh"] > best_e:
            best_e, best_c = ps["e_eh"], c_s

    log_opt, ts_coords = run_orca(
        wdir / "wb97x3c", symbols, best_c, "wB97X-3c TightSCF OptTS Freq",
        extra="%geom Calc_Hess true Recalc_Hess 8 Trust 0.10 MaxIter 85 end",
    )
    p_opt = parse_orca(log_opt)
    r_cc = float(np.linalg.norm(ts_coords[atk_idx] - ts_coords[elec_beta]))

    log_wb, _ = run_orca(wdir / "wb97mv", symbols, ts_coords, "wB97M-V def2-TZVPD def2/J RIJCOSX TightSCF")
    p_wb = parse_orca(log_wb)
    log_tol, _ = run_orca(wdir / "wb97mv_tol", symbols, ts_coords, "wB97M-V def2-TZVPD def2/J RIJCOSX TightSCF CPCM(Toluene)")
    p_tol = parse_orca(log_tol)
    g_corr = (p_opt["g_eh"] - p_opt["e_eh"]) if (p_opt["g_eh"] and p_opt["e_eh"]) else None
    g_wb = (p_wb["e_eh"] + g_corr) if (p_wb["e_eh"] and g_corr is not None) else None
    g_tol = (p_tol["e_eh"] + g_corr) if (p_tol["e_eh"] and g_corr is not None) else None

    ep_r_cc, ep_bits = [], []
    mode = extract_imag_mode(log_opt, len(symbols))
    if mode is not None and p_opt["n_imag_lt_m25"] == 1:
        for sign, tag in ((+1.0, "plus"), (-1.0, "minus")):
            _, ep_c = run_orca(
                wdir / f"ep_{tag}", symbols, ts_coords + sign * 0.30 * mode, "wB97X-3c Opt",
                extra="%geom MaxIter 40 end",
            )
            ep_r_cc.append(round(float(np.linalg.norm(ep_c[atk_idx] - ep_c[elec_beta])), 3))
            ep_bits.append(list(classify_pph3(ep_c[:47])))

    p_opt["r_cc_ts_A"] = round(r_cc, 3)
    p_opt["ep_r_cc_A"] = ep_r_cc
    p_opt["ep_adduct_bits"] = ep_bits
    p_opt["ts_adduct_bits"] = list(classify_pph3(ts_coords[:47]))
    return kind, lbl, {
        "electrophile": meta["electrophile"], "source_bits": meta["source_bits"], "site": meta["site"],
        "wb97x3c": p_opt,
        "e_wb97mv_eh": p_wb["e_eh"], "g_wb97mv_eh": g_wb,
        "e_wb97mv_tol_eh": p_tol["e_eh"], "g_wb97mv_tol_eh": g_tol,
        "e_xtb_gas_eh": run_xtb_sp(symbols, ts_coords, None),
        "e_xtb_tol_eh": run_xtb_sp(symbols, ts_coords, "toluene"),
        "coords": ts_coords.tolist(),
    }


def main() -> None:
    t0 = time.time()
    out_root = ROOT / "real_systems" / "pph3_lu_orca"
    out_root.mkdir(parents=True, exist_ok=True)
    res_dir = ROOT / "results" / "real_systems"
    res_dir.mkdir(parents=True, exist_ok=True)

    # Stage 1: 2 monomers + 4 PPh3 zwitterion conformers + 4 exchange TSs (10 parallel jobs!)
    s1_tasks = [
        ("monomer", "acrolein", ACROLEIN_SYMBOLS, build_acrolein().tolist(), {}, str(out_root)),
        ("monomer", "fumaronitrile", FUMARONITRILE_SYMBOLS, build_fumaronitrile().tolist(), {}, str(out_root)),
    ]
    ze_vals, est_vals = (0.0, 180.0), (0.0, 180.0)
    for b0 in (0, 1):
        for b1 in (0, 1):
            c = build_pph3_adduct(ze_vals[b0], est_vals[b1])
            s1_tasks.append(("conf", f"C_{b0}{b1}", PPH3_ADDUCT_SYMBOLS, c.tolist(), {"bits": [b0, b1]}, str(out_root)))
    for b1 in (0, 1):
        c = build_pph3_adduct(90.0, est_vals[b1])
        s1_tasks.append(("exchange_ts", f"EX_0{b1}_1{b1}_ZE", PPH3_ADDUCT_SYMBOLS, c.tolist(),
                         {"u": [0, b1], "v": [1, b1], "axis": "ZE", "mid_ang": 90.0}, str(out_root)))
    for b0 in (0, 1):
        c = build_pph3_adduct(ze_vals[b0], 90.0)
        s1_tasks.append(("exchange_ts", f"EX_{b0}0_{b0}1_est", PPH3_ADDUCT_SYMBOLS, c.tolist(),
                         {"u": [b0, 0], "v": [b0, 1], "axis": "est", "mid_ang": 90.0}, str(out_root)))

    results = {"name": "Full_PPh3_Lu_3plus2_Toluene", "monomers": {}, "conformers": {}, "exchange_ts": {}, "chemical_ts": {}}
    n_workers = min(16, int(os.environ.get("SLURM_CPUS_PER_TASK", "16")))
    print(f"Stage 1: Launching {len(s1_tasks)} 47-atom PPh3 conformer/exchange/monomer ORCA jobs...", flush=True)
    with ProcessPoolExecutor(max_workers=min(10, n_workers)) as pool:
        futs = [pool.submit(worker, t) for t in s1_tasks]
        for fut in as_completed(futs):
            kind, lbl, data = fut.result()
            if kind == "monomer":
                results["monomers"][lbl] = data
            elif kind == "conf":
                results["conformers"][lbl] = data
            else:
                results["exchange_ts"][lbl] = data
            p = data["wb97x3c"]
            print(f"[{kind.upper()}] {lbl}: conv={p['opt_converged']} imag={p['n_imag_lt_m25']} ({p['lowest_freq_cm1']})", flush=True)
            (res_dir / "pph3_lu_orca.json").write_text(json.dumps(results, indent=2))

    # Stage 2: Launch all 16 55-atom bimolecular Michael C-C TSs in parallel on 16 cores!
    s2_tasks = []
    for ename, msyms in (("acrolein", ACROLEIN_SYMBOLS), ("fumaronitrile", FUMARONITRILE_SYMBOLS)):
        comb_syms = PPH3_ADDUCT_SYMBOLS + msyms
        mono_c = np.asarray(results["monomers"][ename]["coords"], dtype=float)
        for b0 in (0, 1):
            for b1 in (0, 1):
                ck = f"C_{b0}{b1}"
                add_c = np.asarray(results["conformers"][ck]["coords"], dtype=float)
                for site in ("alpha", "gamma"):
                    lbl = f"CHEM_{ename}_{b0}{b1}_{site}"
                    atk_idx = 2 if site == "alpha" else 3
                    c0 = place_electrophile_pph3(add_c, mono_c, site, r_cc=2.20)
                    meta = {
                        "electrophile": ename, "source_bits": [b0, b1], "site": site,
                        "atk_idx": atk_idx, "adduct_coords": add_c.tolist(), "mono_coords": mono_c.tolist(),
                    }
                    s2_tasks.append(("chemical_ts", lbl, comb_syms, c0.tolist(), meta, str(out_root)))

    print(f"Stage 2: Launching {len(s2_tasks)} 55-atom PPh3 Michael C-C TS jobs on {n_workers} workers...", flush=True)
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        futs = [pool.submit(worker, t) for t in s2_tasks]
        for fut in as_completed(futs):
            kind, lbl, data = fut.result()
            results["chemical_ts"][lbl] = data
            p = data["wb97x3c"]
            print(f"[CHEM-TS] {lbl}: conv={p['opt_converged']} imag={p['n_imag_lt_m25']} ({p['lowest_freq_cm1']}) rCC={p['r_cc_ts_A']} ep={p['ep_r_cc_A']}", flush=True)
            (res_dir / "pph3_lu_orca.json").write_text(json.dumps(results, indent=2))

    # Relative free energies
    g0_gas = min(v["g_wb97mv_eh"] for v in results["conformers"].values() if v["g_wb97mv_eh"] is not None)
    g0_tol = min(v["g_wb97mv_tol_eh"] for v in results["conformers"].values() if v["g_wb97mv_tol_eh"] is not None)
    for bucket in ("conformers", "exchange_ts"):
        for d in results[bucket].values():
            if d["g_wb97mv_eh"] is not None:
                d["g_rel_wb97mv_gas_kcal"] = round((d["g_wb97mv_eh"] - g0_gas) * HARTREE_TO_KCAL, 3)
            if d["g_wb97mv_tol_eh"] is not None:
                d["g_rel_wb97mv_tol_kcal"] = round((d["g_wb97mv_tol_eh"] - g0_tol) * HARTREE_TO_KCAL, 3)
    for d in results["chemical_ts"].values():
        ename = d["electrophile"]
        gm_gas = results["monomers"][ename]["g_wb97mv_eh"]
        gm_tol = results["monomers"][ename]["g_wb97mv_tol_eh"]
        if d["g_wb97mv_eh"] is not None and gm_gas is not None:
            d["g_rel_wb97mv_gas_1atm_kcal"] = round((d["g_wb97mv_eh"] - (g0_gas + gm_gas)) * HARTREE_TO_KCAL, 3)
        if d["g_wb97mv_tol_eh"] is not None and gm_tol is not None:
            d["g_rel_wb97mv_tol_1atm_kcal"] = round((d["g_wb97mv_tol_eh"] - (g0_tol + gm_tol)) * HARTREE_TO_KCAL, 3)
            d["g_rel_wb97mv_tol_1M_kcal"] = round(d["g_rel_wb97mv_tol_1atm_kcal"] - 1.894, 3)

    results["elapsed_sec"] = round(time.time() - t0, 1)
    out_json = res_dir / "pph3_lu_orca.json"
    out_json.write_text(json.dumps(results, indent=2))
    print(f"\nALL FULL-SCALE PPh3 LU [3+2] DONE in {results['elapsed_sec']}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
