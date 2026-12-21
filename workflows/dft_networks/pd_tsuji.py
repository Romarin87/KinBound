"""Flagship System #2: Transition-Metal Homogeneous Catalysis — Pd(0)-Catalyzed Tsuji-Trost
Allylic Amination (Memory Effect / Non-Curtin-Hammett syn <-> anti pi-sigma-pi Isomerization):
  Complex: [(dppe)Pd(eta3-1-methylallyl)]+ (C30 H31 P2 Pd+, charge +1, spin 1, 64 atoms!)
  Nucleophile: Me2NH (dimethylamine, C2 H7 N, 10 atoms -> 74-atom outer-sphere attack TSs!)
  Solvent: THF (CPCM=THF, ALPB=thf)

Computes on a single 20-CPU / 100 GB RAM HPC-可上网区资源-2 job:
  Stage 1: Me2NH monomer + 4 [(dppe)Pd(eta3-crotyl)]+ conformers:
             (syn_exo, syn_endo, anti_exo, anti_endo)
  Stage 2:
    - Exact pi-sigma-pi syn <-> anti isomerization TSs (via ORCA wB97X-3c NEB-TS Freq!)
    - Exact exo <-> endo dppe-chelate / allyl flip TSs (via ORCA wB97X-3c NEB-TS Freq!)
    - 4 competing outer-sphere nucleophilic C-N bond-forming TSs (74 atoms):
        Me2NH attacking C1 (terminal CH2) of syn_exo/syn_endo -> (E)-allylic amine
        Me2NH attacking C1 (terminal CH2) of anti_exo/anti_endo -> (Z)-allylic amine
      plus branched C3 attack TSs (2 TSs) for complete regio + E/Z selectivity!
  Method: ORCA 6.1.1 wB97M-V/def2-TZVPD(Gas & CPCM=THF)//wB97X-3c (with def2-ECP on Pd)
          + GFN2-xTB(Gas & ALPB=thf, --chrg +1)!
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
from qc_pph3_lu_orca import PHENYL_SYMS, _attach_phenyl
from qc_proline_orca import _add_methyl_h

ORCA_BIN = "orca"
XTB_BIN = "xtb"
HARTREE_TO_KCAL = 627.5094740631

# 64-atom [(dppe)Pd(eta3-1-methylallyl)]+ (C30 H31 P2 Pd, charge +1):
#  0: Pd
#  1: P1, 2: P2 (dppe phosphorus atoms in xy plane, -x side)
#  3: C_b1, 4: C_b2 (ethylene bridge between P1 and P2)
#  5: C_a1 (allyl terminal CH2, +x/+y side — attacked by Me2NH for linear E/Z!)
#  6: C_a2 (allyl central CH)
#  7: C_a3 (allyl substituted CH-Me, +x/-y side)
#  8: C_me (methyl on C_a3: syn or anti to H_a2!)
#  9..12: 4 H on ethylene bridge (C3, C4)
# 13, 14: 2 H on C_a1 (CH2)
# 15:     1 H on C_a2 (central CH)
# 16:     1 H on C_a3 (CH-Me)
# 17..19: 3 H on C_me (C8)
# 20..63: 4 phenyl rings on P1 & P2 (4 x 11 = 44 atoms!)
PD_CORE_SYMS = (
    ["Pd", "P", "P", "C", "C", "C", "C", "C", "C"]
    + ["H"] * 11
)
PD_COMPLEX_SYMBOLS = PD_CORE_SYMS + PHENYL_SYMS * 4
assert len(PD_COMPLEX_SYMBOLS) == 64

# Dimethylamine Me2NH (10 atoms): 0:N, 1:C1, 2:C2, 3:H(N), 4..6:H(C1), 7..9:H(C2)
ME2NH_SYMBOLS = ["N", "C", "C", "H", "H", "H", "H", "H", "H", "H"]


def build_me2nh() -> np.ndarray:
    p = np.zeros((10, 3), dtype=float)
    p[0] = np.array([0.0, 0.0, 0.0])         # N (lone pair along -z!)
    p[1] = np.array([1.22,  0.70, 0.40])     # C1
    p[2] = np.array([-1.22, 0.70, 0.40])     # C2
    p[3] = np.array([0.0,  -0.92, 0.42])     # H(N)
    _add_methyl_h(p, 2, 0, 1, 4)
    _add_methyl_h(p, 1, 0, 2, 7)
    return p


def build_pd_allyl(is_anti: bool, is_endo: bool) -> np.ndarray:
    """Clash-free 64-atom [(dppe)Pd(eta3-1-methylallyl)]+ (charge +1) builder."""
    p = np.zeros((64, 3), dtype=float)
    p[0] = np.array([0.0, 0.0, 0.0])  # Pd at origin

    # dppe chelate in xy plane on -x side (P1-Pd-P2 bite angle ~ 86 deg, Pd-P ~ 2.32 A)
    half_bite = math.radians(43.0)
    r_pdp = 2.32
    p[1] = np.array([-r_pdp * math.cos(half_bite),  r_pdp * math.sin(half_bite), 0.0])  # P1
    p[2] = np.array([-r_pdp * math.cos(half_bite), -r_pdp * math.sin(half_bite), 0.0])  # P2

    # Puckered ethylene bridge C3-C4 (gauche +/- 0.35 A in z)
    p[3] = np.array([-3.25,  0.76,  0.34])
    p[4] = np.array([-3.25, -0.76, -0.34])
    # Bridge CH2 hydrogens
    p[9]  = p[3] + np.array([-0.55,  0.42,  0.84])
    p[10] = p[3] + np.array([-0.55,  0.42, -0.84])
    p[11] = p[4] + np.array([-0.55, -0.42,  0.84])
    p[12] = p[4] + np.array([-0.55, -0.42, -0.84])

    # eta3-allyl on +x side: C5(CH2, +y), C6(central CH, z = +0.52 exo or -0.52 endo), C7(CH-Me, -y)
    z_flap = -0.52 if is_endo else 0.52
    p[5] = np.array([1.95,  1.22, -0.10 * np.sign(z_flap)])  # C_a1 (CH2)
    p[6] = np.array([2.05,  0.00,  z_flap])                  # C_a2 (central CH)
    p[7] = np.array([1.95, -1.22, -0.10 * np.sign(z_flap)])  # C_a3 (CH-Me)

    # Central H15 on C6 pointing outward (+x and z_flap)
    p[15] = p[6] + np.array([0.98, 0.0, 0.45 * np.sign(z_flap)])

    # C5 (CH2) hydrogens: H13 (syn to H15, +x/+y) and H14 (anti to H15, -x/+y)
    p[13] = p[5] + np.array([0.82,  0.66,  0.25 * np.sign(z_flap)])
    p[14] = p[5] + np.array([-0.35, 0.96, -0.38 * np.sign(z_flap)])

    # C7 (CH-Me): syn means C8(Me) points toward +x/-y (same side as H15); anti means C8 points -x/-y (toward Pd/P2 side, tilted away from z_flap)
    u_syn = np.array([0.82, -0.66, 0.25 * np.sign(z_flap)])
    u_syn /= np.linalg.norm(u_syn)
    u_anti = np.array([-0.22, -0.92, -0.32 * np.sign(z_flap)])
    u_anti /= np.linalg.norm(u_anti)

    if not is_anti:
        p[8] = p[7] + 1.51 * u_syn
        p[16] = p[7] + 1.09 * u_anti
    else:
        p[8] = p[7] + 1.51 * u_anti
        p[16] = p[7] + 1.09 * u_syn
    _add_methyl_h(p, 6, 7, 8, 17)

    # 4 phenyl rings on P1 (2 rings: +z and -z) and P2 (2 rings: +z and -z)
    ph_specs = [
        (1, 3, +120.0,  55.0),
        (1, 3, -120.0,  55.0),
        (2, 4, +120.0, -55.0),
        (2, 4, -120.0, -55.0),
    ]
    for k, (p_idx, br_idx, phi_p, tw) in enumerate(ph_specs):
        p_ipso = _place_atom(p[0], p[br_idx], p[p_idx], 1.83, 112.0, phi_p)
        p[20 + 11 * k : 20 + 11 * (k + 1)] = _attach_phenyl(p[p_idx], p_ipso, p[0] - p[p_idx], twist_deg=tw)
    return p


def place_me2nh_outer_sphere(pd_coords: np.ndarray, nu_coords: np.ndarray, atk_idx: int, r_cn: float = 2.15) -> np.ndarray:
    """Place neutral Me2NH N(0) attacking allyl carbon atk_idx (5=terminal C1, 7=internal C3)
    from the outer-sphere (+x, away from Pd) face at distance r_cn!"""
    atk_pt = pd_coords[atk_idx]
    # Outer-sphere vector points away from Pd(0) through atk_pt
    out_v = atk_pt - pd_coords[0]
    out_v /= np.linalg.norm(out_v)
    # Build orthonormal frame with -z_local = out_v (since Me2NH lone pair is along -z, tail along +z!)
    z_loc = out_v
    ref = np.array([0.0, 0.0, 1.0]) if abs(z_loc[2]) < 0.9 else np.array([0.0, 1.0, 0.0])
    x_loc = np.cross(ref, z_loc)
    x_loc /= np.linalg.norm(x_loc)
    y_loc = np.cross(z_loc, x_loc)

    best_comb, best_md = None, -1.0
    for rot_deg in range(0, 360, 30):
        a = math.radians(rot_deg)
        xl = math.cos(a) * x_loc + math.sin(a) * y_loc
        yl = -math.sin(a) * x_loc + math.cos(a) * y_loc
        R = np.column_stack([xl, yl, z_loc])
        m_pos = (nu_coords @ R.T) + (atk_pt + r_cn * out_v)
        dmat = np.linalg.norm(pd_coords[:, None, :] - m_pos[None, :, :], axis=-1)
        dmat[atk_idx, 0] = 99.0
        md = float(dmat.min())
        if md > best_md:
            best_md = md
            best_comb = np.vstack([pd_coords, m_pos])
    return best_comb


def classify_pd_allyl(coords: np.ndarray) -> dict:
    # Dihedral H15-C6-C7-C8: |phi| < 90 -> syn, >= 90 -> anti
    d_sa = dihedral_deg(coords, (15, 6, 7, 8))
    is_anti = abs(d_sa) >= 90.0
    # Orientation of C6 relative to P1-Pd-P2 plane (signed volume det([P1-Pd, P2-Pd, C6-Pd]))
    v = np.linalg.det(np.array([coords[1] - coords[0], coords[2] - coords[0], coords[6] - coords[0]]))
    return {"syn_anti": "anti" if is_anti else "syn", "dih_H2C2C3Me": round(d_sa, 2), "flap_sign": "+" if v >= 0 else "-"}


def read_xyz(path: Path) -> np.ndarray:
    lines = path.read_text().strip().splitlines()
    n = int(lines[0].strip())
    return np.array([[float(x) for x in l.split()[1:4]] for l in lines[2 : 2 + n]], dtype=float)


def write_xyz(path: Path, symbols: list[str], coords: np.ndarray) -> None:
    lines = [str(len(symbols)), ""]
    for s, (x, y, z) in zip(symbols, coords):
        lines.append(f"{s:2s} {x:14.8f} {y:14.8f} {z:14.8f}")
    path.write_text("\n".join(lines) + "\n")


def xtb_preopt(symbols: list[str], coords: np.ndarray, charge: int, xcontrol: str | None = None) -> np.ndarray:
    tmp_root = Path("/tmp/kinbound_xtb_pd")
    tmp_root.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    with tempfile.TemporaryDirectory(dir=tmp_root) as td:
        tdir = Path(td)
        write_xyz(tdir / "mol.xyz", symbols, coords)
        cmd = [XTB_BIN, "mol.xyz", "--gfn", "2", "--chrg", str(charge), "--opt"]
        if xcontrol:
            (tdir / "xcontrol").write_text(xcontrol)
            cmd += ["--input", "xcontrol"]
        subprocess.run(cmd, cwd=tdir, capture_output=True, text=True, env=env, check=False)
        opt_xyz = tdir / "xtbopt.xyz"
        return read_xyz(opt_xyz) if opt_xyz.exists() else coords.copy()


def run_xtb_sp(symbols: list[str], coords: np.ndarray, charge: int, solvent: str | None = None) -> float | None:
    tmp_root = Path("/tmp/kinbound_xtb_pdsp")
    tmp_root.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    with tempfile.TemporaryDirectory(dir=tmp_root) as td:
        tdir = Path(td)
        write_xyz(tdir / "mol.xyz", symbols, coords)
        cmd = [XTB_BIN, "mol.xyz", "--gfn", "2", "--chrg", str(charge)]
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
    charge: int,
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
    inp = f"! {keywords}\n{pal}\n{extra}\n* xyz {charge} 1\n{xyz_block}\n*\n"
    (work_dir / "job.inp").write_text(inp)
    env = orca_env()
    tmp_root = Path("/tmp/kinbound_orca_pd")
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
    kind, lbl, symbols, charge, init_coords, meta, out_root_str = args
    wdir = Path(out_root_str) / lbl
    coords = np.asarray(init_coords, dtype=float)

    if kind in ("monomer", "conf"):
        c_pre = xtb_preopt(symbols, coords, charge)
        log_opt, opt_coords = run_orca(wdir / "wb97x3c", symbols, c_pre, charge, "wB97X-3c TightSCF Opt Freq")
        p_opt = parse_orca(log_opt)
        if kind == "conf":
            p_opt["state"] = classify_pd_allyl(opt_coords)
        log_wb, _ = run_orca(wdir / "wb97mv", symbols, opt_coords, charge, "wB97M-V def2-TZVPD def2/J RIJCOSX TightSCF")
        p_wb = parse_orca(log_wb)
        log_thf, _ = run_orca(wdir / "wb97mv_thf", symbols, opt_coords, charge, "wB97M-V def2-TZVPD def2/J RIJCOSX TightSCF CPCM(THF)")
        p_thf = parse_orca(log_thf)
        g_corr = (p_opt["g_eh"] - p_opt["e_eh"]) if (p_opt["g_eh"] and p_opt["e_eh"]) else None
        g_wb = (p_wb["e_eh"] + g_corr) if (p_wb["e_eh"] and g_corr is not None) else None
        g_thf = (p_thf["e_eh"] + g_corr) if (p_thf["e_eh"] and g_corr is not None) else None
        return kind, lbl, {
            "wb97x3c": p_opt,
            "e_wb97mv_eh": p_wb["e_eh"], "g_wb97mv_eh": g_wb,
            "e_wb97mv_thf_eh": p_thf["e_eh"], "g_wb97mv_thf_eh": g_thf,
            "e_xtb_gas_eh": run_xtb_sp(symbols, opt_coords, charge, None),
            "e_xtb_thf_eh": run_xtb_sp(symbols, opt_coords, charge, "thf"),
            "coords": opt_coords.tolist(),
        }

    if kind == "neb_ts":
        # 2-step fast collective pi-sigma-pi or exo/endo isomerization TS:
        #   Step A: XTB2 ALPB(THF) NEB-TS (~3-5 min) to locate exact saddle guess
        #   Step B: Full 20-core wB97X-3c TightSCF CPCM(THF) OptTS Freq at 100% CPU!
        end_coords = np.asarray(meta["end_coords"], dtype=float)
        end_lines = [str(len(symbols)), ""] + [
            f"{s:2s} {x:14.8f} {y:14.8f} {z:14.8f}" for s, (x, y, z) in zip(symbols, end_coords)
        ]
        neb_extra = (
            '%neb\n  NEB_End_XYZFile "end.xyz"\n  NImages 8\n  MaxIter 180\nend\n'
            '%geom MaxIter 60 end'
        )
        _, ts_guess = run_orca(
            wdir / "xtb2_neb", symbols, coords, charge,
            "XTB2 ALPB(THF) NEB-TS",
            extra=neb_extra,
            aux_files={"end.xyz": "\n".join(end_lines) + "\n"},
            force_serial=True,
        )
        log_opt, ts_coords = run_orca(
            wdir / "wb97x3c_thf", symbols, ts_guess, charge,
            "wB97X-3c TightSCF CPCM(THF) OptTS Freq",
            extra="%geom Calc_Hess true Recalc_Hess 8 Trust 0.10 MaxIter 90 end",
        )
        p_opt = parse_orca(log_opt)
        log_wb, _ = run_orca(wdir / "wb97mv", symbols, ts_coords, charge, "wB97M-V def2-TZVPD def2/J RIJCOSX TightSCF")
        p_wb = parse_orca(log_wb)
        log_thf, _ = run_orca(wdir / "wb97mv_thf", symbols, ts_coords, charge, "wB97M-V def2-TZVPD def2/J RIJCOSX TightSCF CPCM(THF)")
        p_thf = parse_orca(log_thf)
        g_corr = (p_opt["g_eh"] - p_opt["e_eh"]) if (p_opt["g_eh"] and p_opt["e_eh"]) else None
        g_wb = (p_wb["e_eh"] + g_corr) if (p_wb["e_eh"] and g_corr is not None) else None
        g_thf = (p_thf["e_eh"] + g_corr) if (p_thf["e_eh"] and g_corr is not None) else None
        p_opt["state"] = classify_pd_allyl(ts_coords)
        p_opt["r_Pd_C1_C2_C3"] = [
            round(float(np.linalg.norm(ts_coords[0] - ts_coords[i])), 3) for i in (5, 6, 7)
        ]
        return kind, lbl, {
            "from_state": meta["u"], "to_state": meta["v"], "pathway": meta["pathway"],
            "wb97x3c": p_opt,
            "e_wb97mv_eh": p_wb["e_eh"], "g_wb97mv_eh": g_wb,
            "e_wb97mv_thf_eh": p_thf["e_eh"], "g_wb97mv_thf_eh": g_thf,
            "e_xtb_gas_eh": run_xtb_sp(symbols, ts_coords, charge, None),
            "e_xtb_thf_eh": run_xtb_sp(symbols, ts_coords, charge, "thf"),
            "coords": ts_coords.tolist(),
        }

    # 74-atom outer-sphere nucleophilic attack TS (C_atk ... N64 of Me2NH) in THF!
    atk_idx = int(meta["atk_idx"])
    nu_n = 64
    pd_c = np.asarray(meta["pd_coords"], dtype=float)
    nu_c = np.asarray(meta["nu_coords"], dtype=float)
    best_e, best_c = -1e18, coords.copy()
    for r_try in (2.05, 2.25):
        c0 = place_me2nh_outer_sphere(pd_c, nu_c, atk_idx, r_cn=r_try)
        xc = f"$constrain\n  force constant=1.0\n  distance: {atk_idx+1},{nu_n+1},{r_try:.2f}\n$end\n"
        c_pre = xtb_preopt(symbols, c0, charge, xc)
        scan_extra = f"%geom Constraints {{ B {atk_idx} {nu_n} {r_try:.2f} C }} end MaxIter 35 end"
        log_s, c_s = run_orca(wdir / f"scan_{int(round(r_try*100))}", symbols, c_pre, charge, "wB97X-3c CPCM(THF) Opt", extra=scan_extra)
        ps = parse_orca(log_s)
        if ps["e_eh"] is not None and ps["e_eh"] > best_e:
            best_e, best_c = ps["e_eh"], c_s

    log_opt, ts_coords = run_orca(
        wdir / "wb97x3c_thf", symbols, best_c, charge, "wB97X-3c TightSCF CPCM(THF) OptTS Freq",
        extra="%geom Calc_Hess true Recalc_Hess 8 Trust 0.10 MaxIter 85 end",
    )
    p_opt = parse_orca(log_opt)
    r_cn = float(np.linalg.norm(ts_coords[atk_idx] - ts_coords[nu_n]))

    log_wb, _ = run_orca(wdir / "wb97mv", symbols, ts_coords, charge, "wB97M-V def2-TZVPD def2/J RIJCOSX TightSCF")
    p_wb = parse_orca(log_wb)
    log_thf, _ = run_orca(wdir / "wb97mv_thf", symbols, ts_coords, charge, "wB97M-V def2-TZVPD def2/J RIJCOSX TightSCF CPCM(THF)")
    p_thf = parse_orca(log_thf)
    g_corr = (p_opt["g_eh"] - p_opt["e_eh"]) if (p_opt["g_eh"] and p_opt["e_eh"]) else None
    g_wb = (p_wb["e_eh"] + g_corr) if (p_wb["e_eh"] and g_corr is not None) else None
    g_thf = (p_thf["e_eh"] + g_corr) if (p_thf["e_eh"] and g_corr is not None) else None

    ep_r_cn = []
    mode = extract_imag_mode(log_opt, len(symbols))
    if mode is not None and p_opt["n_imag_lt_m25"] == 1:
        for sign, tag in ((+1.0, "plus"), (-1.0, "minus")):
            _, ep_c = run_orca(
                wdir / f"ep_{tag}", symbols, ts_coords + sign * 0.30 * mode, charge, "wB97X-3c CPCM(THF) Opt",
                extra="%geom MaxIter 40 end",
            )
            ep_r_cn.append(round(float(np.linalg.norm(ep_c[atk_idx] - ep_c[nu_n])), 3))

    p_opt["r_cn_ts_A"] = round(r_cn, 3)
    p_opt["ep_r_cn_A"] = ep_r_cn
    p_opt["state"] = classify_pd_allyl(ts_coords[:64])
    return kind, lbl, {
        "source_state": meta["source_state"], "site": meta["site"], "product": meta["product"],
        "wb97x3c": p_opt,
        "e_wb97mv_eh": p_wb["e_eh"], "g_wb97mv_eh": g_wb,
        "e_wb97mv_thf_eh": p_thf["e_eh"], "g_wb97mv_thf_eh": g_thf,
        "e_xtb_gas_eh": run_xtb_sp(symbols, ts_coords, charge, None),
        "e_xtb_thf_eh": run_xtb_sp(symbols, ts_coords, charge, "thf"),
        "coords": ts_coords.tolist(),
    }


def main() -> None:
    t0 = time.time()
    out_root = ROOT / "real_systems" / "pd_tsuji_orca"
    out_root.mkdir(parents=True, exist_ok=True)
    res_dir = ROOT / "results" / "real_systems"
    res_dir.mkdir(parents=True, exist_ok=True)

    # Stage 1: Me2NH monomer + 4 [(dppe)Pd(eta3-crotyl)]+ conformers (5 jobs in parallel!)
    s1_tasks = [("monomer", "me2nh", ME2NH_SYMBOLS, 0, build_me2nh().tolist(), {}, str(out_root))]
    for is_anti, sa in ((False, "syn"), (True, "anti")):
        for is_endo, ee in ((False, "exo"), (True, "endo")):
            lbl = f"{sa}_{ee}"
            s1_tasks.append(("conf", lbl, PD_COMPLEX_SYMBOLS, 1, build_pd_allyl(is_anti, is_endo).tolist(), {}, str(out_root)))

    results = {"name": "Pd_dppe_Tsuji_Trost_64_74atom_THF", "monomer": {}, "conformers": {}, "isomer_ts": {}, "attack_ts": {}}
    print(f"Stage 1: Launching {len(s1_tasks)} Pd-allyl conformer & Me2NH ORCA jobs...", flush=True)
    with ProcessPoolExecutor(max_workers=5) as pool:
        futs = [pool.submit(worker, t) for t in s1_tasks]
        for fut in as_completed(futs):
            kind, lbl, data = fut.result()
            if kind == "monomer":
                results["monomer"] = data
            else:
                results["conformers"][lbl] = data
            p = data["wb97x3c"]
            print(f"[{kind.upper()}] {lbl}: conv={p['opt_converged']} imag={p['n_imag_lt_m25']} ({p['lowest_freq_cm1']})", flush=True)
            (res_dir / "pd_tsuji_orca.json").write_text(json.dumps(results, indent=2))

    # Stage 2: Launch 4 collective NEB-TS isomerization TSs + 6 outer-sphere 74-atom Me2NH attack TSs in parallel (10 jobs!)
    s2_tasks = []
    # 4 isomerization edges: 2 pi-sigma-pi (syn_exo<->anti_exo, syn_endo<->anti_endo) + 2 flap (syn_exo<->syn_endo, anti_exo<->anti_endo)
    iso_pairs = [
        ("TS_syn_exo_to_anti_exo_psp",   "syn_exo",  "anti_exo",  "pi-sigma-pi"),
        ("TS_syn_endo_to_anti_endo_psp", "syn_endo", "anti_endo", "pi-sigma-pi"),
        ("TS_syn_exo_to_syn_endo_flap",  "syn_exo",  "syn_endo",  "allyl-flap"),
        ("TS_anti_exo_to_anti_endo_flap","anti_exo", "anti_endo", "allyl-flap"),
    ]
    for lbl, u, v, pw in iso_pairs:
        s2_tasks.append((
            "neb_ts", lbl, PD_COMPLEX_SYMBOLS, 1,
            results["conformers"][u]["coords"],
            {"u": u, "v": v, "pathway": pw, "end_coords": results["conformers"][v]["coords"]},
            str(out_root),
        ))

    # 6 outer-sphere nucleophilic attack TSs (74 atoms): linear C1 attack on all 4 states (E vs Z) + branched C3 attack on syn_exo & anti_exo
    comb_syms = PD_COMPLEX_SYMBOLS + ME2NH_SYMBOLS
    nu_c = np.asarray(results["monomer"]["coords"], dtype=float)
    atk_specs = [
        ("ATK_syn_exo_linear_E",   "syn_exo",  5, "linear",   "E_linear"),
        ("ATK_syn_endo_linear_E",  "syn_endo", 5, "linear",   "E_linear"),
        ("ATK_anti_exo_linear_Z",  "anti_exo", 5, "linear",   "Z_linear"),
        ("ATK_anti_endo_linear_Z", "anti_endo",5, "linear",   "Z_linear"),
        ("ATK_syn_exo_branched",   "syn_exo",  7, "branched", "branched"),
        ("ATK_anti_exo_branched",  "anti_exo", 7, "branched", "branched"),
    ]
    for lbl, st, atk_idx, site, prod in atk_specs:
        pd_c = np.asarray(results["conformers"][st]["coords"], dtype=float)
        c0 = place_me2nh_outer_sphere(pd_c, nu_c, atk_idx, r_cn=2.15)
        meta = {"source_state": st, "atk_idx": atk_idx, "site": site, "product": prod,
                "pd_coords": pd_c.tolist(), "nu_coords": nu_c.tolist()}
        s2_tasks.append(("attack_ts", lbl, comb_syms, 1, c0.tolist(), meta, str(out_root)))

    print(f"Stage 2: Launching {len(s2_tasks)} Pd-allyl NEB-TS & 74-atom attack TS jobs in parallel...", flush=True)
    with ProcessPoolExecutor(max_workers=10) as pool:
        futs = [pool.submit(worker, t) for t in s2_tasks]
        for fut in as_completed(futs):
            kind, lbl, data = fut.result()
            bucket = "isomer_ts" if kind == "neb_ts" else "attack_ts"
            results[bucket][lbl] = data
            p = data["wb97x3c"]
            print(f"[{kind.upper()}] {lbl}: conv={p['opt_converged']} imag={p['n_imag_lt_m25']} ({p['lowest_freq_cm1']})", flush=True)
            (res_dir / "pd_tsuji_orca.json").write_text(json.dumps(results, indent=2))

    # Relative free energies
    g0_gas = min(v["g_wb97mv_eh"] for v in results["conformers"].values() if v["g_wb97mv_eh"] is not None)
    g0_thf = min(v["g_wb97mv_thf_eh"] for v in results["conformers"].values() if v["g_wb97mv_thf_eh"] is not None)
    gm_gas = results["monomer"]["g_wb97mv_eh"]
    gm_thf = results["monomer"]["g_wb97mv_thf_eh"]
    for bucket in ("conformers", "isomer_ts"):
        for d in results[bucket].values():
            if d["g_wb97mv_eh"] is not None:
                d["g_rel_wb97mv_gas_kcal"] = round((d["g_wb97mv_eh"] - g0_gas) * HARTREE_TO_KCAL, 3)
            if d["g_wb97mv_thf_eh"] is not None:
                d["g_rel_wb97mv_thf_kcal"] = round((d["g_wb97mv_thf_eh"] - g0_thf) * HARTREE_TO_KCAL, 3)
    for d in results["attack_ts"].values():
        if d["g_wb97mv_eh"] is not None and gm_gas is not None:
            d["g_rel_wb97mv_gas_1atm_kcal"] = round((d["g_wb97mv_eh"] - (g0_gas + gm_gas)) * HARTREE_TO_KCAL, 3)
        if d["g_wb97mv_thf_eh"] is not None and gm_thf is not None:
            d["g_rel_wb97mv_thf_1atm_kcal"] = round((d["g_wb97mv_thf_eh"] - (g0_thf + gm_thf)) * HARTREE_TO_KCAL, 3)
            d["g_rel_wb97mv_thf_1M_kcal"] = round(d["g_rel_wb97mv_thf_1atm_kcal"] - 1.894, 3)

    results["elapsed_sec"] = round(time.time() - t0, 1)
    out_json = res_dir / "pd_tsuji_orca.json"
    out_json.write_text(json.dumps(results, indent=2))
    print(f"\nALL Pd TSUJI-TROST ORCA DONE in {results['elapsed_sec']}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
