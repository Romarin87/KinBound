"""Option 1B HPC Campaign:
1. Fumaronitrile mechanistic completeness:
   - Forward zwitterion adduct intermediates (INT_fum_11_alpha, INT_fum_10_gamma)
   - 5-exo-trig ring-closure TSs (TS_cyc_fum_11_alpha, TS_cyc_fum_10_gamma) to prove
     whether initial C-C bond formation is irreversible (G_cyc < G_CC)
   - Exhaustive multi-seed search for missing CHEM_fumaronitrile_10_alpha
2. Genuine Asymmetric Electrophile for PPh3-Lu [3+2] Cycloaddition (distinguishable
   1,3- vs 1,4-disubstituted cyclopentene regioisomers):
   - Fast GFN2-xTB + MACE-OMol+ALPB screen of:
       (a) methyl_acrylate:           CH2=CH-CO2Me (Lu 1995 classic substrate, 12 atoms)
       (b) acrylonitrile:             CH2=CH-CN    (Lu 1995 classic substrate, 7 atoms)
       (c) ethylidene_malononitrile:  Me-CH=C(CN)2 (asymmetric gem-dinitrile, 14 atoms)
       (d) methyl_3cyanoacrylate:     (E)-NC-CH=CH-CO2Me (asymmetric fumaronitrile analog, 12 atoms)
   - Full 20-core ORCA 6.1.1 wB97M-V/def2-TZVPD(Gas & CPCM=Toluene)//wB97X-3c worker
     for the chosen asymmetric electrophile (monomer + 8 C-C TSs + 2 INTs + 2 TS_cycs).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "real_systems"))

os.environ.setdefault("ORCA_NPROCS", "20")
os.environ.setdefault("ORCA_MAXCORE", "3500")

from orca_mpi_env import atomic_write_json
from qc_mace_multi_system import _place_atom
from qc_pph3_lu_orca import (
    HARTREE_TO_KCAL,
    PPH3_ADDUCT_SYMBOLS,
    XTB_BIN,
    classify_pph3,
    place_electrophile_pph3,
    read_xyz,
    run_xtb_sp,
    write_xyz,
    xtb_constrained_opt,
)
from repair_43_tasks import extract_imag_mode, parse_orca, run_orca
from repair_wave3_neb import _run_sp_and_xtb

MACE_PY = "python3"
MODEL_PATH = ROOT / "mace_cache" / "MACE-omol-0-extra-large-1024.model"
OUT_DIR = ROOT / "real_systems" / "pph3_lu_1b_orca"


# ==============================================================================
# Asymmetric Electrophile Builders (atom 0 = electrophilic C_beta, atom 1 = C_alpha)
# ==============================================================================

def build_acrylonitrile() -> tuple[list[str], np.ndarray]:
    """CH2=CH-CN (7 atoms): 0:C_beta(CH2), 1:C_alpha(CH), 2:C(CN), 3:N, 4-5:H(C0), 6:H(C1)."""
    syms = ["C", "C", "C", "N", "H", "H", "H"]
    p = np.zeros((7, 3), dtype=float)
    p[0] = [0.0, 0.0, 0.0]
    p[1] = [1.34, 0.0, 0.0]
    p[2] = _place_atom(np.array([0.0, 1.0, 0.0]), p[0], p[1], 1.43, 121.0, 0.0)
    u = (p[2] - p[1]) / np.linalg.norm(p[2] - p[1])
    p[3] = p[2] + 1.16 * u
    p[4] = _place_atom(p[2], p[1], p[0], 1.08, 121.0, 0.0)
    p[5] = _place_atom(p[2], p[1], p[0], 1.08, 121.0, 180.0)
    p[6] = _place_atom(p[4], p[0], p[1], 1.08, 120.0, 180.0)
    return syms, p


def build_methyl_acrylate() -> tuple[list[str], np.ndarray]:
    """CH2=CH-CO2Me (12 atoms): 0:C_beta(CH2), 1:C_alpha(CH), 2:C(=O), 3:O(=), 4:O(Me), 5:C(Me), 6-11:H."""
    syms = ["C", "C", "C", "O", "O", "C", "H", "H", "H", "H", "H", "H"]
    p = np.zeros((12, 3), dtype=float)
    p[0] = [0.0, 0.0, 0.0]
    p[1] = [1.34, 0.0, 0.0]
    p[2] = _place_atom(np.array([0.0, 1.0, 0.0]), p[0], p[1], 1.48, 121.0, 0.0)
    p[3] = _place_atom(p[0], p[1], p[2], 1.21, 124.0, 0.0)
    p[4] = _place_atom(p[0], p[1], p[2], 1.35, 113.0, 180.0)
    p[5] = _place_atom(p[1], p[2], p[4], 1.44, 115.0, 180.0)
    p[6] = _place_atom(p[2], p[1], p[0], 1.08, 121.0, 0.0)
    p[7] = _place_atom(p[2], p[1], p[0], 1.08, 121.0, 180.0)
    p[8] = _place_atom(p[6], p[0], p[1], 1.08, 119.0, 180.0)
    for k, phi in enumerate((60.0, 180.0, 300.0)):
        p[9 + k] = _place_atom(p[2], p[4], p[5], 1.09, 109.5, phi)
    return syms, p


def build_ethylidene_malononitrile() -> tuple[list[str], np.ndarray]:
    """Me-CH=C(CN)2 (14 atoms): 0:C_beta(CHMe), 1:C_alpha(C(CN)2), 2:C(CN1), 3:N1, 4:C(CN2), 5:N2, 6:C(Me), 7:H(C0), 8-10:H(Me)... wait 11 atoms!"""
    # C5 H4 N2 = 11 atoms!
    syms = ["C", "C", "C", "N", "C", "N", "C", "H", "H", "H", "H"]
    p = np.zeros((11, 3), dtype=float)
    p[0] = [0.0, 0.0, 0.0]
    p[1] = [1.35, 0.0, 0.0]
    p[2] = _place_atom(np.array([0.0, 1.0, 0.0]), p[0], p[1], 1.43, 122.0, 0.0)
    u1 = (p[2] - p[1]) / np.linalg.norm(p[2] - p[1])
    p[3] = p[2] + 1.16 * u1
    p[4] = _place_atom(np.array([0.0, 1.0, 0.0]), p[0], p[1], 1.43, 122.0, 180.0)
    u2 = (p[4] - p[1]) / np.linalg.norm(p[4] - p[1])
    p[5] = p[4] + 1.16 * u2
    p[6] = _place_atom(p[2], p[1], p[0], 1.49, 124.0, 0.0)
    p[7] = _place_atom(p[2], p[1], p[0], 1.09, 118.0, 180.0)
    for k, phi in enumerate((60.0, 180.0, 300.0)):
        p[8 + k] = _place_atom(p[1], p[0], p[6], 1.09, 109.5, phi)
    return syms, p


def build_methyl_3cyanoacrylate() -> tuple[list[str], np.ndarray]:
    """(E)-NC-CH=CH-CO2Me (13 atoms: C5 H5 N O2):
    Attack at C0 (=CH-CO2Me, beta to CN, or C1 =CH-CN, beta to CO2Me).
    Here atom 0 = C(beta to CN, bearing -CO2Me? No: CN is more EWG -> beta to CN is atom 0 bearing CO2Me,
    OR beta to CO2Me is atom 0 bearing CN). We place atom 0 = CH(CO2Me) and atom 1 = CH(CN) so C0 is beta to CN."""
    syms = ["C", "C", "C", "N", "C", "O", "O", "C", "H", "H", "H", "H", "H"]
    p = np.zeros((13, 3), dtype=float)
    p[0] = [0.0, 0.0, 0.0]
    p[1] = [1.34, 0.0, 0.0]
    # CN on C1
    p[2] = _place_atom(np.array([0.0, 1.0, 0.0]), p[0], p[1], 1.43, 121.0, 0.0)
    u = (p[2] - p[1]) / np.linalg.norm(p[2] - p[1])
    p[3] = p[2] + 1.16 * u
    # CO2Me on C0 trans to CN
    p[4] = _place_atom(p[2], p[1], p[0], 1.48, 121.0, 180.0)
    p[5] = _place_atom(p[1], p[0], p[4], 1.21, 124.0, 0.0)
    p[6] = _place_atom(p[1], p[0], p[4], 1.35, 113.0, 180.0)
    p[7] = _place_atom(p[0], p[4], p[6], 1.44, 115.0, 180.0)
    p[8] = _place_atom(p[2], p[1], p[0], 1.08, 119.0, 0.0)
    p[9] = _place_atom(p[4], p[0], p[1], 1.08, 119.0, 0.0)
    for k, phi in enumerate((60.0, 180.0, 300.0)):
        p[10 + k] = _place_atom(p[4], p[6], p[7], 1.09, 109.5, phi)
    return syms, p


ELECTROPHILES = {
    "acrylonitrile": build_acrylonitrile,
    "methyl_acrylate": build_methyl_acrylate,
    "ethylidene_malononitrile": build_ethylidene_malononitrile,
    "methyl_3cyanoacrylate": build_methyl_3cyanoacrylate,
}


def xtb_ohess(symbols: list[str], coords: np.ndarray, solvent: str = "toluene") -> dict:
    """Fast GFN2-xTB optimization + Hessian (ALPB)."""
    tmp_root = Path("/tmp/kinbound_1b_xtb")
    tmp_root.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "OMP_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    with tempfile.TemporaryDirectory(dir=tmp_root) as td:
        tdir = Path(td)
        write_xyz(tdir / "mol.xyz", symbols, coords)
        cmd = [XTB_BIN, "mol.xyz", "--gfn", "2", "--ohess", "--alpb", solvent]
        r = subprocess.run(cmd, cwd=tdir, capture_output=True, text=True, env=env, check=False)
        out = r.stdout + "\n" + r.stderr
        opt = tdir / "xtbopt.xyz"
        c_opt = read_xyz(opt) if opt.exists() else coords.copy()
        m_e = re.findall(r"TOTAL ENERGY\s+(-?\d+\.\d+)\s+Eh", out)
        m_g = re.findall(r"TOTAL FREE ENERGY\s+(-?\d+\.\d+)\s+Eh", out)
        e_tol = float(m_e[-1]) if m_e else None
        g_tol = float(m_g[-1]) if m_g else None
        e_gas = run_xtb_sp(symbols, c_opt, solvent=None)
        return {
            "coords": c_opt.tolist(),
            "e_xtb_tol_eh": e_tol,
            "g_xtb_tol_eh": g_tol,
            "g_corr_xtb_eh": (g_tol - e_tol) if (g_tol is not None and e_tol is not None) else None,
            "e_xtb_gas_eh": e_gas,
        }


def mace_batch_score(items: list[dict]) -> list[float]:
    """Score a batch of geometries with MACE-OMol-0-extra-large-1024 (float64)."""
    tmp_root = Path("/tmp/kinbound_1b_mace")
    tmp_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=tmp_root) as td:
        tdir = Path(td)
        inp = tdir / "in.json"
        outp = tdir / "out.json"
        inp.write_text(json.dumps(items))
        code = f"""
import json, os, torch
from ase import Atoms
from mace.calculators import MACECalculator
os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "20")))
calc = MACECalculator(model_paths="{MODEL_PATH}", device="cpu", default_dtype="float64")
items = json.loads(open("{inp}").read())
res = []
for it in items:
    a = Atoms(symbols=it["symbols"], positions=it["coords"])
    a.info["charge"] = 0
    a.info["spin"] = 1
    a.calc = calc
    res.append(float(a.get_potential_energy()) / 27.211386245988)
open("{outp}", "w").write(json.dumps(res))
"""
        r = subprocess.run([MACE_PY, "-c", code], capture_output=True, text=True, check=False)
        if not outp.exists():
            raise RuntimeError(f"MACE failed: {r.stderr[-800:]}")
        return json.loads(outp.read_text())


def screen_asymmetric_electrophiles() -> None:
    """Fast (~2-4 min) GFN2-xTB + MACE-OMol+ALPB screen across 4 asymmetric electrophiles."""
    pph3 = json.loads((ROOT / "results" / "real_systems" / "pph3_lu_orca.json").read_text())
    confs = {k: np.array(v["coords"], dtype=float) for k, v in pph3["conformers"].items()}
    # Reference C_00 xTB + MACE
    c00_xtb = xtb_ohess(PPH3_ADDUCT_SYMBOLS, confs["C_00"], "toluene")
    c00_coords = np.array(c00_xtb["coords"], dtype=float)
    mace_items = [{"symbols": PPH3_ADDUCT_SYMBOLS, "coords": c00_coords.tolist()}]
    meta_idx = [("c00", None, None)]

    elec_data: dict[str, dict] = {}
    for ename, builder in ELECTROPHILES.items():
        print(f"=== Screening {ename} ===", flush=True)
        esyms, ecoords = builder()
        m_xtb = xtb_ohess(esyms, ecoords, "toluene")
        m_coords = np.array(m_xtb["coords"], dtype=float)
        mace_items.append({"symbols": esyms, "coords": m_coords.tolist()})
        meta_idx.append(("mono", ename, None))
        elec_data[ename] = {"mono": m_xtb, "ts": {}}

        all_syms = PPH3_ADDUCT_SYMBOLS + esyms
        for cname in ("C_00", "C_01", "C_10", "C_11"):
            for site in ("alpha", "gamma"):
                atk_idx = 2 if site == "alpha" else 3
                comb = place_electrophile_pph3(confs[cname], m_coords, site, r_cc=2.05)
                # Constrained xTB opt at r_cc=2.05 A (approximate saddle)
                xctrl = (
                    "$constrain\n"
                    "  force constant=1.0\n"
                    f"  distance: {atk_idx + 1}, 48, 2.05\n"
                    "$end\n"
                )
                c_ts = xtb_constrained_opt(all_syms, comb, xctrl)
                e_tol = run_xtb_sp(all_syms, c_ts, "toluene")
                e_gas = run_xtb_sp(all_syms, c_ts, None)
                elec_data[ename]["ts"][f"{cname}_{site}"] = {
                    "coords": c_ts.tolist(),
                    "e_xtb_tol_eh": e_tol,
                    "e_xtb_gas_eh": e_gas,
                    "r_cc": float(np.linalg.norm(c_ts[atk_idx] - c_ts[47])),
                    "basin": list(classify_pph3(c_ts[:47])),
                }
                mace_items.append({"symbols": all_syms, "coords": c_ts.tolist()})
                meta_idx.append(("ts", ename, f"{cname}_{site}"))

    print(f"Scoring {len(mace_items)} geometries with MACE-OMol...", flush=True)
    mace_e = mace_batch_score(mace_items)
    e_mace_map = {meta_idx[i]: mace_e[i] for i in range(len(mace_items))}
    e_c00_m = e_mace_map[("c00", None, None)]
    dg_solv_c00 = c00_xtb["e_xtb_tol_eh"] - c00_xtb["e_xtb_gas_eh"]

    summary = {}
    for ename, edata in elec_data.items():
        e_mono_m = e_mace_map[("mono", ename, None)]
        dg_solv_m = edata["mono"]["e_xtb_tol_eh"] - edata["mono"]["e_xtb_gas_eh"]
        print(f"\n--- {ename} (dE_MACE+ALPB + ~11.5 kcal/mol thermochem approx -> 1 M dG_eff) ---", flush=True)
        rows = {}
        for k, td in edata["ts"].items():
            e_ts_m = e_mace_map[("ts", ename, k)]
            dg_solv_ts = td["e_xtb_tol_eh"] - td["e_xtb_gas_eh"]
            de_alpb = ((e_ts_m - e_c00_m - e_mono_m) + (dg_solv_ts - dg_solv_c00 - dg_solv_m)) * HARTREE_TO_KCAL
            # Approximate 1 M G_eff (typical bimolecular dG_corr - 1.894 ~ +11.5 kcal/mol in toluene)
            dg_est = de_alpb + 11.5
            rows[k] = {"de_mace_alpb_kcal": round(de_alpb, 2), "dg_1M_est_kcal": round(dg_est, 2), "basin": td["basin"]}
            print(f"  {k:12s} | basin={td['basin']} | dE_MACE+ALPB={de_alpb:6.2f} | est_1M_dG={dg_est:6.2f}", flush=True)
        # Check s-cis (00, 10) vs s-trans (01, 11) alpha/gamma preference!
        scis_a = min(rows["C_00_alpha"]["de_mace_alpb_kcal"], rows["C_10_alpha"]["de_mace_alpb_kcal"])
        scis_g = min(rows["C_00_gamma"]["de_mace_alpb_kcal"], rows["C_10_gamma"]["de_mace_alpb_kcal"])
        str_a = min(rows["C_01_alpha"]["de_mace_alpb_kcal"], rows["C_11_alpha"]["de_mace_alpb_kcal"])
        str_g = min(rows["C_01_gamma"]["de_mace_alpb_kcal"], rows["C_11_gamma"]["de_mace_alpb_kcal"])
        print(f"  >>> s-cis: alpha={scis_a:.2f}, gamma={scis_g:.2f} (pref={'gamma' if scis_g < scis_a else 'alpha'} by {abs(scis_a-scis_g):.2f})", flush=True)
        print(f"  >>> s-trans: alpha={str_a:.2f}, gamma={str_g:.2f} (pref={'alpha' if str_a < str_g else 'gamma'} by {abs(str_a-str_g):.2f})", flush=True)
        summary[ename] = {"rows": rows, "scis_a": scis_a, "scis_g": scis_g, "str_a": str_a, "str_g": str_g}

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    atomic_write_json(OUT_DIR / "asym_screen_summary.json", summary)
    print(f"\nSaved screen summary to {OUT_DIR / 'asym_screen_summary.json'}", flush=True)


# ==============================================================================
# 20-Core ORCA 6.1.1 Workers (1B-i Fumaronitrile Reversibility & 10_alpha; 1B-ii Asym)
# ==============================================================================

def _run_orca_min(work: Path, tag: str, symbols: list[str], coords: np.ndarray) -> dict:
    """wB97X-3c Opt Freq + wB97M-V/def2-TZVPD(Gas & CPCM=Toluene) + GFN2-xTB."""
    t0 = time.perf_counter()
    work.mkdir(parents=True, exist_ok=True)
    log, c_opt, _ = run_orca(
        work / "opt", symbols, coords, "wB97X-3c Opt Freq CPCM(Toluene)",
        extra="%geom MaxIter 180 end",
    )
    p = parse_orca(log)
    sp = _run_sp_and_xtb(work, symbols, c_opt, p, "Toluene", "toluene", "tol")
    g_corr = (p["g_eh"] - p["e_eh"]) if (p["g_eh"] is not None and p["e_eh"] is not None) else None
    g_tol = sp.get("g_wb97mv_tol_eh")
    return {
        "tag": tag,
        "kind": "minimum",
        "terminated": p["terminated"],
        "opt_converged": p["opt_converged"],
        "n_imag_lt_m25": p["n_imag_lt_m25"],
        "lowest_freq_cm1": p["lowest_freq_cm1"],
        "e_wb97x3c_eh": p["e_eh"],
        "g_wb97x3c_eh": p["g_eh"],
        "g_corr_eh": g_corr,
        **sp,
        "g_wb97mv_tol_eh": g_tol,
        "coords": c_opt.tolist(),
        "symbols": symbols,
        "wall_sec_20core": round(time.perf_counter() - t0, 2),
    }


def _run_orca_ts_with_eps(
    work: Path,
    tag: str,
    symbols: list[str],
    coords_guess: np.ndarray,
    bond_pair: tuple[int, int],
) -> dict:
    """wB97X-3c OptTS Freq (Calc_Hess) + bidirectional endpoints + wB97M-V/def2-TZVPD SP."""
    t0 = time.perf_counter()
    work.mkdir(parents=True, exist_ok=True)
    log, c_opt, _ = run_orca(
        work / "ts", symbols, coords_guess, "wB97X-3c OptTS Freq CPCM(Toluene)",
        extra="%geom Calc_Hess true Recalc_Hess 15 MaxIter 180 Trust 0.15 end",
    )
    p = parse_orca(log)
    sp = _run_sp_and_xtb(work, symbols, c_opt, p, "Toluene", "toluene", "tol")
    g_corr = (p["g_eh"] - p["e_eh"]) if (p["g_eh"] is not None and p["e_eh"] is not None) else None
    g_tol = sp.get("g_wb97mv_tol_eh")

    endpoints = []
    mode = extract_imag_mode(log, len(symbols))
    if mode is not None and p["terminated"] and p["opt_converged"] and p["n_imag_lt_m25"] == 1:
        for sgn, ename in ((+1.0, "ep_plus"), (-1.0, "ep_minus")):
            c_disp = c_opt + sgn * 0.35 * mode
            ep_log, c_ep, _ = run_orca(
                work / ename, symbols, c_disp, "wB97X-3c Opt CPCM(Toluene)",
                extra="%geom MaxIter 140 end",
            )
            ep_p = parse_orca(ep_log)
            r_bond = float(np.linalg.norm(c_ep[bond_pair[0]] - c_ep[bond_pair[1]]))
            endpoints.append({
                "tag": ename,
                "terminated": ep_p["terminated"],
                "opt_converged": ep_p["opt_converged"],
                "r_bond_A": round(r_bond, 3),
                "basin": list(classify_pph3(c_ep[:47])),
                "e_wb97x3c_eh": ep_p["e_eh"],
            })

    return {
        "tag": tag,
        "kind": "ts",
        "bond_pair": list(bond_pair),
        "r_bond_ts_A": round(float(np.linalg.norm(c_opt[bond_pair[0]] - c_opt[bond_pair[1]])), 3),
        "basin": list(classify_pph3(c_opt[:47])),
        "terminated": p["terminated"],
        "opt_converged": p["opt_converged"],
        "n_imag_lt_m25": p["n_imag_lt_m25"],
        "lowest_freq_cm1": p["lowest_freq_cm1"],
        "e_wb97x3c_eh": p["e_eh"],
        "g_wb97x3c_eh": p["g_eh"],
        "g_corr_eh": g_corr,
        **sp,
        "g_wb97mv_tol_eh": g_tol,
        "endpoints": endpoints,
        "coords": c_opt.tolist(),
        "symbols": symbols,
        "wall_sec_20core": round(time.perf_counter() - t0, 2),
    }


def run_fum_mech_task(task: str) -> None:
    """Run one 1B-i Fumaronitrile mechanistic task on 20-core ORCA 6.1.1."""
    pph3 = json.loads((ROOT / "results" / "real_systems" / "pph3_lu_orca.json").read_text())
    from qc_lu_electrophiles import FUMARONITRILE_SYMBOLS, build_fumaronitrile
    all_syms = PPH3_ADDUCT_SYMBOLS + FUMARONITRILE_SYMBOLS
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    work = OUT_DIR / task

    if task in ("INT_fum_11_alpha", "TS_cyc_fum_11_alpha"):
        ts_c = np.array(pph3["chemical_ts"]["CHEM_fumaronitrile_11_alpha"]["coords"], dtype=float)
        # First push C2-C47 to 1.56 A via xTB constrained opt -> zwitterionic intermediate
        xctrl_int = "$constrain\n  force constant=1.0\n  distance: 3, 48, 1.56\n$end\n"
        c_int_guess = xtb_constrained_opt(all_syms, ts_c, xctrl_int)
        if task == "INT_fum_11_alpha":
            res = _run_orca_min(work, task, all_syms, c_int_guess)
            res["r_C2_C47_A"] = round(float(np.linalg.norm(np.array(res["coords"])[2] - np.array(res["coords"])[47])), 3)
            res["r_C3_C48_A"] = round(float(np.linalg.norm(np.array(res["coords"])[3] - np.array(res["coords"])[48])), 3)
        else:
            # Stepped xTB pull of C3(idx 3) - C48(idx 48) from int down to 2.15 A while keeping C2-C47 ~ 1.56 A
            c_cur = c_int_guess.copy()
            for r_t in (3.2, 2.6, 2.15):
                xctrl = (
                    "$constrain\n  force constant=1.0\n"
                    f"  distance: 3, 48, 1.56\n  distance: 4, 49, {r_t:.2f}\n$end\n"
                )
                c_cur = xtb_constrained_opt(all_syms, c_cur, xctrl)
            # Relax C2-C47 constraint, keep only C3-C48 at 2.15 A
            xctrl_f = "$constrain\n  force constant=1.0\n  distance: 4, 49, 2.15\n$end\n"
            c_ts_guess = xtb_constrained_opt(all_syms, c_cur, xctrl_f)
            res = _run_orca_ts_with_eps(work, task, all_syms, c_ts_guess, bond_pair=(3, 48))

    elif task in ("INT_fum_10_gamma", "TS_cyc_fum_10_gamma"):
        ts_c = np.array(pph3["chemical_ts"]["CHEM_fumaronitrile_10_gamma"]["coords"], dtype=float)
        xctrl_int = "$constrain\n  force constant=1.0\n  distance: 4, 48, 1.56\n$end\n"
        c_int_guess = xtb_constrained_opt(all_syms, ts_c, xctrl_int)
        if task == "INT_fum_10_gamma":
            res = _run_orca_min(work, task, all_syms, c_int_guess)
            res["r_C3_C47_A"] = round(float(np.linalg.norm(np.array(res["coords"])[3] - np.array(res["coords"])[47])), 3)
            res["r_C2_C48_A"] = round(float(np.linalg.norm(np.array(res["coords"])[2] - np.array(res["coords"])[48])), 3)
        else:
            c_cur = c_int_guess.copy()
            for r_t in (3.2, 2.6, 2.15):
                xctrl = (
                    "$constrain\n  force constant=1.0\n"
                    f"  distance: 4, 48, 1.56\n  distance: 3, 49, {r_t:.2f}\n$end\n"
                )
                c_cur = xtb_constrained_opt(all_syms, c_cur, xctrl)
            xctrl_f = "$constrain\n  force constant=1.0\n  distance: 3, 49, 2.15\n$end\n"
            c_ts_guess = xtb_constrained_opt(all_syms, c_cur, xctrl_f)
            res = _run_orca_ts_with_eps(work, task, all_syms, c_ts_guess, bond_pair=(2, 48))

    elif task == "CHEM_fumaronitrile_10_alpha_retry":
        # Exhaustive multi-seed search for 10_alpha starting from C_10 and from rotated 11_alpha
        c10 = np.array(pph3["conformers"]["C_10"]["coords"], dtype=float)
        fum_c = np.array(pph3["monomers"]["fumaronitrile"]["coords"], dtype=float)
        best_c, best_e = None, 1e9
        for r_try in (1.95, 2.10, 2.25):
            comb = place_electrophile_pph3(c10, fum_c, "alpha", r_cc=r_try)
            # Also try shifting ester dihedral slightly while constraining C2-C47 and keeping ester s-cis (<60 deg)
            xctrl = (
                "$constrain\n  force constant=1.0\n"
                f"  distance: 3, 48, {r_try:.2f}\n"
                "  dihedral: 2, 3, 5, 6, 0.0\n"
                "$end\n"
            )
            cg = xtb_constrained_opt(all_syms, comb, xctrl)
            if classify_pph3(cg[:47]) == (1, 0):
                e_t = run_xtb_sp(all_syms, cg, "toluene")
                if e_t is not None and e_t < best_e:
                    best_e, best_c = e_t, cg
        if best_c is None:
            best_c = place_electrophile_pph3(c10, fum_c, "alpha", r_cc=2.05)
        res = _run_orca_ts_with_eps(work, task, all_syms, best_c, bond_pair=(2, 47))
    else:
        raise ValueError(f"Unknown fum_mech task: {task}")

    atomic_write_json(OUT_DIR / f"{task}.json", res)
    print(f"DONE {task}: conv={res.get('opt_converged')} n_imag={res.get('n_imag_lt_m25')} freq={res.get('lowest_freq_cm1')} g={res.get('g_wb97mv_tol_eh')}", flush=True)


def run_asym_dft_task(elec: str, task: str) -> None:
    """Run one 1B-ii Asymmetric Electrophile DFT task on 20-core ORCA 6.1.1."""
    pph3 = json.loads((ROOT / "results" / "real_systems" / "pph3_lu_orca.json").read_text())
    esyms, ecoords = ELECTROPHILES[elec]()
    all_syms = PPH3_ADDUCT_SYMBOLS + esyms
    edir = OUT_DIR / f"asym_{elec}"
    edir.mkdir(parents=True, exist_ok=True)
    work = edir / task

    if task == "monomer":
        m_xtb = xtb_ohess(esyms, ecoords, "toluene")
        c_m = np.array(m_xtb["coords"], dtype=float)
        # Break planar Cs symmetry slightly on methyl H's (or if prior imag mode exists, displace along it)
        prev_out = work / "opt" / "job.out"
        if prev_out.exists():
            mode = extract_imag_mode(prev_out.read_text(errors="replace"), len(esyms))
            prev_json = edir / "monomer.json"
            if mode is not None and prev_json.exists():
                c_m = np.array(json.loads(prev_json.read_text())["coords"], dtype=float) + 0.35 * mode
                work = edir / "monomer_reopt"
        res = _run_orca_min(work, f"{elec}_mono", esyms, c_m)
    elif task.startswith("CHEM_"):
        # e.g. CHEM_C_00_alpha
        parts = task.split("_")
        cname = f"{parts[1]}_{parts[2]}"
        site = parts[3]
        atk_idx = 2 if site == "alpha" else 3
        m_xtb = xtb_ohess(esyms, ecoords, "toluene")
        m_coords = np.array(m_xtb["coords"], dtype=float)
        c_conf = np.array(pph3["conformers"][cname]["coords"], dtype=float)
        comb = place_electrophile_pph3(c_conf, m_coords, site, r_cc=2.05)
        xctrl = (
            "$constrain\n  force constant=1.0\n"
            f"  distance: {atk_idx + 1}, 48, 2.05\n"
            "$end\n"
        )
        c_guess = xtb_constrained_opt(all_syms, comb, xctrl)
        res = _run_orca_ts_with_eps(work, task, all_syms, c_guess, bond_pair=(atk_idx, 47))
    elif task.startswith("INT_") or task.startswith("TS_cyc_"):
        # e.g. INT_C_11_alpha or TS_cyc_C_11_alpha (uses converged CHEM_C_11_alpha if available, else builds)
        is_int = task.startswith("INT_")
        base = task[4:] if is_int else task[7:]  # C_11_alpha
        parts = base.split("_")
        cname = f"{parts[0]}_{parts[1]}"
        site = parts[2]
        atk_idx = 2 if site == "alpha" else 3
        cyc_idx = 3 if site == "alpha" else 2
        chem_json = edir / f"CHEM_{base}.json"
        if chem_json.exists():
            ts_c = np.array(json.loads(chem_json.read_text())["coords"], dtype=float)
        else:
            m_xtb = xtb_ohess(esyms, ecoords, "toluene")
            ts_c = place_electrophile_pph3(np.array(pph3["conformers"][cname]["coords"]), np.array(m_xtb["coords"]), site, r_cc=1.95)
        xctrl_int = f"$constrain\n  force constant=1.0\n  distance: {atk_idx + 1}, 48, 1.56\n$end\n"
        c_int = xtb_constrained_opt(all_syms, ts_c, xctrl_int)
        if is_int:
            res = _run_orca_min(work, task, all_syms, c_int)
        else:
            c_cur = c_int.copy()
            for r_t in (3.2, 2.6, 2.15):
                xctrl = (
                    "$constrain\n  force constant=1.0\n"
                    f"  distance: {atk_idx + 1}, 48, 1.56\n  distance: {cyc_idx + 1}, 49, {r_t:.2f}\n$end\n"
                )
                c_cur = xtb_constrained_opt(all_syms, c_cur, xctrl)
            xctrl_f = f"$constrain\n  force constant=1.0\n  distance: {cyc_idx + 1}, 49, 2.15\n$end\n"
            c_ts = xtb_constrained_opt(all_syms, c_cur, xctrl_f)
            res = _run_orca_ts_with_eps(work, task, all_syms, c_ts, bond_pair=(cyc_idx, 48))
    else:
        raise ValueError(f"Unknown asym task: {task}")

    atomic_write_json(edir / f"{task}.json", res)
    print(f"DONE {elec}::{task}: conv={res.get('opt_converged')} n_imag={res.get('n_imag_lt_m25')} freq={res.get('lowest_freq_cm1')} g={res.get('g_wb97mv_tol_eh')}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["screen_asym", "fum_mech", "asym_dft"], required=True)
    ap.add_argument("--task", default="")
    ap.add_argument("--elec", default="ethylidene_malononitrile")
    args = ap.parse_args()
    if args.mode == "screen_asym":
        screen_asymmetric_electrophiles()
    elif args.mode == "fum_mech":
        run_fum_mech_task(args.task)
    elif args.mode == "asym_dft":
        run_asym_dft_task(args.elec, args.task)


if __name__ == "__main__":
    main()
