"""Strictly Frozen-Rule End-to-End Blind Prospective KinBound Pilot on 39-Atom Germacrene A (Option 2B).

Pre-Registered Frozen Protocol (sealed BEFORE Phase 1 execution; ZERO prior DFT geometries or energies):
  1. Phase 1 — Pure Surrogate Network Construction (timed continuously on 20-core HPC-可上网区资源-2):
     - Build all 8 Germacrene A conformers ({UU, UD, DU, DD} x {iso0, iso1}) purely from analytic
       internal coordinates -> GFN2-xTB --ohess --alpb toluene -> xTB geoms + xTB G_corr.
     - Build all 8 exchange TS candidates (4 collective macrocycle ring-flips + 4 isopropenyl rotations)
       purely via XTB2 NEB-TS -> XTB2 ALPB(Toluene) OptTS Freq + XTB2 bidirectional endpoints.
     - Build all 4 competing [3,3]-Cope exit TSs (COPE_UU, COPE_UD, COPE_DU, COPE_DD) purely via
       XTB2 constrained opt -> XTB2 ALPB(Toluene) OptTS Freq + XTB2 bidirectional endpoints
       (verifying one beta-elemene product endpoint and one Germacrene reactant endpoint).
     - Score ALL Phase 1 xTB geometries with MACE-omol-0-extra-large-1024 (float64) + GFN2-xTB
       ALPB(toluene) differential solvation:
           G_surr = E_MACE(xTB_geom) + dG_ALPB(xTB_geom) + G_corr_xTB(xTB_geom).
  2. Phase 2 — Frozen-Rule Online Adaptive KinBound Refinement (timed continuously):
     - Initial half-widths strictly frozen from LOSO on the 6 OTHER real systems (excluding Germacrene A):
           delta_ex_0 = 5.15 kcal/mol,   delta_exit_0 = 4.38 kcal/mol.
     - Online residual-triggered inflation rule frozen BEFORE execution:
           if |G_DFT - G_surr| > delta_kind:
               delta_kind = round(1.15 * |G_DFT - G_surr|, 3)
       applied immediately to all remaining unrefined TSs of that class (`exchange` or `exit`),
       while the queried TS's half-width is permanently set to 0.0 once it passes live QC!
     - Strict live QC gate before locking any DFT parameter:
           terminated & opt_converged & n_imag_lt_m25 == 1 & valid endpoints & complete SP (gas + toluene).
       Failed DFT queries remain counted in elapsed wall time and are NOT silently locked.
     - Initial distribution p0: uniform over active DD conformers (DD_init, matching main benchmark).
     - Target product: UU-chair Cope exit (COPE_UU, matching main benchmark).
     - Deterministic selection: seed=0, tie-breaking by parameter label, tol = 0.02 (2 pp).
  3. Mode `--mode exhaustive_same_pool`:
     - Uses the EXACT Phase 1 xTB candidate pool and xTB starting geometries from `--pilot-json`,
       optimizing all remaining unqueried TSs at identical 20-core ORCA 6.1.1 settings so we obtain
       (a) exact same-graph DFT ground truth, AND (b) exact apples-to-apples paired prospective
       wall-clock cost (exhaustive vs adaptive on the identical candidate pool)!
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "real_systems"))

os.environ.setdefault("ORCA_NPROCS", "20")
os.environ.setdefault("ORCA_MAXCORE", "3500")

from orca_mpi_env import atomic_write_json
from qc_germacrene_orca import (
    GERM_SYMBOLS,
    XTB_BIN,
    build_germacrene_conformer,
    classify_germacrene,
    xtb_constrained_opt,
)
from repair_43_tasks import extract_imag_mode, parse_orca, read_xyz, run_orca, write_xyz, xtb_sp
from repair_wave3_neb import _run_sp_and_xtb
from solver import (
    ChemicalExit,
    ConformerNetwork,
    ExchangeEdge,
    box_uncertainty_bound,
    select_next_parameter,
    solve_network,
)

HARTREE_TO_KCAL = 627.5094740631
MACE_PY = "python3"
MODEL_PATH = ROOT / "mace_cache" / "MACE-omol-0-extra-large-1024.model"

# Pre-registered frozen LOSO half-widths from the 6 non-Germacrene real systems (zero tuning on Germacrene!)
FROZEN_DELTA_EX_KCAL = 5.15
FROZEN_DELTA_EXIT_KCAL = 4.38
FROZEN_INFLATION_FACTOR = 1.15
FROZEN_TOL = 0.02
FROZEN_SEED = 0


def parse_all_freqs(log: str) -> list[float]:
    freqs = []
    if "VIBRATIONAL FREQUENCIES" in log:
        block = log.rsplit("VIBRATIONAL FREQUENCIES", 1)[-1]
        for m in re.finditer(r"^\s*(\d+):\s+(-?[\d.]+)\s+cm\*\*-1", block, re.M):
            if int(m.group(1)) >= 6:
                freqs.append(float(m.group(2)))
    return freqs


def state_key_from_cls(cls: dict) -> str:
    return f"{cls['ring']}_iso{cls['iso_bit']}"


def run_xtb_ohess(work_dir: Path, syms: list[str], coords: np.ndarray) -> dict:
    work_dir.mkdir(parents=True, exist_ok=True)
    inp = work_dir / "in.xyz"
    write_xyz(inp, syms, coords)
    env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    r = subprocess.run([XTB_BIN, str(inp), "--ohess", "--alpb", "toluene", "-P", "1"],
                       cwd=work_dir, capture_output=True, text=True, env=env)
    out = r.stdout + "\n" + r.stderr
    (work_dir / "xtb.out").write_text(out)
    opt_xyz = work_dir / "xtbopt.xyz"
    if not opt_xyz.exists():
        return {"ok": False, "coords": coords.copy()}
    c_opt = read_xyz(opt_xyz)
    m_e = re.findall(r"TOTAL ENERGY\s+(-?\d+\.\d+)\s+Eh", out)
    m_g = re.findall(r"TOTAL FREE ENERGY\s+(-?\d+\.\d+)\s+Eh", out)
    e_eh = float(m_e[-1]) if m_e else None
    g_eh = float(m_g[-1]) if m_g else None
    g_corr = (g_eh - e_eh) if (e_eh is not None and g_eh is not None) else None
    imags = []
    vs = work_dir / "vibspectrum"
    if vs.exists():
        for line in vs.read_text().splitlines():
            parts = line.split()
            if len(parts) >= 3 and parts[0].isdigit():
                try:
                    f = float(parts[2])
                    if f < -25.0:
                        imags.append(f)
                except ValueError:
                    pass
    cls = classify_germacrene(c_opt)
    return {
        "ok": (r.returncode == 0 and g_corr is not None),
        "coords": c_opt,
        "e_xtb_solv_eh": e_eh,
        "g_xtb_solv_eh": g_eh,
        "g_corr_xtb_eh": g_corr,
        "n_imag_lt_m25": len(imags),
        "lowest_freq_cm1": min(imags) if imags else None,
        "cls": cls,
        "state_key": state_key_from_cls(cls),
    }


def run_xtb2_neb_and_ts(
    work_dir: Path,
    syms: list[str],
    c_start: np.ndarray,
    c_end: np.ndarray,
) -> dict:
    """Pure surrogate XTB2 NEB-TS -> XTB2 ALPB(Toluene) OptTS Freq -> XTB2 endpoints."""
    work_dir.mkdir(parents=True, exist_ok=True)
    end_lines = [str(len(syms)), ""] + [
        f"{s:2s} {x:14.8f} {y:14.8f} {z:14.8f}" for s, (x, y, z) in zip(syms, c_end)
    ]
    neb_extra = '%neb\n  NEB_End_XYZFile "end.xyz"\n  NImages 8\n  MaxIter 160\nend\n%geom MaxIter 60 end\n'
    _, ts_guess, _ = run_orca(
        work_dir / "xtb2_neb", syms, c_start, "XTB2 ALPB(Toluene) NEB-TS",
        extra=neb_extra, aux_files={"end.xyz": "\n".join(end_lines) + "\n"}, force_serial=True,
    )
    ts_extra = "%geom Calc_Hess true Recalc_Hess 8 Trust 0.08 MaxIter 100 end\n"
    log_ts, c_ts, _ = run_orca(
        work_dir / "xtb2_ts", syms, ts_guess, "XTB2 ALPB(Toluene) OptTS Freq", extra=ts_extra, force_serial=True,
    )
    p = parse_orca(log_ts)
    g_corr = (p["g_eh"] - p["e_eh"]) if (p.get("g_eh") is not None and p.get("e_eh") is not None) else None
    mode = extract_imag_mode(log_ts, len(syms))
    endpoints = []
    if mode is not None and p["terminated"] and p["opt_converged"] and p["n_imag_lt_m25"] == 1:
        for tag, sgn in (("ep_plus", +0.35), ("ep_minus", -0.35)):
            _, ep_c, _ = run_orca(
                work_dir / tag, syms, c_ts + sgn * mode, "XTB2 ALPB(Toluene) Opt",
                extra="%geom MaxIter 80 end", force_serial=True,
            )
            cls = classify_germacrene(ep_c)
            endpoints.append({"tag": tag, "state_key": state_key_from_cls(cls), "ring": cls["ring"], "iso_bit": cls["iso_bit"]})
    return {
        "coords": c_ts,
        "terminated": p["terminated"],
        "opt_converged": p["opt_converged"],
        "n_imag_lt_m25": p["n_imag_lt_m25"],
        "lowest_freq_cm1": p["lowest_freq_cm1"],
        "e_xtb_solv_eh": p["e_eh"],
        "g_xtb_solv_eh": p["g_eh"],
        "g_corr_xtb_eh": g_corr,
        "endpoints": endpoints,
    }


def run_xtb2_cope_ts(work_dir: Path, syms: list[str], seed_c: np.ndarray) -> dict:
    """Pure surrogate XTB2 constrained Cope opt -> XTB2 ALPB(Toluene) OptTS Freq -> XTB2 endpoints."""
    work_dir.mkdir(parents=True, exist_ok=True)
    xc1 = "$constrain\n  force constant=1.0\n  distance: 1,6,2.45\n  distance: 3,4,1.90\n$end\n"
    c1 = xtb_constrained_opt(syms, seed_c, xc1)
    xc2 = "$constrain\n  force constant=1.5\n  distance: 1,6,2.15\n  distance: 3,4,2.15\n$end\n"
    c2 = xtb_constrained_opt(syms, c1, xc2)
    con_extra = "%geom Constraints { B 0 5 2.15 C } { B 2 3 2.15 C } end MaxIter 50 end\n"
    _, c_con, _ = run_orca(
        work_dir / "con_opt", syms, c2, "XTB2 ALPB(Toluene) Opt", extra=con_extra, force_serial=True,
    )
    ts_extra = "%geom Calc_Hess true Recalc_Hess 8 TS_Mode { B 0 5 } end Trust 0.08 MaxIter 100 end\n"
    log_ts, c_ts, _ = run_orca(
        work_dir / "xtb2_ts", syms, c_con, "XTB2 ALPB(Toluene) OptTS Freq", extra=ts_extra, force_serial=True,
    )
    p = parse_orca(log_ts)
    g_corr = (p["g_eh"] - p["e_eh"]) if (p.get("g_eh") is not None and p.get("e_eh") is not None) else None
    mode = extract_imag_mode(log_ts, len(syms))
    endpoints = []
    if mode is not None and p["terminated"] and p["opt_converged"] and p["n_imag_lt_m25"] == 1:
        for tag, sgn in (("ep_plus", +0.35), ("ep_minus", -0.35)):
            _, ep_c, _ = run_orca(
                work_dir / tag, syms, c_ts + sgn * mode, "XTB2 ALPB(Toluene) Opt",
                extra="%geom MaxIter 80 end", force_serial=True,
            )
            e05 = round(float(np.linalg.norm(ep_c[0] - ep_c[5])), 3)
            e23 = round(float(np.linalg.norm(ep_c[2] - ep_c[3])), 3)
            kind = "elemene" if (e05 < 1.75 and e23 > 2.5) else ("germacrene" if (e23 < 1.75 and e05 > 2.5) else "other")
            rec = {"tag": tag, "kind": kind, "r05_A": e05, "r23_A": e23}
            if kind == "germacrene":
                cls = classify_germacrene(ep_c)
                rec["state_key"] = state_key_from_cls(cls)
                rec["ring"] = cls["ring"]
            endpoints.append(rec)
    return {
        "coords": c_ts,
        "terminated": p["terminated"],
        "opt_converged": p["opt_converged"],
        "n_imag_lt_m25": p["n_imag_lt_m25"],
        "lowest_freq_cm1": p["lowest_freq_cm1"],
        "e_xtb_solv_eh": p["e_eh"],
        "g_xtb_solv_eh": p["g_eh"],
        "g_corr_xtb_eh": g_corr,
        "endpoints": endpoints,
    }


def score_batch_mace_and_alpb(structures: dict[str, np.ndarray], syms: list[str], wdir: Path) -> dict[str, dict]:
    payload_path = wdir / "mace_batch_in.json"
    out_path = wdir / "mace_batch_out.json"
    payload = {"symbols": syms, "geoms": {k: v.tolist() for k, v in structures.items()}}
    payload_path.write_text(json.dumps(payload))
    helper = (
        "import json, os, torch, numpy as np\n"
        "from ase import Atoms\n"
        "from mace.calculators import MACECalculator\n"
        "os.environ['TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD'] = '1'\n"
        "torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK', '20')))\n"
        "EV_TO_EH = 1.0 / 27.211386245988\n"
        f"d = json.loads(open({str(payload_path)!r}).read())\n"
        f"calc = MACECalculator(model_paths={str(MODEL_PATH)!r}, device='cpu', default_dtype='float64')\n"
        "out = {}\n"
        "for k, c in d['geoms'].items():\n"
        "    at = Atoms(symbols=d['symbols'], positions=np.array(c))\n"
        "    at.info['charge'] = 0; at.info['spin'] = 1\n"
        "    at.calc = calc\n"
        "    out[k] = float(at.get_potential_energy()) * EV_TO_EH\n"
        f"open({str(out_path)!r}, 'w').write(json.dumps(out, indent=2))\n"
    )
    subprocess.run([MACE_PY, "-c", helper], check=True)
    e_mace = json.loads(out_path.read_text())
    res = {}
    for k, c in structures.items():
        eg = xtb_sp(syms, c, charge=0, solvent=None)
        es = xtb_sp(syms, c, charge=0, solvent="toluene")
        if eg is None or es is None:
            raise RuntimeError(f"GFN2-xTB SP failed for {k}")
        res[k] = {
            "e_mace_eh": e_mace[k],
            "e_xtb_gas_eh": eg,
            "e_xtb_tol_eh": es,
            "dg_alpb_eh": es - eg,
        }
    return res


def run_dft_conformer(wdir: Path, syms: list[str], init_c: np.ndarray) -> dict:
    t0 = time.perf_counter()
    wdir.mkdir(parents=True, exist_ok=True)
    log_opt, c_opt, _ = run_orca(wdir / "wb97x3c", syms, init_c, "wB97X-3c TightSCF Opt Freq", extra="%geom MaxIter 120 end")
    p = parse_orca(log_opt)
    freqs = parse_all_freqs(log_opt)
    sp = _run_sp_and_xtb(wdir, syms, c_opt, p, "Toluene", "toluene", "tol")
    qc_ok = bool(p["terminated"] and p["opt_converged"] and p["n_imag_lt_m25"] == 0 and sp["g_wb97mv_tol_eh"] is not None)
    return {
        "wall_sec": round(time.perf_counter() - t0, 2),
        "qc_ok": qc_ok,
        "terminated": p["terminated"],
        "opt_converged": p["opt_converged"],
        "n_imag_lt_m25": p["n_imag_lt_m25"],
        "lowest_freq_cm1": min(freqs) if freqs else None,
        "g_wb97mv_tol_eh": sp["g_wb97mv_tol_eh"],
        "g_wb97mv_eh": sp["g_wb97mv_eh"],
        "state_key": state_key_from_cls(classify_germacrene(c_opt)),
        "coords": c_opt.tolist(),
    }


def run_dft_ts_from_xtb(wdir: Path, syms: list[str], xtb_c: np.ndarray, is_exit: bool) -> dict:
    t0 = time.perf_counter()
    wdir.mkdir(parents=True, exist_ok=True)
    ts_mode = "  TS_Mode { B 0 5 } end\n" if is_exit else ""
    ts_extra = (
        "%geom\n"
        "  Calc_Hess true\n"
        "  Recalc_Hess 8\n"
        f"{ts_mode}"
        "  Trust 0.08\n"
        "  MaxIter 110\n"
        "end\n"
    )
    log_ts, c_ts, _ = run_orca(wdir / "wb97x3c", syms, xtb_c, "wB97X-3c TightSCF OptTS Freq", extra=ts_extra)
    p = parse_orca(log_ts)
    freqs = parse_all_freqs(log_ts)
    mode = extract_imag_mode(log_ts, len(syms))
    endpoints = []
    ep_ok = False
    if mode is not None and p["terminated"] and p["opt_converged"] and p["n_imag_lt_m25"] == 1:
        for tag, sgn in (("ep_plus", +0.30), ("ep_minus", -0.30)):
            le, ep_c, _ = run_orca(wdir / tag, syms, c_ts + sgn * mode, "wB97X-3c Opt", extra="%geom MaxIter 70 end")
            pe = parse_orca(le)
            if is_exit:
                e05 = round(float(np.linalg.norm(ep_c[0] - ep_c[5])), 3)
                e23 = round(float(np.linalg.norm(ep_c[2] - ep_c[3])), 3)
                kind = "elemene" if (e05 < 1.75 and e23 > 2.5) else ("germacrene" if (e23 < 1.75 and e05 > 2.5) else "other")
                rec = {"tag": tag, "terminated": pe["terminated"], "opt_converged": pe["opt_converged"],
                       "kind": kind, "r05_A": e05, "r23_A": e23}
                if kind == "germacrene":
                    cls = classify_germacrene(ep_c)
                    rec["state_key"] = state_key_from_cls(cls)
                    rec["ring"] = cls["ring"]
                endpoints.append(rec)
            else:
                cls = classify_germacrene(ep_c)
                endpoints.append({
                    "tag": tag, "terminated": pe["terminated"], "opt_converged": pe["opt_converged"],
                    "state_key": state_key_from_cls(cls), "ring": cls["ring"], "iso_bit": cls["iso_bit"],
                })
        if is_exit:
            kinds = {e["kind"] for e in endpoints}
            ep_ok = ("elemene" in kinds and "germacrene" in kinds)
        else:
            st_set = {e["state_key"] for e in endpoints}
            ep_ok = (len(st_set) == 2)
    sp = _run_sp_and_xtb(wdir, syms, c_ts, p, "Toluene", "toluene", "tol")
    qc_ok = bool(p["terminated"] and p["opt_converged"] and p["n_imag_lt_m25"] == 1 and ep_ok and sp["g_wb97mv_tol_eh"] is not None)
    return {
        "wall_sec": round(time.perf_counter() - t0, 2),
        "qc_ok": qc_ok,
        "terminated": p["terminated"],
        "opt_converged": p["opt_converged"],
        "n_imag_lt_m25": p["n_imag_lt_m25"],
        "lowest_freq_cm1": min(freqs) if freqs else None,
        "g_wb97mv_tol_eh": sp["g_wb97mv_tol_eh"],
        "g_wb97mv_eh": sp["g_wb97mv_eh"],
        "endpoints": endpoints,
        "coords": c_ts.tolist(),
    }


def run_blind_adaptive(run_id: str) -> None:
    t_total_start = time.perf_counter()
    pilot_dir = ROOT / "real_systems" / f"germacrene_pilot_{run_id}"
    pilot_dir.mkdir(parents=True, exist_ok=True)
    out_json = ROOT / "results" / "real_systems" / "germacrene_prospective_pilot_frozen.json"
    syms = list(GERM_SYMBOLS)

    print(f"=== PHASE 1: Pure Surrogate Germacrene A Network (run_id={run_id}, ZERO DFT) ===", flush=True)
    t_p1_start = time.perf_counter()

    # 1A: 8 conformers via GFN2-xTB --ohess --alpb toluene
    ring_specs = [("UU", True, True), ("UD", True, False), ("DU", False, True), ("DD", False, False)]
    conf_inits = {}
    for rtag, m1, m5 in ring_specs:
        for b_iso, ang in ((0, 70.0), (1, -110.0)):
            conf_inits[f"{rtag}_iso{b_iso}"] = build_germacrene_conformer(m1, m5, ang)

    xtb_confs = {}
    with ThreadPoolExecutor(max_workers=8) as pool:
        futs = {pool.submit(run_xtb_ohess, pilot_dir / "xtb_confs" / k, syms, c): k for k, c in conf_inits.items()}
        for fut in as_completed(futs):
            k = futs[fut]
            xtb_confs[k] = fut.result()
            print(f"  [xTB CONF] {k}: ok={xtb_confs[k]['ok']} -> {xtb_confs[k].get('state_key')} imag={xtb_confs[k].get('n_imag_lt_m25')}", flush=True)

    # Deduplicate surrogate states by state_key (keep lowest xTB free energy per state_key)
    surr_states = {}
    for k, rec in xtb_confs.items():
        if not rec["ok"]:
            continue
        sk = rec["state_key"]
        if sk not in surr_states or rec["g_xtb_solv_eh"] < surr_states[sk]["g_xtb_solv_eh"]:
            surr_states[sk] = rec

    # Pick lowest-energy representative per macrocycle ring
    ring_rep = {}
    for rtag in ("UU", "UD", "DU", "DD"):
        cands = [(v["g_xtb_solv_eh"], sk, v) for sk, v in surr_states.items() if v["cls"]["ring"] == rtag]
        cands.sort(key=lambda x: x[0])
        if cands:
            ring_rep[rtag] = (cands[0][1], cands[0][2]["coords"])

    # 1B: 8 exchange TS candidates + 4 Cope exit TS candidates purely at XTB2 level
    # Match identical isopropenyl rotamer (iso0 <-> iso0) on macrocycle ring flips so NEB flips one degree of freedom
    edge_jobs = []
    for u_ring, v_ring in (("UU", "UD"), ("UU", "DU"), ("UD", "DD"), ("DU", "DD")):
        ku, kv = f"{u_ring}_iso0", f"{v_ring}_iso0"
        if ku in surr_states and kv in surr_states:
            edge_jobs.append((f"FLIP_{u_ring}_to_{v_ring}", surr_states[ku]["coords"], surr_states[kv]["coords"]))
        elif u_ring in ring_rep and v_ring in ring_rep:
            edge_jobs.append((f"FLIP_{u_ring}_to_{v_ring}", ring_rep[u_ring][1], ring_rep[v_ring][1]))
    for rtag in ("UU", "UD", "DU", "DD"):
        k0, k1 = f"{rtag}_iso0", f"{rtag}_iso1"
        if k0 in surr_states and k1 in surr_states:
            edge_jobs.append((f"ISO_{rtag}_0_to_1", surr_states[k0]["coords"], surr_states[k1]["coords"]))

    xtb_edges = {}
    xtb_exits = {}
    with ThreadPoolExecutor(max_workers=12) as pool:
        efuts = {pool.submit(run_xtb2_neb_and_ts, pilot_dir / "xtb_edges" / lbl, syms, cu, cv): ("edge", lbl)
                 for lbl, cu, cv in edge_jobs}
        xfuts = {pool.submit(run_xtb2_cope_ts, pilot_dir / "xtb_exits" / f"COPE_{rtag}", syms, c): ("exit", f"COPE_{rtag}")
                 for rtag, (_, c) in ring_rep.items()}
        for fut in as_completed({**efuts, **xfuts}):
            kind, lbl = efuts[fut] if fut in efuts else xfuts[fut]
            res = fut.result()
            if kind == "edge":
                xtb_edges[lbl] = res
            else:
                xtb_exits[lbl] = res
            print(f"  [xTB {kind.upper()}] {lbl}: conv={res['opt_converged']} imag={res['n_imag_lt_m25']} ({res['lowest_freq_cm1']}) eps={res['endpoints']}", flush=True)

    # 1C: Batch MACE-OMol (float64) + GFN2-xTB ALPB solvation on ALL Phase 1 geometries
    all_geoms = {f"conf::{k}": v["coords"] for k, v in surr_states.items()}
    for lbl, r in xtb_edges.items():
        if r["opt_converged"] and r["n_imag_lt_m25"] == 1 and r["g_corr_xtb_eh"] is not None:
            all_geoms[f"edge::{lbl}"] = r["coords"]
    for lbl, r in xtb_exits.items():
        if r["opt_converged"] and r["n_imag_lt_m25"] == 1 and r["g_corr_xtb_eh"] is not None:
            all_geoms[f"exit::{lbl}"] = r["coords"]

    scores = score_batch_mace_and_alpb(all_geoms, syms, pilot_dir)

    # Compute surrogate absolute G_surr = E_MACE + dG_ALPB + G_corr_xTB
    conf_g_surr = {}
    for sk, r in surr_states.items():
        sc = scores[f"conf::{sk}"]
        conf_g_surr[sk] = sc["e_mace_eh"] + sc["dg_alpb_eh"] + r["g_corr_xtb_eh"]
    ref_conf_key = min(conf_g_surr, key=lambda k: conf_g_surr[k])
    g0_surr = conf_g_surr[ref_conf_key]

    # Assemble surrogate edges (verified distinct endpoints, keep lowest G_surr per undirected pair)
    best_pair = {}
    for lbl, r in sorted(xtb_edges.items()):
        if f"edge::{lbl}" not in scores or len(r["endpoints"]) != 2:
            continue
        u, v = r["endpoints"][0]["state_key"], r["endpoints"][1]["state_key"]
        if u == v or u not in surr_states or v not in surr_states:
            continue
        sc = scores[f"edge::{lbl}"]
        g_rel = (sc["e_mace_eh"] + sc["dg_alpb_eh"] + r["g_corr_xtb_eh"] - g0_surr) * HARTREE_TO_KCAL
        pair = tuple(sorted((u, v)))
        if pair not in best_pair or g_rel < best_pair[pair]["g_surr_kcal"]:
            best_pair[pair] = {"label": lbl, "u": pair[0], "v": pair[1], "g_surr_kcal": g_rel, "coords": r["coords"].tolist()}
    surr_edges = sorted(best_pair.values(), key=lambda x: x["label"])

    # Assemble surrogate exits (verified germacrene reactant + elemene product)
    surr_exits = []
    for lbl, r in sorted(xtb_exits.items()):
        if f"exit::{lbl}" not in scores or len(r["endpoints"]) != 2:
            continue
        react_eps = [e for e in r["endpoints"] if e["kind"] == "germacrene"]
        prod_eps = [e for e in r["endpoints"] if e["kind"] == "elemene"]
        if len(react_eps) != 1 or len(prod_eps) != 1:
            continue
        src = react_eps[0]["state_key"]
        if src not in surr_states:
            continue
        sc = scores[f"exit::{lbl}"]
        g_rel = (sc["e_mace_eh"] + sc["dg_alpb_eh"] + r["g_corr_xtb_eh"] - g0_surr) * HARTREE_TO_KCAL
        surr_exits.append({
            "label": lbl,
            "source": src,
            "source_ring": react_eps[0]["ring"],
            "is_target": (lbl == "COPE_UU"),
            "g_surr_kcal": g_rel,
            "coords": r["coords"].tolist(),
        })

    # Restrict to absorbing-connected states (components with >=1 exit)
    adj = {sk: set() for sk in surr_states}
    for e in surr_edges:
        adj[e["u"]].add(e["v"]); adj[e["v"]].add(e["u"])
    exit_states = {x["source"] for x in surr_exits}
    absorbing = set()
    visited = set()
    for sk in sorted(surr_states):
        if sk in visited:
            continue
        comp = set()
        stack = [sk]
        while stack:
            cur = stack.pop()
            if cur in comp:
                continue
            comp.add(cur); visited.add(cur)
            stack.extend(adj[cur] - comp)
        if comp & exit_states:
            absorbing |= comp

    state_labels = sorted(absorbing)
    surr_edges = [e for e in surr_edges if e["u"] in absorbing and e["v"] in absorbing]
    surr_exits = [x for x in surr_exits if x["source"] in absorbing]
    s_idx = {sk: i for i, sk in enumerate(state_labels)}

    # Initial distribution p0: uniform over active DD states (DD_init)
    dd_mask = np.array([1.0 if sk.startswith("DD_") else 0.0 for sk in state_labels], dtype=float)
    assert dd_mask.sum() > 0, f"No DD states in absorbing set: {state_labels}"
    p0 = dd_mask / dd_mask.sum()

    t_p1_sec = time.perf_counter() - t_p1_start
    print(f"=== PHASE 1 COMPLETE in {t_p1_sec:.2f}s: {len(state_labels)} states, {len(surr_edges)} edges, {len(surr_exits)} exits, ref_conf={ref_conf_key} ===", flush=True)

    # Save frozen Phase 1 snapshot immediately (so exhaustive_same_pool can use the EXACT same pool!)
    protocol_record = {
        "run_id": run_id,
        "system": "germacrene",
        "protocol": "frozen_rule_blind_prospective_xtb_mace_alpb_orca611_20core",
        "frozen_config": {
            "loso_delta_ex_kcal": FROZEN_DELTA_EX_KCAL,
            "loso_delta_exit_kcal": FROZEN_DELTA_EXIT_KCAL,
            "inflation_rule": "if abs(g_dft - g_surr) > delta_kind: delta_kind = round(1.15 * abs(g_dft - g_surr), 3)",
            "tol": FROZEN_TOL,
            "seed": FROZEN_SEED,
            "p0_mode": "DD_init_uniform",
            "target_exit": "COPE_UU",
        },
        "ref_conf_key": ref_conf_key,
        "ref_conf_xtb_coords": surr_states[ref_conf_key]["coords"].tolist(),
        "state_labels": state_labels,
        "p0": p0.tolist(),
        "surrogate_edges": surr_edges,
        "surrogate_exits": surr_exits,
        "phase1_sec": round(t_p1_sec, 2),
        "dft_ref_conf": None,
        "dft_queries": [],
        "failed_queries": [],
        "adaptive_inflation_events": [],
        "trace": [],
    }
    atomic_write_json(out_json, protocol_record)

    # === PHASE 2: Frozen-Rule Online Adaptive KinBound Loop ===
    print("=== PHASE 2: Frozen-Rule Online Adaptive KinBound Refinement ===", flush=True)
    g_ex_cur = np.array([e["g_surr_kcal"] for e in surr_edges], dtype=float)
    g_exit_cur = np.array([x["g_surr_kcal"] for x in surr_exits], dtype=float)
    delta_ex_cur = FROZEN_DELTA_EX_KCAL
    delta_exit_cur = FROZEN_DELTA_EXIT_KCAL
    refined_edges: set[int] = set()
    refined_exits: set[int] = set()
    failed_params: set[tuple[str, int]] = set()
    ref_conf_dft = None

    def make_net(ge: np.ndarray, gx: np.ndarray) -> ConformerNetwork:
        return ConformerNetwork(
            n_states=len(state_labels),
            p0=p0,
            edges=tuple(ExchangeEdge(s_idx[e["u"]], s_idx[e["v"]], float(ge[i]), e["label"]) for i, e in enumerate(surr_edges)),
            exits=tuple(ChemicalExit(s_idx[x["source"]], float(gx[i]), bool(x["is_target"]), x["label"]) for i, x in enumerate(surr_exits)),
            state_labels=tuple(state_labels),
        )

    for step in range(len(surr_edges) + len(surr_exits) + 1):
        net = make_net(g_ex_cur, g_exit_cur)
        q_cur = solve_network(net).q_alpha
        d_ex_vec = np.array([0.0 if i in refined_edges else delta_ex_cur for i in range(len(surr_edges))], dtype=float)
        d_exit_vec = np.array([0.0 if i in refined_exits else delta_exit_cur for i in range(len(surr_exits))], dtype=float)
        bnd = box_uncertainty_bound(
            net,
            g_ex_cur - d_ex_vec, g_ex_cur + d_ex_vec,
            exit_lower=g_exit_cur - d_exit_vec, exit_upper=g_exit_cur + d_exit_vec,
            exact_threshold=10, max_bnb_nodes=300, seed=FROZEN_SEED, target_width=FROZEN_TOL,
        )
        tol_met = bool(bnd.certified and bnd.outer_width <= FROZEN_TOL)
        step_rec = {
            "step": step,
            "q_target_pct": round(100.0 * q_cur, 6),
            "q_min_outer_pct": round(100.0 * bnd.q_min_outer, 6),
            "q_max_outer_pct": round(100.0 * bnd.q_max_outer, 6),
            "outer_width_pp": round(100.0 * bnd.outer_width, 6),
            "bound_valid": bool(bnd.certified),
            "tolerance_met": tol_met,
            "delta_ex_kcal": delta_ex_cur,
            "delta_exit_kcal": delta_exit_cur,
            "elapsed_total_sec": round(time.perf_counter() - t_total_start, 2),
        }
        protocol_record["trace"].append(step_rec)
        print(f"  [STEP {step}] q={step_rec['q_target_pct']:.4f}% outer=[{step_rec['q_min_outer_pct']:.4f}%, {step_rec['q_max_outer_pct']:.4f}%] W={step_rec['outer_width_pp']:.4f}pp tol_met={tol_met}", flush=True)
        atomic_write_json(out_json, protocol_record)

        if tol_met:
            break

        un_e = [i for i in range(len(surr_edges)) if i not in refined_edges and ("edge", i) not in failed_params]
        un_x = [i for i in range(len(surr_exits)) if i not in refined_exits and ("exit", i) not in failed_params]
        if not un_e and not un_x:
            break

        # Compute reference conformer DFT ONCE on demand before first TS query
        if ref_conf_dft is None:
            print(f"  [REF CONF DFT] Computing {ref_conf_key} at 20-core ORCA 6.1.1...", flush=True)
            ref_conf_dft = run_dft_conformer(pilot_dir / "dft_ref_conf", syms, surr_states[ref_conf_key]["coords"])
            protocol_record["dft_ref_conf"] = {k: v for k, v in ref_conf_dft.items() if k != "coords"}
            atomic_write_json(out_json, protocol_record)
            if not ref_conf_dft["qc_ok"]:
                raise RuntimeError(f"Reference conformer DFT QC failed: {ref_conf_dft}")

        sol_cur = solve_network(net)
        kind, idx = select_next_parameter(
            proxy_network=net,
            strategy="interval_gate",
            sol_cur=sol_cur,
            g_cur=g_ex_cur,
            lo=g_ex_cur - d_ex_vec,
            hi=g_ex_cur + d_ex_vec,
            deltas=d_ex_vec,
            unrefined_edges=un_e,
            gx_cur=g_exit_cur,
            ex_lo=g_exit_cur - d_exit_vec,
            ex_hi=g_exit_cur + d_exit_vec,
            ex_deltas=d_exit_vec,
            unrefined_exits=un_x,
            e_cost=np.ones(len(surr_edges), dtype=float),
            x_cost=np.ones(len(surr_exits), dtype=float),
            tol=FROZEN_TOL,
            box=bnd,
        )
        if kind == "edge":
            item = surr_edges[idx]
            lbl = item["label"]
            g_surr = float(item["g_surr_kcal"])
            print(f"  [QUERY {step+1}] EDGE {lbl} (g_surr={g_surr:.2f} kcal/mol)...", flush=True)
            dft = run_dft_ts_from_xtb(pilot_dir / "dft_queries" / lbl, syms, np.asarray(item["coords"], dtype=float), is_exit=False)
        else:
            item = surr_exits[idx]
            lbl = item["label"]
            g_surr = float(item["g_surr_kcal"])
            print(f"  [QUERY {step+1}] EXIT {lbl} (g_surr={g_surr:.2f} kcal/mol)...", flush=True)
            dft = run_dft_ts_from_xtb(pilot_dir / "dft_queries" / lbl, syms, np.asarray(item["coords"], dtype=float), is_exit=True)

        if not dft["qc_ok"]:
            print(f"  [QUERY {step+1} FAILED QC] {lbl} (wall={dft['wall_sec']}s) — NOT locking parameter!", flush=True)
            failed_params.add((kind, idx))
            protocol_record["failed_queries"].append({
                "step": step + 1, "kind": kind, "label": lbl,
                **{k: v for k, v in dft.items() if k != "coords"},
            })
            atomic_write_json(out_json, protocol_record)
            continue

        g_dft = (dft["g_wb97mv_tol_eh"] - ref_conf_dft["g_wb97mv_tol_eh"]) * HARTREE_TO_KCAL
        res_abs = abs(g_dft - g_surr)
        print(f"  [QUERY {step+1} QC PASS] {lbl}: g_surr={g_surr:.3f} -> g_dft={g_dft:.3f} (|r|={res_abs:.3f} kcal/mol, wall={dft['wall_sec']}s)", flush=True)

        protocol_record["dft_queries"].append({
            "step": step + 1, "kind": kind, "label": lbl,
            "g_surr_kcal": round(g_surr, 4), "g_dft_kcal": round(g_dft, 4),
            "abs_residual_kcal": round(res_abs, 4),
            **{k: v for k, v in dft.items() if k != "coords"},
        })

        if kind == "edge":
            g_ex_cur[idx] = g_dft
            refined_edges.add(idx)
            if res_abs > delta_ex_cur:
                old_d = delta_ex_cur
                delta_ex_cur = round(FROZEN_INFLATION_FACTOR * res_abs, 3)
                protocol_record["adaptive_inflation_events"].append({
                    "after_step": step + 1, "kind": "edge", "label": lbl,
                    "abs_residual_kcal": round(res_abs, 4), "old_delta": old_d, "new_delta": delta_ex_cur,
                })
                print(f"  [ADAPTIVE INFLATE] delta_ex: {old_d} -> {delta_ex_cur} kcal/mol", flush=True)
        else:
            g_exit_cur[idx] = g_dft
            refined_exits.add(idx)
            if res_abs > delta_exit_cur:
                old_d = delta_exit_cur
                delta_exit_cur = round(FROZEN_INFLATION_FACTOR * res_abs, 3)
                protocol_record["adaptive_inflation_events"].append({
                    "after_step": step + 1, "kind": "exit", "label": lbl,
                    "abs_residual_kcal": round(res_abs, 4), "old_delta": old_d, "new_delta": delta_exit_cur,
                })
                print(f"  [ADAPTIVE INFLATE] delta_exit: {old_d} -> {delta_exit_cur} kcal/mol", flush=True)
        atomic_write_json(out_json, protocol_record)

    t_total_sec = time.perf_counter() - t_total_start
    protocol_record["timing_sec_20core"] = {
        "phase1_surrogate_sec": round(t_p1_sec, 2),
        "phase2_ref_conf_dft_sec": ref_conf_dft["wall_sec"] if ref_conf_dft else 0.0,
        "phase2_queried_ts_dft_sec": round(sum(q["wall_sec"] for q in protocol_record["dft_queries"]), 2),
        "phase2_failed_ts_dft_sec": round(sum(q["wall_sec"] for q in protocol_record["failed_queries"]), 2),
        "continuous_end_to_end_wall_sec": round(t_total_sec, 2),
        "continuous_end_to_end_wall_hours": round(t_total_sec / 3600.0, 4),
    }
    protocol_record["n_dft_ts_queried"] = len(protocol_record["dft_queries"])
    protocol_record["n_dft_ts_failed"] = len(protocol_record["failed_queries"])
    protocol_record["final"] = protocol_record["trace"][-1]
    atomic_write_json(out_json, protocol_record)
    print(f"\n=== GERMACRENE FROZEN BLIND PILOT COMPLETE in {t_total_sec/3600.0:.3f} h -> {out_json} ===", flush=True)


def run_exhaustive_same_pool(pilot_json: Path, only_label: str = "") -> None:
    """Evaluate remaining unqueried TSs from the EXACT same Phase 1 xTB pool at identical 20-core ORCA 6.1.1."""
    rec = json.loads(pilot_json.read_text())
    run_id = rec["run_id"]
    pilot_dir = ROOT / "real_systems" / f"germacrene_pilot_{run_id}"
    syms = list(GERM_SYMBOLS)
    ref_g = rec["dft_ref_conf"]["g_wb97mv_tol_eh"]
    already = {q["label"] for q in rec["dft_queries"]}

    out_dir = pilot_dir / "same_pool_exhaustive"
    out_dir.mkdir(parents=True, exist_ok=True)

    tasks = [("edge", e) for e in rec["surrogate_edges"]] + [("exit", x) for x in rec["surrogate_exits"]]
    for kind, item in tasks:
        lbl = item["label"]
        if lbl in already:
            continue
        if only_label and lbl != only_label:
            continue
        print(f"=== EXHAUSTIVE SAME-POOL DFT: {kind.upper()} {lbl} ===", flush=True)
        dft = run_dft_ts_from_xtb(out_dir / lbl, syms, np.asarray(item["coords"], dtype=float), is_exit=(kind == "exit"))
        g_dft = (dft["g_wb97mv_tol_eh"] - ref_g) * HARTREE_TO_KCAL if dft["g_wb97mv_tol_eh"] is not None else None
        out_item = {
            "kind": kind, "label": lbl,
            "g_surr_kcal": round(float(item["g_surr_kcal"]), 4),
            "g_dft_kcal": round(g_dft, 4) if g_dft is not None else None,
            **{k: v for k, v in dft.items() if k != "coords"},
        }
        atomic_write_json(out_dir / f"{lbl}.json", out_item)
        print(f"  DONE {lbl}: qc_ok={dft['qc_ok']} g_dft={out_item['g_dft_kcal']} wall={dft['wall_sec']}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["blind_adaptive", "exhaustive_same_pool"], default="blind_adaptive")
    ap.add_argument("--run-id", default=time.strftime("r%Y%m%d_%H%M%S"))
    ap.add_argument("--pilot-json", default=str(ROOT / "results" / "real_systems" / "germacrene_prospective_pilot_frozen.json"))
    ap.add_argument("--only-label", default="")
    args = ap.parse_args()
    if args.mode == "blind_adaptive":
        run_blind_adaptive(args.run_id)
    else:
        run_exhaustive_same_pool(Path(args.pilot_json), only_label=args.only_label)


if __name__ == "__main__":
    main()
