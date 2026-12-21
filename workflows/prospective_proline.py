"""Strictly Pre-Registered Frozen-Rule End-to-End Blind Prospective KinBound Pilot
on 35-Atom L-Proline Enamine Michael Addition in DMSO (Option 2B).

Pre-registered BEFORE Phase 1 execution in results/real_systems/preregistered_blind_pilots_w6.json:
  - ZERO prior DFT geometries or energies used in Phase 1.
  - Phase 1 builds all 8 enamine conformers, (E)-1-nitroprop-1-ene monomer, all 12 exchange TS
    guesses (4 EZ + 4 CN + 4 COOH via XTB2 constrained dihedral opt + Hessian), and all 8
    bimolecular 35-atom Michael C-C exit TS guesses (4 core conformers x 2 faces via XTB2
    constrained C6-C24 opt + Hessian) purely at GFN2-xTB(ALPB=DMSO), then scores every geometry
    with MACE-omol-0-extra-large-1024(float64) + dG_ALPB(DMSO) + G_corr_xTB(DMSO) - 1.894.
  - Phase 2 runs strictly frozen-rule KinBound:
      loso_delta_ex_kcal = 2.00, loso_delta_exit_kcal = 4.21,
      inflation rule: if |G_DFT - G_surr| > delta_kind: delta_kind = round(1.15 * |G_DFT - G_surr|, 3),
      tol = 0.02, seed = 0, p0 = Z_init_uniform (b0=1 conformers), target = syn.
  - Mode `--only-task <label>` completes remaining unqueried Phase-1 xTB candidates in parallel
    at identical 20-core ORCA 6.1.1 settings for exact same-pool DFT ground truth and exact 5-way
    prospective workflow comparison (Exhaustive DFT vs Surrogate-only vs Local-Adjoint vs Morris vs KinBound).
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
from qc_pph3_lu_1b import mace_batch_score, xtb_ohess
from qc_pph3_lu_orca import HARTREE_TO_KCAL, XTB_BIN, read_xyz, run_xtb_sp, write_xyz, xtb_constrained_opt
from qc_proline_orca import (
    ENAMINE_DIH,
    ENAMINE_SYMBOLS,
    NITROPROPENE_SYMBOLS,
    build_enamine,
    build_nitropropene,
    classify_enamine,
    classify_michael_diast,
    place_nitropropene_for_attack,
)
from repair_43_tasks import extract_imag_mode, parse_orca, run_orca
from repair_wave3_neb import _run_sp_and_xtb
from solver import (
    ChemicalExit,
    ConformerNetwork,
    ExchangeEdge,
    box_uncertainty_bound,
    select_next_parameter,
    solve_network,
)

STD_SHIFT_1M = 1.894
ALL_SYMS = ENAMINE_SYMBOLS + NITROPROPENE_SYMBOLS


def place_nitropropene_for_diast(
    enamine_coords: np.ndarray,
    nitro_coords: np.ndarray,
    face_sign: float,
    target_diast: str,
    r_cc: float = 2.15,
) -> np.ndarray:
    """Place (E)-beta-nitropropene C0(beta) at distance r_cc above (+1) or below (-1)
    the enamine C6(beta) pi-face, filtering strictly for the requested syn/anti diastereomer."""
    atk_idx = 6
    atk_pt = enamine_coords[atk_idx]
    v1 = enamine_coords[5] - enamine_coords[6]
    v2 = enamine_coords[7] - enamine_coords[6]
    n_hat = np.cross(v1, v2)
    n_hat /= np.linalg.norm(n_hat)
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
                cand = np.vstack([enamine_coords, m_pos])
                if classify_michael_diast(cand) != target_diast:
                    continue
                dmat = np.linalg.norm(enamine_coords[:, None, :] - m_pos[None, :, :], axis=-1)
                dmat[atk_idx, 0] = 99.0
                md = float(dmat.min())
                if md < 1.45:
                    continue
                d_hb = min(
                    float(np.linalg.norm(m_pos[3] - enamine_coords[23])),
                    float(np.linalg.norm(m_pos[4] - enamine_coords[23])),
                )
                score = md - (0.12 * abs(d_hb - 2.3) if face_sign > 0 else 0.0)
                if score > best_score:
                    best_score = score
                    best_comb = cand
    if best_comb is None:
        # Fallback without min-distance cutoff
        best_md = -1.0
        for az_deg in range(0, 360, 15):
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
                cand = np.vstack([enamine_coords, m_pos])
                if classify_michael_diast(cand) != target_diast:
                    continue
                dmat = np.linalg.norm(enamine_coords[:, None, :] - m_pos[None, :, :], axis=-1)
                dmat[atk_idx, 0] = 99.0
                md = float(dmat.min())
                if md > best_md:
                    best_md = md
                    best_comb = cand
    return best_comb


def _xtb_bhess_dmso(symbols: list[str], coords: np.ndarray) -> dict:
    tmp_root = Path("/tmp/kinbound_pro_pilot_xtb")
    tmp_root.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "OMP_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    with tempfile.TemporaryDirectory(dir=tmp_root) as td:
        tdir = Path(td)
        write_xyz(tdir / "mol.xyz", symbols, coords)
        r = subprocess.run([XTB_BIN, "mol.xyz", "--gfn", "2", "--hess", "--alpb", "dmso"], cwd=tdir, capture_output=True, text=True, env=env, check=False)
        out = r.stdout + "\n" + r.stderr
        m_e = re.findall(r"TOTAL ENERGY\s+(-?\d+\.\d+)\s+Eh", out)
        m_g = re.findall(r"TOTAL FREE ENERGY\s+(-?\d+\.\d+)\s+Eh", out)
        e_solv = float(m_e[-1]) if m_e else run_xtb_sp(symbols, coords, "dmso")
        g_solv = float(m_g[-1]) if m_g else None
        e_gas = run_xtb_sp(symbols, coords, None)
        return {
            "e_xtb_dmso_eh": e_solv,
            "g_xtb_dmso_eh": g_solv,
            "g_corr_xtb_eh": (g_solv - e_solv) if (g_solv is not None and e_solv is not None) else 0.0,
            "e_xtb_gas_eh": e_gas,
        }


def _orca_min_dmso(work: Path, tag: str, symbols: list[str], coords: np.ndarray) -> dict:
    t0 = time.perf_counter()
    work.mkdir(parents=True, exist_ok=True)
    log, c_opt, _ = run_orca(
        work / "opt", symbols, coords, "wB97X-3c Opt Freq CPCM(DMSO)",
        extra="%geom MaxIter 180 end",
    )
    p = parse_orca(log)
    sp = _run_sp_and_xtb(work, symbols, c_opt, p, "DMSO", "dmso", "dmso")
    g_corr = (p["g_eh"] - p["e_eh"]) if (p["g_eh"] is not None and p["e_eh"] is not None) else None
    g_dmso = sp.get("g_wb97mv_dmso_eh")
    return {
        "tag": tag,
        "terminated": p["terminated"],
        "opt_converged": p["opt_converged"],
        "n_imag_lt_m25": p["n_imag_lt_m25"],
        "lowest_freq_cm1": p["lowest_freq_cm1"],
        "g_corr_eh": g_corr,
        **sp,
        "g_wb97mv_dmso_eh": g_dmso,
        "coords": c_opt.tolist(),
        "wall_sec_20core": round(time.perf_counter() - t0, 2),
    }


def _orca_ts_dmso(work: Path, tag: str, symbols: list[str], coords_guess: np.ndarray, is_exit: bool) -> dict:
    t0 = time.perf_counter()
    work.mkdir(parents=True, exist_ok=True)
    log, c_opt, _ = run_orca(
        work / "ts", symbols, coords_guess, "wB97X-3c OptTS Freq CPCM(DMSO)",
        extra="%geom Calc_Hess true Recalc_Hess 15 MaxIter 180 Trust 0.15 end",
    )
    p = parse_orca(log)
    sp = _run_sp_and_xtb(work, symbols, c_opt, p, "DMSO", "dmso", "dmso")
    g_corr = (p["g_eh"] - p["e_eh"]) if (p["g_eh"] is not None and p["e_eh"] is not None) else None
    g_dmso = sp.get("g_wb97mv_dmso_eh")

    endpoints = []
    mode = extract_imag_mode(log, len(symbols))
    if mode is not None and p["terminated"] and p["opt_converged"] and p["n_imag_lt_m25"] == 1:
        for sgn, ename in ((+1.0, "ep_plus"), (-1.0, "ep_minus")):
            c_disp = c_opt + sgn * 0.35 * mode
            ep_log, c_ep, _ = run_orca(
                work / ename, symbols, c_disp, "wB97X-3c Opt CPCM(DMSO)",
                extra="%geom MaxIter 140 end",
            )
            ep_p = parse_orca(ep_log)
            ep_info = {
                "tag": ename,
                "terminated": ep_p["terminated"],
                "opt_converged": ep_p["opt_converged"],
                "basin": list(classify_enamine(c_ep[:24])),
            }
            if is_exit:
                ep_info["r_cc_A"] = round(float(np.linalg.norm(c_ep[6] - c_ep[24])), 3)
            endpoints.append(ep_info)

    return {
        "tag": tag,
        "terminated": p["terminated"],
        "opt_converged": p["opt_converged"],
        "n_imag_lt_m25": p["n_imag_lt_m25"],
        "lowest_freq_cm1": p["lowest_freq_cm1"],
        "g_corr_eh": g_corr,
        **sp,
        "g_wb97mv_dmso_eh": g_dmso,
        "endpoints": endpoints,
        "product_diast": classify_michael_diast(c_opt) if is_exit else None,
        "coords": c_opt.tolist(),
        "wall_sec_20core": round(time.perf_counter() - t0, 2),
    }


def run_phase1(work_dir: Path) -> dict:
    t0 = time.perf_counter()
    work_dir.mkdir(parents=True, exist_ok=True)
    confs = {}
    for b0 in (0, 1):
        for b1 in (0, 1):
            for b2 in (0, 1):
                cname = f"C_{b0}{b1}{b2}"
                aez = 180.0 if b0 == 0 else 0.0
                acn = 180.0 if b1 == 0 else 0.0
                aco = 0.0 if b2 == 0 else 180.0
                c_init = build_enamine(aez, acn, aco)
                res = xtb_ohess(ENAMINE_SYMBOLS, c_init, "dmso")
                res["basin"] = list(classify_enamine(np.array(res["coords"])))
                confs[cname] = res
                print(f"  [Phase1] conf {cname}: basin={res['basin']}", flush=True)

    nitro = xtb_ohess(NITROPROPENE_SYMBOLS, build_nitropropene(), "dmso")
    nitro_coords = np.array(nitro["coords"], dtype=float)

    # 12 exchange TS guesses
    edges = {}
    for b0 in (0, 1):
        for b1 in (0, 1):
            for b2 in (0, 1):
                for axis_idx, (axis_name, target_ang) in enumerate([("EZ", 90.0), ("CN", 90.0), ("COOH", 90.0)]):
                    bits = [b0, b1, b2]
                    if bits[axis_idx] == 1:
                        continue
                    bits2 = list(bits)
                    bits2[axis_idx] = 1
                    u = f"C_{bits[0]}{bits[1]}{bits[2]}"
                    v = f"C_{bits2[0]}{bits2[1]}{bits2[2]}"
                    lbl = f"TS_{bits[0]}{bits[1]}{bits[2]}_{bits2[0]}{bits2[1]}{bits2[2]}_{axis_name}"
                    aez = target_ang if axis_name == "EZ" else (180.0 if b0 == 0 else 0.0)
                    acn = target_ang if axis_name == "CN" else (180.0 if b1 == 0 else 0.0)
                    aco = target_ang if axis_name == "COOH" else (0.0 if b2 == 0 else 180.0)
                    c_init = build_enamine(aez, acn, aco)
                    a, b, c_i, d = ENAMINE_DIH[axis_name]
                    xctrl = (
                        "$constrain\n  force constant=1.0\n"
                        f"  dihedral: {a + 1}, {b + 1}, {c_i + 1}, {d + 1}, 90.0\n$end\n"
                    )
                    c_ts = xtb_constrained_opt(ENAMINE_SYMBOLS, c_init, xctrl)
                    h = _xtb_bhess_dmso(ENAMINE_SYMBOLS, c_ts)
                    edges[lbl] = {"label": lbl, "u": u, "v": v, "axis": axis_name, "coords": c_ts.tolist(), **h}

    # 16 bimolecular Michael exit TS guesses (4 core b0,b1 with b2=0 x 2 faces x 2 diastereomers syn/anti)
    exits = {}
    for b0 in (0, 1):
        for b1 in (0, 1):
            cname = f"C_{b0}{b1}0"
            c_en = np.array(confs[cname]["coords"], dtype=float)
            for face_sgn, fname in ((+1.0, "cooh_face"), (-1.0, "open_face")):
                for target_diast in ("syn", "anti"):
                    lbl = f"MICHAEL_{b0}{b1}0_{fname}_{target_diast}"
                    comb = place_nitropropene_for_diast(c_en, nitro_coords, face_sgn, target_diast, r_cc=2.15)
                    xctrl = "$constrain\n  force constant=1.0\n  distance: 7, 25, 2.15\n$end\n"
                    c_ts = xtb_constrained_opt(ALL_SYMS, comb, xctrl)
                    h = _xtb_bhess_dmso(ALL_SYMS, c_ts)
                    b_ts = classify_enamine(c_ts[:24])
                    diast = classify_michael_diast(c_ts)
                    exits[lbl] = {
                        "label": lbl,
                        "state": f"C_{b_ts[0]}{b_ts[1]}{b_ts[2]}",
                        "intended_state": cname,
                        "product": diast,
                        "is_target": (diast == "syn"),
                        "coords": c_ts.tolist(),
                        **h,
                    }

    # Batch MACE-OMol scoring
    items, keys = [], []
    for k, d in confs.items():
        items.append({"symbols": ENAMINE_SYMBOLS, "coords": d["coords"]})
        keys.append(("conf", k))
    items.append({"symbols": NITROPROPENE_SYMBOLS, "coords": nitro["coords"]})
    keys.append(("mono", "nitro"))
    for k, d in edges.items():
        items.append({"symbols": ENAMINE_SYMBOLS, "coords": d["coords"]})
        keys.append(("ex", k))
    for k, d in exits.items():
        items.append({"symbols": ALL_SYMS, "coords": d["coords"]})
        keys.append(("exit", k))

    mace_e = mace_batch_score(items)
    m_map = {keys[i]: mace_e[i] for i in range(len(items))}

    def _g_eh(rec: dict, em: float) -> float:
        e_solv = rec.get("e_xtb_dmso_eh", rec.get("e_xtb_tol_eh"))
        return em + (e_solv - rec["e_xtb_gas_eh"]) + rec["g_corr_xtb_eh"]

    ref_key = "C_000"
    g_ref = _g_eh(confs[ref_key], m_map[("conf", ref_key)])
    g_nitro = _g_eh(nitro, m_map[("mono", "nitro")])

    for k, d in edges.items():
        d["e_mace_eh"] = m_map[("ex", k)]
        d["g_surr_kcal"] = round((_g_eh(d, d["e_mace_eh"]) - g_ref) * HARTREE_TO_KCAL, 4)

    for k, d in exits.items():
        d["e_mace_eh"] = m_map[("exit", k)]
        d["g_surr_kcal"] = round((_g_eh(d, d["e_mace_eh"]) - g_ref - g_nitro) * HARTREE_TO_KCAL - STD_SHIFT_1M, 4)

    p1_sec = round(time.perf_counter() - t0, 2)
    p1 = {
        "phase1_surrogate_sec": p1_sec,
        "ref_conf_key": ref_key,
        "conformers": confs,
        "nitropropene": nitro,
        "edges": edges,
        "exits": exits,
    }
    atomic_write_json(work_dir / "phase1_surrogate.json", p1)
    print(f"[Phase1 Proline] COMPLETE in {p1_sec:.1f} s", flush=True)
    return p1


def run_live_dft_task(work_dir: Path, p1: dict, kind: str, label: str, g_ref_dft: float, g_nitro_dft: float) -> dict:
    dft_dir = work_dir / "dft_tasks" / label
    if kind == "ex":
        ed = p1["edges"][label]
        res = _orca_ts_dmso(dft_dir, label, ENAMINE_SYMBOLS, np.array(ed["coords"], dtype=float), is_exit=False)
        eps = [f"C_{ep['basin'][0]}{ep['basin'][1]}{ep['basin'][2]}" for ep in res.get("endpoints", []) if ep.get("terminated")]
        ep_ok = (len(eps) == 2) and (eps[0] != eps[1])
        qc_ok = bool(res["terminated"] and res["opt_converged"] and res["n_imag_lt_m25"] == 1 and res.get("g_wb97mv_dmso_eh") is not None and ep_ok)
        res["qc_passed"] = qc_ok
        res["ep_ok"] = ep_ok
        res["verified_endpoints"] = eps
        res["g_dft_kcal"] = round((res["g_wb97mv_dmso_eh"] - g_ref_dft) * HARTREE_TO_KCAL, 4) if res.get("g_wb97mv_dmso_eh") is not None else None
    else:
        ex = p1["exits"][label]
        res = _orca_ts_dmso(dft_dir, label, ALL_SYMS, np.array(ex["coords"], dtype=float), is_exit=True)
        rs = [ep["r_cc_A"] for ep in res.get("endpoints", []) if ep.get("terminated")]
        ep_ok = (len(rs) == 2) and (min(rs) < 1.85 and max(rs) > 2.35)
        qc_ok = bool(res["terminated"] and res["opt_converged"] and res["n_imag_lt_m25"] == 1 and res.get("g_wb97mv_dmso_eh") is not None and ep_ok)
        res["qc_passed"] = qc_ok
        res["ep_ok"] = ep_ok
        res["g_dft_kcal"] = round((res["g_wb97mv_dmso_eh"] - g_ref_dft - g_nitro_dft) * HARTREE_TO_KCAL - STD_SHIFT_1M, 4) if res.get("g_wb97mv_dmso_eh") is not None else None
    atomic_write_json(work_dir / "dft_tasks" / f"{label}.json", res)
    return res


def run_frozen_pilot(work_dir: Path, out_json: Path) -> None:
    t_start = time.perf_counter()
    prereg_path = ROOT / "results" / "real_systems" / "preregistered_blind_pilots_w6.json"
    prereg_sha = hashlib.sha256(prereg_path.read_bytes()).hexdigest() if prereg_path.exists() else "untracked"
    delta_ex = 2.00
    delta_exit = 4.21
    tol = 0.02

    p1 = run_phase1(work_dir)
    t_ref0 = time.perf_counter()
    ref_en = _orca_min_dmso(work_dir / "dft_ref" / "C_000", "C_000", ENAMINE_SYMBOLS, np.array(p1["conformers"]["C_000"]["coords"]))
    ref_ni = _orca_min_dmso(work_dir / "dft_ref" / "nitro", "nitro", NITROPROPENE_SYMBOLS, np.array(p1["nitropropene"]["coords"]))
    ref_sec = round(time.perf_counter() - t_ref0, 2)
    g_ref_dft = float(ref_en["g_wb97mv_dmso_eh"])
    g_ni_dft = float(ref_ni["g_wb97mv_dmso_eh"])
    atomic_write_json(work_dir / "dft_ref" / "refs.json", {"C_000": ref_en, "nitro": ref_ni, "ref_sec": ref_sec})

    state_labels = tuple(sorted(p1["conformers"].keys()))
    s_idx = {s: i for i, s in enumerate(state_labels)}
    # Z_init uniform over b0=1 conformers (C_100, C_101, C_110, C_111)
    p0 = np.array([0.25 if s.startswith("C_1") else 0.0 for s in state_labels], dtype=float)

    edge_order = sorted(p1["edges"].keys())
    exit_order = sorted(p1["exits"].keys())
    g_ex_cur = np.array([p1["edges"][lbl]["g_surr_kcal"] for lbl in edge_order], dtype=float)
    g_xt_cur = np.array([p1["exits"][lbl]["g_surr_kcal"] for lbl in exit_order], dtype=float)

    def _make_net() -> ConformerNetwork:
        eds = tuple(ExchangeEdge(s_idx[p1["edges"][lbl]["u"]], s_idx[p1["edges"][lbl]["v"]], float(g_ex_cur[i]), lbl) for i, lbl in enumerate(edge_order))
        exs = tuple(
            ChemicalExit(
                state=s_idx[p1["exits"][lbl]["state"]],
                g_ts=float(g_xt_cur[i]),
                is_target=bool(p1["exits"][lbl]["is_target"]),
                label=lbl,
            )
            for i, lbl in enumerate(exit_order)
        )
        return ConformerNetwork(len(state_labels), p0, eds, exs, state_labels=state_labels)

    refined_ex, refined_xt, failed_ex, failed_xt = set(), set(), set(), set()
    queried, failed, inflations, trace = [], [], [], []
    live_sec = fail_sec = 0.0

    for step in range(len(edge_order) + len(exit_order) + 1):
        net = _make_net()
        lo_ex = np.array([g_ex_cur[i] if i in refined_ex else g_ex_cur[i] - delta_ex for i in range(len(edge_order))], dtype=float)
        hi_ex = np.array([g_ex_cur[i] if i in refined_ex else g_ex_cur[i] + delta_ex for i in range(len(edge_order))], dtype=float)
        lo_xt = np.array([g_xt_cur[i] if i in refined_xt else g_xt_cur[i] - delta_exit for i in range(len(exit_order))], dtype=float)
        hi_xt = np.array([g_xt_cur[i] if i in refined_xt else g_xt_cur[i] + delta_exit for i in range(len(exit_order))], dtype=float)

        sol = solve_network(net)
        box = box_uncertainty_bound(
            net, lo_ex, hi_ex,
            unrefined_indices=[i for i in range(len(edge_order)) if i not in refined_ex],
            exit_lower=lo_xt, exit_upper=hi_xt,
            exact_threshold=10, use_certified_bnb=True,
            target_width=tol, certify_only_if_inner_le=tol, seed=0,
        )
        rec = {
            "step": step,
            "q_target_pct": round(100.0 * sol.q_alpha, 6),
            "q_min_outer_pct": round(100.0 * box.q_min_outer, 6),
            "q_max_outer_pct": round(100.0 * box.q_max_outer, 6),
            "outer_width_pp": round(100.0 * box.outer_width, 6),
            "certified": bool(box.certified),
            "tolerance_met": bool(box.certified and box.outer_width <= tol),
            "delta_ex_kcal": delta_ex,
            "delta_exit_kcal": delta_exit,
            "elapsed_total_sec": round(time.perf_counter() - t_start, 2),
        }
        trace.append(rec)
        print(f"[Proline Step {step}] q={rec['q_target_pct']:.2f}% outer=[{rec['q_min_outer_pct']:.2f}, {rec['q_max_outer_pct']:.2f}]% W={rec['outer_width_pp']:.3f} pp cert={rec['certified']}", flush=True)
        if rec["tolerance_met"]:
            break

        cand_ex = [i for i in range(len(edge_order)) if i not in refined_ex and i not in failed_ex]
        cand_xt = [i for i in range(len(exit_order)) if i not in refined_xt and i not in failed_xt]
        if not cand_ex and not cand_xt:
            break

        kind, idx = select_next_parameter(
            proxy_network=net,
            strategy="interval_gate",
            sol_cur=sol,
            g_cur=g_ex_cur,
            lo=lo_ex,
            hi=hi_ex,
            deltas=np.full(len(edge_order), delta_ex, dtype=float),
            unrefined_edges=cand_ex,
            gx_cur=g_xt_cur,
            ex_lo=lo_xt,
            ex_hi=hi_xt,
            ex_deltas=np.full(len(exit_order), delta_exit, dtype=float),
            unrefined_exits=cand_xt,
            e_cost=np.ones(len(edge_order), dtype=float),
            x_cost=np.ones(len(exit_order), dtype=float),
            tol=tol,
            box=box,
        )
        lbl = edge_order[idx] if kind == "edge" else exit_order[idx]
        g_surr = float(g_ex_cur[idx] if kind == "edge" else g_xt_cur[idx])
        print(f"  -> Querying live DFT: {kind} {lbl} (g_surr={g_surr:.2f})", flush=True)

        res = run_live_dft_task(work_dir, p1, "ex" if kind == "edge" else "exit", lbl, g_ref_dft, g_ni_dft)
        if res["qc_passed"]:
            live_sec += float(res["wall_sec_20core"])
            g_dft = float(res["g_dft_kcal"])
            resid = abs(g_dft - g_surr)
            if kind == "edge":
                g_ex_cur[idx] = g_dft
                refined_ex.add(idx)
                if resid > delta_ex:
                    old_d = delta_ex
                    delta_ex = round(1.15 * resid, 3)
                    inflations.append({"after_step": step + 1, "kind": "exchange", "label": lbl, "abs_residual_kcal": round(resid, 4), "old_delta": old_d, "new_delta": delta_ex})
            else:
                g_xt_cur[idx] = g_dft
                refined_xt.add(idx)
                if resid > delta_exit:
                    old_d = delta_exit
                    delta_exit = round(1.15 * resid, 3)
                    inflations.append({"after_step": step + 1, "kind": "exit", "label": lbl, "abs_residual_kcal": round(resid, 4), "old_delta": old_d, "new_delta": delta_exit})
            queried.append({"step": step + 1, "kind": kind, "label": lbl, "g_surr_kcal": round(g_surr, 4), "g_dft_kcal": round(g_dft, 4), "residual_kcal": round(g_dft - g_surr, 4), "wall_sec_20core": res["wall_sec_20core"]})
        else:
            fail_sec += float(res["wall_sec_20core"])
            if kind == "edge":
                failed_ex.add(idx)
            else:
                failed_xt.add(idx)
            failed.append({"step": step + 1, "kind": kind, "label": lbl, "wall_sec_20core": res["wall_sec_20core"], "lowest_freq_cm1": res.get("lowest_freq_cm1"), "ep_ok": res.get("ep_ok")})
            print(f"  !! Live DFT QC FAILED on {lbl}; kept unrefined and counted in wall time", flush=True)

    tot_sec = round(time.perf_counter() - t_start, 2)
    out = {
        "run_id": "proline_z_init_frozen_w6",
        "system": "proline_z_init",
        "preregistered_sha256": prereg_sha,
        "frozen_config": {
            "loso_delta_ex_kcal": 2.0,
            "loso_delta_exit_kcal": 4.21,
            "inflation_rule": "if abs(g_dft - g_surr) > delta_kind: delta_kind = round(1.15 * abs(g_dft - g_surr), 3)",
            "tol": tol,
            "seed": 0,
        },
        "timing_sec_20core": {
            "phase1_surrogate_sec": p1["phase1_surrogate_sec"],
            "phase2_ref_dft_sec": ref_sec,
            "phase2_queried_ts_dft_sec": round(live_sec, 2),
            "phase2_failed_ts_dft_sec": round(fail_sec, 2),
            "continuous_end_to_end_wall_sec": tot_sec,
            "continuous_end_to_end_wall_hours": round(tot_sec / 3600.0, 4),
        },
        "n_dft_ts_queried": len(queried),
        "n_dft_ts_failed": len(failed),
        "queried_records": queried,
        "failed_records": failed,
        "adaptive_inflation_events": inflations,
        "trace": trace,
        "final": trace[-1],
    }
    atomic_write_json(out_json, out)
    print(f"=== PROLINE PILOT COMPLETE in {tot_sec/3600:.2f} h | final q={trace[-1]['q_target_pct']:.2f}% W={trace[-1]['outer_width_pp']:.3f} pp ===", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", default=str(ROOT / "real_systems" / "proline_pilot_w6"))
    ap.add_argument("--out-json", default=str(ROOT / "results" / "real_systems" / "proline_prospective_pilot_frozen.json"))
    ap.add_argument("--only-task", default="")
    args = ap.parse_args()
    wdir = Path(args.work_dir)
    if args.only_task:
        p1 = json.loads((wdir / "phase1_surrogate.json").read_text())
        refs = json.loads((wdir / "dft_ref" / "refs.json").read_text())
        kind = "ex" if args.only_task in p1["edges"] else "exit"
        run_live_dft_task(wdir, p1, kind, args.only_task, float(refs["C_000"]["g_wb97mv_dmso_eh"]), float(refs["nitro"]["g_wb97mv_dmso_eh"]))
    else:
        run_frozen_pilot(wdir, Path(args.out_json))


if __name__ == "__main__":
    main()
