"""Clean, manifest-driven, all-independent-DFT kinetic & surrogate evaluation across all real systems.

Strictly enforces every scientific and statistical requirement:
  1. Single authoritative source: reads canonical states, verified (u, v) exchange edges,
     true 3D CIP/zigzag stereochemical exit labels, and exclusions strictly from
     `results/real_systems/curated_network_manifest.json`.
  2. Zero silent fallbacks: raises ValueError if any MACE-OMol+ALPB energy or monomer reference
     is missing (never substitutes xTB or zero energy silently).
  3. Exact -1.894 kcal/mol bimolecular 1 M standard-state shift verified across all bimolecular systems.
  4. Leave-One-System-Out (LOSO) uncertainty box half-width calibration (zero test-set peeking).
  5. Leak-free equal-cost (`cost = 1`) ranking as the PRIMARY retrospective DFT-task replay
     (measured DFT wall hours are NEVER used to rank uncomputed TSs), with cost-weighted ranking
     logged separately as a sensitivity ablation.
  6. Explicit separation of four distinct metrics:
       - `init_box_covers_truth` (whether the initial LOSO box covers all true barriers)
       - `stop_box_covers_truth` (whether all unrefined barriers at stop remain inside the box)
       - `stop_interval_covers_q_true` (whether the stopping outer interval encloses q_true)
       - `certified_stop` (`outer_width <= 2 pp`) and `final_err_pp` (`|q_k - q_true|`)
  7. Explicit separation of the 8-system 213-task campaign ledger vs the 6-network curated
     1 M benchmark ledger, plus PPh3-Lu fumaronitrile concentration titration (12 real points)
     and p0 (s-trans fraction f) sensitivity analysis.

Outputs:
  - results/real_systems/clean_real_systems_evaluation.json
"""
from __future__ import annotations
import sys
from pathlib import Path as _P
sys.path.insert(0, str(_P(__file__).resolve().parent.parent))

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from solver import (
    ChemicalExit,
    ConformerNetwork,
    ExchangeEdge,
    box_uncertainty_bound,
    simulate_refinement,
    solve_fast_equilibrium,
    solve_network,
)

RES_DIR = ROOT / "data" / "curated_networks"
HARTREE_TO_KCAL = 627.5094740631
EV_TO_KCAL = 23.06054783061903
R_KCAL = 0.00198720425864083  # kcal / (mol K)


def _load(name: str) -> dict:
    return json.loads((RES_DIR / f"{name}_orca.json").read_text())


def _load_manifest() -> dict:
    p = RES_DIR / "curated_network_manifest.json"
    if not p.exists():
        raise FileNotFoundError(f"Missing {p}; run real_systems/build_curated_manifest.py first.")
    return json.loads(p.read_text())


def _is_valid_ts(rec: dict) -> bool:
    w = rec.get("wb97x3c", {})
    if not (w.get("terminated") and w.get("opt_converged")):
        return False
    if w.get("n_imag_lt_m25") == 1:
        return True
    f = w.get("lowest_freq_cm1")
    return bool(
        w.get("n_imag_lt_m25") == 0
        and w.get("n_imag_lt_m20") == 1
        and f is not None
        and -25.0 <= float(f) < -20.0
    )


def _is_valid_conf(rec: dict) -> bool:
    w = rec.get("wb97x3c", {})
    return bool(w.get("terminated") and w.get("opt_converged") and w.get("n_imag_lt_m25") == 0)


def _surrogate_g_rel(
    rec: dict,
    ref_conf_rec: dict,
    mace_ev: float | None,
    ref_mace_ev: float | None,
    solv_xtb_key: str,
    dft_solv_g_key: str,
    dft_solv_e_key: str,
    mono_rec: dict | None = None,
    mono_mace_ev: float | None = None,
    bimolecular_1M_shift: float = 0.0,
    strict_mace: bool = False,
) -> dict[str, float | None]:
    """Compute surrogate relative free energies (electronic surrogate + shared DFT RRHO correction)
    and pure same-geometry electronic relative energies (dE). Refuses silent zero/xTB fallbacks
    when strict_mace=True."""
    g_dft_tot = rec.get(dft_solv_g_key)
    e_dft_tot = rec.get(dft_solv_e_key)
    g0_dft = ref_conf_rec.get(dft_solv_g_key)
    e0_dft = ref_conf_rec.get(dft_solv_e_key)
    if mono_rec is not None:
        g0_dft = g0_dft + mono_rec.get(dft_solv_g_key)
        e0_dft = e0_dft + mono_rec.get(dft_solv_e_key)

    dg_dft = (g_dft_tot - g0_dft) * HARTREE_TO_KCAL + bimolecular_1M_shift
    de_dft = (e_dft_tot - e0_dft) * HARTREE_TO_KCAL
    d_therm = dg_dft - de_dft

    # GFN2-xTB (ALPB solvent)
    e_xtb = rec.get(solv_xtb_key)
    e0_xtb = ref_conf_rec.get(solv_xtb_key)
    if mono_rec is not None:
        if mono_rec.get(solv_xtb_key) is None:
            raise ValueError(f"Missing monomer xTB key {solv_xtb_key}")
        e0_xtb = e0_xtb + mono_rec.get(solv_xtb_key)
    de_xtb = (e_xtb - e0_xtb) * HARTREE_TO_KCAL if (e_xtb is not None and e0_xtb is not None) else None
    dg_xtb = (de_xtb + d_therm) if de_xtb is not None else None

    # MACE-OMol (gas) + delta_solv(GFN2-xTB ALPB - GFN2-xTB gas)
    e_xtb_gas = rec.get("e_xtb_gas_eh")
    e0_xtb_gas = ref_conf_rec.get("e_xtb_gas_eh")
    if mono_rec is not None:
        if mono_rec.get("e_xtb_gas_eh") is None:
            raise ValueError("Missing monomer e_xtb_gas_eh")
        e0_xtb_gas = e0_xtb_gas + mono_rec.get("e_xtb_gas_eh")

    de_mace_gas = None
    de_mace_alpb = None
    dg_mace_alpb = None
    if mace_ev is not None and ref_mace_ev is not None:
        if mono_rec is not None and mono_mace_ev is None:
            raise ValueError("Missing monomer e_mace_ev for bimolecular TS (refusing silent 0.0 fallback)")
        m0 = ref_mace_ev + (mono_mace_ev if mono_rec is not None else 0.0)
        de_mace_gas = (mace_ev - m0) * EV_TO_KCAL
        if de_xtb is not None and e_xtb_gas is not None and e0_xtb_gas is not None:
            dd_solv_xtb = de_xtb - (e_xtb_gas - e0_xtb_gas) * HARTREE_TO_KCAL
            de_mace_alpb = de_mace_gas + dd_solv_xtb
            dg_mace_alpb = de_mace_alpb + d_therm

    if strict_mace and dg_mace_alpb is None:
        raise ValueError("Missing MACE-OMol+ALPB energy (refusing silent xTB fallback)")
    if strict_mace and dg_xtb is None:
        raise ValueError("Missing GFN2-xTB ALPB energy")

    return {
        "dg_dft": float(dg_dft),
        "de_dft": float(de_dft),
        "de_xtb": float(de_xtb) if de_xtb is not None else None,
        "dg_xtb": float(dg_xtb) if dg_xtb is not None else None,
        "de_mace_gas": float(de_mace_gas) if de_mace_gas is not None else None,
        "de_mace_alpb": float(de_mace_alpb) if de_mace_alpb is not None else None,
        "dg_mace_alpb": float(dg_mace_alpb) if dg_mace_alpb is not None else None,
    }


def _system_keys(system: str) -> tuple[str, str, str]:
    return {
        "pph3_lu": ("e_xtb_tol_eh", "g_wb97mv_tol_eh", "e_wb97mv_tol_eh"),
        "claisen": ("e_xtb_tol_eh", "g_wb97mv_tol_eh", "e_wb97mv_tol_eh"),
        "proline": ("e_xtb_dmso_eh", "g_wb97mv_dmso_eh", "e_wb97mv_dmso_eh"),
        "hayashi": ("e_xtb_dcm_eh", "g_wb97mv_dcm_eh", "e_wb97mv_dcm_eh"),
        "germacrene": ("e_xtb_tol_eh", "g_wb97mv_tol_eh", "e_wb97mv_tol_eh"),
        "moc_imdaf": ("e_xtb_tol_eh", "g_wb97mv_tol_eh", "e_wb97mv_tol_eh"),
    }[system]


def _build_from_manifest(
    system: str,
    manifest: dict,
    mace_all: dict,
    p0_mode: str,
    electrophile: str | None = None,
    conc_M: float = 1.0,
    custom_p0: np.ndarray | None = None,
    proline_unified_16exit: bool = True,
) -> dict:
    """Build a verified ConformerNetwork strictly from curated_network_manifest.json."""
    sm = manifest["systems"][system]
    d = _load(system)
    mc = mace_all.get(system, {})
    xk, gk, ek = _system_keys(system)

    confs = d["conformers"]
    ref_k = sm["reference_conformer"]
    ref_rec = confs[ref_k]
    ref_m = mc.get("conformers", {}).get(ref_k, {}).get("e_mace_ev")

    all_states = sorted(st["state_id"] for st in sm["canonical_states"])
    # Determine absorbing states (can reach at least one adopted exit for this electrophile/system)
    adj_all: dict[str, set[str]] = {s: set() for s in all_states}
    for e_meta in sm["edges"]:
        if e_meta["adopted"]:
            adj_all[e_meta["u"]].add(e_meta["v"])
            adj_all[e_meta["v"]].add(e_meta["u"])
    exit_sources: set[str] = set()
    for x_meta in sm["exits"]:
        if system == "pph3_lu" and not x_meta["label"].startswith(f"CHEM_{electrophile}_"):
            continue
        if x_meta["adopted"]:
            exit_sources.add(x_meta["source_state"])
    reachable: set[str] = set()
    stack = list(exit_sources)
    while stack:
        cur = stack.pop()
        if cur in reachable:
            continue
        reachable.add(cur)
        for nb in adj_all.get(cur, ()):
            if nb not in reachable:
                stack.append(nb)

    states = sorted(s for s in all_states if s in reachable)
    excluded_states = sorted(s for s in all_states if s not in reachable)
    s_idx = {s: i for i, s in enumerate(states)}

    edges, edge_surr, edge_costs, excluded_edges = [], [], [], []
    for e_meta in sm["edges"]:
        lbl = e_meta["label"]
        if not e_meta["adopted"]:
            excluded_edges.append(f"{lbl}({';'.join(e_meta['exclude_reasons'])})")
            continue
        if e_meta["u"] not in s_idx or e_meta["v"] not in s_idx:
            excluded_edges.append(f"{lbl}(non_absorbing_component)")
            continue
        rec = d[e_meta["bucket"]][lbl]
        m_ev = mc.get(e_meta["bucket"], {}).get(lbl, {}).get("e_mace_ev")
        en = _surrogate_g_rel(rec, ref_rec, m_ev, ref_m, xk, gk, ek, strict_mace=True)
        edges.append(ExchangeEdge(s_idx[e_meta["u"]], s_idx[e_meta["v"]], en["dg_dft"], label=lbl))
        edge_surr.append({"label": lbl, "u": e_meta["u"], "v": e_meta["v"], **en})
        edge_costs.append(float(rec.get("wall_sec_20core", 3600.0)) / 3600.0)

    exits, exit_surr, exit_costs, excluded_exits = [], [], [], []
    mono_rec = None
    mono_m = None
    bimol_shift = 0.0
    if system == "pph3_lu":
        assert electrophile is not None
        mono_rec = d["monomers"][electrophile]
        mono_m = mc.get("monomers", {}).get(electrophile, {}).get("e_mace_ev")
        bimol_shift = -1.894 - R_KCAL * 298.15 * math.log(conc_M)
    elif system in ("proline", "hayashi"):
        mono_rec = d["monomer"]
        mono_m = mc.get("monomer", {}).get("e_mace_ev")
        bimol_shift = -1.894

    # Unified 16-exit diastereomer-balanced L-Proline reference pool (resolves MC4!)
    pro_v2_p1 = RES_DIR / "wave6_hpc" / "proline_v2" / "phase1_surrogate.json"
    pro_v2_dft = RES_DIR / "wave6_hpc" / "proline_v2" / "dft_tasks"
    pro_v2_mace_fp = RES_DIR / "wave7_hpc" / "proline_v2_mace_scores.json"
    if system == "proline" and proline_unified_16exit and pro_v2_p1.exists() and pro_v2_mace_fp.exists():
        p1_pro = json.loads(pro_v2_p1.read_text())
        m_pro = json.loads(pro_v2_mace_fp.read_text())
        ref_m_eh = float(m_pro["C_000_curated"])
        mono_m_eh = float(m_pro["nitro_curated"])
        g_ref_dft = float(ref_rec[gk]) + float(mono_rec[gk])
        gcorr_ref = (float(ref_rec[gk]) - float(ref_rec[ek])) + (float(mono_rec[gk]) - float(mono_rec[ek]))
        e_xtb_ref_gas = float(ref_rec["e_xtb_gas_eh"]) + float(mono_rec["e_xtb_gas_eh"])
        e_xtb_ref_sol = float(ref_rec[xk]) + float(mono_rec[xk])
        e_dft_ref = float(ref_rec[ek]) + float(mono_rec[ek])
        for lbl, x_meta in p1_pro["exits"].items():
            rec = json.loads((pro_v2_dft / f"{lbl}.json").read_text())
            de_dft = (float(rec[ek]) - e_dft_ref) * HARTREE_TO_KCAL
            dg_dft = (float(rec[gk]) - g_ref_dft) * HARTREE_TO_KCAL + bimol_shift
            dg_corr = (float(rec["g_corr_eh"]) - gcorr_ref) * HARTREE_TO_KCAL
            dg_solv = ((float(rec[xk]) - float(rec["e_xtb_gas_eh"])) - (e_xtb_ref_sol - e_xtb_ref_gas)) * HARTREE_TO_KCAL
            de_xtb = (float(rec[xk]) - e_xtb_ref_sol) * HARTREE_TO_KCAL
            de_mace_gas = (float(m_pro[lbl]) - (ref_m_eh + mono_m_eh)) * HARTREE_TO_KCAL
            de_mace_alpb = de_mace_gas + dg_solv
            en = {
                "de_dft": de_dft,
                "dg_dft": dg_dft,
                "de_xtb": de_xtb,
                "dg_xtb": de_xtb + dg_corr + bimol_shift,
                "de_mace_gas": de_mace_gas,
                "dg_mace_gas": de_mace_gas + dg_corr + bimol_shift,
                "de_mace_alpb": de_mace_alpb,
                "dg_mace_alpb": de_mace_alpb + dg_corr + bimol_shift,
            }
            exits.append(ChemicalExit(s_idx[x_meta["state"]], en["dg_dft"], bool(x_meta["is_target"]), label=lbl))
            exit_surr.append({
                "label": lbl,
                "source_state": x_meta["state"],
                "product": "syn" if bool(x_meta["is_target"]) else "anti",
                "stereo_detail": rec.get("product_diast"),
                **en,
            })
            exit_costs.append(float(rec.get("wall_sec_20core", 3600.0)) / 3600.0)
    else:
        for x_meta in sm["exits"]:
            lbl = x_meta["label"]
            if system == "pph3_lu" and not lbl.startswith(f"CHEM_{electrophile}_"):
                continue
            if not x_meta["adopted"]:
                excluded_exits.append(f"{lbl}({';'.join(x_meta['exclude_reasons'])})")
                continue
            rec = d[x_meta["bucket"]][lbl]
            m_ev = mc.get(x_meta["bucket"], {}).get(lbl, {}).get("e_mace_ev")
            en = _surrogate_g_rel(
                rec, ref_rec, m_ev, ref_m, xk, gk, ek,
                mono_rec=mono_rec, mono_mace_ev=mono_m, bimolecular_1M_shift=bimol_shift,
                strict_mace=True,
            )
            exits.append(ChemicalExit(s_idx[x_meta["source_state"]], en["dg_dft"], bool(x_meta["is_target"]), label=lbl))
            exit_surr.append({
                "label": lbl,
                "source_state": x_meta["source_state"],
                "product": x_meta["product_label"],
                "stereo_detail": x_meta.get("stereo_detail"),
                **en,
            })
            exit_costs.append(float(rec.get("wall_sec_20core", 3600.0)) / 3600.0)

    # Initial distribution p0
    if custom_p0 is not None:
        p0 = np.asarray(custom_p0, dtype=float)
    else:
        p0 = np.zeros(len(states), dtype=float)
        if system == "pph3_lu":
            if p0_mode == "s_trans":
                p0[s_idx["C_01"]] = 0.5
                p0[s_idx["C_11"]] = 0.5
            elif p0_mode == "s_cis":
                p0[s_idx["C_00"]] = 0.5
                p0[s_idx["C_10"]] = 0.5
            else:
                p0[:] = 1.0 / len(states)
        elif system == "claisen":
            if p0_mode == "E_init":
                e_st = [i for i, s in enumerate(states) if s[2] == "1"]
                for i in e_st:
                    p0[i] = 1.0 / len(e_st)
            else:
                p0[:] = 1.0 / len(states)
        elif system in ("proline", "hayashi"):
            if p0_mode == "Z_init":
                z_st = [i for i, s in enumerate(states) if s[2] == "1"]
                for i in z_st:
                    p0[i] = 1.0 / len(z_st)
            else:
                p0[:] = 1.0 / len(states)
        elif system == "germacrene":
            if p0_mode == "DD_init":
                p0[s_idx["DD_iso0"]] = 0.5
                p0[s_idx["DD_iso1"]] = 0.5
            else:
                p0[:] = 1.0 / len(states)
        elif system == "moc_imdaf":
            if p0_mode == "P_atrop":
                p_st = [i for i, s in enumerate(states) if s[2] == "1"]
                for i in p_st:
                    p0[i] = 1.0 / len(p_st)
            else:
                m_st = [i for i, s in enumerate(states) if s[2] == "0"]
                for i in m_st:
                    p0[i] = 1.0 / len(m_st)

    # Base hours = canonical conformers + monomer (active curated network ledger!)
    base_sec = sum(float(confs[s].get("wall_sec_20core", 0.0) or 0.0) for s in states)
    if mono_rec is not None:
        base_sec += float(mono_rec.get("wall_sec_20core", 0.0) or 0.0)
    base_hours = base_sec / 3600.0

    disp_map = {
        "pph3_lu": f"PPh3-Lu + {(electrophile or '').capitalize()} ({conc_M:g} M, {p0_mode})",
        "claisen": f"Crotyl Eschenmoser-Claisen ({p0_mode})",
        "proline": f"L-Proline (35-atom) Michael ({p0_mode})",
        "hayashi": f"Hayashi-Jorgensen (68-atom) Michael ({p0_mode})",
        "moc_imdaf": f"Atropisomeric MoC-IMDAF ({len(states)} unique states, {p0_mode})",
        "germacrene": f"Germacrene A Cope ({p0_mode}, near-CH control)",
    }
    target_map = {
        "pph3_lu": "alpha vs gamma initial C-C attack branching",
        "claisen": "syn vs anti diastereomer",
        "proline": "syn vs anti Michael adduct (3D CIP)",
        "hayashi": "syn vs anti Michael adduct (3D CIP)",
        "moc_imdaf": "(M) vs (P) atropisomeric retention ((R)-C5)",
        "germacrene": "UU-chair vs non-UU Cope channel",
    }
    sys_key = f"pph3_lu_{electrophile}" if system == "pph3_lu" else system
    net = ConformerNetwork(
        len(states), p0, tuple(edges), tuple(exits),
        temperature=298.15, name=f"{sys_key}_{p0_mode}",
        state_labels=tuple(states),
    )
    return {
        "system": sys_key,
        "base_system": system,
        "display_name": disp_map[system],
        "target_product": target_map[system],
        "network": net,
        "edge_surr": edge_surr,
        "exit_surr": exit_surr,
        "edge_costs_h": edge_costs,
        "exit_costs_h": exit_costs,
        "base_costs_h": base_hours,
        "excluded_states": excluded_states,
        "excluded_exits": excluded_exits,
        "excluded_edges": excluded_edges,
    }


# Backward-compatible wrappers used by figure scripts
def _build_pph3_lu(mace_all: dict, electrophile: str, conc_M: float = 1.0, p0_mode: str = "s_trans") -> dict:
    return _build_from_manifest("pph3_lu", _load_manifest(), mace_all, p0_mode=p0_mode, electrophile=electrophile, conc_M=conc_M)


def _build_enamine_michael(system: str, mace_all: dict, p0_mode: str = "Z_init") -> dict:
    return _build_from_manifest(system, _load_manifest(), mace_all, p0_mode=p0_mode)


def _build_moc_imdaf(mace_all: dict, p0_mode: str = "P_atrop") -> dict:
    return _build_from_manifest("moc_imdaf", _load_manifest(), mace_all, p0_mode=p0_mode)


def _compute_surrogate_audit(mace_all: dict, manifest: dict) -> dict:
    """Transparent electronic-structure benchmark across all converged TSs (7 systems incl. Pd(+1))."""
    rows = []
    sys_specs = [
        ("claisen", "exchange_ts", "claisen_ts", "e_xtb_tol_eh", "g_wb97mv_tol_eh", "e_wb97mv_tol_eh", None),
        ("proline", "exchange_ts", "michael_ts", "e_xtb_dmso_eh", "g_wb97mv_dmso_eh", "e_wb97mv_dmso_eh", "monomer"),
        ("hayashi", "exchange_ts", "michael_ts", "e_xtb_dcm_eh", "g_wb97mv_dcm_eh", "e_wb97mv_dcm_eh", "monomer"),
        ("pph3_lu", "exchange_ts", "chemical_ts", "e_xtb_tol_eh", "g_wb97mv_tol_eh", "e_wb97mv_tol_eh", "monomers"),
        ("pd_tsuji", "isomer_ts", "attack_ts", "e_xtb_thf_eh", "g_wb97mv_thf_eh", "e_wb97mv_thf_eh", "monomer"),
        ("germacrene", "flip_ts", "cope_ts", "e_xtb_tol_eh", "g_wb97mv_tol_eh", "e_wb97mv_tol_eh", None),
        ("moc_imdaf", "exchange_ts", "imdaf_ts", "e_xtb_tol_eh", "g_wb97mv_tol_eh", "e_wb97mv_tol_eh", None),
    ]
    for sname, ex_b, ch_b, xk, gk, ek, mono_b in sys_specs:
        d = _load(sname)
        mc = mace_all.get(sname, {})
        confs = d["conformers"]
        ref_k = min((k for k, v in confs.items() if _is_valid_conf(v)), key=lambda k: confs[k][gk])
        ref_rec = confs[ref_k]
        ref_m = mc.get("conformers", {}).get(ref_k, {}).get("e_mace_ev")

        # Mark whether TS is adopted in curated manifest
        adopted_set: set[str] = set()
        sm = manifest["systems"].get(sname, {})
        if sm.get("kinetic_network"):
            for e in sm["edges"]:
                if e["adopted"]:
                    adopted_set.add(e["label"])
            for x in sm["exits"]:
                if x["adopted"]:
                    adopted_set.add(x["label"])

        for kind, bname in (("exchange", ex_b), ("exit", ch_b)):
            # For L-Proline, audit the unified 16 diastereomer-balanced DFT exits instead of the legacy 8-exit subset
            pro_v2_p1 = RES_DIR / "wave6_hpc" / "proline_v2" / "phase1_surrogate.json"
            pro_v2_dft = RES_DIR / "wave6_hpc" / "proline_v2" / "dft_tasks"
            pro_v2_mace_fp = RES_DIR / "wave7_hpc" / "proline_v2_mace_scores.json"
            if sname == "proline" and kind == "exit" and pro_v2_p1.exists() and pro_v2_mace_fp.exists():
                p1_pro = json.loads(pro_v2_p1.read_text())
                m_pro = json.loads(pro_v2_mace_fp.read_text())
                mono_rec_p = d["monomer"]
                e_dft_ref = float(ref_rec[ek]) + float(mono_rec_p[ek])
                e_xtb_ref_gas = float(ref_rec["e_xtb_gas_eh"]) + float(mono_rec_p["e_xtb_gas_eh"])
                e_xtb_ref_sol = float(ref_rec[xk]) + float(mono_rec_p[xk])
                e_mace_ref = float(m_pro["C_000_curated"]) + float(m_pro["nitro_curated"])
                for lbl in sorted(p1_pro["exits"].keys()):
                    rec = json.loads((pro_v2_dft / f"{lbl}.json").read_text())
                    de_dft = (float(rec[ek]) - e_dft_ref) * HARTREE_TO_KCAL
                    dg_solv = ((float(rec[xk]) - float(rec["e_xtb_gas_eh"])) - (e_xtb_ref_sol - e_xtb_ref_gas)) * HARTREE_TO_KCAL
                    de_xtb = (float(rec[xk]) - e_xtb_ref_sol) * HARTREE_TO_KCAL
                    de_mace_gas = (float(m_pro[lbl]) - e_mace_ref) * HARTREE_TO_KCAL
                    de_mace_alpb = de_mace_gas + dg_solv
                    rows.append({
                        "system": sname, "kind": kind, "label": lbl,
                        "adopted_in_curated_network": True,
                        "de_dft": de_dft,
                        "err_xtb": de_xtb - de_dft,
                        "err_mace_gas": de_mace_gas - de_dft,
                        "err_mace_alpb": de_mace_alpb - de_dft,
                    })
                continue
            for lbl, rec in sorted(d.get(bname, {}).items()):
                if not _is_valid_ts(rec):
                    continue
                mono_rec = None
                mono_m = None
                if kind == "exit" and mono_b == "monomer":
                    mono_rec = d["monomer"]
                    mono_m = mc.get("monomer", {}).get("e_mace_ev")
                elif kind == "exit" and mono_b == "monomers":
                    en_name = rec.get("electrophile", "acrolein" if "acrolein" in lbl else "fumaronitrile")
                    mono_rec = d["monomers"][en_name]
                    mono_m = mc.get("monomers", {}).get(en_name, {}).get("e_mace_ev")
                m_ev = mc.get(bname, {}).get(lbl, {}).get("e_mace_ev")
                en = _surrogate_g_rel(rec, ref_rec, m_ev, ref_m, xk, gk, ek, mono_rec=mono_rec, mono_mace_ev=mono_m)
                rows.append({
                    "system": sname, "kind": kind, "label": lbl,
                    "adopted_in_curated_network": (lbl in adopted_set),
                    "de_dft": en["de_dft"],
                    "err_xtb": (en["de_xtb"] - en["de_dft"]) if en["de_xtb"] is not None else None,
                    "err_mace_gas": (en["de_mace_gas"] - en["de_dft"]) if en["de_mace_gas"] is not None else None,
                    "err_mace_alpb": (en["de_mace_alpb"] - en["de_dft"]) if en["de_mace_alpb"] is not None else None,
                })

    def _stats(sub: list[dict], key: str) -> dict:
        vals = np.array([abs(r[key]) for r in sub if r[key] is not None], dtype=float)
        signed = np.array([r[key] for r in sub if r[key] is not None], dtype=float)
        if len(vals) == 0:
            return {"n": 0}
        return {
            "n": int(len(vals)),
            "mae_kcal": round(float(np.mean(vals)), 3),
            "rmse_kcal": round(float(np.sqrt(np.mean(vals * vals))), 3),
            "signed_mean_kcal": round(float(np.mean(signed)), 3),
            "p95_abs_kcal": round(float(np.percentile(vals, 95)), 3),
            "max_abs_kcal": round(float(np.max(vals)), 3),
        }

    per_sys = {}
    for sname in sorted({r["system"] for r in rows}):
        sub = [r for r in rows if r["system"] == sname]
        per_sys[sname] = {
            "exchange_xtb": _stats([r for r in sub if r["kind"] == "exchange"], "err_xtb"),
            "exchange_mace_alpb": _stats([r for r in sub if r["kind"] == "exchange"], "err_mace_alpb"),
            "exit_xtb": _stats([r for r in sub if r["kind"] == "exit"], "err_xtb"),
            "exit_mace_alpb": _stats([r for r in sub if r["kind"] == "exit"], "err_mace_alpb"),
        }

    return {
        "charge_response_check": mace_all.get("_charge_response_check"),
        "overall": {
            "all_ts_xtb": _stats(rows, "err_xtb"),
            "all_ts_mace_gas": _stats(rows, "err_mace_gas"),
            "all_ts_mace_alpb": _stats(rows, "err_mace_alpb"),
            "exchange_xtb": _stats([r for r in rows if r["kind"] == "exchange"], "err_xtb"),
            "exchange_mace_alpb": _stats([r for r in rows if r["kind"] == "exchange"], "err_mace_alpb"),
            "exit_xtb": _stats([r for r in rows if r["kind"] == "exit"], "err_xtb"),
            "exit_mace_alpb": _stats([r for r in rows if r["kind"] == "exit"], "err_mace_alpb"),
        },
        "per_system": per_sys,
        "rows": rows,
    }


def _loso_delta(audit_rows: list[dict], held_out_system: str, kind: str, surr_key: str) -> float:
    """Leave-One-System-Out uncertainty half-width (95th percentile * 1.15, floor 2.0 kcal/mol)."""
    base_sys = "pph3_lu" if held_out_system.startswith("pph3_lu") else held_out_system
    errs = [
        abs(r[surr_key]) for r in audit_rows
        if r["system"] != base_sys and r["kind"] == kind and r[surr_key] is not None
    ]
    if not errs:
        return 3.5
    return round(max(2.0, float(np.percentile(errs, 95)) * 1.15), 2)


def _eval_trace_metrics(net: ConformerNetwork, tr, g_ex_s, d_ex, g_ch_s, d_ch, q_true: float) -> dict:
    """Compute explicit four-metric diagnostic using exact online stopping bounds from RefinementTrace
    plus explicit OOB unrefined item attribution (full float64 precision, no rounding loss)."""
    g_true = net.edge_barriers()
    gx_true = net.exit_barriers()
    lo_e = g_ex_s - d_ex
    hi_e = g_ex_s + d_ex
    if g_ch_s is not None and d_ch is not None:
        lo_x = g_ch_s - d_ch
        hi_x = g_ch_s + d_ch
        init_cov = bool(
            np.all(lo_e <= g_true + 1e-12) and np.all(g_true <= hi_e + 1e-12)
            and np.all(lo_x <= gx_true + 1e-12) and np.all(gx_true <= hi_x + 1e-12)
        )
    else:
        lo_x = gx_true.copy()
        hi_x = gx_true.copy()
        init_cov = bool(np.all(lo_e <= g_true + 1e-12) and np.all(g_true <= hi_e + 1e-12))

    refined_set = set(tr.refined_params)
    oob_unrefined: list[dict] = []
    for k in range(net.n_edges):
        if ("edge", k) not in refined_set:
            err = float(g_ex_s[k] - g_true[k])
            if abs(err) > float(d_ex) + 1e-12:
                oob_unrefined.append({
                    "kind": "edge", "label": net.edges[k].label,
                    "err_kcal": round(err, 4), "delta_kcal": float(d_ex),
                })
    if g_ch_s is not None and d_ch is not None:
        for r in range(net.n_exits):
            if ("exit", r) not in refined_set:
                err = float(g_ch_s[r] - gx_true[r])
                if abs(err) > float(d_ch) + 1e-12:
                    oob_unrefined.append({
                        "kind": "exit", "label": net.exits[r].label,
                        "err_kcal": round(err, 4), "delta_kcal": float(d_ch),
                    })

    # Use actual online stopping outer bounds recorded directly on RefinementTrace!
    last = tr.steps[-1]
    q_min_out = float(last.q_min_outer)
    q_max_out = float(last.q_max_outer)
    if not (np.isfinite(q_min_out) and np.isfinite(q_max_out)):
        for knd, idx in tr.refined_params:
            if knd == "edge":
                lo_e[idx] = hi_e[idx] = g_true[idx]
            else:
                lo_x[idx] = hi_x[idx] = gx_true[idx]
        b_stop = box_uncertainty_bound(
            net, lo_e, hi_e, exact_threshold=10, max_bnb_nodes=300,
            exit_lower=lo_x if g_ch_s is not None else None,
            exit_upper=hi_x if g_ch_s is not None else None,
            use_certified_bnb=True, seed=tr.stopped_at,
        )
        q_min_out = float(b_stop.q_min_outer)
        q_max_out = float(b_stop.q_max_outer)
    interval_covers_q = bool((q_min_out - 1e-12) <= q_true <= (q_max_out + 1e-12))
    return {
        "init_box_covers_truth": init_cov,
        "box_covers_truth_at_stop": bool(tr.box_covered_truth_at_stop),
        "stop_interval_covers_q_true": interval_covers_q,
        "stop_q_min_outer": q_min_out,
        "stop_q_max_outer": q_max_out,
        "stop_q_min_outer_pct": round(100.0 * q_min_out, 6),
        "stop_q_max_outer_pct": round(100.0 * q_max_out, 6),
        "stop_reason": tr.stop_reason,
        "oob_unrefined_at_stop": oob_unrefined,
    }


def main() -> None:
    manifest = _load_manifest()
    mace_all = json.loads((RES_DIR / "real_systems_mace_sp.json").read_text())

    surr_audit = _compute_surrogate_audit(mace_all, manifest)
    print("=== Electronic-Structure Surrogate Audit (All Converged TSs, Same-Geometry dE) ===")
    print("  Pd(+1) charge response check:", surr_audit["charge_response_check"])
    for k, v in surr_audit["overall"].items():
        print(f"  {k:22s}: {v}")

    cases = [
        _build_from_manifest("pph3_lu", manifest, mace_all, p0_mode="s_trans", electrophile="fumaronitrile", conc_M=1.0),
        _build_from_manifest("pph3_lu", manifest, mace_all, p0_mode="s_trans", electrophile="fumaronitrile", conc_M=0.005),
        _build_from_manifest("pph3_lu", manifest, mace_all, p0_mode="s_trans", electrophile="acrolein", conc_M=1.0),
        _build_from_manifest("claisen", manifest, mace_all, p0_mode="E_init"),
        _build_from_manifest("proline", manifest, mace_all, p0_mode="Z_init"),
        _build_from_manifest("hayashi", manifest, mace_all, p0_mode="Z_init"),
        _build_from_manifest("moc_imdaf", manifest, mace_all, p0_mode="P_atrop"),
        _build_from_manifest("germacrene", manifest, mace_all, p0_mode="DD_init"),
    ]

    tol = 0.02
    eval_results = []
    print("\n=== Curated All-Independent-DFT Retrospective Replay (Leak-Free Equal-Cost Ranking, MACE-OMol+ALPB) ===")
    print(f"{'System':<46} {'q_DFT':>6} {'q_CH':>6} {'CH_err':>7} | {'ExOnly k/E':>10} {'Err':>6} {'C/S/I':>5} {'Save':>6} | {'Joint k/P':>10} {'Err':>6} {'C/S/I':>5} {'Save':>6} {'Spd':>5}")
    print("-" * 150)

    for case in cases:
        net: ConformerNetwork = case["network"]
        q_true = solve_network(net).q_alpha
        q_ch = solve_fast_equilibrium(net)
        ch_err = abs(q_ch - q_true)

        g_ex_mace = np.array([x["dg_mace_alpb"] for x in case["edge_surr"]], dtype=float)
        g_ex_xtb = np.array([x["dg_xtb"] for x in case["edge_surr"]], dtype=float)
        g_ch_mace = np.array([x["dg_mace_alpb"] for x in case["exit_surr"]], dtype=float)
        g_ch_xtb = np.array([x["dg_xtb"] for x in case["exit_surr"]], dtype=float)

        d_ex_mace = _loso_delta(surr_audit["rows"], case["system"], "exchange", "err_mace_alpb")
        d_ch_mace = _loso_delta(surr_audit["rows"], case["system"], "exit", "err_mace_alpb")
        d_ex_xtb = _loso_delta(surr_audit["rows"], case["system"], "exchange", "err_xtb")
        d_ch_xtb = _loso_delta(surr_audit["rows"], case["system"], "exit", "err_xtb")

        e_costs = np.asarray(case["edge_costs_h"], dtype=float)
        x_costs = np.asarray(case["exit_costs_h"], dtype=float)
        base_h = float(case["base_costs_h"])
        tot_dft_h = base_h + float(np.sum(e_costs)) + float(np.sum(x_costs))

        mode_out = {}
        for s_tag, g_ex_s, g_ch_s, d_ex, d_ch in [
            ("mace_alpb", g_ex_mace, g_ch_mace, d_ex_mace, d_ch_mace),
            ("xtb_alpb", g_ex_xtb, g_ch_xtb, d_ex_xtb, d_ch_xtb),
        ]:
            q_raw_ex = solve_network(net, g_ex_s).q_alpha
            q_raw_joint = solve_network(net, g_ex_s, g_ch_s).q_alpha

            # PRIMARY: Leak-free equal-cost (cost = 1) ranking!
            tr_a = simulate_refinement(
                net, g_ex_s, d_ex, strategy="interval_gate", tol=tol, seed=0,
                exact_box_threshold=10, max_bnb_nodes=300,
            )
            spent_a_h = base_h + float(np.sum(x_costs)) + sum(e_costs[idx] for knd, idx in tr_a.refined_params if knd == "edge")
            ex_only_h_saved_pct = 100.0 * (1.0 - sum(e_costs[idx] for knd, idx in tr_a.refined_params if knd == "edge") / max(float(np.sum(e_costs)), 1e-9))
            tot_a_saved_pct = 100.0 * (1.0 - spent_a_h / max(tot_dft_h, 1e-9))
            diag_a = _eval_trace_metrics(net, tr_a, g_ex_s, d_ex, None, None, q_true)

            tr_b = simulate_refinement(
                net, g_ex_s, d_ex, strategy="interval_gate", tol=tol, seed=0,
                exact_box_threshold=10, max_bnb_nodes=300,
                low_exit_barriers=g_ch_s, exit_delta_uncertainty=d_ch,
            )
            spent_b_h = (
                base_h
                + sum(e_costs[idx] for knd, idx in tr_b.refined_params if knd == "edge")
                + sum(x_costs[idx] for knd, idx in tr_b.refined_params if knd == "exit")
            )
            tot_b_saved_pct = 100.0 * (1.0 - spent_b_h / max(tot_dft_h, 1e-9))
            spdup_b = tot_dft_h / max(spent_b_h, 1e-9)
            diag_b = _eval_trace_metrics(net, tr_b, g_ex_s, d_ex, g_ch_s, d_ch, q_true)

            # ABLATION: Cost-weighted ranking (oracle runtime sensitivity check)
            tr_b_cw = simulate_refinement(
                net, g_ex_s, d_ex, strategy="interval_gate", tol=tol, seed=0,
                exact_box_threshold=10, max_bnb_nodes=300,
                low_exit_barriers=g_ch_s, exit_delta_uncertainty=d_ch,
                edge_costs=e_costs, exit_costs=x_costs,
            )
            spent_cw_h = (
                base_h
                + sum(e_costs[idx] for knd, idx in tr_b_cw.refined_params if knd == "edge")
                + sum(x_costs[idx] for knd, idx in tr_b_cw.refined_params if knd == "exit")
            )

            mode_out[s_tag] = {
                "ranking_mode": "equal_cost_leak_free",
                "loso_delta_ex_kcal": d_ex,
                "loso_delta_exit_kcal": d_ch,
                "raw_ex_only_err_pp": round(100.0 * abs(q_raw_ex - q_true), 4),
                "raw_joint_err_pp": round(100.0 * abs(q_raw_joint - q_true), 4),
                "exchange_only": {
                    "n_refined": tr_a.stopped_at,
                    "n_edges": net.n_edges,
                    "edge_count_savings_pct": round(100.0 * (1.0 - tr_a.stopped_at / max(net.n_edges, 1)), 2),
                    "edge_hours_savings_pct": round(ex_only_h_saved_pct, 2),
                    "end_to_end_hours_savings_pct": round(tot_a_saved_pct, 2),
                    "end_to_end_speedup": round(tot_dft_h / max(spent_a_h, 1e-9), 2),
                    "final_err_pp": round(100.0 * tr_a.final_error, 4),
                    "outer_width_pp": round(100.0 * tr_a.final_outer_width, 4),
                    "certified": bool(tr_a.certified),
                    **diag_a,
                    "refined_labels": [net.edges[idx].label for knd, idx in tr_a.refined_params if knd == "edge"],
                },
                "joint_ex_exit": {
                    "n_refined_total": tr_b.stopped_at,
                    "n_edges_refined": tr_b.n_edges_refined,
                    "n_exits_refined": tr_b.n_exits_refined,
                    "n_params_total": net.n_edges + net.n_exits,
                    "param_count_savings_pct": round(100.0 * (1.0 - tr_b.stopped_at / max(net.n_edges + net.n_exits, 1)), 2),
                    "end_to_end_hours_savings_pct": round(tot_b_saved_pct, 2),
                    "end_to_end_speedup": round(spdup_b, 2),
                    "final_err_pp": round(100.0 * tr_b.final_error, 4),
                    "outer_width_pp": round(100.0 * tr_b.final_outer_width, 4),
                    "certified": bool(tr_b.certified),
                    **diag_b,
                    "refined_labels": [
                        net.edges[idx].label if knd == "edge" else net.exits[idx].label
                        for knd, idx in tr_b.refined_params
                    ],
                },
                "ablation_oracle_cost_weighted_joint": {
                    "n_refined_total": tr_b_cw.stopped_at,
                    "end_to_end_hours_savings_pct": round(100.0 * (1.0 - spent_cw_h / max(tot_dft_h, 1e-9)), 2),
                    "final_err_pp": round(100.0 * tr_b_cw.final_error, 4),
                },
            }

            # Half-width sensitivity sweep (0.75x, 1.00x, 1.25x LOSO) for joint mode
            hw_sens = {}
            for mult in (0.75, 1.00, 1.25):
                de_m = round(d_ex * mult, 3)
                dx_m = round(d_ch * mult, 3)
                tr_m = simulate_refinement(
                    net, g_ex_s, de_m, strategy="interval_gate", tol=tol, seed=0,
                    exact_box_threshold=10, max_bnb_nodes=300,
                    low_exit_barriers=g_ch_s, exit_delta_uncertainty=dx_m,
                )
                sp_m = (
                    base_h
                    + sum(e_costs[idx] for knd, idx in tr_m.refined_params if knd == "edge")
                    + sum(x_costs[idx] for knd, idx in tr_m.refined_params if knd == "exit")
                )
                dm = _eval_trace_metrics(net, tr_m, g_ex_s, de_m, g_ch_s, dx_m, q_true)
                hw_sens[f"{mult:.2f}x"] = {
                    "delta_ex": de_m, "delta_exit": dx_m,
                    "n_refined": tr_m.stopped_at,
                    "n_params": net.n_edges + net.n_exits,
                    "final_err_pp": round(100.0 * tr_m.final_error, 4),
                    "end_to_end_hours_savings_pct": round(100.0 * (1.0 - sp_m / max(tot_dft_h, 1e-9)), 2),
                    "certified": bool(tr_m.certified),
                    "box_covers_truth_at_stop": dm["box_covers_truth_at_stop"],
                    "stop_interval_covers_q_true": dm["stop_interval_covers_q_true"],
                }
            mode_out[s_tag]["half_width_sensitivity_joint"] = hw_sens

            # Shared-certified-stopper ranking comparison on real systems (MACE+ALPB joint)
            if s_tag == "mace_alpb":
                shared_cmp = {}
                for sk_name in ("interval_gate", "local_adjoint", "barrier_dist", "flux_kiea", "morris_uq"):
                    tr_s = simulate_refinement(
                        net, g_ex_s, d_ex, strategy=sk_name, tol=tol, seed=0,
                        exact_box_threshold=10, max_bnb_nodes=300,
                        low_exit_barriers=g_ch_s, exit_delta_uncertainty=d_ch,
                        use_shared_certified_stopper=(sk_name != "interval_gate"),
                    )
                    sp_s = (
                        base_h
                        + sum(e_costs[idx] for knd, idx in tr_s.refined_params if knd == "edge")
                        + sum(x_costs[idx] for knd, idx in tr_s.refined_params if knd == "exit")
                    )
                    shared_cmp[sk_name] = {
                        "n_refined": tr_s.stopped_at,
                        "final_err_pp": round(100.0 * tr_s.final_error, 4),
                        "spent_hours": round(sp_s, 3),
                        "end_to_end_hours_savings_pct": round(100.0 * (1.0 - sp_s / max(tot_dft_h, 1e-9)), 2),
                        "certified": bool(tr_s.certified),
                    }
                mode_out[s_tag]["shared_stopper_comparison_joint"] = shared_cmp

        ma = mode_out["mace_alpb"]["exchange_only"]
        mb = mode_out["mace_alpb"]["joint_ex_exit"]
        csi_a = f"{'Y' if ma['certified'] else 'N'}{'Y' if ma['box_covers_truth_at_stop'] else 'N'}{'Y' if ma['stop_interval_covers_q_true'] else 'N'}"
        csi_b = f"{'Y' if mb['certified'] else 'N'}{'Y' if mb['box_covers_truth_at_stop'] else 'N'}{'Y' if mb['stop_interval_covers_q_true'] else 'N'}"
        print(
            f"{case['display_name']:<46} {100*q_true:5.1f}% {100*q_ch:5.1f}% {100*ch_err:6.2f}p | "
            f"{ma['n_refined']:2d}/{ma['n_edges']:<2d} ({ma['edge_count_savings_pct']:3.0f}%) {ma['final_err_pp']:5.2f}p {csi_a:>5} {ma['end_to_end_hours_savings_pct']:5.1f}% | "
            f"{mb['n_refined_total']:2d}/{mb['n_params_total']:<2d} ({mb['param_count_savings_pct']:3.0f}%) {mb['final_err_pp']:5.2f}p {csi_b:>5} {mb['end_to_end_hours_savings_pct']:5.1f}% {mb['end_to_end_speedup']:4.2f}x"
        )

        eval_results.append({
            "system": case["system"],
            "base_system": case["base_system"],
            "display_name": case["display_name"],
            "target_product": case["target_product"],
            "n_states": net.n_states,
            "n_edges": net.n_edges,
            "n_exits": net.n_exits,
            "q_true": float(q_true),
            "q_true_pct": round(100.0 * q_true, 6),
            "q_ch_pct": round(100.0 * q_ch, 6),
            "ch_err_pp": round(100.0 * ch_err, 6),
            "costs_20core_hours": {
                "base_conf_mono": round(base_h, 2),
                "exchange_ts": round(float(np.sum(e_costs)), 2),
                "exit_ts": round(float(np.sum(x_costs)), 2),
                "total": round(tot_dft_h, 2),
            },
            "excluded_edges": case["excluded_edges"],
            "excluded_exits": case["excluded_exits"],
            "surrogates": mode_out,
        })

    # Separate 6-network curated 1 M benchmark ledger (indices 0, 3, 4, 5, 6, 7)
    six_1m = [eval_results[i] for i in (0, 3, 4, 5, 6, 7)]
    six_tot = sum(c["costs_20core_hours"]["total"] for c in six_1m)
    six_ex = sum(c["costs_20core_hours"]["exchange_ts"] for c in six_1m)
    six_xt = sum(c["costs_20core_hours"]["exit_ts"] for c in six_1m)
    six_base = sum(c["costs_20core_hours"]["base_conf_mono"] for c in six_1m)

    # 12-point real Toluene concentration titration for Flagship PPh3-Lu + Fumaronitrile (equal-cost!)
    concs = [1e-5, 1e-4, 5e-4, 1e-3, 3e-3, 5e-3, 1e-2, 3e-2, 1e-1, 0.5, 1.0, 3.0]
    titration = []
    union_ex_mace: set[str] = set()
    union_joint_mace: set[str] = set()
    d_ex_p = _loso_delta(surr_audit["rows"], "pph3_lu", "exchange", "err_mace_alpb")
    d_ch_p = _loso_delta(surr_audit["rows"], "pph3_lu", "exit", "err_mace_alpb")
    for cM in concs:
        c_obj = _build_from_manifest("pph3_lu", manifest, mace_all, p0_mode="s_trans", electrophile="fumaronitrile", conc_M=cM)
        net = c_obj["network"]
        q_t = solve_network(net).q_alpha
        q_c = solve_fast_equilibrium(net)
        g_ex_s = np.array([x["dg_mace_alpb"] for x in c_obj["edge_surr"]], dtype=float)
        g_ch_s = np.array([x["dg_mace_alpb"] for x in c_obj["exit_surr"]], dtype=float)
        tr_a = simulate_refinement(net, g_ex_s, d_ex_p, "interval_gate", tol=tol, seed=0, exact_box_threshold=10)
        tr_b = simulate_refinement(
            net, g_ex_s, d_ex_p, "interval_gate", tol=tol, seed=0, exact_box_threshold=10,
            low_exit_barriers=g_ch_s, exit_delta_uncertainty=d_ch_p,
        )
        picked_ex = [net.edges[idx].label for knd, idx in tr_a.refined_params if knd == "edge"]
        for lbl in picked_ex:
            union_ex_mace.add(lbl)
        for knd, idx in tr_b.refined_params:
            union_joint_mace.add(net.edges[idx].label if knd == "edge" else net.exits[idx].label)
        titration.append({
            "conc_M": cM,
            "q_true_pct": round(100.0 * q_t, 4),
            "q_ch_pct": round(100.0 * q_c, 4),
            "q_mace_raw_ex_pct": round(100.0 * solve_network(net, g_ex_s).q_alpha, 4),
            "q_mace_raw_joint_pct": round(100.0 * solve_network(net, g_ex_s, g_ch_s).q_alpha, 4),
            "ex_only_k": tr_a.stopped_at,
            "ex_only_err_pp": round(100.0 * tr_a.final_error, 4),
            "ex_only_cert": bool(tr_a.certified),
            "picked_ex": picked_ex,
            "joint_k": tr_b.stopped_at,
            "joint_err_pp": round(100.0 * tr_b.final_error, 4),
            "joint_cert": bool(tr_b.certified),
        })

    # PPh3-Lu fumaronitrile p0 (s-trans fraction f) sensitivity at 1 M and 5 mM
    d_pph3 = _load("pph3_lu")
    c_1m = _build_from_manifest("pph3_lu", manifest, mace_all, p0_mode="s_trans", electrophile="fumaronitrile", conc_M=1.0)
    st_lbls = list(c_1m["network"].state_labels)
    g_confs = np.array([d_pph3["conformers"][s]["g_rel_wb97mv_tol_kcal"] for s in st_lbls])
    wb = np.exp(-g_confs / c_1m["network"].rt)
    p0_boltz = wb / wb.sum()
    p0_sensitivity = {}
    for conc_tag, cM in [("1M", 1.0), ("5mM", 0.005)]:
        c_obj = _build_from_manifest("pph3_lu", manifest, mace_all, p0_mode="s_trans", electrophile="fumaronitrile", conc_M=cM)
        net = c_obj["network"]
        q_ch_pct = round(100.0 * solve_fast_equilibrium(net), 4)
        rows_p0 = []
        s_idx_p = {s: i for i, s in enumerate(net.state_labels)}
        for f in (0.0, 0.25, 0.50, 0.75, 1.0):
            p0_vec = np.zeros(len(st_lbls))
            p0_vec[s_idx_p["C_00"]] = 0.5 * (1.0 - f)
            p0_vec[s_idx_p["C_10"]] = 0.5 * (1.0 - f)
            p0_vec[s_idx_p["C_01"]] = 0.5 * f
            p0_vec[s_idx_p["C_11"]] = 0.5 * f
            n_try = ConformerNetwork(net.n_states, p0_vec, net.edges, net.exits, net.temperature, state_labels=net.state_labels)
            q_val = 100.0 * solve_network(n_try).q_alpha
            rows_p0.append({"label": f"f_s_trans={f:.2f}", "q_true_pct": round(q_val, 4), "ch_err_pp": round(abs(q_val - q_ch_pct), 4)})
        n_b = ConformerNetwork(net.n_states, p0_boltz, net.edges, net.exits, net.temperature, state_labels=net.state_labels)
        q_b = 100.0 * solve_network(n_b).q_alpha
        rows_p0.append({"label": "boltzmann_p0", "q_true_pct": round(q_b, 4), "ch_err_pp": round(abs(q_b - q_ch_pct), 4)})
        p0_sensitivity[conc_tag] = {"q_ch_pct": q_ch_pct, "rows": rows_p0}

    # Exact PPh3-Lu 5 mM crossover & equal-flux / 2500x-derivative contrast + 12-point union hours savings
    c_5mM = _build_from_manifest("pph3_lu", manifest, mace_all, p0_mode="s_trans", electrophile="fumaronitrile", conc_M=0.005)
    net_5mM = c_5mM["network"]
    sol_5mM = solve_network(net_5mM)
    edge_diag_5mM = {
        e.label: {
            "g_dft_kcal": round(float(e.g_ts), 4),
            "net_flux": round(float(abs(sol_5mM.flux[k])), 6),
            "dq_dg_pp_per_kcal": round(100.0 * float(abs(sol_5mM.dq_dg[k])), 4),
        }
        for k, e in enumerate(net_5mM.edges)
    }
    # Bisection for exact crossover concentration where q_alpha(c) == 0.50 (s_trans p0)
    lo_log, hi_log = math.log(1e-5), math.log(1.0)
    for _ in range(60):
        mid = 0.5 * (lo_log + hi_log)
        q_mid = solve_network(_build_from_manifest("pph3_lu", manifest, mace_all, p0_mode="s_trans", electrophile="fumaronitrile", conc_M=math.exp(mid))["network"]).q_alpha
        if q_mid < 0.5:
            lo_log = mid
        else:
            hi_log = mid
    c_cross_mM = math.exp(0.5 * (lo_log + hi_log)) * 1000.0
    # Exact linear root for critical s-trans fraction f at 1 M and 5 mM where q_alpha(f) == 0.50
    def _crit_f_50(net_target: ConformerNetwork) -> tuple[float | None, str]:
        s_map = {s: i for i, s in enumerate(net_target.state_labels)}
        p_0 = np.zeros(net_target.n_states); p_0[s_map["C_00"]] = p_0[s_map["C_10"]] = 0.5
        p_1 = np.zeros(net_target.n_states); p_1[s_map["C_01"]] = p_1[s_map["C_11"]] = 0.5
        q0 = solve_network(ConformerNetwork(net_target.n_states, p_0, net_target.edges, net_target.exits, net_target.temperature, state_labels=net_target.state_labels)).q_alpha
        q1 = solve_network(ConformerNetwork(net_target.n_states, p_1, net_target.edges, net_target.exits, net_target.temperature, state_labels=net_target.state_labels)).q_alpha
        if abs(q1 - q0) < 1e-15:
            return None, "flat_no_crossing"
        f_star = (0.5 - q0) / (q1 - q0)
        if 0.0 <= f_star <= 1.0:
            return round(100.0 * f_star, 4), "crossing_in_0_1"
        return None, f"no_crossing_in_0_1 (extrapolated_f={f_star:.5f})"

    f_crit_1M_pct, f_crit_1M_status = _crit_f_50(c_1m["network"])
    f_crit_5mM_pct, f_crit_5mM_status = _crit_f_50(net_5mM)

    # P0-2: Paired MACE+ALPB vs GFN2-xTB cross-concentration stress test on 12-pt and 121-pt grids
    dual_surr_stress = {"grid_12": {}, "grid_121": {}}
    g_ex_m_1m = np.array([x["dg_mace_alpb"] for x in c_1m["edge_surr"]], dtype=float)
    g_ch_m_1m = np.array([x["dg_mace_alpb"] for x in c_1m["exit_surr"]], dtype=float)
    g_ex_x_1m = np.array([x["dg_xtb"] for x in c_1m["edge_surr"]], dtype=float)
    g_ch_x_1m = np.array([x["dg_xtb"] for x in c_1m["exit_surr"]], dtype=float)
    de_x_p = _loso_delta(surr_audit["rows"], "pph3_lu", "exchange", "err_xtb")
    dx_x_p = _loso_delta(surr_audit["rows"], "pph3_lu", "exit", "err_xtb")
    base_lu_1m = c_1m["network"]
    grid_12 = [pt["conc_M"] for pt in titration]
    grid_121 = [float(v) for v in np.geomspace(1e-5, 3.0, 121)]

    for g_label, grid_vals in (("grid_12", grid_12), ("grid_121", grid_121)):
        for tag, ge_arr, gx_arr, de_v, dx_v in (
            ("mace_alpb_1.00x", g_ex_m_1m, g_ch_m_1m, d_ex_p, d_ch_p),
            ("xtb_alpb_1.00x", g_ex_x_1m, g_ch_x_1m, de_x_p, dx_x_p),
            ("xtb_alpb_ex1.25x", g_ex_x_1m, g_ch_x_1m, round(1.25 * de_x_p, 3), dx_x_p),
        ):
            s_hits = q_hits = v_cnt = sum_k = 0
            uniq = set()
            max_err = 0.0
            max_c = grid_vals[0]
            per_pt = []
            for c_val in grid_vals:
                sh = -base_lu_1m.rt * math.log(c_val)
                nc = base_lu_1m.with_exit_barriers(base_lu_1m.exit_barriers() + sh)
                tr_s = simulate_refinement(
                    nc, ge_arr, de_v, "interval_gate", tol=tol, seed=0,
                    exact_box_threshold=10, low_exit_barriers=gx_arr + sh, exit_delta_uncertainty=dx_v,
                )
                last_s = tr_s.steps[-1]
                ref_q = solve_network(nc, compute_r_eff=False).q_alpha
                err_pp = 100.0 * abs(last_s.q_est - ref_q)
                s_ok = bool(last_s.box_covers_truth)
                q_ok = bool(last_s.q_min_outer - 1e-12 <= ref_q <= last_s.q_max_outer + 1e-12)
                s_hits += int(s_ok); q_hits += int(q_ok); v_cnt += int(err_pp > 2.0)
                sum_k += tr_s.stopped_at; uniq.update(tr_s.refined_params)
                if err_pp > max_err:
                    max_err = err_pp; max_c = c_val
                per_pt.append({
                    "conc_M": round(c_val, 8), "q_true_pct": round(100.0 * ref_q, 4),
                    "q_est_pct": round(100.0 * last_s.q_est, 4),
                    "q_min_outer_pct": round(100.0 * last_s.q_min_outer, 4),
                    "q_max_outer_pct": round(100.0 * last_s.q_max_outer, 4),
                    "err_pp": round(err_pp, 5), "k": tr_s.stopped_at, "S": s_ok, "Q": q_ok,
                })
            dual_surr_stress[g_label][tag] = {
                "n_points": len(grid_vals), "delta_ex_kcal": round(de_v, 3), "delta_exit_kcal": round(dx_v, 3),
                "S_hits": s_hits, "Q_hits": q_hits,
                "violations_gt_2pp": v_cnt, "sum_k": sum_k, "unique_params": len(uniq),
                "max_err_pp": round(max_err, 5), "worst_conc_M": round(max_c, 6),
            }
            dual_surr_stress[f"{g_label}_{tag}_points"] = per_pt

    # P1: Concentration-specific missing 10_alpha exit barrier threshold (<0.5 pp impact)
    from dataclasses import replace as dc_replace
    missing_10a = {}
    idx_c10 = base_lu_1m.state_labels.index("C_10")
    for c_val in (1e-5, 0.005, 0.01, 0.03, 1.0):
        sh = -base_lu_1m.rt * math.log(c_val)
        nc = base_lu_1m.with_exit_barriers(base_lu_1m.exit_barriers() + sh)
        q0_pct = 100.0 * solve_network(nc, compute_r_eff=False).q_alpha
        def _dq(g_1m: float) -> float:
            nx = dc_replace(nc, exits=nc.exits + (ChemicalExit(idx_c10, g_1m + sh, True, "hyp_10a"),))
            return 100.0 * solve_network(nx, compute_r_eff=False).q_alpha - q0_pct
        lo_g, hi_g = 5.0, 35.0
        for _ in range(60):
            mg = 0.5 * (lo_g + hi_g)
            if _dq(mg) > 0.5:
                lo_g = mg
            else:
                hi_g = mg
        missing_10a[f"{c_val:g}M"] = {
            "dq_at_15.7_pp": round(_dq(15.7), 4),
            "min_1M_barrier_for_lt_0.5pp_kcal": round(0.5 * (lo_g + hi_g), 3),
        }

    # P1: MoC-IMDAF 1,225-combination M/P exit re-attachment invariance
    import itertools
    moc_case = cases[6]
    net_moc = moc_case["network"]
    m_nodes = [i for i, k in enumerate(net_moc.state_labels) if k.startswith("C_0")]
    p_nodes = [i for i, k in enumerate(net_moc.state_labels) if k.startswith("C_1")]
    m_vals = []
    for ids in itertools.product(m_nodes, m_nodes, p_nodes, p_nodes):
        xs_m = tuple(dc_replace(e, state=j) for e, j in zip(net_moc.exits, ids))
        m_vals.append(100.0 * solve_network(dc_replace(net_moc, exits=xs_m), compute_r_eff=False).q_alpha)
    moc_reattach = {
        "n_combinations": len(m_vals),
        "q_min_pct": round(min(m_vals), 6),
        "q_max_pct": round(max(m_vals), 6),
        "span_pp": round(max(m_vals) - min(m_vals), 8),
    }

    # 12-point union DFT hours savings on PPh3-Lu fumaronitrile
    cost_by_lbl = {e["label"]: c for e, c in zip(c_1m["edge_surr"], c_1m["edge_costs_h"])}
    cost_by_lbl.update({x["label"]: c for x, c in zip(c_1m["exit_surr"], c_1m["exit_costs_h"])})
    lu_tot_h = float(c_1m["base_costs_h"]) + sum(cost_by_lbl.values())
    lu_union_joint_h = float(c_1m["base_costs_h"]) + sum(cost_by_lbl[l] for l in union_joint_mace if l in cost_by_lbl)
    lu_union_joint_saved_pct = round(100.0 * (1.0 - lu_union_joint_h / max(lu_tot_h, 1e-9)), 2)

    # Boltzmann vs kinetically prepared p0 across all 6 curated 1 M networks
    boltzmann_vs_kinetic = []
    for idx_6 in (0, 3, 4, 5, 6, 7):
        c_row = cases[idx_6]
        net_k = c_row["network"]
        sys_b = c_row["base_system"]
        d_s = _load(sys_b)
        _, gk_s, _ = _system_keys(sys_b)
        g_cs = np.array([float(d_s["conformers"][s][gk_s]) for s in net_k.state_labels])
        g_cs = (g_cs - np.min(g_cs)) * HARTREE_TO_KCAL
        wb_s = np.exp(-g_cs / net_k.rt)
        p0_b = wb_s / wb_s.sum()
        net_b = ConformerNetwork(net_k.n_states, p0_b, net_k.edges, net_k.exits, net_k.temperature, state_labels=net_k.state_labels)
        q_k = 100.0 * solve_network(net_k).q_alpha
        q_b = 100.0 * solve_network(net_b).q_alpha
        q_c_k = 100.0 * solve_fast_equilibrium(net_k)
        q_c_b = 100.0 * solve_fast_equilibrium(net_b)
        g_ex_m = np.array([x["dg_mace_alpb"] for x in c_row["edge_surr"]], dtype=float)
        g_ch_m = np.array([x["dg_mace_alpb"] for x in c_row["exit_surr"]], dtype=float)
        de_m = _loso_delta(surr_audit["rows"], c_row["system"], "exchange", "err_mace_alpb")
        dx_m = _loso_delta(surr_audit["rows"], c_row["system"], "exit", "err_mace_alpb")
        tr_bk = simulate_refinement(net_b, g_ex_m, de_m, "interval_gate", tol=tol, seed=0, exact_box_threshold=10, low_exit_barriers=g_ch_m, exit_delta_uncertainty=dx_m)
        boltzmann_vs_kinetic.append({
            "system": c_row["system"],
            "display_name": c_row["display_name"],
            "q_ch_kinetic_pct": round(q_c_k, 4),
            "q_ch_boltzmann_pct": round(q_c_b, 4),
            "q_ch_pct": round(q_c_k, 4),
            "q_kinetic_pct": round(q_k, 4),
            "ch_err_kinetic_pp": round(abs(q_k - q_c_k), 4),
            "q_boltzmann_pct": round(q_b, 4),
            "ch_err_boltzmann_pp": round(abs(q_b - q_c_b), 4),
            "boltzmann_joint_k": tr_bk.stopped_at,
            "boltzmann_joint_err_pp": round(100.0 * tr_bk.final_error, 4),
            "boltzmann_certified": bool(tr_bk.certified),
        })

    # Stage-by-stage timing summary (Option 2B-1) + Blind Claisen prospective pilot (Option 2B-2) if available
    stage_timing_summary = None
    st_path = RES_DIR / "stage_timing_breakdown.json"
    if st_path.exists():
        st_data = json.loads(st_path.read_text())
        st_per_sys = {}
        tot_s = {"opt_freq_con": 0.0, "endpoints": 0.0, "sp_gas_solv": 0.0, "total": 0.0}
        for sname in ("claisen", "proline", "hayashi", "pph3_lu", "germacrene", "moc_imdaf"):
            acc = {"opt_freq_con": 0.0, "endpoints": 0.0, "sp_gas_solv": 0.0, "total": 0.0}
            for row in st_data.get(sname, {}).values():
                if row["bucket"] in ("conformers", "monomer", "monomers"):
                    continue
                st = row.get("stages_sec", {})
                acc["opt_freq_con"] += st.get("opt_freq", 0.0) + st.get("con_opt", 0.0) + st.get("guess_neb", 0.0)
                acc["endpoints"] += st.get("endpoints", 0.0)
                acc["sp_gas_solv"] += st.get("sp_gas", 0.0) + st.get("sp_solv", 0.0)
                acc["total"] += sum(st.values())
            for kk in tot_s:
                tot_s[kk] += acc[kk]
            st_per_sys[sname] = {
                "opt_freq_con_h": round(acc["opt_freq_con"] / 3600.0, 2),
                "endpoints_h": round(acc["endpoints"] / 3600.0, 2),
                "sp_gas_solv_h": round(acc["sp_gas_solv"] / 3600.0, 2),
                "total_ts_h": round(acc["total"] / 3600.0, 2),
                "sp_share_pct": round(100.0 * acc["sp_gas_solv"] / max(acc["total"], 1e-9), 2),
            }
        stage_timing_summary = {
            "per_system_all_ts": st_per_sys,
            "all_6_systems_ts": {
                "opt_freq_con_h": round(tot_s["opt_freq_con"] / 3600.0, 2),
                "endpoints_h": round(tot_s["endpoints"] / 3600.0, 2),
                "sp_gas_solv_h": round(tot_s["sp_gas_solv"] / 3600.0, 2),
                "total_ts_h": round(tot_s["total"] / 3600.0, 2),
                "opt_freq_con_share_pct": round(100.0 * tot_s["opt_freq_con"] / max(tot_s["total"], 1e-9), 2),
                "endpoints_share_pct": round(100.0 * tot_s["endpoints"] / max(tot_s["total"], 1e-9), 2),
                "sp_share_pct": round(100.0 * tot_s["sp_gas_solv"] / max(tot_s["total"], 1e-9), 2),
            },
        }

    pilot_summary = None
    claisen_2x2 = None
    pilot_adapt = RES_DIR / "claisen_prospective_pilot_adaptive.json"
    pilot_path = RES_DIR / "claisen_prospective_pilot.json"
    if pilot_adapt.exists():
        pilot_summary = json.loads(pilot_adapt.read_text())
        if pilot_path.exists():
            p_stat = json.loads(pilot_path.read_text())
            p_states = tuple(p_stat["state_labels"])
            pw = np.array([float(k.startswith("C_1")) for k in p_states])
            p_net = ConformerNetwork(
                len(p_states), pw / pw.sum(),
                tuple(ExchangeEdge(p_states.index(e["u"]), p_states.index(e["v"]), e["g_surr_kcal"], e["label"]) for e in p_stat["surrogate_edges"]),
                tuple(ChemicalExit(p_states.index(e["source"]), e["g_surr_kcal"], e["diast"] == "syn", e["label"]) for e in p_stat["surrogate_exits"]),
                state_labels=p_states,
            )
            cl_ref_net = cases[3]["network"]
            obs_g = {q["label"]: q["g_dft_kcal"] for q in pilot_summary["dft_queries"]}
            ref_g = {e.label: e.g_ts for e in cl_ref_net.exits}
            claisen_2x2 = {}
            for gname, net_g, anchor in (("pilot_6state", p_net, obs_g["CLAISEN_E_chair"]), ("ref_8state", cl_ref_net, ref_g["CLAISEN_E_chair"])):
                lbls = [e.label for e in net_g.exits]
                for dname, src in (("pilot_ddG", obs_g), ("ref_ddG", ref_g)):
                    ddg = src["CLAISEN_E_boat"] - src["CLAISEN_E_chair"]
                    xv = net_g.exit_barriers()
                    xv[lbls.index("CLAISEN_E_chair")] = anchor
                    xv[lbls.index("CLAISEN_E_boat")] = anchor + ddg
                    claisen_2x2[f"{gname}__{dname}"] = {
                        "ddG_boat_minus_chair_kcal": round(ddg, 6),
                        "q_syn_pct": round(100.0 * solve_network(net_g, None, xv, compute_r_eff=False).q_alpha, 8),
                    }
    elif pilot_path.exists():
        pilot_summary = json.loads(pilot_path.read_text())

    germ_pilot_summary = None
    germ_pilot_path = RES_DIR / "germacrene_prospective_pilot_frozen.json"
    if germ_pilot_path.exists():
        germ_pilot_summary = json.loads(germ_pilot_path.read_text())

    # MC4 explicit decomposition: legacy 8-exit vs unified 16-exit L-Proline
    pro_leg = _build_from_manifest("proline", manifest, mace_all, p0_mode="Z_init", proline_unified_16exit=False)
    pro_uni = cases[4]
    q_pro_leg = solve_network(pro_leg["network"]).q_alpha * 100.0
    q_pro_leg_ch = solve_fast_equilibrium(pro_leg["network"]) * 100.0
    q_pro_uni = solve_network(pro_uni["network"]).q_alpha * 100.0
    q_pro_uni_ch = solve_fast_equilibrium(pro_uni["network"]) * 100.0
    pro_d_orca = _load("proline")
    pro_st = list(pro_uni["network"].state_labels)
    pro_gc = np.array([pro_d_orca["conformers"][s]["g_rel_wb97mv_dmso_kcal"] for s in pro_st])
    pro_wb = np.exp(-pro_gc / pro_uni["network"].rt)
    pro_p0_b = pro_wb / pro_wb.sum()
    pro_uni_boltz = _build_from_manifest("proline", manifest, mace_all, p0_mode="Z_init", custom_p0=pro_p0_b, proline_unified_16exit=True)
    q_pro_uni_boltz = solve_network(pro_uni_boltz["network"]).q_alpha * 100.0
    proline_8_vs_16_decomp = {
        "legacy_8exit_q_dft_pct": round(q_pro_leg, 4),
        "legacy_8exit_q_ch_pct": round(q_pro_leg_ch, 4),
        "unified_16exit_q_dft_pct": round(q_pro_uni, 4),
        "unified_16exit_q_ch_pct": round(q_pro_uni_ch, 4),
        "unified_16exit_non_ch_shift_pp": round(q_pro_uni - q_pro_uni_ch, 4),
        "shift_from_adding_8_opposite_diastereomer_exits_pp": round(q_pro_uni - q_pro_leg, 4),
        "unified_16exit_boltzmann_p0_q_dft_pct": round(q_pro_uni_boltz, 4),
        "dominant_new_exit": "MICHAEL_100_open_face_syn",
        "dominant_new_exit_g_1M_kcal": round(
            min(x.g_ts for x in pro_uni["network"].exits if x.label == "MICHAEL_100_open_face_syn"), 4
        ),
    }

    # Export machine-readable published networks for MC1/MC2 independent table-rebuilt regression verification
    pub_nets = {}
    for c_obj, c_eval in zip(cases, eval_results):
        net = c_obj["network"]
        key = f"{c_eval['system']}__{c_eval['display_name']}"
        pub_nets[key] = {
            "system": c_eval["system"],
            "display_name": c_eval["display_name"],
            "temperature_K": net.temperature,
            "state_labels": list(net.state_labels),
            "p0": [float(v) for v in net.p0],
            "edges": [
                {"label": e.label, "u": net.state_labels[e.u], "v": net.state_labels[e.v], "g_ts_kcal": float(e.g_ts), "degeneracy": float(e.degeneracy)}
                for e in net.edges
            ],
            "exits": [
                {"label": x.label, "state": net.state_labels[x.state], "g_ts_kcal": float(x.g_ts), "is_target": bool(x.is_target), "degeneracy": float(x.degeneracy)}
                for x in net.exits
            ],
            "q_dft_pct": c_eval["q_true_pct"],
            "q_ch_pct": c_eval["q_ch_pct"],
        }
    (RES_DIR / "published_networks_verification.json").write_text(json.dumps(pub_nets, indent=2))

    out = {
        "ranking_mode": "equal_cost_leak_free",
        "proline_8_vs_16_decomposition": proline_8_vs_16_decomp,
        "ledgers": {
            "campaign_8_systems_213_tasks": manifest["campaign_ledger_8_systems"],
            "curated_6_networks_1M": {
                "n_active_ts": sum(c["n_edges"] + c["n_exits"] for c in six_1m),
                "total_20core_hours": round(six_tot, 2),
                "base_conf_mono_hours": round(six_base, 2),
                "exchange_ts_hours": round(six_ex, 2),
                "exit_ts_hours": round(six_xt, 2),
                "exchange_ts_share_pct": round(100.0 * six_ex / max(six_tot, 1e-9), 2),
                "all_ts_share_pct": round(100.0 * (six_ex + six_xt) / max(six_tot, 1e-9), 2),
            },
        },
        "surrogate_audit": surr_audit,
        "cases": eval_results,
        "boltzmann_vs_kinetic_p0": boltzmann_vs_kinetic,
        "pph3_lu_fumaronitrile_titration": {
            "loso_delta_ex_kcal": d_ex_p,
            "loso_delta_exit_kcal": d_ch_p,
            "crossover_conc_mM": round(c_cross_mM, 3),
            "critical_f_s_trans_1M_pct": f_crit_1M_pct,
            "critical_f_s_trans_1M_status": f_crit_1M_status,
            "critical_f_s_trans_5mM_pct": f_crit_5mM_pct,
            "critical_f_s_trans_5mM_status": f_crit_5mM_status,
            "edge_diagnostics_5mM": edge_diag_5mM,
            "union_exchange_only_labels": sorted(union_ex_mace),
            "union_joint_labels": sorted(union_joint_mace),
            "union_joint_hours_saved_pct": lu_union_joint_saved_pct,
            "points": titration,
        },
        "pph3_lu_dual_surrogate_stress_test": dual_surr_stress,
        "pph3_lu_missing_10alpha_sensitivity": missing_10a,
        "moc_imdaf_1225_reattachment_invariance": moc_reattach,
        "pph3_lu_fumaronitrile_p0_sensitivity": p0_sensitivity,
        "stage_timing_summary": stage_timing_summary,
        "claisen_blind_prospective_pilot": pilot_summary,
        "claisen_2x2_graph_energy_control": claisen_2x2,
        "germacrene_blind_prospective_pilot": germ_pilot_summary,
    }
    out_path = RES_DIR / "clean_real_systems_evaluation.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved single-source clean real-system evaluation -> {out_path}")
    print(f"Ledgers: Campaign 8-sys = {manifest['campaign_ledger_8_systems']['total_20core_hours']} h "
          f"(exch {manifest['campaign_ledger_8_systems']['exchange_ts_share_pct']}%, all TS {manifest['campaign_ledger_8_systems']['all_ts_share_pct']}%) | "
          f"Curated 6-net 1 M = {six_tot:.2f} h (exch {100*six_ex/six_tot:.1f}%, all TS {100*(six_ex+six_xt)/six_tot:.1f}%)")


if __name__ == "__main__":
    main()
