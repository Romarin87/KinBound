"""Universal 20-core single-task ORCA 6.1.1 runner & assembler for all 8 real systems.

Each stationary point runs on 20 CPU cores (%pal nprocs 20 end, %maxcore 3500) in its own
queued HPC job, writing atomically to <out_root>/_results/<task_key>.json and reusing any
already-completed ORCA job.out files from prior runs.

Usage:
  python -u real_systems/run_single_task.py --system pd_tsuji --list-pending --stage 1
  python -u real_systems/run_single_task.py --system pd_tsuji --run syn_exo
  python -u real_systems/run_single_task.py --system pd_tsuji --assemble
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "real_systems"))

os.environ.setdefault("ORCA_NPROCS", "20")
os.environ.setdefault("ORCA_MAXCORE", "3500")

from orca_mpi_env import atomic_write_json

HARTREE_TO_KCAL = 627.5094740631
RES_DIR = ROOT / "results" / "real_systems"


def _out_root(system: str) -> Path:
    mapping = {
        "lu_electrophiles": ROOT / "real_systems" / "lu_electrophiles_orca",
        "claisen": ROOT / "real_systems" / "claisen_orca",
        "proline": ROOT / "real_systems" / "proline_orca",
        "pph3_lu": ROOT / "real_systems" / "pph3_lu_orca",
        "pd_tsuji": ROOT / "real_systems" / "pd_tsuji_orca",
        "hayashi": ROOT / "real_systems" / "hayashi_orca",
        "germacrene": ROOT / "real_systems" / "germacrene_orca",
        "moc_imdaf": ROOT / "real_systems" / "moc_imdaf_orca",
    }
    return mapping[system]


def _json_path(system: str) -> Path:
    return RES_DIR / f"{system}_orca.json"


def _safe_key(k: str) -> str:
    return k.replace("/", "__")


def _load_merged_state(system: str) -> dict:
    """Load existing master JSON (if any) merged with all atomic per-task _results/*.json."""
    out_root = _out_root(system)
    jp = _json_path(system)
    if jp.exists():
        data = json.loads(jp.read_text())
    else:
        data = _empty_master(system)

    rdir = out_root / "_results"
    if rdir.exists():
        for p in sorted(rdir.glob("*.json")):
            rec = json.loads(p.read_text())
            _insert_record(system, data, rec)
    return data


def _empty_master(system: str) -> dict:
    if system == "lu_electrophiles":
        return {
            "fumaronitrile": {"monomer": {}, "chemical_ts": {}},
            "dicyanoethene": {"monomer": {}, "chemical_ts": {}},
        }
    if system == "claisen":
        return {"name": "Crotyl_Eschenmoser_Claisen_C9H17NO", "conformers": {}, "exchange_ts": {}, "claisen_ts": {}}
    if system == "proline":
        return {"name": "Proline_Propanal_Nitropropene_DMSO", "monomer": {}, "conformers": {}, "exchange_ts": {}, "michael_ts": {}}
    if system == "pph3_lu":
        return {"name": "Full_PPh3_Lu_3plus2_Toluene", "monomers": {}, "conformers": {}, "exchange_ts": {}, "chemical_ts": {}}
    if system == "pd_tsuji":
        return {"name": "Pd_dppe_Tsuji_Trost_64_74atom_THF", "monomer": {}, "conformers": {}, "isomer_ts": {}, "attack_ts": {}}
    if system == "hayashi":
        return {"name": "Hayashi_Jorgensen_57_68atom_CH2Cl2", "monomer": {}, "conformers": {}, "exchange_ts": {}, "michael_ts": {}}
    if system == "germacrene":
        return {"name": "Germacrene_A_Macrocycle_Cope_C15H24", "conformers": {}, "flip_ts": {}, "cope_ts": {}}
    if system == "moc_imdaf":
        return {"name": "Atropisomeric_MoC_IMDAF_C19H23NO2_16conf", "conformers": {}, "exchange_ts": {}, "imdaf_ts": {}}
    raise ValueError(f"Unknown system: {system}")


def _insert_record(system: str, master: dict, rec: dict) -> None:
    kind = rec["kind"]
    lbl = rec["lbl"]
    payload = rec["data"]
    if system == "lu_electrophiles":
        ename = rec["ename"]
        master.setdefault(ename, {"monomer": {}, "chemical_ts": {}})
        if kind == "monomer":
            master[ename]["monomer"] = payload
        else:
            master[ename]["chemical_ts"][lbl] = payload
    elif system == "claisen":
        bucket = "conformers" if kind == "conf" else ("exchange_ts" if kind == "exchange_ts" else "claisen_ts")
        master[bucket][lbl] = payload
    elif system in ("proline", "hayashi"):
        if kind == "monomer":
            master["monomer"] = payload
        elif kind == "conf":
            master["conformers"][lbl] = payload
        elif kind == "exchange_ts":
            master["exchange_ts"][lbl] = payload
        else:
            master["michael_ts"][lbl] = payload
    elif system == "pph3_lu":
        if kind == "monomer":
            master["monomers"][lbl] = payload
        elif kind == "conf":
            master["conformers"][lbl] = payload
        elif kind == "exchange_ts":
            master["exchange_ts"][lbl] = payload
        else:
            master["chemical_ts"][lbl] = payload
    elif system == "pd_tsuji":
        if kind == "monomer":
            master["monomer"] = payload
        elif kind == "conf":
            master["conformers"][lbl] = payload
        elif kind == "neb_ts":
            master["isomer_ts"][lbl] = payload
        else:
            master["attack_ts"][lbl] = payload
    elif system == "germacrene":
        bucket = "conformers" if kind == "conf" else ("flip_ts" if kind == "neb_flip" else "cope_ts")
        master[bucket][lbl] = payload
    elif system == "moc_imdaf":
        bucket = "conformers" if kind == "conf" else ("exchange_ts" if kind == "exchange_ts" else "imdaf_ts")
        master[bucket][lbl] = payload


def _is_done(system: str, master: dict, task_key: str) -> bool:
    if system == "lu_electrophiles":
        ename, lbl = task_key.split("/", 1)
        if lbl == "monomer":
            return bool(master.get(ename, {}).get("monomer", {}).get("coords"))
        return bool(master.get(ename, {}).get("chemical_ts", {}).get(lbl, {}).get("coords"))
    if system in ("proline", "hayashi"):
        if task_key == "nitropropene":
            return bool(master.get("monomer", {}).get("coords"))
        for b in ("conformers", "exchange_ts", "michael_ts"):
            if master.get(b, {}).get(task_key, {}).get("coords"):
                return True
        return False
    if system == "pd_tsuji":
        if task_key == "me2nh":
            return bool(master.get("monomer", {}).get("coords"))
        for b in ("conformers", "isomer_ts", "attack_ts"):
            if master.get(b, {}).get(task_key, {}).get("coords"):
                return True
        return False
    for b in ("monomers", "conformers", "exchange_ts", "claisen_ts", "chemical_ts", "flip_ts", "cope_ts", "imdaf_ts"):
        if master.get(b, {}).get(task_key, {}).get("coords"):
            return True
    return False


def build_tasks(system: str, stage: str, master: dict) -> tuple[dict[str, tuple], callable]:
    """Return ({task_key: worker_args_tuple}, worker_fn) for the requested system & stage."""
    out_root = _out_root(system)
    out_root.mkdir(parents=True, exist_ok=True)
    tasks: dict[str, tuple] = {}

    if system == "lu_electrophiles":
        import qc_lu_electrophiles as m

        lu_mace = json.loads((ROOT / "results" / "lu_allenoate_mace_results.json").read_text())
        conf_coords = {k: np.asarray(v["mace"]["coords"], dtype=float) for k, v in lu_mace["conformers"].items()}
        if stage in ("1", "all"):
            for ename, (syms, builder) in m.ELECTROPHILES.items():
                tasks[f"{ename}/monomer"] = (ename, "monomer", "monomer", syms, builder().tolist(), {}, str(out_root))
        if stage in ("2", "all"):
            for ename, (syms, builder) in m.ELECTROPHILES.items():
                # Ensure monomer coords exist (reuse completed monomer job.xyz if master json doesn't have it yet)
                mono_xyz = out_root / ename / "monomer" / "wb97x3c" / "job.xyz"
                if master.get(ename, {}).get("monomer", {}).get("coords"):
                    mono_c = np.asarray(master[ename]["monomer"]["coords"], dtype=float)
                elif mono_xyz.exists():
                    mono_c = m.read_xyz(mono_xyz)
                else:
                    continue
                comb_syms = m.ADDUCT_SYMBOLS + syms
                for ck in ("C_00", "C_01", "C_10", "C_11"):
                    bits_str = ck.split("_")[1]
                    for site in ("alpha", "gamma"):
                        lbl = f"CHEM_{bits_str}_{site}"
                        atk_idx = 2 if site == "alpha" else 3
                        init_c = m.place_electrophile_for_attack(conf_coords[ck], mono_c, site, r_cc=2.20)
                        meta = {
                            "atk_idx": atk_idx,
                            "elec_beta": 26,
                            "site": site,
                            "adduct_coords": conf_coords[ck].tolist(),
                            "mono_coords": mono_c.tolist(),
                        }
                        tasks[f"{ename}/{lbl}"] = (ename, "chemical_ts", lbl, comb_syms, init_c.tolist(), meta, str(out_root))
        return tasks, m.worker

    if system == "claisen":
        import qc_claisen_orca as m

        ez_vals, co_vals, al_vals = (0.0, 180.0), (20.0, 175.0), (75.0, 175.0)
        for b0 in (0, 1):
            for b1 in (0, 1):
                for b2 in (0, 1):
                    lbl = f"C_{b0}{b1}{b2}"
                    c = m.build_claisen_conformer(ez_vals[b0], co_vals[b1], al_vals[b2])
                    tasks[lbl] = ("conf", lbl, c.tolist(), {"bits": [b0, b1, b2]}, str(out_root))
                    if b0 == 0:
                        k = f"TS_0{b1}{b2}_1{b1}{b2}_EZ"
                        c = m.build_claisen_conformer(90.0, co_vals[b1], al_vals[b2])
                        tasks[k] = ("exchange_ts", k, c.tolist(), {"u": [0, b1, b2], "v": [1, b1, b2], "axis": "EZ", "mid_ang": 90.0}, str(out_root))
                    if b1 == 0:
                        k = f"TS_{b0}0{b2}_{b0}1{b2}_CO"
                        c = m.build_claisen_conformer(ez_vals[b0], 95.0, al_vals[b2])
                        tasks[k] = ("exchange_ts", k, c.tolist(), {"u": [b0, 0, b2], "v": [b0, 1, b2], "axis": "CO", "mid_ang": 95.0}, str(out_root))
                    if b2 == 0:
                        k = f"TS_{b0}{b1}0_{b0}{b1}1_allyl"
                        c = m.build_claisen_conformer(ez_vals[b0], co_vals[b1], 125.0)
                        tasks[k] = ("exchange_ts", k, c.tolist(), {"u": [b0, b1, 0], "v": [b0, b1, 1], "axis": "allyl", "mid_ang": 125.0}, str(out_root))
        for is_E, tag_ez in ((False, "Z"), (True, "E")):
            for boat, tag_cb in ((False, "chair"), (True, "boat")):
                lbl = f"CLAISEN_{tag_ez}_{tag_cb}"
                c = m.build_claisen_33_ts(is_E=is_E, boat=boat)
                tasks[lbl] = ("claisen_ts", lbl, c.tolist(), {"is_E": is_E, "boat": boat}, str(out_root))
        return tasks, m.worker

    if system == "proline":
        import qc_proline_orca as m

        ez_vals, cn_vals, ch_vals = (180.0, 0.0), (170.0, -15.0), (15.0, 175.0)
        if stage in ("1", "all"):
            tasks["nitropropene"] = ("monomer", "nitropropene", m.NITROPROPENE_SYMBOLS, m.build_nitropropene().tolist(), {}, str(out_root))
            for b0 in (0, 1):
                for b1 in (0, 1):
                    for b2 in (0, 1):
                        lbl = f"C_{b0}{b1}{b2}"
                        c = m.build_enamine(ez_vals[b0], cn_vals[b1], ch_vals[b2])
                        tasks[lbl] = ("conf", lbl, m.ENAMINE_SYMBOLS, c.tolist(), {"bits": [b0, b1, b2]}, str(out_root))
                        if b0 == 0:
                            k = f"TS_0{b1}{b2}_1{b1}{b2}_EZ"
                            c_ts = m.build_enamine(90.0, cn_vals[b1], ch_vals[b2])
                            tasks[k] = ("exchange_ts", k, m.ENAMINE_SYMBOLS, c_ts.tolist(), {"u": [0, b1, b2], "v": [1, b1, b2], "axis": "EZ", "mid_ang": 90.0}, str(out_root))
                        if b1 == 0:
                            k = f"TS_{b0}0{b2}_{b0}1{b2}_CN"
                            c_ts = m.build_enamine(ez_vals[b0], 85.0, ch_vals[b2])
                            tasks[k] = ("exchange_ts", k, m.ENAMINE_SYMBOLS, c_ts.tolist(), {"u": [b0, 0, b2], "v": [b0, 1, b2], "axis": "CN", "mid_ang": 85.0}, str(out_root))
                        if b2 == 0:
                            k = f"TS_{b0}{b1}0_{b0}{b1}1_COOH"
                            c_ts = m.build_enamine(ez_vals[b0], cn_vals[b1], 95.0)
                            tasks[k] = ("exchange_ts", k, m.ENAMINE_SYMBOLS, c_ts.tolist(), {"u": [b0, b1, 0], "v": [b0, b1, 1], "axis": "COOH", "mid_ang": 95.0}, str(out_root))
        if stage in ("2", "all") and master.get("monomer", {}).get("coords") and len(master.get("conformers", {})) == 8:
            comb_syms = m.ENAMINE_SYMBOLS + m.NITROPROPENE_SYMBOLS
            np_coords = np.asarray(master["monomer"]["coords"], dtype=float)
            for b0 in (0, 1):
                for b1 in (0, 1):
                    c0 = master["conformers"][f"C_{b0}{b1}0"]
                    c1 = master["conformers"][f"C_{b0}{b1}1"]
                    g0 = c0["g_wb97mv_dmso_eh"] if c0["g_wb97mv_dmso_eh"] is not None else 0.0
                    g1 = c1["g_wb97mv_dmso_eh"] if c1["g_wb97mv_dmso_eh"] is not None else 0.0
                    b2_best = 0 if g0 <= g1 else 1
                    en_coords = np.asarray(master["conformers"][f"C_{b0}{b1}{b2_best}"]["coords"], dtype=float)
                    for face_sign, ftag in ((+1.0, "cooh_face"), (-1.0, "open_face")):
                        lbl = f"MICHAEL_{b0}{b1}{b2_best}_{ftag}"
                        init_c = m.place_nitropropene_for_attack(en_coords, np_coords, face_sign, r_cc=2.15)
                        meta = {"source_bits": [b0, b1, b2_best], "face": ftag, "face_sign": face_sign,
                                "enamine_coords": en_coords.tolist(), "nitro_coords": np_coords.tolist()}
                        tasks[lbl] = ("michael_ts", lbl, comb_syms, init_c.tolist(), meta, str(out_root))
        return tasks, m.worker

    if system == "pph3_lu":
        import qc_pph3_lu_orca as m

        ze_vals, est_vals = (0.0, 180.0), (0.0, 180.0)
        if stage in ("1", "all"):
            tasks["acrolein"] = ("monomer", "acrolein", m.ACROLEIN_SYMBOLS, m.build_acrolein().tolist(), {}, str(out_root))
            tasks["fumaronitrile"] = ("monomer", "fumaronitrile", m.FUMARONITRILE_SYMBOLS, m.build_fumaronitrile().tolist(), {}, str(out_root))
            for b0 in (0, 1):
                for b1 in (0, 1):
                    c = m.build_pph3_adduct(ze_vals[b0], est_vals[b1])
                    tasks[f"C_{b0}{b1}"] = ("conf", f"C_{b0}{b1}", m.PPH3_ADDUCT_SYMBOLS, c.tolist(), {"bits": [b0, b1]}, str(out_root))
            for b1 in (0, 1):
                k = f"EX_0{b1}_1{b1}_ZE"
                c = m.build_pph3_adduct(90.0, est_vals[b1])
                tasks[k] = ("exchange_ts", k, m.PPH3_ADDUCT_SYMBOLS, c.tolist(), {"u": [0, b1], "v": [1, b1], "axis": "ZE", "mid_ang": 90.0}, str(out_root))
            for b0 in (0, 1):
                k = f"EX_{b0}0_{b0}1_est"
                c = m.build_pph3_adduct(ze_vals[b0], 90.0)
                tasks[k] = ("exchange_ts", k, m.PPH3_ADDUCT_SYMBOLS, c.tolist(), {"u": [b0, 0], "v": [b0, 1], "axis": "est", "mid_ang": 90.0}, str(out_root))
        if stage in ("2", "all") and len(master.get("monomers", {})) == 2 and len(master.get("conformers", {})) == 4:
            for ename, msyms in (("acrolein", m.ACROLEIN_SYMBOLS), ("fumaronitrile", m.FUMARONITRILE_SYMBOLS)):
                comb_syms = m.PPH3_ADDUCT_SYMBOLS + msyms
                mono_c = np.asarray(master["monomers"][ename]["coords"], dtype=float)
                for b0 in (0, 1):
                    for b1 in (0, 1):
                        ck = f"C_{b0}{b1}"
                        add_c = np.asarray(master["conformers"][ck]["coords"], dtype=float)
                        for site in ("alpha", "gamma"):
                            lbl = f"CHEM_{ename}_{b0}{b1}_{site}"
                            atk_idx = 2 if site == "alpha" else 3
                            c0 = m.place_electrophile_pph3(add_c, mono_c, site, r_cc=2.20)
                            meta = {"electrophile": ename, "source_bits": [b0, b1], "site": site,
                                    "atk_idx": atk_idx, "adduct_coords": add_c.tolist(), "mono_coords": mono_c.tolist()}
                            tasks[lbl] = ("chemical_ts", lbl, comb_syms, c0.tolist(), meta, str(out_root))
        return tasks, m.worker

    if system == "pd_tsuji":
        import qc_pd_tsuji_orca as m

        if stage in ("1", "all"):
            tasks["me2nh"] = ("monomer", "me2nh", m.ME2NH_SYMBOLS, 0, m.build_me2nh().tolist(), {}, str(out_root))
            for is_anti, sa in ((False, "syn"), (True, "anti")):
                for is_endo, ee in ((False, "exo"), (True, "endo")):
                    lbl = f"{sa}_{ee}"
                    tasks[lbl] = ("conf", lbl, m.PD_COMPLEX_SYMBOLS, 1, m.build_pd_allyl(is_anti, is_endo).tolist(), {}, str(out_root))
        if stage in ("2", "all") and master.get("monomer", {}).get("coords") and len(master.get("conformers", {})) == 4:
            iso_pairs = [
                ("TS_syn_exo_to_anti_exo_psp", "syn_exo", "anti_exo", "pi-sigma-pi"),
                ("TS_syn_endo_to_anti_endo_psp", "syn_endo", "anti_endo", "pi-sigma-pi"),
                ("TS_syn_exo_to_syn_endo_flap", "syn_exo", "syn_endo", "allyl-flap"),
                ("TS_anti_exo_to_anti_endo_flap", "anti_exo", "anti_endo", "allyl-flap"),
            ]
            for lbl, u, v, pw in iso_pairs:
                tasks[lbl] = (
                    "neb_ts", lbl, m.PD_COMPLEX_SYMBOLS, 1,
                    master["conformers"][u]["coords"],
                    {"u": u, "v": v, "pathway": pw, "end_coords": master["conformers"][v]["coords"]},
                    str(out_root),
                )
            comb_syms = m.PD_COMPLEX_SYMBOLS + m.ME2NH_SYMBOLS
            nu_c = np.asarray(master["monomer"]["coords"], dtype=float)
            atk_specs = [
                ("ATK_syn_exo_linear_E", "syn_exo", 5, "linear", "E_linear"),
                ("ATK_syn_endo_linear_E", "syn_endo", 5, "linear", "E_linear"),
                ("ATK_anti_exo_linear_Z", "anti_exo", 5, "linear", "Z_linear"),
                ("ATK_anti_endo_linear_Z", "anti_endo", 5, "linear", "Z_linear"),
                ("ATK_syn_exo_branched", "syn_exo", 7, "branched", "branched"),
                ("ATK_anti_exo_branched", "anti_exo", 7, "branched", "branched"),
            ]
            for lbl, st, atk_idx, site, prod in atk_specs:
                pd_c = np.asarray(master["conformers"][st]["coords"], dtype=float)
                c0 = m.place_me2nh_outer_sphere(pd_c, nu_c, atk_idx, r_cn=2.15)
                meta = {"source_state": st, "atk_idx": atk_idx, "site": site, "product": prod,
                        "pd_coords": pd_c.tolist(), "nu_coords": nu_c.tolist()}
                tasks[lbl] = ("attack_ts", lbl, comb_syms, 1, c0.tolist(), meta, str(out_root))
        return tasks, m.worker

    if system == "hayashi":
        import qc_hayashi_orca as m

        ez_vals, cn_vals, sc_vals = (180.0, 0.0), (170.0, -15.0), (55.0, 175.0)
        if stage in ("1", "all"):
            tasks["nitropropene"] = ("monomer", "nitropropene", m.NITROPROPENE_SYMBOLS, m.build_nitropropene().tolist(), {}, str(out_root))
            for b0 in (0, 1):
                for b1 in (0, 1):
                    for b2 in (0, 1):
                        lbl = f"C_{b0}{b1}{b2}"
                        c = m.build_hayashi_enamine(ez_vals[b0], cn_vals[b1], sc_vals[b2])
                        tasks[lbl] = ("conf", lbl, m.HAYASHI_SYMBOLS, c.tolist(), {"bits": [b0, b1, b2]}, str(out_root))
                        if b0 == 0:
                            k = f"TS_0{b1}{b2}_1{b1}{b2}_EZ"
                            c_ts = m.build_hayashi_enamine(90.0, cn_vals[b1], sc_vals[b2])
                            tasks[k] = ("exchange_ts", k, m.HAYASHI_SYMBOLS, c_ts.tolist(), {"u": [0, b1, b2], "v": [1, b1, b2], "axis": "EZ", "mid_ang": 90.0}, str(out_root))
                        if b1 == 0:
                            k = f"TS_{b0}0{b2}_{b0}1{b2}_CN"
                            c_ts = m.build_hayashi_enamine(ez_vals[b0], 85.0, sc_vals[b2])
                            tasks[k] = ("exchange_ts", k, m.HAYASHI_SYMBOLS, c_ts.tolist(), {"u": [b0, 0, b2], "v": [b0, 1, b2], "axis": "CN", "mid_ang": 85.0}, str(out_root))
                        if b2 == 0:
                            k = f"TS_{b0}{b1}0_{b0}{b1}1_C1C8"
                            c_ts = m.build_hayashi_enamine(ez_vals[b0], cn_vals[b1], 115.0)
                            tasks[k] = ("exchange_ts", k, m.HAYASHI_SYMBOLS, c_ts.tolist(), {"u": [b0, b1, 0], "v": [b0, b1, 1], "axis": "C1C8", "mid_ang": 115.0}, str(out_root))
        if stage in ("2", "all") and master.get("monomer", {}).get("coords") and len(master.get("conformers", {})) == 8:
            comb_syms = m.HAYASHI_SYMBOLS + m.NITROPROPENE_SYMBOLS
            np_coords = np.asarray(master["monomer"]["coords"], dtype=float)
            for b0 in (0, 1):
                for b1 in (0, 1):
                    c0 = master["conformers"][f"C_{b0}{b1}0"]
                    c1 = master["conformers"][f"C_{b0}{b1}1"]
                    g0 = c0["g_wb97mv_dcm_eh"] if c0["g_wb97mv_dcm_eh"] is not None else 0.0
                    g1 = c1["g_wb97mv_dcm_eh"] if c1["g_wb97mv_dcm_eh"] is not None else 0.0
                    b2_best = 0 if g0 <= g1 else 1
                    en_c = np.asarray(master["conformers"][f"C_{b0}{b1}{b2_best}"]["coords"], dtype=float)
                    for face_sign, ftag in ((-1.0, "open_Si"), (+1.0, "bulky_Re")):
                        lbl = f"MICHAEL_{b0}{b1}{b2_best}_{ftag}"
                        init_c = m.place_nitropropene_hayashi(en_c, np_coords, face_sign, r_cc=2.15)
                        meta = {"source_bits": [b0, b1, b2_best], "face": ftag, "face_sign": face_sign,
                                "enamine_coords": en_c.tolist(), "nitro_coords": np_coords.tolist()}
                        tasks[lbl] = ("michael_ts", lbl, comb_syms, init_c.tolist(), meta, str(out_root))
        return tasks, m.worker

    if system == "germacrene":
        import qc_germacrene_orca as m

        ring_specs = [("UU", True, True), ("UD", True, False), ("DU", False, True), ("DD", False, False)]
        if stage in ("1", "all"):
            for rtag, m1, m5 in ring_specs:
                for b_iso, ang_iso in ((0, 70.0), (1, -110.0)):
                    lbl = f"{rtag}_iso{b_iso}"
                    c = m.build_germacrene_conformer(m1, m5, ang_iso)
                    tasks[lbl] = ("conf", lbl, c.tolist(), {"ring": rtag, "iso_bit": b_iso}, str(out_root))
        if stage in ("2", "all") and len(master.get("conformers", {})) == 8:
            ring_rep = {}
            for rtag in ("UU", "UD", "DU", "DD"):
                cands = [(v["g_wb97mv_eh"] or 0.0, k, v) for k, v in master["conformers"].items() if v["wb97x3c"]["state"]["ring"] == rtag]
                if not cands:
                    cands = [(v["g_wb97mv_eh"] or 0.0, k, v) for k, v in master["conformers"].items() if k.startswith(rtag)]
                cands.sort(key=lambda x: x[0])
                ring_rep[rtag] = cands[0][2]["coords"]
            for u, v in (("UU", "UD"), ("UU", "DU"), ("UD", "DD"), ("DU", "DD")):
                lbl = f"FLIP_{u}_to_{v}"
                tasks[lbl] = ("neb_flip", lbl, ring_rep[u], {"u": u, "v": v, "axis": "macrocycle_flip", "end_coords": ring_rep[v]}, str(out_root))
            for rtag in ("UU", "UD", "DU", "DD"):
                lbl_iso = f"ISO_{rtag}_0_to_1"
                tasks[lbl_iso] = ("neb_flip", lbl_iso, master["conformers"][f"{rtag}_iso0"]["coords"],
                                  {"u": f"{rtag}_iso0", "v": f"{rtag}_iso1", "axis": "isopropenyl_rot",
                                   "end_coords": master["conformers"][f"{rtag}_iso1"]["coords"]}, str(out_root))
                lbl_cope = f"COPE_{rtag}"
                tasks[lbl_cope] = ("cope_ts", lbl_cope, ring_rep[rtag], {"ring": rtag}, str(out_root))
        return tasks, m.worker

    if system == "moc_imdaf":
        import qc_moc_imdaf_orca as m

        arn_vals, cn_vals, vin_vals, fur_vals = (85.0, -85.0), (5.0, 175.0), (5.0, 175.0), (60.0, -165.0)
        for b0 in (0, 1):
            for b1 in (0, 1):
                for b2 in (0, 1):
                    for b3 in (0, 1):
                        lbl = f"C_{b0}{b1}{b2}{b3}"
                        c = m.build_imdaf_conformer(arn_vals[b0], cn_vals[b1], vin_vals[b2], fur_vals[b3])
                        tasks[lbl] = ("conf", lbl, c.tolist(), {"bits": [b0, b1, b2, b3]}, str(out_root))
                        if b0 == 0:
                            k = f"TS_0{b1}{b2}{b3}_1{b1}{b2}{b3}_ArN"
                            c = m.build_imdaf_conformer(0.0, cn_vals[b1], vin_vals[b2], fur_vals[b3])
                            tasks[k] = ("exchange_ts", k, c.tolist(), {"u": [0, b1, b2, b3], "v": [1, b1, b2, b3], "axis": "ArN", "mid_ang": 0.0}, str(out_root))
                        if b1 == 0:
                            k = f"TS_{b0}0{b2}{b3}_{b0}1{b2}{b3}_CN"
                            c = m.build_imdaf_conformer(arn_vals[b0], 90.0, vin_vals[b2], fur_vals[b3])
                            tasks[k] = ("exchange_ts", k, c.tolist(), {"u": [b0, 0, b2, b3], "v": [b0, 1, b2, b3], "axis": "CN", "mid_ang": 90.0}, str(out_root))
                        if b2 == 0:
                            k = f"TS_{b0}{b1}0{b3}_{b0}{b1}1{b3}_vinyl"
                            c = m.build_imdaf_conformer(arn_vals[b0], cn_vals[b1], 90.0, fur_vals[b3])
                            tasks[k] = ("exchange_ts", k, c.tolist(), {"u": [b0, b1, 0, b3], "v": [b0, b1, 1, b3], "axis": "vinyl", "mid_ang": 90.0}, str(out_root))
                        if b3 == 0:
                            k = f"TS_{b0}{b1}{b2}0_{b0}{b1}{b2}1_fur"
                            c = m.build_imdaf_conformer(arn_vals[b0], cn_vals[b1], vin_vals[b2], -55.0)
                            tasks[k] = ("exchange_ts", k, c.tolist(), {"u": [b0, b1, b2, 0], "v": [b0, b1, b2, 1], "axis": "fur", "mid_ang": -55.0}, str(out_root))
        for b0, atag in ((0, "M"), (1, "P")):
            for b3, mtag in ((0, "exo"), (1, "endo")):
                lbl = f"IMDAF_{atag}_{mtag}"
                c = m.build_imdaf_conformer(arn_vals[b0], 0.0, 0.0 if mtag == "exo" else 180.0, fur_vals[b3])
                tasks[lbl] = ("imdaf_ts", lbl, c.tolist(), {"atrop": atag, "mode": mtag}, str(out_root))
        return tasks, m.worker

    raise ValueError(f"Unknown system: {system}")


def assemble(system: str) -> None:
    master = _load_merged_state(system)
    # Compute relative free energies where conformers are available
    if system == "lu_electrophiles":
        lu_ref = json.loads((ROOT / "results" / "lu_allenoate_orca_wb97x3c_snapshot.json").read_text())
        g0_gas = float(lu_ref["C_00"]["g_wb97mv_gas_eh"])
        g0_tol = float(lu_ref["C_00"]["g_wb97mv_tol_eh"])
        for ename in ("fumaronitrile", "dicyanoethene"):
            gm_gas = master.get(ename, {}).get("monomer", {}).get("g_wb97mv_eh")
            gm_tol = master.get(ename, {}).get("monomer", {}).get("g_wb97mv_tol_eh")
            for d in master.get(ename, {}).get("chemical_ts", {}).values():
                if d.get("g_wb97mv_eh") is not None and gm_gas is not None:
                    d["g_rel_wb97mv_gas_1atm_kcal"] = round((d["g_wb97mv_eh"] - (g0_gas + gm_gas)) * HARTREE_TO_KCAL, 3)
                if d.get("g_wb97mv_tol_eh") is not None and gm_tol is not None:
                    d["g_rel_wb97mv_tol_1atm_kcal"] = round((d["g_wb97mv_tol_eh"] - (g0_tol + gm_tol)) * HARTREE_TO_KCAL, 3)
                    # Bimolecular A + B -> TS (Delta n = -1): 1 atm -> 1 M subtracts RT ln(C0 R T / p0) = 1.894 kcal/mol at 298.15 K
                    d["g_rel_wb97mv_tol_1M_kcal"] = round(d["g_rel_wb97mv_tol_1atm_kcal"] - 1.894, 3)
    elif master.get("conformers"):
        solv_key_map = {
            "claisen": ("g_wb97mv_tol_eh", "tol", ("conformers", "exchange_ts", "claisen_ts"), ()),
            "germacrene": ("g_wb97mv_tol_eh", "tol", ("conformers", "flip_ts", "cope_ts"), ()),
            "moc_imdaf": ("g_wb97mv_tol_eh", "tol", ("conformers", "exchange_ts", "imdaf_ts"), ()),
            "proline": ("g_wb97mv_dmso_eh", "dmso", ("conformers", "exchange_ts"), ("michael_ts",)),
            "hayashi": ("g_wb97mv_dcm_eh", "dcm", ("conformers", "exchange_ts"), ("michael_ts",)),
            "pd_tsuji": ("g_wb97mv_thf_eh", "thf", ("conformers", "isomer_ts"), ("attack_ts",)),
            "pph3_lu": ("g_wb97mv_tol_eh", "tol", ("conformers", "exchange_ts"), ("chemical_ts",)),
        }
        skey, stag, uni_buckets, bi_buckets = solv_key_map[system]
        g_gas_vals = [
            v["g_wb97mv_eh"]
            for v in master["conformers"].values()
            if v.get("g_wb97mv_eh") is not None
            and v.get("wb97x3c", {}).get("opt_converged")
            and v.get("wb97x3c", {}).get("n_imag_lt_m25") == 0
        ]
        g_sol_vals = [
            v[skey]
            for v in master["conformers"].values()
            if v.get(skey) is not None
            and v.get("wb97x3c", {}).get("opt_converged")
            and v.get("wb97x3c", {}).get("n_imag_lt_m25") == 0
        ]
        if g_gas_vals and g_sol_vals:
            g0_gas, g0_sol = min(g_gas_vals), min(g_sol_vals)
            for b in uni_buckets:
                for d in master.get(b, {}).values():
                    if d.get("g_wb97mv_eh") is not None:
                        d["g_rel_wb97mv_gas_kcal"] = round((d["g_wb97mv_eh"] - g0_gas) * HARTREE_TO_KCAL, 3)
                    if d.get(skey) is not None:
                        d[f"g_rel_wb97mv_{stag}_kcal"] = round((d[skey] - g0_sol) * HARTREE_TO_KCAL, 3)
            for b in bi_buckets:
                for lbl, d in master.get(b, {}).items():
                    if system == "pph3_lu":
                        ename = d.get("electrophile", "acrolein" if "acrolein" in lbl else "fumaronitrile")
                        gm_gas = master.get("monomers", {}).get(ename, {}).get("g_wb97mv_eh")
                        gm_sol = master.get("monomers", {}).get(ename, {}).get(skey)
                    else:
                        gm_gas = master.get("monomer", {}).get("g_wb97mv_eh")
                        gm_sol = master.get("monomer", {}).get(skey)
                    if d.get("g_wb97mv_eh") is not None and gm_gas is not None:
                        d["g_rel_wb97mv_gas_1atm_kcal"] = round((d["g_wb97mv_eh"] - (g0_gas + gm_gas)) * HARTREE_TO_KCAL, 3)
                    if d.get(skey) is not None and gm_sol is not None:
                        d[f"g_rel_wb97mv_{stag}_1atm_kcal"] = round((d[skey] - (g0_sol + gm_sol)) * HARTREE_TO_KCAL, 3)
                        # Bimolecular A + B -> TS (Delta n = -1): 1 atm -> 1 M subtracts 1.894 kcal/mol at 298.15 K
                        d[f"g_rel_wb97mv_{stag}_1M_kcal"] = round(d[f"g_rel_wb97mv_{stag}_1atm_kcal"] - 1.894, 3)

    atomic_write_json(_json_path(system), master)
    counts = {k: len(v) for k, v in master.items() if isinstance(v, dict)}
    print(f"[ASSEMBLE] {system} -> {_json_path(system)} | {counts}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", required=True)
    ap.add_argument("--stage", default="all", choices=("1", "2", "all"))
    ap.add_argument("--list-pending", action="store_true")
    ap.add_argument("--run", default="", help="Comma-separated task keys to run on 20 cores")
    ap.add_argument("--assemble", action="store_true")
    args = ap.parse_args()

    master = _load_merged_state(args.system)
    if args.assemble:
        assemble(args.system)
        return

    tasks, worker_fn = build_tasks(args.system, args.stage, master)

    if args.list_pending:
        pending = [k for k in tasks if not _is_done(args.system, master, k)]
        done = [k for k in tasks if _is_done(args.system, master, k)]
        print(f"SYSTEM={args.system} STAGE={args.stage} TOTAL={len(tasks)} DONE={len(done)} PENDING={len(pending)}")
        for k in pending:
            print(k)
        return

    if not args.run:
        ap.error("Specify --list-pending, --run <keys>, or --assemble")

    keys = [x.strip() for x in args.run.split(",") if x.strip()]
    out_root = _out_root(args.system)
    rdir = out_root / "_results"
    rdir.mkdir(parents=True, exist_ok=True)

    for k in keys:
        if k not in tasks:
            raise KeyError(f"Task '{k}' not found in {args.system} (stage={args.stage}). Available: {list(tasks)[:10]}...")
        t0 = time.time()
        print(f"[START 20-core] {args.system} :: {k} (ORCA_NPROCS={os.environ.get('ORCA_NPROCS')})", flush=True)
        res = worker_fn(tasks[k])
        elapsed = round(time.time() - t0, 2)
        if args.system == "lu_electrophiles":
            ename, kind, lbl, payload = res
            payload["wall_sec_20core"] = elapsed
            payload["compute_env"] = {"orca": "6.1.1", "openmpi": "4.1.6", "nprocs": int(os.environ.get("ORCA_NPROCS", "20")), "maxcore_mb": int(os.environ.get("ORCA_MAXCORE", "3500"))}
            rec = {"ename": ename, "kind": kind, "lbl": lbl, "data": payload}
        else:
            kind, lbl, payload = res
            payload["wall_sec_20core"] = elapsed
            payload["compute_env"] = {"orca": "6.1.1", "openmpi": "4.1.6", "nprocs": int(os.environ.get("ORCA_NPROCS", "20")), "maxcore_mb": int(os.environ.get("ORCA_MAXCORE", "3500"))}
            rec = {"kind": kind, "lbl": lbl, "data": payload}
        atomic_write_json(rdir / f"{_safe_key(k)}.json", rec)
        p = payload.get("wb97x3c", {})
        print(
            f"[DONE  {elapsed:.1f}s] {args.system} :: {k} "
            f"conv={p.get('opt_converged')} imag={p.get('n_imag_lt_m25')} ({p.get('lowest_freq_cm1')})",
            flush=True,
        )


if __name__ == "__main__":
    main()
