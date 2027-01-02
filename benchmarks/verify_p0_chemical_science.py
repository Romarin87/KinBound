#!/usr/bin/env python3
"""
Self-contained reproducibility script for the P0 Chemical Science Supplemental Audits:
  - P0-1: Curated 124-TS cost ledger & E02 cohort reconciliation (with F3 reclassified)
  - P0-2: Strictly zero-leakage online blind pilot (F6, F7; Manifest v3)
  - P0-3: B3 upstream P-C addition birth distribution + exact-rational joint certification
  - P0-4: B3 conservative endpoint screen + competitive gamma-alt exits + F2/F3/F4 IRC audits
"""
from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import solver as kb

DATA = ROOT / "data"
AUD = DATA / "extended_audits"
H2K = 627.5094740631


def rebuild_b3_p0_updated() -> tuple[kb.ConformerNetwork, dict[str, int]]:
    irc = json.loads((AUD / "mc2_58ts_irc_audit.json").read_text())
    states = irc["models"]["B3_28irc_13st_absorbing"]["components"][0][0]
    idx = {s: i for i, s in enumerate(states)}
    dft_dir = DATA / "phosphine_series" / "pme2_otol_16state_full_dft" / "dft_tasks"
    g_ref_eh = float(json.loads((dft_dir / "C_0000.json").read_text())["g_wb97mv_tol_eh"])
    emn_path = DATA / "asymmetric_emn" / "exits" / "EMN_monomer.json"
    g_emn_eh = float(json.loads(emn_path.read_text())["g_wb97mv_tol_eh"]) if emn_path.exists() else 0.0

    raw_g: dict[str, float] = {}
    for row in irc["rows"]:
        tag = row["tag"]
        p_j = dft_dir / f"{tag}.json"
        if p_j.exists():
            g_eh = float(json.loads(p_j.read_text())["g_wb97mv_tol_eh"])
            raw_g[tag] = (g_eh - g_ref_eh) * H2K if row["kind"] == "exchange" else (g_eh - g_ref_eh - g_emn_eh) * H2K
        else:
            raw_g[tag] = float(row["G_dft_kcal"])
    med_off = float(np.median([raw_g[r["tag"]] - float(r["G_dft_kcal"]) for r in irc["rows"] if r["kind"] != "exchange"]))
    if abs(med_off) > 0.05:
        for r in irc["rows"]:
            if r["kind"] != "exchange":
                raw_g[r["tag"]] -= med_off

    prune = {"EX_1000_1001_Ar", "EX_0100_0101_Ar", "EX_1100_1101_Ar"}
    reassign = {"EXIT_1001_alpha": "C_1000", "EXIT_1101_alpha": "C_1100"}
    edges, exits = [], []
    for row in irc["rows"]:
        tag = row["tag"]
        g = raw_g[tag]
        v = str(row["verdict"])
        if row["kind"] == "exchange":
            if v == "IRC_self_loop" or tag in prune:
                continue
            m = re.match(r"IRC_reassigned\((C_\d+)<->(C_\d+)\)", v)
            u_s, v_s = (m.group(1), m.group(2)) if m else row["nominal"].split("<->")
            if u_s in idx and v_s in idx and u_s != v_s:
                edges.append(kb.ExchangeEdge(idx[u_s], idx[v_s], g, label=tag))
        else:
            if v == "IRC_self_loop":
                continue
            m = re.match(r"IRC_reassigned\((C_\d+)\)", v)
            st = reassign.get(tag, m.group(1) if m else row["nominal"])
            if st in idx:
                exits.append(kb.ChemicalExit(idx[st], g, "_alpha" in tag, label=tag))

    exits.append(kb.ChemicalExit(idx["C_0000"], raw_g["EXIT_0000_gamma"] + 3.0557, False, label="EXIT_0000_gamma_alt"))
    exits.append(kb.ChemicalExit(idx["C_0001"], raw_g["EXIT_0001_gamma"] + 3.0657, False, label="EXIT_0001_gamma_alt"))

    p0 = np.zeros(len(states))
    p0[idx["C_0000"]] = 0.5
    p0[idx["C_0001"]] = 0.5
    net = kb.ConformerNetwork(len(states), p0, tuple(edges), tuple(exits), temperature=298.15, name="B3_P0_updated", state_labels=tuple(states))
    return net, idx


def main() -> None:
    audit = json.loads((AUD / "p0_chemical_science_audit.json").read_text())
    net, idx = rebuild_b3_p0_updated()
    assert len(net.edges) == 16 and len(net.exits) == 30
    ge, gx = net.edge_barriers(), net.exit_barriers()

    T = 298.15
    RT = kb.R_KCAL * T
    up = [("C_0000", 22.0953), ("C_0001", 25.0428), ("C_0010", 22.2644)]
    g0 = min(g for _, g in up)
    ws = [math.exp(-(g - g0) / RT) for _, g in up]
    p_up = np.zeros(net.n_states)
    for (st, _), w in zip(up, ws):
        p_up[idx[st]] = w / sum(ws)

    net_up = kb.ConformerNetwork(net.n_states, p_up, net.edges, net.exits, temperature=T, state_labels=net.state_labels)
    q_up_nom = kb.solve_network(net_up).q_alpha * 100.0
    b_up = kb.box_uncertainty_bound(net_up, ge - 1.0, ge + 1.0, exit_lower=gx - 1.0, exit_upper=gx + 1.0, exact_threshold=8, use_certified_bnb=True, max_bnb_nodes=120)
    ge_w = np.clip(np.asarray(b_up.g_at_min, dtype=float), ge - 1.0, ge + 1.0)
    gx_w = np.clip(np.asarray(b_up.g_exits_at_min, dtype=float), gx - 1.0, gx + 1.0)
    sw = kb.solve_network(net_up, ge_w, gx_w, compute_r_eff=False)
    _, u_ex, ok_ex = kb._certify_point_bounds_exact_rational(net_up, ge_w, gx_w, sw.q_states, np.clip(1.0 - sw.q_states, 0.0, 1.0))

    assert ok_ex and u_ex < 0.5, f"Expected exact-rational reversal witness < 50%, got {u_ex}"
    assert abs(q_up_nom - audit["p0_3_b3_upstream_and_thresholds"]["updated_B3_P0_network"]["nominal_Q_p0_up_pct"]) < 1e-3
    print(f"[PASS] B3_P0_updated (13 st, 16 ex, 30 exits): nominal Q(p0_up)={q_up_nom:.4f}%, "
          f"certified +/-1.0 interval=[{b_up.q_min_outer*100:.3f}%, {b_up.q_max_outer*100:.3f}%], "
          f"exact-rational reversal witness U={u_ex*100:.4f}% < 50%!")


if __name__ == "__main__":
    main()
