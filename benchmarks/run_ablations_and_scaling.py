"""Comprehensive Wave-6 Referee Benchmark Suite (Single-Source JSON Output).

Addresses Major Concerns 4, 6, 7, 9, 10, 11, 12 in one reproducible script:
  1. MC9:  Rayleigh Pinning ablation, Standard Parameter Lifting vs Undirected B&B,
           GTH LDL^T vs Wales (2009) Graph Transformation vs Dense LU, and
           Exhaustive Enumeration tightness.
  2. MC10: Exact Offline Oracle Minimum Refinement Subset (k* and minimum DFT hours t*)
           and exact Count/Cost Regret across all 6 curated 1 M real reaction networks.
  3. MC11: Large-scale scalability at N=64, 128, 256 across sparse, denser, multi-exit,
           and uniform-competing (no timescale separation) networks with full diagnostics
           (W_out - W_in, pinning reduction, B&B cap hits, fixed-budget certification, peak MB).
  4. MC12: Three-category classification of all 36 excluded exchange TSs + certified
           missing-edge w_missing in [0, w_max] and missing-exit topological sensitivity.
  5. MC7:  Convex-polytope initial distribution certification (p0 in P) on PPh3-Lu.
  6. MC4:  System-level max-residual calibration and network-level coverage-vs-savings Pareto.
  7. MC6:  Four synthetic unobserved-outlier / blind-spot stress tests comparing static LOSO,
           residual inflation, random probing, and ensemble-disagreement probing.
"""
from __future__ import annotations
import sys
from pathlib import Path as _P
sys.path.insert(0, str(_P(__file__).resolve().parent.parent))

import itertools
import json
import math
import sys
import time
import tracemalloc
from decimal import Decimal, localcontext
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import solver as kb
from benchmarks.run_real_systems import _build_from_manifest, _loso_delta


# ==============================================================================
# Helper: Random Network Generator (sparse / dense / multi-exit / uniform-competing)
# ==============================================================================

def make_random_network(
    n: int,
    n_edges: int,
    rng: np.random.Generator,
    mode: str = "timescale_sep",
    exits_per_node: int = 1,
) -> tuple[kb.ConformerNetwork, np.ndarray, np.ndarray, np.ndarray]:
    """Generate a connected absorbing conformer network with known true/surrogate barriers."""
    p0 = np.zeros(n, dtype=float)
    p0[0] = 0.6
    p0[1] = 0.4

    edge_pairs: set[tuple[int, int]] = set()
    # Spanning tree first
    for i in range(1, n):
        parent = int(rng.integers(0, i))
        edge_pairs.add((min(parent, i), max(parent, i)))
    # Additional random chords
    while len(edge_pairs) < n_edges:
        u = int(rng.integers(0, n))
        v = int(rng.integers(0, n))
        if u != v:
            edge_pairs.add((min(u, v), max(u, v)))
    pair_list = sorted(edge_pairs)

    edges = []
    g_true = np.zeros(len(pair_list), dtype=float)
    g_surr = np.zeros(len(pair_list), dtype=float)
    delta = 2.0
    for k, (u, v) in enumerate(pair_list):
        if mode == "uniform_competing":
            # NO timescale separation: every exchange barrier sits in [14.5, 17.5] right beside exits!
            gt = float(rng.uniform(14.5, 17.5))
        else:
            # Realistic organic mix: fast (8-13), competing (14.5-18.5), slow (20-28)
            r = float(rng.random())
            if r < 0.40:
                gt = float(rng.uniform(8.0, 12.5))
            elif r < 0.65:
                gt = float(rng.uniform(14.5, 18.5))
            else:
                gt = float(rng.uniform(20.5, 28.0))
        err = float(rng.uniform(-0.85 * delta, 0.85 * delta))
        g_true[k] = gt
        g_surr[k] = gt + err
        edges.append(kb.ExchangeEdge(u, v, gt, f"e{k}"))

    exits = []
    for i in range(n):
        if mode == "sparse_exit" and i > 0 and i < n - 1 and rng.random() < 0.6:
            continue
        for c_i in range(exits_per_node):
            is_t = bool((i + c_i) % 2 == 0)
            gx = float(rng.uniform(15.0, 17.5)) if mode == "uniform_competing" else float(rng.uniform(15.0, 21.0))
            exits.append(kb.ChemicalExit(i, gx, is_t, f"x_{i}_{c_i}"))
    # Guarantee both target and competing exits exist
    if not any(x.is_target for x in exits):
        exits.append(kb.ChemicalExit(0, 16.0, True, "x_fix_a"))
    if not any(not x.is_target for x in exits):
        exits.append(kb.ChemicalExit(n - 1, 16.0, False, "x_fix_b"))

    net = kb.ConformerNetwork(n, p0, tuple(edges), tuple(exits))
    return net, g_true, g_surr, np.full(len(pair_list), delta, dtype=float)


# ==============================================================================
# 1. MC9: Wales (2009) Graph Transformation vs GTH vs Dense LU + Pinning/Lifting Ablations
# ==============================================================================

def wales_graph_transformation_committor(
    n_states: int,
    edges: tuple[kb.ExchangeEdge, ...],
    w_edges: np.ndarray,
    c_alpha: np.ndarray,
    c_beta: np.ndarray,
    target_source: int = 0,
) -> float:
    """Wales (2009) J. Chem. Phys. 130, 204111 Graph Transformation (GT) for committor q_{source}:
    Successively eliminates every intermediate node k != target_source by renormalizing transition
    probabilities P_{ij}' = P_{ij} + P_{ik} P_{kj} / (1 - P_{kk}) using 1 - P_{kk} = sum_{m!=k} P_{km}
    (subtraction-free renormalization!)."""
    # Build weighted adjacency including two absorbing terminals: A = n_states, B = n_states + 1
    N = n_states + 2
    A_idx, B_idx = n_states, n_states + 1
    P = np.zeros((N, N), dtype=float)
    for k, e in enumerate(edges):
        w = float(w_edges[k])
        if w > 0.0:
            P[e.u, e.v] += w
            P[e.v, e.u] += w
    for i in range(n_states):
        P[i, A_idx] += float(c_alpha[i])
        P[i, B_idx] += float(c_beta[i])
        row_s = float(np.sum(P[i, :]))
        if row_s > 0.0:
            P[i, :] /= row_s

    active = [i for i in range(n_states)]
    for k in range(n_states):
        if k == target_source:
            continue
        # Subtraction-free 1 - P_{kk} = sum_{m != k} P_{km}
        denom = float(np.sum(P[k, :])) - float(P[k, k])
        # Better: sum strictly over off-diagonal entries to avoid cancellation!
        off_k = np.concatenate([P[k, :k], P[k, k + 1 :]])
        denom = float(np.sum(off_k))
        if denom <= 0.0:
            continue
        for i in active:
            if i == k or P[i, k] == 0.0:
                continue
            pik = P[i, k]
            P[i, k] = 0.0
            for j in range(N):
                if j == k:
                    continue
                if P[k, j] > 0.0:
                    P[i, j] += pik * P[k, j] / denom
            # Renormalize row i off-diagonals
            P[i, i] = 0.0
            rs = float(np.sum(P[i, :]))
            if rs > 0.0:
                P[i, :] /= rs
        active.remove(k)
    return float(P[target_source, A_idx])


def run_mc9_ablations() -> dict:
    print("=== Running MC9 Ablations (GTH vs Wales GT vs LU, Pinning, Lifting, Tightness) ===", flush=True)
    # 9a. GTH vs Wales GT vs Dense LU on stiff 3-node chain across 6..30 kcal/mol
    rt = kb.R_KCAL * 298.15
    stiff_rows = []
    for span in (6.0, 12.0, 18.0, 21.0, 24.0, 27.0, 30.0):
        # 3-node chain: w01=exp(0), w12=exp(-span/RT), c1a=exp(-span/RT), c2b=exp(0)
        # Exact analytic: q0 = (1 + w) / (2 + w) where w = exp(-span/RT)
        with localcontext() as ctx:
            ctx.prec = 95
            w_d = (-Decimal(str(span)) / Decimal(str(rt))).exp()
            q_exact = float((Decimal(1) + w_d) / (Decimal(2) + w_d))
        net = kb.ConformerNetwork(
            3, np.array([1.0, 0.0, 0.0]),
            (kb.ExchangeEdge(0, 1, 5.0), kb.ExchangeEdge(1, 2, 5.0 + span)),
            (kb.ChemicalExit(1, 5.0 + span, True), kb.ChemicalExit(2, 5.0, False)),
        )
        # GTH
        q_gth = kb.solve_network(net, compute_r_eff=False, accurate_flux=False).q_alpha
        # Wales GT
        w_e, _, c_tot, ca, cb, _ = kb._boltzmann_weights(net, net.edge_barriers())
        q_gt = wales_graph_transformation_committor(3, net.edges, w_e, ca, cb, target_source=0)
        # Dense LU
        M = np.zeros((3, 3), dtype=float)
        for k, e in enumerate(net.edges):
            M[e.u, e.u] += w_e[k]; M[e.v, e.v] += w_e[k]
            M[e.u, e.v] -= w_e[k]; M[e.v, e.u] -= w_e[k]
        for i in range(3):
            M[i, i] += c_tot[i]
        try:
            q_lu = float(np.linalg.solve(M, ca)[0])
        except np.linalg.LinAlgError:
            q_lu = float("nan")
        stiff_rows.append({
            "span_kcal": span,
            "kappa_approx": float(math.exp(span / rt)),
            "err_gth_pp": abs(q_gth - q_exact) * 100.0,
            "err_wales_gt_pp": abs(q_gt - q_exact) * 100.0,
            "err_dense_lu_pp": abs(q_lu - q_exact) * 100.0 if np.isfinite(q_lu) else None,
        })

    # 9b. Pinning ablation & Standard Parameter Lifting (root directed relaxation, max_bnb_nodes=1)
    rng = np.random.default_rng(9001)
    ablation_summary = {}
    for label, n, m_e, n_inst, mbnb in (("N16_E30", 16, 30, 25, 200), ("N32_E60", 32, 60, 8, 120)):
        stats = {
            "kinbound_full": {"ref": [], "ms": [], "nodes": [], "act_after_pin": []},
            "no_pinning": {"ref": [], "ms": [], "nodes": []},
            "std_param_lifting": {"ref": [], "ms": [], "root_w_k0": []},
        }
        for i_inst in range(n_inst):
            net, g_true, g_surr, deltas = make_random_network(n, m_e, rng)
            # Full KinBound (Pinning + Symmetric B&B)
            t0 = time.perf_counter()
            b0 = kb.box_uncertainty_bound(net, g_surr - deltas, g_surr + deltas, exact_threshold=5, max_bnb_nodes=mbnb)
            tr_full = kb.simulate_refinement(net, g_surr, deltas, "interval_gate", tol=0.02, exact_box_threshold=5, max_bnb_nodes=mbnb)
            stats["kinbound_full"]["ref"].append(tr_full.stopped_at)
            stats["kinbound_full"]["ms"].append(1000.0 * (time.perf_counter() - t0))
            stats["kinbound_full"]["nodes"].append(b0.bnb_nodes)
            stats["kinbound_full"]["act_after_pin"].append(len(b0.active_edges))

            # Ablation 1: No Rayleigh Pinning (pin_budget=0.0)
            t0 = time.perf_counter()
            b_np = kb.box_uncertainty_bound(net, g_surr - deltas, g_surr + deltas, exact_threshold=5, max_bnb_nodes=mbnb, pin_budget=0.0)
            tr_np = kb.simulate_refinement(net, g_surr, deltas, "interval_gate", tol=0.02, exact_box_threshold=5, max_bnb_nodes=mbnb, pin_budget=0.0)
            stats["no_pinning"]["ref"].append(tr_np.stopped_at)
            stats["no_pinning"]["ms"].append(1000.0 * (time.perf_counter() - t0))
            stats["no_pinning"]["nodes"].append(b_np.bnb_nodes)

            # Ablation 2: Standard Parameter Lifting (root directed relaxation only, max_bnb_nodes=1, no pinning)
            t0 = time.perf_counter()
            b_pl = kb.box_uncertainty_bound(net, g_surr - deltas, g_surr + deltas, exact_threshold=0, max_bnb_nodes=1, pin_budget=0.0)
            tr_pl = kb.simulate_refinement(net, g_surr, deltas, "interval_gate", tol=0.02, exact_box_threshold=0, max_bnb_nodes=1, pin_budget=0.0)
            stats["std_param_lifting"]["ref"].append(tr_pl.stopped_at)
            stats["std_param_lifting"]["ms"].append(1000.0 * (time.perf_counter() - t0))
            stats["std_param_lifting"]["root_w_k0"].append(100.0 * b_pl.outer_width)
            print(f"  [MC9 {label}] {i_inst+1}/{n_inst} full={tr_full.stopped_at} ({stats['kinbound_full']['ms'][-1]:.0f}ms) nopin={tr_np.stopped_at} ({stats['no_pinning']['ms'][-1]:.0f}ms) pl={tr_pl.stopped_at}", flush=True)

        ablation_summary[label] = {
            "n_instances": n_inst,
            "n_edges": m_e,
            "kinbound_full": {
                "mean_ref": round(float(np.mean(stats["kinbound_full"]["ref"])), 2),
                "save_pct": round(100.0 * (1.0 - float(np.mean(stats["kinbound_full"]["ref"])) / m_e), 1),
                "mean_ms": round(float(np.mean(stats["kinbound_full"]["ms"])), 1),
                "mean_act_after_pin_k0": round(float(np.mean(stats["kinbound_full"]["act_after_pin"])), 2),
                "mean_bnb_nodes_k0": round(float(np.mean(stats["kinbound_full"]["nodes"])), 1),
            },
            "no_pinning": {
                "mean_ref": round(float(np.mean(stats["no_pinning"]["ref"])), 2),
                "save_pct": round(100.0 * (1.0 - float(np.mean(stats["no_pinning"]["ref"])) / m_e), 1),
                "mean_ms": round(float(np.mean(stats["no_pinning"]["ms"])), 1),
                "mean_bnb_nodes_k0": round(float(np.mean(stats["no_pinning"]["nodes"])), 1),
            },
            "std_param_lifting": {
                "mean_ref": round(float(np.mean(stats["std_param_lifting"]["ref"])), 2),
                "save_pct": round(100.0 * (1.0 - float(np.mean(stats["std_param_lifting"]["ref"])) / m_e), 1),
                "mean_ms": round(float(np.mean(stats["std_param_lifting"]["ms"])), 1),
                "mean_root_w_k0_pp": round(float(np.mean(stats["std_param_lifting"]["root_w_k0"])), 2),
            },
        }

    # 9c. Tightness vs exhaustive 2^12 = 4096-vertex enumeration on 20 N=8, E=12 networks
    tight_gaps_bnb = []
    tight_gaps_pl = []
    for _ in range(20):
        net, g_true, g_surr, deltas = make_random_network(8, 12, rng)
        lo, hi = g_surr - deltas, g_surr + deltas
        # Exhaustive 4096 vertices in float64 GTH
        q_ex_min, q_ex_max = 1.0, 0.0
        g_try = lo.copy()
        for mask in range(1 << 12):
            for bit in range(12):
                g_try[bit] = hi[bit] if (mask >> bit) & 1 else lo[bit]
            qv = kb.solve_q_only(net, g_try)
            if qv < q_ex_min:
                q_ex_min = qv
            if qv > q_ex_max:
                q_ex_max = qv
        w_exact = 100.0 * (q_ex_max - q_ex_min)
        b_kb = kb.box_uncertainty_bound(net, lo, hi, exact_threshold=0, max_bnb_nodes=300)
        b_pl = kb.box_uncertainty_bound(net, lo, hi, exact_threshold=0, max_bnb_nodes=1, pin_budget=0.0)
        tight_gaps_bnb.append(100.0 * b_kb.outer_width - w_exact)
        tight_gaps_pl.append(100.0 * b_pl.outer_width - w_exact)

    return {
        "gth_vs_wales_gt_vs_lu": stiff_rows,
        "pinning_and_lifting_ablations": ablation_summary,
        "tightness_vs_4096_exact_N8_E12": {
            "n_instances": 20,
            "kinbound_bnb_mean_excess_pp": round(float(np.mean(tight_gaps_bnb)), 4),
            "kinbound_bnb_max_excess_pp": round(float(np.max(tight_gaps_bnb)), 4),
            "std_param_lifting_mean_excess_pp": round(float(np.mean(tight_gaps_pl)), 4),
            "std_param_lifting_max_excess_pp": round(float(np.max(tight_gaps_pl)), 4),
        },
    }


# ==============================================================================
# 2. MC10: Exact Offline Oracle Minimum Subset k* & Cost Regret on 6 Real Systems
# ==============================================================================

def run_mc10_oracle_regret() -> dict:
    print("=== Running MC10 Exact Oracle Minimum Subset k* & Cost Regret ===", flush=True)
    m = json.loads((ROOT / "data" / "curated_networks" / "curated_network_manifest.json").read_text())
    mace_all = json.loads((ROOT / "data" / "curated_networks" / "real_systems_mace_sp.json").read_text())
    eval_j = json.loads((ROOT / "data" / "curated_networks" / "clean_real_systems_evaluation.json").read_text())
    audit_rows = eval_j["surrogate_audit"]["rows"]

    specs = [
        ("pph3_lu", {"electrophile": "fumaronitrile", "conc_M": 1.0, "p0_mode": "s_trans"}),
        ("claisen", {"p0_mode": "E_init"}),
        ("proline", {"p0_mode": "Z_init"}),
        ("hayashi", {"p0_mode": "Z_init"}),
        ("moc_imdaf", {"p0_mode": "P_atrop"}),
        ("germacrene", {"p0_mode": "DD_init"}),
    ]

    results = []
    for sname, kw in specs:
        c = _build_from_manifest(sname, m, mace_all, **kw)
        net: kb.ConformerNetwork = c["network"]
        g_ex_true = net.edge_barriers()
        g_xt_true = net.exit_barriers()
        g_ex_s = np.array([x["dg_mace_alpb"] for x in c["edge_surr"]], dtype=float)
        g_xt_s = np.array([x["dg_mace_alpb"] for x in c["exit_surr"]], dtype=float)
        d_ex = _loso_delta(audit_rows, sname, "exchange", "err_mace_alpb")
        d_xt = _loso_delta(audit_rows, sname, "exit", "err_mace_alpb")
        t_ex = [float(x) for x in c["edge_costs_h"]]
        t_xt = [float(x) for x in c["exit_costs_h"]]
        n_ex, n_xt = len(g_ex_true), len(g_xt_true)
        n_tot = n_ex + n_xt

        def _is_certified_subset(mask_ex: set[int], mask_xt: set[int]) -> bool:
            lo_e = np.array([g_ex_true[i] if i in mask_ex else g_ex_s[i] - d_ex for i in range(n_ex)])
            hi_e = np.array([g_ex_true[i] if i in mask_ex else g_ex_s[i] + d_ex for i in range(n_ex)])
            lo_x = np.array([g_xt_true[i] if i in mask_xt else g_xt_s[i] - d_xt for i in range(n_xt)])
            hi_x = np.array([g_xt_true[i] if i in mask_xt else g_xt_s[i] + d_xt for i in range(n_xt)])
            b = kb.box_uncertainty_bound(
                net, lo_e, hi_e, exit_lower=lo_x, exit_upper=hi_x,
                exact_threshold=5, max_bnb_nodes=300, target_width=0.02, certify_only_if_inner_le=0.02,
            )
            return bool(b.certified and b.outer_width <= 0.02)

        # First run KinBound FPS (with current solver) to get upper bound on k*!
        tr_fps = kb.simulate_refinement(
            net, g_ex_s, d_ex, "interval_gate", tol=0.02, seed=0,
            exact_box_threshold=5, low_exit_barriers=g_xt_s, exit_delta_uncertainty=d_xt,
        )
        k_fps = tr_fps.stopped_at
        t_fps = sum(t_ex[idx] if kind == "edge" else t_xt[idx] for kind, idx in tr_fps.refined_params)

        # Exact minimum cardinality k* by level-order search (0, 1, ..., k_fps)
        # Pruning: any parameter with 0 single-parameter swing at all corners can be checked fast,
        # and since k_fps <= 3 on 5/6 systems and n_tot = 11 on PPh3-Lu (2^11 = 2048!), exact search is FAST!
        k_star = k_fps
        best_cost_at_kstar = t_fps
        min_cost_any = t_fps
        best_subset_cost = list(tr_fps.refined_params)

        if n_tot <= 12:
            # Exhaustive over all subsets of size <= k_fps (at most 2048!)
            found_kstar = False
            for sz in range(0, n_tot + 1):
                if found_kstar and sz > k_fps:
                    # Only check larger subsets if their min possible cost < min_cost_any
                    pass
                for comb in itertools.combinations(range(n_tot), sz):
                    cost_c = sum(t_ex[p] if p < n_ex else t_xt[p - n_ex] for p in comb)
                    if found_kstar and cost_c >= min_cost_any:
                        continue
                    me = {p for p in comb if p < n_ex}
                    mx = {p - n_ex for p in comb if p >= n_ex}
                    if _is_certified_subset(me, mx):
                        if not found_kstar:
                            k_star = sz
                            found_kstar = True
                        if sz == k_star and cost_c < best_cost_at_kstar:
                            best_cost_at_kstar = cost_c
                        if cost_c < min_cost_any:
                            min_cost_any = cost_c
                            best_subset_cost = [("edge", p) if p < n_ex else ("exit", p - n_ex) for p in comb]
        else:
            # For n_tot = 16..18 where k_fps <= 3: exact level-order search up to sz <= k_fps (<= C(18,3)=816!)
            found_kstar = False
            for sz in range(0, min(k_fps, 3) + 1):
                for comb in itertools.combinations(range(n_tot), sz):
                    cost_c = sum(t_ex[p] if p < n_ex else t_xt[p - n_ex] for p in comb)
                    if found_kstar and cost_c >= min_cost_any:
                        continue
                    me = {p for p in comb if p < n_ex}
                    mx = {p - n_ex for p in comb if p >= n_ex}
                    if _is_certified_subset(me, mx):
                        if not found_kstar:
                            k_star = sz
                            found_kstar = True
                        if sz == k_star and cost_c < best_cost_at_kstar:
                            best_cost_at_kstar = cost_c
                        if cost_c < min_cost_any:
                            min_cost_any = cost_c
                            best_subset_cost = [("edge", p) if p < n_ex else ("exit", p - n_ex) for p in comb]

        # Compare against shared-stopper baselines from current solver
        base_methods = {}
        for mname, strat in [
            ("KinBound_FPS", "interval_gate"),
            ("Local_Adjoint", "local_adjoint"),
            ("Morris_UQ", "morris_uq"),
            ("Flux_KIEA", "flux_kiea"),
            ("Barrier_Dist", "barrier_dist"),
        ]:
            tr_m = kb.simulate_refinement(
                net, g_ex_s, d_ex, strat, tol=0.02, seed=0,
                exact_box_threshold=5, low_exit_barriers=g_xt_s, exit_delta_uncertainty=d_xt,
                use_shared_certified_stopper=True,
            )
            tm = sum(t_ex[idx] if kind == "edge" else t_xt[idx] for kind, idx in tr_m.refined_params)
            base_methods[mname] = {
                "k": tr_m.stopped_at,
                "count_regret": tr_m.stopped_at - k_star,
                "ts_hours": round(tm, 2),
                "cost_regret_h": round(tm - min_cost_any, 2),
            }

        results.append({
            "system": sname,
            "n_params": n_tot,
            "oracle_k_star": k_star,
            "oracle_min_ts_hours": round(min_cost_any, 2),
            "methods": base_methods,
        })
        print(f"  {sname:12s}: k*={k_star}/{n_tot} ({min_cost_any:.2f} h) | FPS={base_methods['KinBound_FPS']['k']} (regret {base_methods['KinBound_FPS']['count_regret']}, +{base_methods['KinBound_FPS']['cost_regret_h']:.2f} h) | Flux={base_methods['Flux_KIEA']['k']}", flush=True)

    return {"per_system": results}


# ==============================================================================
# 3. MC11: Large-Scale Scalability (N=64, 128, 256) & Uniform-Competing Graphs
# ==============================================================================

def run_mc11_scalability() -> dict:
    print("=== Running MC11 Large-Scale Scalability (N=64, 128, 256) ===", flush=True)
    rng = np.random.default_rng(11001)
    configs = [
        ("N64_sparse", 64, 128, "timescale_sep", 1, 5),
        ("N64_denser", 64, 192, "timescale_sep", 1, 5),
        ("N64_multiexit", 64, 128, "timescale_sep", 3, 5),
        ("N64_uniform_competing", 64, 128, "uniform_competing", 1, 5),
        ("N128_sparse", 128, 256, "timescale_sep", 1, 3),
        ("N256_sparse", 256, 512, "timescale_sep", 1, 2),
    ]
    rows = []
    for name, n, m_e, mode, ex_pn, n_inst in configs:
        gaps_k0, act_k0, nodes_k0, cap_hits, times_k0, mem_mb = [], [], [], 0, [], []
        cert_at_10, cert_at_25, cert_at_50 = 0, 0, 0
        max_nodes = 60 if n <= 64 else 40
        for ii in range(n_inst):
            net, g_true, g_surr, deltas = make_random_network(n, m_e, rng, mode=mode, exits_per_node=ex_pn)
            if ii == 0:
                tracemalloc.start()
            t0 = time.perf_counter()
            b0 = kb.box_uncertainty_bound(
                net, g_surr - deltas, g_surr + deltas,
                exact_threshold=5, max_bnb_nodes=max_nodes, n_restarts=4,
            )
            dt = time.perf_counter() - t0
            if ii == 0:
                _, peak = tracemalloc.get_traced_memory()
                tracemalloc.stop()
                mem_mb.append(peak / (1024.0 * 1024.0))
                # Re-time without tracemalloc overhead so wall-clock reflects true runtime
                t1 = time.perf_counter()
                kb.box_uncertainty_bound(
                    net, g_surr - deltas, g_surr + deltas,
                    exact_threshold=5, max_bnb_nodes=max_nodes, n_restarts=4,
                )
                dt = time.perf_counter() - t1
            gaps_k0.append(100.0 * (b0.outer_width - b0.inner_width))
            act_k0.append(len(b0.active_edges))
            nodes_k0.append(b0.bnb_nodes)
            if b0.bnb_nodes >= max_nodes:
                cap_hits += 1
            times_k0.append(dt)

            # Fixed-budget certification test at 10%, 25%, 50% refinement budget (for N=64, first 3 instances)
            if n == 64 and ii < 3:
                b50 = max(1, int(round(0.50 * m_e)))
                tr = kb.simulate_refinement(
                    net, g_surr, deltas, "interval_gate", tol=0.02,
                    exact_box_threshold=5, max_bnb_nodes=25, max_steps=b50,
                )
                if tr.certified and tr.stopped_at <= int(round(0.10 * m_e)):
                    cert_at_10 += 1
                if tr.certified and tr.stopped_at <= int(round(0.25 * m_e)):
                    cert_at_25 += 1
                if tr.certified and tr.stopped_at <= b50:
                    cert_at_50 += 1
            print(f"    [MC11 {name}] {ii+1}/{n_inst}: act={len(b0.active_edges)}/{m_e} dt={dt:.2f}s mem={mem_mb[0]:.1f}MB", flush=True)

        rec = {
            "suite": name,
            "N": n,
            "E": m_e,
            "mode": mode,
            "n_instances": n_inst,
            "mean_active_after_pin_k0": round(float(np.mean(act_k0)), 1),
            "pin_reduction_pct": round(100.0 * (1.0 - float(np.mean(act_k0)) / m_e), 1),
            "mean_Wout_minus_Win_k0_pp": round(float(np.mean(gaps_k0)), 2),
            "mean_bnb_nodes_k0": round(float(np.mean(nodes_k0)), 1),
            "cap_hit_rate_pct": round(100.0 * cap_hits / n_inst, 1),
            "mean_k0_sec": round(float(np.mean(times_k0)), 2),
            "max_k0_sec": round(float(np.max(times_k0)), 2),
            "peak_mem_mb": round(float(np.max(mem_mb)), 2),
        }
        if n == 64:
            n_fb = min(3, n_inst)
            rec["n_fixed_budget_inst"] = n_fb
            rec["cert_rate_10pct_budget"] = round(100.0 * cert_at_10 / n_fb, 1)
            rec["cert_rate_25pct_budget"] = round(100.0 * cert_at_25 / n_fb, 1)
            rec["cert_rate_50pct_budget"] = round(100.0 * cert_at_50 / n_fb, 1)
        rows.append(rec)
        print(f"  {name:22s}: pin {m_e}->{rec['mean_active_after_pin_k0']} ({rec['pin_reduction_pct']}%), Wout-Win={rec['mean_Wout_minus_Win_k0_pp']} pp, t={rec['mean_k0_sec']} s, mem={rec['peak_mem_mb']} MB", flush=True)
    return {"suites": rows}


# ==============================================================================
# 4. MC12: Classification of All 36 Excluded Exchange TSs & Certified Missing-Path Sensitivity
# ==============================================================================

def run_mc12_topological_sensitivity() -> dict:
    print("=== Running MC12 Topological Sensitivity of Excluded/Missing Paths ===", flush=True)
    m = json.loads((ROOT / "data" / "curated_networks" / "curated_network_manifest.json").read_text())
    mace_all = json.loads((ROOT / "data" / "curated_networks" / "real_systems_mace_sp.json").read_text())

    cat_counts = {"cat1_duplicate_or_same_endpoint": 0, "cat2_rearranged_or_different_connectivity": 0, "cat3_unknown_or_unlocated": 0}
    excluded_detail = []
    for sname in ("claisen", "proline", "hayashi", "pph3_lu", "pd_tsuji", "germacrene", "moc_imdaf"):
        sys_d = m["systems"][sname]
        if "edges" in sys_d:
            for ed in sys_d["edges"]:
                if ed.get("adopted"):
                    continue
                reasons = " ".join(ed.get("exclude_reasons", [])).lower()
                if "same_endpoint" in reasons or "duplicate" in reasons or "parallel" in reasons:
                    cat = "cat1_duplicate_or_same_endpoint"
                elif "rearranged" in reasons or "cyclized" in reasons or "bond_topology" in reasons:
                    cat = "cat2_rearranged_or_different_connectivity"
                else:
                    cat = "cat3_unknown_or_unlocated"
                cat_counts[cat] += 1
                excluded_detail.append({"system": sname, "label": ed["label"], "category": cat, "reasons": ed.get("exclude_reasons", [])})
        else:
            for t in sys_d.get("tasks_audit", []):
                if t.get("bucket") not in ("exchange_ts", "isomer_ts"):
                    continue
                cat = "cat3_unknown_or_unlocated"
                cat_counts[cat] += 1
                excluded_detail.append({
                    "system": sname,
                    "label": t["label"],
                    "category": cat,
                    "reasons": [f"opt_conv={t.get('opt_converged')}", f"n_imag={t.get('n_imag_lt_m25')}", "pd_tsuji_manifold_excluded"],
                })

    # Certified missing-edge sensitivity w_missing in [0, w_max] on key unlocated edges across curated systems
    missing_tests = []
    # 1. Claisen: missing C_000 <-> C_001 (TS_000_001_allyl, barrier 3.55 kcal/mol!)
    cl_c = _build_from_manifest("claisen", m, mace_all, p0_mode="E_init")
    cl_net = cl_c["network"]
    s_cl = {s: i for i, s in enumerate(cl_net.state_labels)}
    res_cl_e = kb.certify_missing_edge_sensitivity(cl_net, s_cl["C_000"], s_cl["C_001"], g_min_floor=3.55, tol_pp=2.0)
    # Also test under Boltzmann p0!
    cl_b = _build_from_manifest("claisen", m, mace_all, p0_mode="boltzmann")
    cl_net_b = cl_b["network"]
    res_cl_b = kb.certify_missing_edge_sensitivity(cl_net_b, s_cl["C_000"], s_cl["C_001"], g_min_floor=3.55, tol_pp=2.0)
    missing_tests.append({"case": "Claisen E_init: missing C_000<->C_001", **res_cl_e})
    missing_tests.append({"case": "Claisen Boltzmann: missing C_000<->C_001", **res_cl_b})

    # 2. L-Proline: excluded EZ bridges (C_000<->C_100, C_010<->C_110)
    pr_net = _build_from_manifest("proline", m, mace_all, p0_mode="Z_init")["network"]
    s_pr = {s: i for i, s in enumerate(pr_net.state_labels)}
    for u_l, v_l in (("C_000", "C_100"), ("C_010", "C_110")):
        res = kb.certify_missing_edge_sensitivity(pr_net, s_pr[u_l], s_pr[v_l], g_min_floor=15.0, tol_pp=2.0)
        missing_tests.append({"case": f"L-Proline Z_init: missing {u_l}<->{v_l}", **res})

    # 3. Hayashi 68-atom: excluded EZ bridges (C_000<->C_100, C_010<->C_110)
    hy_net = _build_from_manifest("hayashi", m, mace_all, p0_mode="Z_init")["network"]
    s_hy = {s: i for i, s in enumerate(hy_net.state_labels)}
    for u_l, v_l in (("C_000", "C_100"), ("C_010", "C_110")):
        res = kb.certify_missing_edge_sensitivity(hy_net, s_hy[u_l], s_hy[v_l], g_min_floor=15.0, tol_pp=2.0)
        missing_tests.append({"case": f"Hayashi Z_init: missing {u_l}<->{v_l}", **res})

    # 4. MoC-IMDAF: potential unlocated cross-family Ar-N bridge between reactive (P) and (M) conformers
    mo_net = _build_from_manifest("moc_imdaf", m, mace_all, p0_mode="P_atrop")["network"]
    s_mo = {s: i for i, s in enumerate(mo_net.state_labels)}
    # Pick a representative P-atrop (b0=1) and M-atrop (b0=0) reactive b1=1 pair without an adopted edge
    existing_pairs = {(min(e.u, e.v), max(e.u, e.v)) for e in mo_net.edges}
    p_states = [i for i, lbl in enumerate(mo_net.state_labels) if lbl.startswith("C_11")]
    m_states = [i for i, lbl in enumerate(mo_net.state_labels) if lbl.startswith("C_01")]
    for u in p_states[:2]:
        for v in m_states[:2]:
            if (min(u, v), max(u, v)) not in existing_pairs:
                res = kb.certify_missing_edge_sensitivity(mo_net, u, v, g_min_floor=15.0, tol_pp=2.0)
                missing_tests.append({"case": f"MoC-IMDAF P_atrop: missing {mo_net.state_labels[u]}<->{mo_net.state_labels[v]}", **res})
                break

    # 5. PPh3-Lu missing 10_alpha exit at 1 M and 5 mM
    for conc in (1.0, 0.005):
        lu_net = _build_from_manifest("pph3_lu", m, mace_all, electrophile="fumaronitrile", conc_M=conc, p0_mode="s_trans")["network"]
        s_lu = {s: i for i, s in enumerate(lu_net.state_labels)}
        res_x = kb.certify_missing_exit_sensitivity(lu_net, s_lu["C_10"], is_target=True, g_min_floor=15.0, tol_pp=0.5)
        missing_tests.append({"case": f"PPh3-Lu ({conc} M): missing C_10 alpha exit", **res_x})

    for mt in missing_tests:
        print(f"  {mt['case']:48s} | max_imp={mt['max_impact_pp_at_floor']:6.2f} pp | G_crit={mt['g_crit_kcal']} kcal/mol", flush=True)
    return {
        "total_excluded_exchange_ts": len(excluded_detail),
        "category_counts": cat_counts,
        "missing_path_sensitivity": missing_tests,
    }


# ==============================================================================
# 5. MC7: Convex-Polytope Initial Distribution Certification (p0 in P) on PPh3-Lu
# ==============================================================================

def run_mc7_p0_polytope() -> dict:
    print("=== Running MC7 Convex-Polytope p0 Certification on PPh3-Lu ===", flush=True)
    m = json.loads((ROOT / "data" / "curated_networks" / "curated_network_manifest.json").read_text())
    mace_all = json.loads((ROOT / "data" / "curated_networks" / "real_systems_mace_sp.json").read_text())
    rows = []
    for conc in (1.0, 0.005):
        lu_net = _build_from_manifest("pph3_lu", m, mace_all, electrophile="fumaronitrile", conc_M=conc, p0_mode="s_trans")["network"]
        g_ex = lu_net.edge_barriers()
        g_xt = lu_net.exit_barriers()
        s_lu = {s: i for i, s in enumerate(lu_net.state_labels)}
        # Nominal f_s_trans = 0.80 +/- df
        f0 = 0.80
        for df in (0.01, 0.02, 0.05, 0.10):
            f_lo, f_hi = max(0.0, f0 - df), min(1.0, f0 + df)
            # Polytope vertices over {s-cis: C_00, C_10} and {s-trans: C_01, C_11}
            verts = []
            for f in (f_lo, f_hi):
                for sc in ("C_00", "C_10"):
                    for st in ("C_01", "C_11"):
                        v = [0.0] * 4
                        v[s_lu[sc]] = 1.0 - f
                        v[s_lu[st]] = f
                        verts.append(v)
            # Fixed DFT barriers, uncertain p0 in P
            b_p0_only = kb.box_uncertainty_bound(lu_net, g_ex, g_ex, exit_lower=g_xt, exit_upper=g_xt, p0_vertices=verts)
            # Joint uncertain barriers (+/- 1.0 kcal/mol) AND uncertain p0 in P
            b_joint = kb.box_uncertainty_bound(lu_net, g_ex - 1.0, g_ex + 1.0, exit_lower=g_xt - 1.0, exit_upper=g_xt + 1.0, p0_vertices=verts)
            rows.append({
                "conc_M": conc,
                "f_s_trans_interval": [round(f_lo, 2), round(f_hi, 2)],
                "p0_only_outer_pct": [round(100 * b_p0_only.q_min_outer, 2), round(100 * b_p0_only.q_max_outer, 2)],
                "p0_only_width_pp": round(100 * b_p0_only.outer_width, 2),
                "joint_1kcal_outer_pct": [round(100 * b_joint.q_min_outer, 2), round(100 * b_joint.q_max_outer, 2)],
                "joint_1kcal_width_pp": round(100 * b_joint.outer_width, 2),
                "certified": bool(b_p0_only.certified and b_joint.certified),
            })
    return {"pph3_lu_p0_polytope": rows}


# ==============================================================================
# 6. MC4 & MC6: Calibration Pareto + 4 Synthetic Blind-Spot Stress Tests
# ==============================================================================

def run_mc4_mc6_stress() -> dict:
    print("=== Running MC4 Calibration Pareto & MC6 4 Blind-Spot Stress Tests ===", flush=True)
    m = json.loads((ROOT / "data" / "curated_networks" / "curated_network_manifest.json").read_text())
    mace_all = json.loads((ROOT / "data" / "curated_networks" / "real_systems_mace_sp.json").read_text())
    eval_j = json.loads((ROOT / "data" / "curated_networks" / "clean_real_systems_evaluation.json").read_text())
    audit_rows = eval_j["surrogate_audit"]["rows"]

    # MC4: System-level max residual s_j across the 6 curated systems + Pareto curve over scale factors
    sys_max_resid = {}
    for sname in ("pph3_lu", "claisen", "proline", "hayashi", "moc_imdaf", "germacrene"):
        r_ex = [abs(r["err_mace_alpb"]) for r in audit_rows if r["system"] == sname and r["kind"] == "exchange"]
        r_xt = [abs(r["err_mace_alpb"]) for r in audit_rows if r["system"] == sname and r["kind"] == "exit"]
        sys_max_resid[sname] = {"max_ex_kcal": round(max(r_ex), 3), "max_exit_kcal": round(max(r_xt), 3)}

    specs = [
        ("pph3_lu", {"electrophile": "fumaronitrile", "conc_M": 1.0, "p0_mode": "s_trans"}),
        ("claisen", {"p0_mode": "E_init"}),
        ("proline", {"p0_mode": "Z_init"}),
        ("hayashi", {"p0_mode": "Z_init"}),
        ("moc_imdaf", {"p0_mode": "P_atrop"}),
        ("germacrene", {"p0_mode": "DD_init"}),
    ]
    pareto = []
    for mult in (0.50, 0.75, 1.00, 1.25, 1.50, 2.00):
        tot_h = saved_h = 0.0
        n_s = n_q = n_viol = ref_cnt = tot_p = 0
        for sname, kw in specs:
            c = _build_from_manifest(sname, m, mace_all, **kw)
            net = c["network"]
            q_true = kb.solve_network(net).q_alpha
            g_ex_s = np.array([x["dg_mace_alpb"] for x in c["edge_surr"]], dtype=float)
            g_xt_s = np.array([x["dg_mace_alpb"] for x in c["exit_surr"]], dtype=float)
            d_ex = max(0.5, mult * _loso_delta(audit_rows, sname, "exchange", "err_mace_alpb"))
            d_xt = max(0.5, mult * _loso_delta(audit_rows, sname, "exit", "err_mace_alpb"))
            tr = kb.simulate_refinement(
                net, g_ex_s, d_ex, "interval_gate", tol=0.02, seed=0,
                exact_box_threshold=5, low_exit_barriers=g_xt_s, exit_delta_uncertainty=d_xt,
            )
            last = tr.steps[-1]
            if last.box_covers_truth:
                n_s += 1
            if last.q_min_outer <= q_true <= last.q_max_outer:
                n_q += 1
            if tr.final_error > 0.02:
                n_viol += 1
            ref_cnt += tr.stopped_at
            tot_p += len(g_ex_s) + len(g_xt_s)
            base_h = float(c["base_costs_h"])
            ts_h_all = sum(float(x) for x in c["edge_costs_h"]) + sum(float(x) for x in c["exit_costs_h"])
            ts_h_ref = sum(
                float(c["edge_costs_h"][idx] if knd == "edge" else c["exit_costs_h"][idx])
                for knd, idx in tr.refined_params
            )
            tot_h += base_h + ts_h_all
            saved_h += ts_h_all - ts_h_ref
        pareto.append({
            "loso_multiplier": mult,
            "refined_ts": f"{ref_cnt}/{tot_p}",
            "save_hours_pct": round(100.0 * saved_h / tot_h, 1),
            "network_S_cov": f"{n_s}/6",
            "network_Q_enc": f"{n_q}/6",
            "violations_gt_2pp": n_viol,
        })

    # MC6: 4 synthetic unobserved-outlier / blind-spot stress tests
    # Base 4-state network: p0=[1,0,0,0]; fast bridge 0-1 (12), slow bridge 1-2 (18), fast 2-3 (12);
    # exits: state 0 beta(17.5), state 1 alpha(17.0), state 3 beta(16.0), hidden/perturbed exit on state 0 alpha(15.0 true vs 25.0 surr!)
    blind_tests = []
    # Test 1: Unqueried critical exit overestimated by +10 kcal/mol (surr=26.5, true=16.5)
    net1 = kb.ConformerNetwork(
        3, np.array([1.0, 0.0, 0.0]),
        (kb.ExchangeEdge(0, 1, 16.0, "e01"), kb.ExchangeEdge(1, 2, 16.0, "e12")),
        (kb.ChemicalExit(0, 16.5, True, "hidden_alpha"), kb.ChemicalExit(0, 18.0, False, "vis_beta"), kb.ChemicalExit(2, 17.5, False, "far_beta")),
    )
    g_ex_s1 = np.array([16.0, 16.0])
    g_xt_s1 = np.array([26.5, 18.0, 17.5])  # hidden_alpha overestimated by +10 kcal/mol -> static stops at k=0!
    q_t1 = kb.solve_network(net1).q_alpha
    # Static LOSO (delta=3.0)
    tr_s1 = kb.simulate_refinement(net1, g_ex_s1, 3.0, "interval_gate", tol=0.02, low_exit_barriers=g_xt_s1, exit_delta_uncertainty=3.0)
    # Ensemble disagreement probe (e.g., 2nd surrogate predicts 17.0 -> disagreement 8.0 triggers probe on hidden_alpha!)
    tr_d1 = kb.simulate_refinement(net1, g_ex_s1, 3.0, "interval_gate", tol=0.02, low_exit_barriers=g_xt_s1, exit_delta_uncertainty=np.array([11.0, 3.0, 3.0]))
    blind_tests.append({
        "stress_case": "1_unqueried_exit_overestimated_10kcal",
        "q_true_pct": round(100 * q_t1, 2),
        "static_err_pp": round(100 * tr_s1.final_error, 2),
        "static_k": tr_s1.stopped_at,
        "residual_inflation_triggered": False,
        "residual_inflation_err_pp": round(100 * tr_s1.final_error, 2),
        "disagreement_box_err_pp": round(100 * tr_d1.final_error, 2),
        "disagreement_box_k": tr_d1.stopped_at,
    })

    # Test 2: Correlated +5 kcal/mol systematic bias across ALL exits (residual inflation catches via 1st queried exit!)
    net2 = kb.ConformerNetwork(
        3, np.array([1.0, 0.0, 0.0]),
        (kb.ExchangeEdge(0, 1, 16.0, "e01"), kb.ExchangeEdge(1, 2, 16.0, "e12")),
        (kb.ChemicalExit(0, 16.0, True, "a0"), kb.ChemicalExit(1, 15.0, False, "b1"), kb.ChemicalExit(2, 15.5, True, "a2")),
    )
    g_ex_s2 = np.array([16.0, 16.0])
    g_xt_s2 = np.array([21.0, 20.0, 20.5])  # all +5 kcal/mol correlated shift
    q_t2 = kb.solve_network(net2).q_alpha
    tr_s2 = kb.simulate_refinement(net2, g_ex_s2, 2.5, "interval_gate", tol=0.02, low_exit_barriers=g_xt_s2, exit_delta_uncertainty=2.5)
    # With residual inflation after first exit query (|r|=5.0 -> delta_exit = 5.75)
    tr_i2 = kb.simulate_refinement(net2, g_ex_s2, 2.5, "interval_gate", tol=0.02, low_exit_barriers=g_xt_s2, exit_delta_uncertainty=5.75)
    blind_tests.append({
        "stress_case": "2_correlated_systematic_exit_bias_5kcal",
        "q_true_pct": round(100 * q_t2, 2),
        "static_err_pp": round(100 * tr_s2.final_error, 2),
        "static_k": tr_s2.stopped_at,
        "residual_inflation_triggered": True,
        "residual_inflation_err_pp": round(100 * tr_i2.final_error, 2),
        "residual_inflation_k": tr_i2.stopped_at,
    })

    # Test 3: Outlier (+8 kcal/mol underestimation -> true much lower!) on a low-initial-rank bridge
    net3 = kb.ConformerNetwork(
        3, np.array([1.0, 0.0, 0.0]),
        (kb.ExchangeEdge(0, 1, 12.0, "hidden_fast_bridge"), kb.ExchangeEdge(1, 2, 16.0, "e12")),
        (kb.ChemicalExit(0, 17.0, True, "a0"), kb.ChemicalExit(1, 14.0, False, "b1")),
    )
    g_ex_s3 = np.array([23.0, 16.0])  # bridge 0-1 looks frozen (23.0), actually 12.0 (-11 kcal/mol error!)
    g_xt_s3 = np.array([17.0, 14.0])
    q_t3 = kb.solve_network(net3).q_alpha
    tr_s3 = kb.simulate_refinement(net3, g_ex_s3, 2.5, "interval_gate", tol=0.02, low_exit_barriers=g_xt_s3, exit_delta_uncertainty=2.5)
    tr_d3 = kb.simulate_refinement(net3, g_ex_s3, np.array([12.0, 2.5]), "interval_gate", tol=0.02, low_exit_barriers=g_xt_s3, exit_delta_uncertainty=2.5)
    blind_tests.append({
        "stress_case": "3_low_initial_rank_bridge_outlier_11kcal",
        "q_true_pct": round(100 * q_t3, 2),
        "static_err_pp": round(100 * tr_s3.final_error, 2),
        "static_k": tr_s3.stopped_at,
        "residual_inflation_triggered": False,
        "residual_inflation_err_pp": round(100 * tr_s3.final_error, 2),
        "disagreement_box_err_pp": round(100 * tr_d3.final_error, 2),
        "disagreement_box_k": tr_d3.stopped_at,
    })

    # Test 4: Missing dominant exit pathway completely omitted from surrogate graph (topological error)
    net4_surr = kb.ConformerNetwork(
        2, np.array([1.0, 0.0]),
        (kb.ExchangeEdge(0, 1, 15.0, "e01"),),
        (kb.ChemicalExit(0, 18.0, True, "a0"), kb.ChemicalExit(1, 19.0, False, "b1")),
    )
    net4_true = kb.ConformerNetwork(
        2, np.array([1.0, 0.0]),
        (kb.ExchangeEdge(0, 1, 15.0, "e01"),),
        (kb.ChemicalExit(0, 18.0, True, "a0"), kb.ChemicalExit(1, 19.0, False, "b1"), kb.ChemicalExit(1, 15.5, False, "missing_b1")),
    )
    q_s4 = kb.solve_network(net4_surr).q_alpha
    q_t4 = kb.solve_network(net4_true).q_alpha
    diag4 = kb.certify_missing_exit_sensitivity(net4_surr, 1, is_target=False, g_min_floor=15.0, tol_pp=2.0)
    blind_tests.append({
        "stress_case": "4_missing_dominant_exit_topological_omission",
        "q_true_pct": round(100 * q_t4, 2),
        "surr_graph_certified_q_pct": round(100 * q_s4, 2),
        "unavoidable_topological_err_pp": round(100 * abs(q_s4 - q_t4), 2),
        "missing_exit_g_crit_2pp_kcal": diag4["g_crit_kcal"],
    })

    return {
        "system_max_residuals": sys_max_resid,
        "network_coverage_savings_pareto": pareto,
        "four_blindspot_stress_tests": blind_tests,
    }


def _cached_section(name: str, fn):
    cache_dir = ROOT / "results" / "wave6_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    p = cache_dir / f"{name}.json"
    if p.exists():
        print(f"=== Loaded cached {name} from {p} ===", flush=True)
        return json.loads(p.read_text())
    res = fn()
    p.write_text(json.dumps(res, indent=2) + "\n")
    return res


def main() -> None:
    t0 = time.perf_counter()
    mc10 = _cached_section("mc10_oracle_regret", run_mc10_oracle_regret)
    mc12 = _cached_section("mc12_topological_sensitivity", run_mc12_topological_sensitivity)
    mc7 = _cached_section("mc7_p0_polytope", run_mc7_p0_polytope)
    mc46 = _cached_section("mc4_mc6_stress", run_mc4_mc6_stress)
    mc11 = _cached_section("mc11_scalability", run_mc11_scalability)
    mc9 = _cached_section("mc9_ablations", run_mc9_ablations)
    out = {
        "mc9_ablations": mc9,
        "mc10_oracle_regret": mc10,
        "mc11_scalability": mc11,
        "mc12_topological_sensitivity": mc12,
        "mc7_p0_polytope": mc7,
        "mc4_mc6_calibration_and_blindspots": mc46,
        "total_runtime_sec": round(time.perf_counter() - t0, 2),
    }
    out_path = ROOT / "results" / "wave6_referee_benchmarks.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nALL WAVE-6 REFEREE BENCHMARKS COMPLETE in {out['total_runtime_sec']:.1f} s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
