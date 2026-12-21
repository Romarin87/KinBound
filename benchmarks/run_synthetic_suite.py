"""Comprehensive, single-source synthetic benchmark of KinBound (Certified Absorbing-Interval
Gating) vs uncertified ablations and kinetics baselines on multi-conformer networks.

Evaluates:
  1. Fast-Equilibrium (Curtin-Hammett): 0 exchange TS refinements.
  2. KinBound (Certified): Universal Symmetric Edge-Pinning + Directed-GTH Policy Iteration
     + Adjoint-Weighted Binary B&B; stops ONLY when certified outer_width <= tol.
  3. Heuristic Vertex (Uncertified Ablation): Multistart vertex search stopping on inner_width <= tol.
  4. Local Adjoint: Linearized |dq/dG| * Delta stopping (<= tol/2).
  5. Morris UQ: Elementary-effect screening variant (24 trajectories, <= tol/4).
  6. Flux-KIEA@k: Net kinetic flux ranking evaluated and timed strictly up to KinBound's budget k.
  7. Barrier-Dist@k: Simple barrier-proximity heuristic (|G_ex - min G_exit|) up to budget k.
  8. Random@k: Random permutation evaluated and timed strictly up to budget k.
  9. Shared-Certified-Stopper Ranking Comparison: isolates edge-selection efficiency from
     stopping-rule conservatism by equipping VOI, Local Adjoint, Flux-KIEA, and Barrier-Dist
     with the identical certified outer-bound stopper.

Suites (every suite uses a distinct RNG seed — zero paired-seed reuse):
  - N8_E12_calibrated (120 instances, exact enumeration / certified B&B)
  - N16_E30_calibrated (100 instances, certified B&B)
  - N32_E60_calibrated (60 instances, certified B&B)
  - N16_E30_unclipped_gaussian (100 instances, unclipped N(0, 1.6^2) noise; tracks box coverage)
  - N16_E24_nonhier_sparse (80 instances, non-hierarchical random graphs with sparse exits)
  - N16_E30_joint_ex_exit (50 instances, joint uncertain exchange +-3.5 & chemical exit +-1.5)
  - huang_yu_8state (3 fixed delta regimes x 80 noise trials, 12 edges)
  - mechanistic_motifs (series gate-and-shunt, parallel bottleneck, and 11-edge adversarial box)
"""

from __future__ import annotations
import sys
from pathlib import Path as _P
sys.path.insert(0, str(_P(__file__).resolve().parent.parent))

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from solver import (
    ChemicalExit,
    ConformerNetwork,
    ExchangeEdge,
    simulate_refinement,
    solve_fast_equilibrium,
    solve_network,
)


def make_hierarchical_conformer_network(
    n_families: int,
    conformers_per_family: int,
    rng: np.random.Generator,
    chem_center: float = 17.5,
    temperature: float = 298.15,
) -> ConformerNetwork:
    """Generate a hierarchical multi-conformer kinetic network.

    Edge counts for conformers_per_family = 4:
      - n_families = 2 -> N = 8,  E = 12 (5*2 intra + 2 inter)
      - n_families = 4 -> N = 16, E = 30 (5*4 intra + 8 inter + 2 cross)
      - n_families = 8 -> N = 32, E = 60 (5*8 intra + 16 inter + 4 cross)
    """
    n = n_families * conformers_per_family
    edges: list[ExchangeEdge] = []
    edge_set: set[tuple[int, int]] = set()

    def add_edge(u: int, v: int, g_ts: float, label: str) -> None:
        a, b = (u, v) if u < v else (v, u)
        if a != b and (a, b) not in edge_set:
            edge_set.add((a, b))
            edges.append(ExchangeEdge(a, b, float(g_ts), label=label))

    # 1. Fast intra-family torsional edges (ring + chord)
    for f in range(n_families):
        base = f * conformers_per_family
        for i in range(conformers_per_family):
            u = base + i
            v = base + ((i + 1) % conformers_per_family)
            if conformers_per_family > 1:
                add_edge(u, v, rng.uniform(5.0, 11.5), f"fast_f{f}_{i}")
        if conformers_per_family >= 4:
            add_edge(base, base + 2, rng.uniform(6.0, 12.0), f"fast_chord_f{f}")

    # 2. Inter-family hindered & slow exchange edges
    for f in range(n_families):
        f_next = (f + 1) % n_families
        if n_families == 2 and f == 1:
            continue
        n_bridges = 2 if conformers_per_family >= 2 else 1
        for b in range(n_bridges):
            u = f * conformers_per_family + (b % conformers_per_family)
            v = f_next * conformers_per_family + (b % conformers_per_family)
            regime = rng.choice(["competitive", "slow", "fast_ish"], p=[0.45, 0.35, 0.20])
            if regime == "competitive":
                g_ex = rng.uniform(chem_center - 2.5, chem_center + 3.5)
            elif regime == "slow":
                g_ex = rng.uniform(chem_center + 6.5, chem_center + 14.0)
            else:
                g_ex = rng.uniform(chem_center - 8.0, chem_center - 4.0)
            add_edge(u, v, g_ex, f"{regime}_f{f}_f{f_next}_b{b}")

    if n_families >= 4:
        for f in range(n_families // 2):
            f2 = f + n_families // 2
            u = f * conformers_per_family
            v = f2 * conformers_per_family
            g_ex = rng.uniform(chem_center - 1.5, chem_center + 12.0)
            add_edge(u, v, g_ex, f"cross_f{f}_f{f2}")

    # 3. Chemical exits with family-dependent selectivity
    exits: list[ChemicalExit] = []
    family_bias = rng.uniform(-2.5, 2.5, size=n_families)
    family_bias[0] = rng.uniform(1.2, 2.5)
    family_bias[1 % n_families] = rng.uniform(-2.5, -1.2)

    for f in range(n_families):
        base = f * conformers_per_family
        for i in range(conformers_per_family):
            s_idx = base + i
            if i == 0 or rng.random() < 0.75:
                g_base = chem_center + rng.uniform(-1.5, 2.2)
                bias = family_bias[f] + rng.uniform(-0.5, 0.5)
                exits.append(ChemicalExit(s_idx, float(g_base - 0.5 * bias), True, f"c{s_idx}_a"))
                exits.append(ChemicalExit(s_idx, float(g_base + 0.5 * bias), False, f"c{s_idx}_b"))

    # 4. Non-equilibrium initial distribution
    p0 = np.zeros(n, dtype=float)
    w_init = rng.dirichlet(np.ones(conformers_per_family))
    p0[:conformers_per_family] = 0.85 * w_init
    p0 += 0.15 * rng.dirichlet(np.ones(n))
    p0 /= p0.sum()

    return ConformerNetwork(
        n_states=n,
        p0=p0,
        edges=tuple(edges),
        exits=tuple(exits),
        temperature=temperature,
        name=f"hier_F{n_families}_C{conformers_per_family}",
    )


def make_nonhierarchical_sparse_network(
    n_states: int,
    n_edges_target: int,
    rng: np.random.Generator,
    chem_center: float = 17.5,
    temperature: float = 298.15,
) -> ConformerNetwork:
    """Generate a connected non-hierarchical random graph with sparse chemical exits."""
    edges: list[ExchangeEdge] = []
    edge_set: set[tuple[int, int]] = set()

    def add_edge(u: int, v: int, g_ts: float, label: str) -> None:
        a, b = (u, v) if u < v else (v, u)
        if a != b and (a, b) not in edge_set:
            edge_set.add((a, b))
            edges.append(ExchangeEdge(a, b, float(g_ts), label=label))

    # Random spanning tree first for guaranteed connectivity
    perm = rng.permutation(n_states)
    for idx in range(1, n_states):
        u = int(perm[idx])
        v = int(perm[rng.integers(0, idx)])
        regime = rng.choice(["fast", "competitive", "slow"], p=[0.40, 0.35, 0.25])
        if regime == "fast":
            g = rng.uniform(6.0, 12.5)
        elif regime == "competitive":
            g = rng.uniform(chem_center - 2.5, chem_center + 3.5)
        else:
            g = rng.uniform(chem_center + 5.5, chem_center + 13.0)
        add_edge(u, v, g, f"tree_{idx}_{regime}")

    # Additional random chords up to n_edges_target
    attempts = 0
    while len(edges) < n_edges_target and attempts < 500:
        attempts += 1
        u, v = int(rng.integers(0, n_states)), int(rng.integers(0, n_states))
        if u == v:
            continue
        regime = rng.choice(["fast", "competitive", "slow"], p=[0.30, 0.40, 0.30])
        if regime == "fast":
            g = rng.uniform(6.0, 12.5)
        elif regime == "competitive":
            g = rng.uniform(chem_center - 2.5, chem_center + 3.5)
        else:
            g = rng.uniform(chem_center + 5.5, chem_center + 13.0)
        add_edge(u, v, g, f"chord_{len(edges)}_{regime}")

    # Sparse exits: only ~35-45% of states have direct chemical exits (at least 4 states)
    n_exit_states = max(4, int(round(0.4 * n_states)))
    exit_states = rng.choice(n_states, size=n_exit_states, replace=False)
    exits: list[ChemicalExit] = []
    for k, s_idx in enumerate(exit_states):
        g_base = chem_center + rng.uniform(-1.5, 2.5)
        if k == 0:
            bias = rng.uniform(1.5, 3.0)
        elif k == 1:
            bias = rng.uniform(-3.0, -1.5)
        else:
            bias = rng.uniform(-2.5, 2.5)
        exits.append(ChemicalExit(int(s_idx), float(g_base - 0.5 * bias), True, f"s{s_idx}_a"))
        exits.append(ChemicalExit(int(s_idx), float(g_base + 0.5 * bias), False, f"s{s_idx}_b"))

    # Concentrated initial distribution on 2 random states (may lack direct exits!)
    p0 = np.zeros(n_states, dtype=float)
    init_states = rng.choice(n_states, size=2, replace=False)
    w = rng.uniform(0.6, 0.9)
    p0[init_states[0]] = w
    p0[init_states[1]] = 1.0 - w

    return ConformerNetwork(
        n_states=n_states,
        p0=p0,
        edges=tuple(edges),
        exits=tuple(exits),
        temperature=temperature,
        name=f"nonhier_N{n_states}_E{len(edges)}",
    )


def make_huang_yu_extended_8state(delta: float = 3.0) -> ConformerNetwork:
    """8-conformer extension of Huang & Yu (2025 JOC) e-iv (12 exchange edges)."""
    act = 0.30
    edges = (
        ExchangeEdge(0, 1, 6.5, "Z_rot_01"),
        ExchangeEdge(1, 2, 7.8, "Z_rot_12"),
        ExchangeEdge(2, 3, 6.9, "Z_rot_23"),
        ExchangeEdge(3, 0, 8.4, "Z_rot_30"),
        ExchangeEdge(4, 5, 6.2, "E_rot_45"),
        ExchangeEdge(5, 6, 8.1, "E_rot_56"),
        ExchangeEdge(6, 7, 7.1, "E_rot_67"),
        ExchangeEdge(7, 4, 8.7, "E_rot_74"),
        ExchangeEdge(0, 4, 18.3, "ZE_main_04"),
        ExchangeEdge(1, 5, 19.6, "ZE_alt_15"),
        ExchangeEdge(2, 6, 24.5, "ZE_slow_26"),
        ExchangeEdge(3, 7, 26.8, "ZE_slow_37"),
    )
    exits = (
        ChemicalExit(0, 14.5 + delta, True, "Z0->alpha", act),
        ChemicalExit(0, 15.9 + delta, False, "Z0->gamma", act),
        ChemicalExit(1, 15.4 + delta, True, "Z1->alpha", act),
        ChemicalExit(1, 16.5 + delta, False, "Z1->gamma", act),
        ChemicalExit(2, 16.2 + delta, True, "Z2->alpha", act),
        ChemicalExit(2, 17.4 + delta, False, "Z2->gamma", act),
        ChemicalExit(4, 13.8 + delta, True, "E4->alpha", act),
        ChemicalExit(4, 13.6 + delta, False, "E4->gamma", act),
        ChemicalExit(5, 14.9 + delta, True, "E5->alpha", act),
        ChemicalExit(5, 14.5 + delta, False, "E5->gamma", act),
        ChemicalExit(6, 15.8 + delta, True, "E6->alpha", act),
        ChemicalExit(6, 15.3 + delta, False, "E6->gamma", act),
    )
    p0 = np.array([0.70, 0.20, 0.07, 0.03, 0.0, 0.0, 0.0, 0.0])
    return ConformerNetwork(
        n_states=8,
        p0=p0,
        edges=edges,
        exits=exits,
        temperature=298.15,
        name=f"HuangYu_8state_delta{delta}",
    )


def make_mechanistic_motifs() -> dict[str, tuple[ConformerNetwork, np.ndarray, float]]:
    """Return the three fixed mechanistic stress demonstrations included in the 753-evaluation suite
    (distinct from the separate 2-topology stress_vs_morris.py suite shown in Fig 2c and the
    separate review/reproduce.py 11-edge counterexample shown in Fig S1c):
      1. series_gate_shunt: 6-state, 7-edge high-barrier hidden shunt gate.
      2. parallel_bottleneck: 6-state, 6-edge dual-channel parallel switch (breaks Local/Morris/Flux).
      3. adversarial_11edge: 8-state, 11-edge coupled box (exact interval [33.84%, 54.72%], k=5/11).
    """
    # 1. Series gate-and-shunt (7 edges)
    net_series = ConformerNetwork(
        n_states=6,
        p0=[1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        edges=(
            ExchangeEdge(0, 1, 7.0, "fast_01"),
            ExchangeEdge(1, 2, 7.5, "fast_12"),
            ExchangeEdge(0, 3, 18.0, "hidden_shunt_03"),
            ExchangeEdge(3, 4, 7.2, "fast_34"),
            ExchangeEdge(4, 5, 7.8, "fast_45"),
            ExchangeEdge(2, 4, 28.0, "dead_24"),
            ExchangeEdge(1, 5, 29.0, "dead_15"),
        ),
        exits=(
            ChemicalExit(0, 18.0, True, "c0_a"),
            ChemicalExit(0, 21.0, False, "c0_b"),
            ChemicalExit(1, 18.5, True, "c1_a"),
            ChemicalExit(3, 21.0, True, "c3_a"),
            ChemicalExit(3, 17.5, False, "c3_b"),
            ChemicalExit(4, 18.0, False, "c4_b"),
        ),
        name="series_gate_shunt",
    )
    g_low_series = np.array([7.5, 7.2, 21.4, 7.0, 7.5, 28.2, 29.1])

    # 2. Parallel bottleneck (6 edges)
    net_parallel = ConformerNetwork(
        n_states=6,
        p0=[1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        edges=(
            ExchangeEdge(0, 1, 17.8, "chanA_in"),
            ExchangeEdge(1, 3, 17.8, "chanA_out"),
            ExchangeEdge(0, 2, 17.9, "chanB_in"),
            ExchangeEdge(2, 3, 17.9, "chanB_out"),
            ExchangeEdge(3, 4, 7.0, "fast_34"),
            ExchangeEdge(4, 5, 27.5, "dead_45"),
        ),
        exits=(
            ChemicalExit(0, 18.0, True, "c0_a"),
            ChemicalExit(0, 21.0, False, "c0_b"),
            ChemicalExit(3, 21.5, True, "c3_a"),
            ChemicalExit(3, 17.2, False, "c3_b"),
            ChemicalExit(4, 17.5, False, "c4_b"),
        ),
        name="parallel_bottleneck",
    )
    g_low_parallel = np.array([21.1, 21.1, 21.2, 21.2, 7.3, 27.8])

    # 3. 11-edge coupled benchmark motif (distinct from the Fig S1c review/reproduce.py counterexample)
    edge_pairs = [(0, 2), (0, 6), (0, 7), (1, 3), (1, 6), (2, 3), (2, 5), (3, 4), (4, 6), (5, 7), (6, 7)]
    g_nom_adv = np.array([15.27641928, 22.90567131, 14.37490335, 19.72347936, 17.75251245, 22.70739821, 15.10742848, 20.47132928, 17.98404954, 19.86552002, 23.16845232])
    g_true_adv = np.array([18.77641928, 26.40567131, 17.87490335, 23.22347936, 14.25251245, 19.20739821, 18.60742848, 16.97132928, 21.48404954, 16.36552002, 19.66845232])
    exits_adv = tuple(
        ChemicalExit(i, g, t, f"s{i}_{'a' if t else 'b'}")
        for i, ga, gb in [
            (0, 17.23482247, 17.46094932),
            (1, 17.61942897, 17.36795400),
            (3, 18.58777707, 19.37117615),
            (4, 18.08111675, 19.01760602),
            (5, 17.90555966, 16.69395439),
            (6, 17.34937000, 17.07257863),
            (7, 16.51740319, 16.82775645),
        ]
        for g, t in [(ga, True), (gb, False)]
    )
    net_adv = ConformerNetwork(
        n_states=8,
        p0=[0.69156283, 0.08865265, 0.00807443, 0.02350594, 0.04426227, 0.11456384, 0.02307199, 0.00630606],
        edges=tuple(ExchangeEdge(u, v, float(g), f"e{k}") for k, ((u, v), g) in enumerate(zip(edge_pairs, g_true_adv))),
        exits=exits_adv,
        temperature=298.15,
        name="adversarial_11edge",
    )

    return {
        "series_gate_shunt": (net_series, g_low_series, 3.5),
        "parallel_bottleneck": (net_parallel, g_low_parallel, 3.5),
        "adversarial_11edge": (net_adv, g_nom_adv, 3.5),
    }


@dataclass
class StrategySummary:
    strategy: str
    n_instances: int
    mean_refined: float
    mean_params: float
    mean_savings_pct: float        # Trial-level mean of (1 - k_i / P_i)
    pooled_savings_pct: float      # Total-parameter ratio 1 - sum(k_i) / sum(P_i)
    mean_abs_error: float
    p95_abs_error: float
    max_abs_error: float
    n_violations: int
    violation_rate_pct: float
    certified_rate_pct: float
    box_covers_truth_pct: float
    certified_and_covered_violations: int
    mean_runtime_ms: float
    median_runtime_ms: float


def _summarize(strategy: str, rows: list[dict], tol: float) -> dict:
    n_ref = np.array([r["n_refined"] for r in rows], dtype=float)
    n_par = np.array([r["n_params"] for r in rows], dtype=float)
    errs = np.array([r["abs_error"] for r in rows], dtype=float)
    mss = np.array([r["ms"] for r in rows], dtype=float)
    certs = np.array([bool(r.get("certified", False)) for r in rows], dtype=bool)
    covs = np.array([bool(r.get("box_covers_truth", True)) for r in rows], dtype=bool)
    viols = errs > tol + 1e-12
    cert_cov_viols = int(np.sum(certs & covs & viols))
    return asdict(
        StrategySummary(
            strategy=strategy,
            n_instances=len(rows),
            mean_refined=float(np.mean(n_ref)),
            mean_params=float(np.mean(n_par)),
            mean_savings_pct=float(100.0 * np.mean(1.0 - n_ref / np.maximum(n_par, 1.0))),
            pooled_savings_pct=float(100.0 * (1.0 - np.sum(n_ref) / max(float(np.sum(n_par)), 1.0))),
            mean_abs_error=float(np.mean(errs)),
            p95_abs_error=float(np.percentile(errs, 95)),
            max_abs_error=float(np.max(errs)),
            n_violations=int(np.sum(viols)),
            violation_rate_pct=float(100.0 * np.mean(viols)),
            certified_rate_pct=float(100.0 * np.mean(certs)),
            box_covers_truth_pct=float(100.0 * np.mean(covs)),
            certified_and_covered_violations=cert_cov_viols,
            mean_runtime_ms=float(np.mean(mss)),
            median_runtime_ms=float(np.median(mss)),
        )
    )


def run_suite(
    suite_kind: str,
    n_instances: int,
    seed: int,
    n_families: int = 4,
    conformers_per_family: int = 4,
    n_states_nonhier: int = 16,
    n_edges_nonhier: int = 24,
    noise_sigma: float = 1.6,
    delta_box: float = 3.5,
    clip_noise: bool = True,
    joint_exit_sigma: float | None = None,
    exit_delta_box: float | None = None,
    tol: float = 0.02,
    run_shared_stopper_n: int = 0,
) -> dict:
    rng = np.random.default_rng(seed)
    strategies = [
        "fast_equil",
        "interval_gate",
        "heuristic_vertex",
        "local_adjoint",
        "morris_uq",
        "flux_kiea_matched",
        "barrier_dist_matched",
        "random_matched",
    ]
    if run_shared_stopper_n > 0:
        strategies += [
            "shared_cert_local_adjoint",
            "shared_cert_flux_kiea",
            "shared_cert_barrier_dist",
            "shared_cert_morris_uq",
        ]
    records: dict[str, list[dict]] = {s: [] for s in strategies}
    instance_meta: list[dict] = []

    for inst in range(n_instances):
        inst_seed = seed * 1000 + inst
        if suite_kind == "hierarchical":
            net = make_hierarchical_conformer_network(n_families, conformers_per_family, rng)
        elif suite_kind == "nonhier_sparse":
            net = make_nonhierarchical_sparse_network(n_states_nonhier, n_edges_nonhier, rng)
        else:
            raise ValueError(f"Unknown suite_kind: {suite_kind}")

        g_true = net.edge_barriers()
        gx_true = net.exit_barriers()
        q_true = solve_network(net, g_true, gx_true).q_alpha

        noise = rng.normal(0.0, noise_sigma, size=net.n_edges)
        if clip_noise:
            noise = np.clip(noise, -delta_box, delta_box)
        g_low = g_true + noise

        if joint_exit_sigma is not None and exit_delta_box is not None:
            ex_noise = rng.normal(0.0, joint_exit_sigma, size=net.n_exits)
            if clip_noise:
                ex_noise = np.clip(ex_noise, -exit_delta_box, exit_delta_box)
            gx_low = gx_true + ex_noise
            n_params = net.n_edges + net.n_exits
            init_covers = bool(
                np.all(np.abs(noise) <= delta_box + 1e-12)
                and np.all(np.abs(ex_noise) <= exit_delta_box + 1e-12)
            )
            n_oob = int(np.sum(np.abs(noise) > delta_box + 1e-12) + np.sum(np.abs(ex_noise) > exit_delta_box + 1e-12))
        else:
            gx_low = None
            n_params = net.n_edges
            init_covers = bool(np.all(np.abs(noise) <= delta_box + 1e-12))
            n_oob = int(np.sum(np.abs(noise) > delta_box + 1e-12))

        instance_meta.append({
            "inst": inst,
            "seed": inst_seed,
            "n_states": net.n_states,
            "n_edges": net.n_edges,
            "n_exits": net.n_exits,
            "q_true": float(q_true),
            "init_box_covers_truth": init_covers,
            "n_oob_params": n_oob,
        })

        common_kw = dict(
            tol=tol,
            seed=inst_seed,
            low_exit_barriers=gx_low,
            exit_delta_uncertainty=exit_delta_box if gx_low is not None else None,
        )

        # 1. Fast equilibrium (Curtin-Hammett)
        t0 = time.perf_counter()
        q_fast = solve_fast_equilibrium(net, g_exits=gx_low if gx_low is not None else gx_true)
        ms_fast = (time.perf_counter() - t0) * 1000.0
        records["fast_equil"].append({
            "inst": inst, "n_refined": 0, "n_params": n_params,
            "abs_error": abs(q_fast - q_true), "certified": False,
            "box_covers_truth": init_covers, "ms": ms_fast,
        })

        # 2. KinBound (Certified)
        t0 = time.perf_counter()
        tr_kb = simulate_refinement(
            net, g_low, delta_box, strategy="interval_gate", exact_box_threshold=10, max_bnb_nodes=300, **common_kw
        )
        ms_kb = (time.perf_counter() - t0) * 1000.0
        records["interval_gate"].append({
            "inst": inst, "n_refined": tr_kb.stopped_at, "n_params": n_params,
            "n_edges_refined": tr_kb.n_edges_refined, "n_exits_refined": tr_kb.n_exits_refined,
            "abs_error": tr_kb.final_error, "outer_width": tr_kb.final_outer_width,
            "inner_width": tr_kb.final_inner_width, "certified": tr_kb.certified,
            "stop_reason": tr_kb.stop_reason, "box_covers_truth": tr_kb.box_covered_truth_at_stop,
            "ms": ms_kb,
        })

        # 3. Heuristic Vertex (Uncertified Ablation)
        t0 = time.perf_counter()
        tr_hv = simulate_refinement(
            net, g_low, delta_box, strategy="heuristic_vertex", exact_box_threshold=10, **common_kw
        )
        ms_hv = (time.perf_counter() - t0) * 1000.0
        records["heuristic_vertex"].append({
            "inst": inst, "n_refined": tr_hv.stopped_at, "n_params": n_params,
            "abs_error": tr_hv.final_error, "inner_width": tr_hv.final_inner_width,
            "certified": tr_hv.certified, "stop_reason": tr_hv.stop_reason,
            "box_covers_truth": tr_hv.box_covered_truth_at_stop, "ms": ms_hv,
        })

        # 4. Local Adjoint
        t0 = time.perf_counter()
        tr_la = simulate_refinement(
            net, g_low, delta_box, strategy="local_adjoint", exact_box_threshold=0, **common_kw
        )
        ms_la = (time.perf_counter() - t0) * 1000.0
        records["local_adjoint"].append({
            "inst": inst, "n_refined": tr_la.stopped_at, "n_params": n_params,
            "abs_error": tr_la.final_error, "certified": False,
            "box_covers_truth": tr_la.box_covered_truth_at_stop, "ms": ms_la,
        })

        # 5. Morris UQ
        t0 = time.perf_counter()
        tr_mo = simulate_refinement(
            net, g_low, delta_box, strategy="morris_uq", exact_box_threshold=0, **common_kw
        )
        ms_mo = (time.perf_counter() - t0) * 1000.0
        records["morris_uq"].append({
            "inst": inst, "n_refined": tr_mo.stopped_at, "n_params": n_params,
            "abs_error": tr_mo.final_error, "certified": False,
            "box_covers_truth": tr_mo.box_covered_truth_at_stop, "ms": ms_mo,
        })

        # 6-8. Matched-budget baselines (timed strictly up to max_steps = budget_k!)
        budget_k = tr_kb.stopped_at
        for key, strat in [
            ("flux_kiea_matched", "flux_kiea"),
            ("barrier_dist_matched", "barrier_dist"),
            ("random_matched", "random"),
        ]:
            t0 = time.perf_counter()
            tr_m = simulate_refinement(
                net, g_low, delta_box, strategy=strat, exact_box_threshold=0, max_steps=budget_k, **common_kw
            )
            ms_m = (time.perf_counter() - t0) * 1000.0
            records[key].append({
                "inst": inst, "n_refined": tr_m.stopped_at, "n_params": n_params,
                "abs_error": tr_m.final_error, "certified": False,
                "box_covers_truth": tr_m.box_covered_truth_at_stop, "ms": ms_m,
            })

        # 9. Shared-Certified-Stopper Ranking Comparison (exact same N instances & max_bnb_nodes=300!)
        if inst < run_shared_stopper_n:
            for key, strat in [
                ("shared_cert_local_adjoint", "local_adjoint"),
                ("shared_cert_flux_kiea", "flux_kiea"),
                ("shared_cert_barrier_dist", "barrier_dist"),
                ("shared_cert_morris_uq", "morris_uq"),
            ]:
                t0 = time.perf_counter()
                tr_sc = simulate_refinement(
                    net, g_low, delta_box, strategy=strat, exact_box_threshold=10, max_bnb_nodes=300,
                    use_shared_certified_stopper=True, **common_kw
                )
                ms_sc = (time.perf_counter() - t0) * 1000.0
                records[key].append({
                    "inst": inst, "n_refined": tr_sc.stopped_at, "n_params": n_params,
                    "abs_error": tr_sc.final_error, "certified": tr_sc.certified,
                    "box_covers_truth": tr_sc.box_covered_truth_at_stop, "ms": ms_sc,
                })
        if (inst + 1) % 25 == 0 or (inst + 1) == n_instances:
            print(f"  [{suite_kind} seed={seed}] completed {inst+1}/{n_instances}", flush=True)

    summaries = {s: _summarize(s, rows, tol) for s, rows in records.items()}
    # Paired shared-stopper statistical comparison on identical instances
    paired_shared_stopper = {}
    if run_shared_stopper_n > 0:
        kb_k = np.array([r["n_refined"] for r in records["interval_gate"][:run_shared_stopper_n]], dtype=float)
        boot_rng = np.random.default_rng(seed + 9999)
        for key in (
            "shared_cert_local_adjoint",
            "shared_cert_flux_kiea",
            "shared_cert_barrier_dist",
            "shared_cert_morris_uq",
        ):
            bk = np.array([r["n_refined"] for r in records[key]], dtype=float)
            diff = bk - kb_k  # positive => KinBound refines fewer parameters
            n_p = len(diff)
            boots = np.array([float(np.mean(diff[boot_rng.integers(0, n_p, size=n_p)])) for _ in range(10000)])
            paired_shared_stopper[key] = {
                "n_paired": int(n_p),
                "kb_mean_k": float(np.mean(kb_k)),
                "baseline_mean_k": float(np.mean(bk)),
                "mean_diff_baseline_minus_kb": float(np.mean(diff)),
                "bootstrap_95ci": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
                "kb_wins": int(np.sum(diff > 0)),
                "ties": int(np.sum(diff == 0)),
                "kb_losses": int(np.sum(diff < 0)),
            }

    # Explicit out-of-box attribution & stop-path breakdown for interval_gate
    kb_rows = records["interval_gate"]
    stop_path_counts: dict[str, int] = {}
    for r in kb_rows:
        sr = str(r.get("stop_reason", ""))
        stop_path_counts[sr] = stop_path_counts.get(sr, 0) + 1
    oob_attr = {
        "n_init_oob_instances": int(sum(not m["init_box_covers_truth"] for m in instance_meta)),
        "n_stop_oob_instances": int(sum(not r["box_covers_truth"] for r in kb_rows)),
        "n_total_violations": int(sum(r["abs_error"] > tol for r in kb_rows)),
        "n_oob_violations": int(sum((r["abs_error"] > tol) and (not r["box_covers_truth"]) for r in kb_rows)),
        "n_covered_violations": int(sum((r["abs_error"] > tol) and r["box_covers_truth"] for r in kb_rows)),
    }

    return {
        "config": {
            "suite_kind": suite_kind,
            "n_instances": n_instances,
            "seed": seed,
            "n_families": n_families if suite_kind == "hierarchical" else None,
            "conformers_per_family": conformers_per_family if suite_kind == "hierarchical" else None,
            "noise_sigma": noise_sigma,
            "delta_box": delta_box,
            "clip_noise": clip_noise,
            "joint_exit_sigma": joint_exit_sigma,
            "exit_delta_box": exit_delta_box,
            "tol": tol,
            "init_box_coverage_pct": float(100.0 * np.mean([m["init_box_covers_truth"] for m in instance_meta])),
            "total_oob_params": int(sum(m["n_oob_params"] for m in instance_meta)),
        },
        "summaries": summaries,
        "paired_shared_stopper": paired_shared_stopper,
        "stop_path_counts": stop_path_counts,
        "oob_attribution": oob_attr,
        "instances": instance_meta,
        "per_strategy_trials": records,
    }


def run_huang_yu_extended_study(n_trials: int = 80, seed: int = 99, tol: float = 0.02) -> dict:
    rng = np.random.default_rng(seed)
    out = {}
    for delta in (0.0, 3.0, 7.0):
        net = make_huang_yu_extended_8state(delta=delta)
        g_true = net.edge_barriers()
        q_true = solve_network(net, g_true).q_alpha
        q_fast = solve_fast_equilibrium(net)
        recs: dict[str, list[dict]] = {
            s: [] for s in ("interval_gate", "heuristic_vertex", "local_adjoint", "morris_uq", "flux_kiea_matched", "barrier_dist_matched")
        }
        for t in range(n_trials):
            noise = np.clip(rng.normal(0.0, 1.5, size=net.n_edges), -3.5, 3.5)
            g_low = g_true + noise

            t0 = time.perf_counter()
            tr_kb = simulate_refinement(net, g_low, 3.5, "interval_gate", tol=tol, seed=t, exact_box_threshold=12)
            ms_kb = (time.perf_counter() - t0) * 1000.0
            recs["interval_gate"].append({"n_refined": tr_kb.stopped_at, "n_params": net.n_edges, "abs_error": tr_kb.final_error, "certified": tr_kb.certified, "box_covers_truth": tr_kb.box_covered_truth_at_stop, "ms": ms_kb})

            t0 = time.perf_counter()
            tr_hv = simulate_refinement(net, g_low, 3.5, "heuristic_vertex", tol=tol, seed=t, exact_box_threshold=10)
            ms_hv = (time.perf_counter() - t0) * 1000.0
            recs["heuristic_vertex"].append({"n_refined": tr_hv.stopped_at, "n_params": net.n_edges, "abs_error": tr_hv.final_error, "certified": tr_hv.certified, "box_covers_truth": tr_hv.box_covered_truth_at_stop, "ms": ms_hv})

            t0 = time.perf_counter()
            tr_la = simulate_refinement(net, g_low, 3.5, "local_adjoint", tol=tol, seed=t, exact_box_threshold=0)
            ms_la = (time.perf_counter() - t0) * 1000.0
            recs["local_adjoint"].append({"n_refined": tr_la.stopped_at, "n_params": net.n_edges, "abs_error": tr_la.final_error, "certified": False, "box_covers_truth": tr_la.box_covered_truth_at_stop, "ms": ms_la})

            t0 = time.perf_counter()
            tr_mo = simulate_refinement(net, g_low, 3.5, "morris_uq", tol=tol, seed=t, exact_box_threshold=0)
            ms_mo = (time.perf_counter() - t0) * 1000.0
            recs["morris_uq"].append({"n_refined": tr_mo.stopped_at, "n_params": net.n_edges, "abs_error": tr_mo.final_error, "certified": False, "box_covers_truth": tr_mo.box_covered_truth_at_stop, "ms": ms_mo})

            for key, strat in [("flux_kiea_matched", "flux_kiea"), ("barrier_dist_matched", "barrier_dist")]:
                t0 = time.perf_counter()
                tr_m = simulate_refinement(net, g_low, 3.5, strat, tol=tol, seed=t, exact_box_threshold=0, max_steps=tr_kb.stopped_at)
                ms_m = (time.perf_counter() - t0) * 1000.0
                recs[key].append({"n_refined": tr_m.stopped_at, "n_params": net.n_edges, "abs_error": tr_m.final_error, "certified": False, "box_covers_truth": tr_m.box_covered_truth_at_stop, "ms": ms_m})

        out[f"delta_{delta}"] = {
            "q_true": float(q_true),
            "q_fast": float(q_fast),
            "fast_equil_err": float(abs(q_fast - q_true)),
            "n_edges": net.n_edges,
            "n_trials": n_trials,
            "summaries": {s: _summarize(s, rows, tol) for s, rows in recs.items()},
        }
    return out


def run_mechanistic_motifs(tol: float = 0.02) -> dict:
    motifs = make_mechanistic_motifs()
    out = {}
    for name, (net, g_low, delta_box) in motifs.items():
        q_true = solve_network(net).q_alpha
        q_fast = solve_fast_equilibrium(net)
        res = {"n_states": net.n_states, "n_edges": net.n_edges, "q_true": float(q_true), "q_fast": float(q_fast), "fast_equil_err": float(abs(q_fast - q_true)), "strategies": {}}
        t0 = time.perf_counter()
        tr_kb = simulate_refinement(net, g_low, delta_box, "interval_gate", tol=tol, seed=0, exact_box_threshold=10)
        ms_kb = (time.perf_counter() - t0) * 1000.0
        res["strategies"]["interval_gate"] = {
            "n_refined": tr_kb.stopped_at, "abs_error": float(tr_kb.final_error),
            "outer_width": float(tr_kb.final_outer_width), "certified": bool(tr_kb.certified),
            "stop_reason": tr_kb.stop_reason, "ms": ms_kb,
        }
        for key, strat, max_s in [
            ("heuristic_vertex", "heuristic_vertex", None),
            ("local_adjoint", "local_adjoint", None),
            ("morris_uq", "morris_uq", None),
            ("flux_kiea_matched", "flux_kiea", tr_kb.stopped_at),
            ("barrier_dist_matched", "barrier_dist", tr_kb.stopped_at),
        ]:
            t0 = time.perf_counter()
            tr = simulate_refinement(net, g_low, delta_box, strat, tol=tol, seed=0, exact_box_threshold=10 if strat == "heuristic_vertex" else 0, max_steps=max_s)
            ms = (time.perf_counter() - t0) * 1000.0
            res["strategies"][key] = {
                "n_refined": tr.stopped_at, "abs_error": float(tr.final_error),
                "certified": bool(tr.certified), "stop_reason": tr.stop_reason, "ms": ms,
            }
        out[name] = res
    return out


def _print_suite_table(label: str, res: dict) -> None:
    cfg = res["config"]
    print(f"\n=== {label} (N_inst={cfg['n_instances']}, seed={cfg['seed']}, init_cov={cfg['init_box_coverage_pct']:.1f}%) ===", flush=True)
    print(f"{'Strategy':<26} {'Ref/Par':>12} {'Save%':>7} {'MeanErr':>8} {'P95Err':>8} {'MaxErr':>8} {'Viol':>7} {'Cert%':>7} {'CCV':>4} {'ms':>7}")
    for s, d in res["summaries"].items():
        print(
            f"{s:<26} {d['mean_refined']:5.2f}/{d['mean_params']:<6.1f} {d['mean_savings_pct']:6.1f}% "
            f"{100*d['mean_abs_error']:7.2f}% {100*d['p95_abs_error']:7.2f}% {100*d['max_abs_error']:7.2f}% "
            f"{d['n_violations']:3d}/{d['n_instances']:<3d} {d['certified_rate_pct']:6.1f}% "
            f"{d['certified_and_covered_violations']:4d} {d['mean_runtime_ms']:6.1f}"
        )


def main() -> None:
    out_dir = Path(__file__).resolve().parent / "results"
    out_dir.mkdir(exist_ok=True)

    suites = [
        ("N8_E12_calibrated", dict(suite_kind="hierarchical", n_families=2, conformers_per_family=4, n_instances=120, seed=2026, noise_sigma=1.6, delta_box=3.5, clip_noise=True)),
        ("N16_E30_calibrated", dict(suite_kind="hierarchical", n_families=4, conformers_per_family=4, n_instances=100, seed=2027, noise_sigma=1.6, delta_box=3.5, clip_noise=True, run_shared_stopper_n=100)),
        ("N32_E60_calibrated", dict(suite_kind="hierarchical", n_families=8, conformers_per_family=4, n_instances=60, seed=2028, noise_sigma=1.6, delta_box=3.5, clip_noise=True)),
        ("N16_E30_unclipped_gaussian", dict(suite_kind="hierarchical", n_families=4, conformers_per_family=4, n_instances=100, seed=2029, noise_sigma=1.6, delta_box=3.5, clip_noise=False)),
        ("N16_E24_nonhier_sparse", dict(suite_kind="nonhier_sparse", n_states_nonhier=16, n_edges_nonhier=24, n_instances=80, seed=2030, noise_sigma=1.6, delta_box=3.5, clip_noise=True)),
        ("N16_E30_joint_ex_exit", dict(suite_kind="hierarchical", n_families=4, conformers_per_family=4, n_instances=50, seed=2031, noise_sigma=1.6, delta_box=3.5, clip_noise=True, joint_exit_sigma=0.7, exit_delta_box=1.5, run_shared_stopper_n=50)),
    ]

    all_results: dict = {"suites": {}, "huang_yu_8state": {}, "mechanistic_motifs": {}}
    for label, kwargs in suites:
        res = run_suite(**kwargs)
        all_results["suites"][label] = res
        _print_suite_table(label, res)

    print("\n=== Extended Huang & Yu (2025 JOC) 8-state / 12-edge study ===", flush=True)
    hy = run_huang_yu_extended_study()
    all_results["huang_yu_8state"] = hy
    for k, v in hy.items():
        s = v["summaries"]
        kb, hv, la, mo, fl = s["interval_gate"], s["heuristic_vertex"], s["local_adjoint"], s["morris_uq"], s["flux_kiea_matched"]
        print(
            f"{k}: q_true={100*v['q_true']:.2f}% (CH_err={100*v['fast_equil_err']:.2f}%) | "
            f"KinBound(Cert): {kb['mean_refined']:.2f}/12 ({kb['mean_savings_pct']:.1f}% saved, cert={kb['certified_rate_pct']:.0f}%, max={100*kb['max_abs_error']:.2f}%, viol={kb['n_violations']}/80) | "
            f"LocalAdj: {la['mean_refined']:.2f}/12 (max={100*la['max_abs_error']:.2f}%, viol={la['n_violations']}/80) | "
            f"Morris: {mo['mean_refined']:.2f}/12 (max={100*mo['max_abs_error']:.2f}%, viol={mo['n_violations']}/80) | "
            f"Flux@k: max={100*fl['max_abs_error']:.2f}%, viol={fl['n_violations']}/80"
        )

    print("\n=== Mechanistic Stress Demonstrations ===", flush=True)
    motifs = run_mechanistic_motifs()
    all_results["mechanistic_motifs"] = motifs
    for name, m in motifs.items():
        print(f"  {name} (N={m['n_states']}, E={m['n_edges']}, CH_err={100*m['fast_equil_err']:.2f}%):")
        for sk, sd in m["strategies"].items():
            print(f"    {sk:<22}: k={sd['n_refined']:2d}/{m['n_edges']}, err={100*sd['abs_error']:6.2f}%, cert={sd['certified']}, reason={sd['stop_reason']}, ms={sd['ms']:.1f}")

    out_path = out_dir / "benchmark_results.json"
    out_path.write_text(json.dumps(all_results, indent=2))
    print(f"\nSaved full single-source benchmark results to {out_path}")


if __name__ == "__main__":
    main()
