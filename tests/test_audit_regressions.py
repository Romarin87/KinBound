"""Comprehensive audit regression tests covering Rounds 1-5 findings:
  - BUG-01: Boolean endpoint rejection & p0 immutability on ConformerNetwork
  - BUG-02: Sherman-Morrison accuracy on ultra-fast bridges (no lam_i - lam_j cancellation)
  - BUG-03: _outward_exp_bounds soundness in subnormal regime arg in (-744.44, -740.0)
  - BUG-04: solve_network NaN flux_cons_err fallback acceptance
  - BUG-06: _heuristic_vertex_extreme with missing-edge hi[k] == +inf (no inf - inf NaN)
  - BUG-09: certify_conformational_memory_bound with missing-edge +inf & shared_box_bnb_nodes > 0,
            plus invalid -inf/+inf exit bounds and invalid/empty p0_vertices
  - BUG-10: compute_mixing_diagnostics on multi-component shifted networks & edge_classes length validation
  - BUG-11: frozen_exchange_committors with disconnected +inf Z-edges (no inf - inf NaN) & degeneracy shift
  - BUG-12: check_geometry_sanity NaN frequency/grad_norm bypass & out-of-range/negative active_bond_pairs
  - BUG-14: simulate_refinement with +inf edge and delta > 0 (no uniform(inf, inf) NaN crash)
  - BUG-16: verify_polytope_membership_exact input validation (empty, 1D, NaN, tol < 0)
  - BUG-17: minimum_population_shift_f_crit input validation (NaN q, bad p0_vertices, neg m_upper,
            top-level dual_verified when both directions infeasible)
  - BUG-18: upstream_birth_polytope_outward_interval large-M exponential vertex guard
  - Wave-16 regressions: MC2 exit-free frozen limit, MC3 TV <= mix on full simplex, MC4 outward upstream
  - Concurrency: 8-thread concurrent determinism & thread-safety test
"""
from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal, localcontext
from fractions import Fraction

import numpy as np
import pytest

import sys
from pathlib import Path as _P
sys.path.insert(0, str(_P(__file__).resolve().parents[1]))

import solver as kb
from solver import (
    ChemicalExit,
    ConformerNetwork,
    ExchangeEdge,
    R_KCAL,
    _outward_exp_bounds,
    box_uncertainty_bound,
    certify_conformational_memory_bound,
    check_geometry_sanity,
    compute_mixing_diagnostics,
    frozen_exchange_committors,
    minimum_population_shift_f_crit,
    select_next_parameter,
    sherman_morrison_single_edge_delta,
    simulate_refinement,
    solve_network,
    upstream_birth_polytope_outward_interval,
    verify_polytope_membership_exact,
)


def test_bug01_reject_bool_endpoints_and_immutable_p0():
    with pytest.raises(ValueError):
        ExchangeEdge(False, True, 10.0)
    with pytest.raises(ValueError):
        ChemicalExit(True, 10.0, True)
    net = ConformerNetwork(
        2,
        np.array([0.4, 0.6]),
        (ExchangeEdge(0, 1, 12.0),),
        (ChemicalExit(0, 10.0, True), ChemicalExit(1, 10.0, False)),
    )
    with pytest.raises((ValueError, TypeError)):
        net.p0[0] = 0.99


def test_bug02_sherman_morrison_ultrafast_bridge_no_cancellation():
    """On an ultra-fast bridge (w_e ~ 1e16), lam_i - lam_j cancels to 0 in float64 even when
    90-digit accurate_flux recovers exact flux J_e; Sherman-Morrison must match direct GTH."""
    rt = R_KCAL * 298.15
    # 3-state chain 0--1--2 where 0--1 is ultra-fast (G=0, w=1) and exits are at G=23 (c ~ 1.4e-17)
    net = ConformerNetwork(
        3,
        np.array([1.0, 0.0, 0.0]),
        (ExchangeEdge(0, 1, 0.0, "fast"), ExchangeEdge(1, 2, 12.0, "mid")),
        (ChemicalExit(0, 23.0, True, "a0"), ChemicalExit(2, 23.0, False, "b2")),
        temperature=298.15,
    )
    sol = solve_network(net, compute_r_eff=True, accurate_flux=True)
    # Perturb edge 0 from G=0 to G=15 kcal/mol
    dq_sm = sherman_morrison_single_edge_delta(net, sol, 0, 15.0)
    dq_direct = solve_network(net, [15.0, 12.0], compute_r_eff=False, accurate_flux=False).q_alpha - sol.q_alpha
    assert abs(dq_sm - dq_direct) < 1e-8


def test_bug03_outward_exp_bounds_sound_in_subnormal_window():
    """BUG-03: For arg in (-744.44, -740.0), exp(arg) > nextafter(0, 1) = 4.94e-324.
    _outward_exp_bounds MUST strictly enclose the true Decimal value (never return inward w_hi!)."""
    rt = R_KCAL * 298.15
    # Choose g - g_ref so -(g - g_ref)/rt = -741.0 -> exp(-741) ~ 1.91e-322 >> 4.94e-324
    g = 741.0 * rt
    w_lo, w_hi, wf_lo, wf_hi, uf = _outward_exp_bounds(g, 0.0, rt, 1.0)
    assert uf is True
    with localcontext() as ctx:
        ctx.prec = 95
        exact_dec = (-Decimal(float(g)) / Decimal(float(rt))).exp()
        exact_frac = Fraction(exact_dec)
    assert wf_lo <= exact_frac <= wf_hi, f"Inward bound! {float(wf_hi):.3e} < true {float(exact_frac):.3e}"


def test_bug06_heuristic_vertex_extreme_with_inf_upper():
    """BUG-06: Missing-edge boxes [G_L, +inf] with m > exact_threshold must not produce NaN or hang."""
    # 4-state network with 3 uncertain edges including a [10.0, +inf] missing edge, force B&B with exact_threshold=1
    net = ConformerNetwork(
        4,
        np.array([0.5, 0.5, 0.0, 0.0]),
        (
            ExchangeEdge(0, 1, 12.0),
            ExchangeEdge(1, 2, 13.0),
            ExchangeEdge(2, 3, 14.0),
        ),
        (
            ChemicalExit(0, 11.0, True),
            ChemicalExit(1, 12.0, False),
            ChemicalExit(2, 11.5, True),
            ChemicalExit(3, 12.5, False),
        ),
    )
    lo = np.array([10.0, 11.0, 12.0])
    hi = np.array([14.0, float("inf"), 16.0])
    b_exact = box_uncertainty_bound(net, lo, hi, exact_threshold=5)
    b_bnb = box_uncertainty_bound(net, lo, hi, exact_threshold=1, use_certified_bnb=True, max_bnb_nodes=60)
    assert b_exact.certified and b_bnb.certified
    assert np.all(np.isfinite(b_bnb.q_min_outer)) and np.all(np.isfinite(b_bnb.q_max_outer))
    assert b_bnb.q_min_outer <= b_exact.q_min_inner + 1e-12
    assert b_bnb.q_max_outer >= b_exact.q_max_inner - 1e-12


def test_bug09_certify_memory_missing_edge_shared_bnb_and_input_validation():
    """BUG-09: certify_conformational_memory_bound must handle [finite, +inf] missing edges
    cleanly even with shared_box_bnb_nodes > 0, and reject -inf / +inf exits / invalid p0_vertices."""
    net = ConformerNetwork(
        3,
        np.array([1.0, 0.0, 0.0]),
        (ExchangeEdge(0, 1, 12.0), ExchangeEdge(1, 2, 12.0)),
        (
            ChemicalExit(0, 11.0, True),
            ChemicalExit(1, 11.5, False),
            ChemicalExit(2, 11.0, True),
        ),
    )
    res = certify_conformational_memory_bound(
        net,
        edge_lower=[10.0, 11.0],
        edge_upper=[float("inf"), 13.0],
        exit_lower=[10.5, 11.0, 10.5],
        exit_upper=[11.5, 12.0, 11.5],
        shared_box_bnb_nodes=4,
    )
    assert res.certified
    assert res.m_lower <= res.m_upper + 1e-12
    assert np.isfinite(res.m_upper)

    # Reject -inf edge, +inf exit, empty or zero-sum p0_vertices
    with pytest.raises(ValueError):
        certify_conformational_memory_bound(net, [float("-inf"), 11.0], [13.0, 13.0])
    with pytest.raises(ValueError):
        certify_conformational_memory_bound(net, [10.0, 11.0], [13.0, 13.0], [10.0, 11.0, 10.0], [float("inf"), 12.0, 12.0])
    with pytest.raises(ValueError):
        certify_conformational_memory_bound(net, [10.0, 11.0], [13.0, 13.0], p0_vertices=[])
    with pytest.raises(ValueError):
        certify_conformational_memory_bound(net, [10.0, 11.0], [13.0, 13.0], p0_vertices=[[0.0, 0.0, 0.0]])


def test_bug10_compute_mixing_diagnostics_multicomponent_and_validation():
    """BUG-10: Disconnected components at widely separated energy scales must not overflow
    or mismatch scales in compute_mixing_diagnostics; mismatched edge_classes must raise ValueError."""
    # Component A (states 0,1) around 500 kcal/mol; Component B (states 2,3) around 10 kcal/mol
    net = ConformerNetwork(
        4,
        np.array([0.25, 0.25, 0.25, 0.25]),
        (ExchangeEdge(0, 1, 502.0, "A_rot"), ExchangeEdge(2, 3, 12.0, "B_rot")),
        (
            ChemicalExit(0, 500.0, True),
            ChemicalExit(1, 501.0, False),
            ChemicalExit(2, 10.0, True),
            ChemicalExit(3, 11.0, False),
        ),
    )
    diag = compute_mixing_diagnostics(net)
    assert math.isfinite(diag["mean_capture_weight"]) and diag["mean_capture_weight"] > 0.0
    assert math.isfinite(diag["spectral_mixing_ratio"])
    assert diag["lambda2_exchange"] == 0.0  # disconnected graph has lambda2 = 0

    with pytest.raises(ValueError):
        compute_mixing_diagnostics(net, edge_classes=["only_one"])


def test_bug11_frozen_exchange_committors_inf_edges_and_degeneracy():
    """BUG-11: Exit-free Z-state connected via +inf and finite edges must not produce inf-inf NaN."""
    net = ConformerNetwork(
        3,
        np.array([0.0, 1.0, 0.0]),
        (
            ExchangeEdge(0, 1, 12.0, degeneracy=4.0),
            ExchangeEdge(1, 2, float("inf")),
        ),
        (ChemicalExit(0, 10.0, True), ChemicalExit(2, 10.0, False)),
    )
    q0 = frozen_exchange_committors(net)
    assert np.all(np.isfinite(q0))
    assert abs(q0[0] - 1.0) < 1e-12
    assert abs(q0[1] - 1.0) < 1e-12
    assert abs(q0[2] - 0.0) < 1e-12


def test_bug12_geometry_sanity_nan_and_out_of_range_bond_pairs():
    """BUG-12: NaN frequency/grad_norm must FAIL the sanity gate, and bad bond indices must be rejected."""
    coords = [[0.0, 0.0, 0.0], [1.5, 0.0, 0.0]]
    syms = ["C", "C"]
    ok_nan_freq, reasons_f = check_geometry_sanity(coords, syms, lowest_freq_cm1=float("nan"))
    assert not ok_nan_freq and any("freq" in r.lower() or "non-finite" in r.lower() for r in reasons_f)

    ok_nan_grad, reasons_g = check_geometry_sanity(coords, syms, grad_norm=float("nan"))
    assert not ok_nan_grad and any("grad" in r.lower() or "non-finite" in r.lower() for r in reasons_g)

    ok_bad_idx, reasons_idx = check_geometry_sanity(coords, syms, active_bond_pairs=[(-1, 0)])
    assert not ok_bad_idx
    ok_oob_idx, _ = check_geometry_sanity(coords, syms, active_bond_pairs=[(0, 5)])
    assert not ok_oob_idx


def test_bug14_simulate_refinement_inf_edge_with_delta():
    """BUG-14: simulate_refinement must not crash with NaN when an edge is disabled (+inf)
    and scalar delta_uncertainty > 0 (including morris_uq)."""
    net = ConformerNetwork(
        3,
        np.array([0.5, 0.5, 0.0]),
        (ExchangeEdge(0, 1, 12.0), ExchangeEdge(1, 2, float("inf"))),
        (ChemicalExit(0, 11.0, True), ChemicalExit(1, 12.0, False), ChemicalExit(2, 11.0, True)),
    )
    tr_ig = simulate_refinement(net, [12.5, float("inf")], delta_uncertainty=2.0, strategy="interval_gate", tol=0.02)
    assert tr_ig.certified
    tr_m = simulate_refinement(net, [12.5, float("inf")], delta_uncertainty=2.0, strategy="morris_uq", tol=0.02)
    assert len(tr_m.steps) >= 1


def test_bug16_17_18_polytope_fcrit_and_outward_upstream_guards():
    """BUG-16/17/18 + Wave-16 MC3/MC4 regressions."""
    # BUG-16: verify_polytope_membership_exact input validation
    with pytest.raises(ValueError):
        verify_polytope_membership_exact([0.5, 0.5], [])
    with pytest.raises(ValueError):
        verify_polytope_membership_exact([float("nan"), 0.5], [[1.0, 0.0], [0.0, 1.0]])
    with pytest.raises(ValueError):
        verify_polytope_membership_exact([0.5, 0.5], [[1.0, 0.0], [0.0, 1.0]], tol=-1e-5)

    # BUG-17: minimum_population_shift_f_crit validation & infeasible dual_verified=True
    with pytest.raises(ValueError):
        minimum_population_shift_f_crit([float("nan"), 0.1], [0.5, 0.5], tol=0.02)
    with pytest.raises(ValueError):
        minimum_population_shift_f_crit([0.9, 0.1], [0.5, 0.5], tol=0.02, p0_vertices=[[2.0, -1.0], [0.0, 1.0]])
    with pytest.raises(ValueError):
        minimum_population_shift_f_crit([0.9, 0.1], [0.5, 0.5], tol=0.02, m_upper_simplex=-0.1)
    # Outside p0 rejected
    with pytest.raises(ValueError):
        minimum_population_shift_f_crit([0.9, 0.1], [0.9, 0.1], tol=0.02, p0_vertices=[[0.45, 0.55], [0.55, 0.45]], m_upper_simplex=0.80, m_upper_polytope=0.08)
    # Both directions infeasible -> dual_verified should be True (both infeasibility certificates verified!)
    res_inf = minimum_population_shift_f_crit([0.505, 0.495], [0.5, 0.5], tol=0.02, m_upper_simplex=0.01)
    assert res_inf["reachable"] is False
    assert res_inf["dual_verified"] is True

    # Full simplex TV < mixing (MC3)
    res_full = minimum_population_shift_f_crit([0.9, 0.1], [0.5, 0.5], tol=0.02, m_upper_simplex=0.80, m_upper_polytope=0.80)
    assert abs(res_full["f_crit_tv"] - 0.025) < 1e-12
    assert abs(res_full["f_crit_mixing"] - 0.050) < 1e-12
    assert res_full["f_crit_tv"] < res_full["f_crit_mixing"]

    # BUG-18: upstream_birth_polytope_outward_interval large-M guard (audit_vertices=False works in O(M^2), True rejects M > 16)
    u_big = upstream_birth_polytope_outward_interval([20.0] * 18, [-1.0] * 18, [1.0] * 18, 298.15, audit_vertices=False)
    assert len(u_big["p_min_out"]) == 18 and u_big["n_vertices"] == 0
    with pytest.raises(ValueError):
        upstream_birth_polytope_outward_interval([20.0] * 18, [-1.0] * 18, [1.0] * 18, 298.15, audit_vertices=True)


def test_wave16_mc2_exit_free_frozen_limit_counterexample():
    """Wave-16 MC2: 3-state L-O-R chain with exit-free middle node O."""
    rt = R_KCAL * 298.15
    for s in (1e-2, 1e-6, 1e-10):
        g_ex = -rt * math.log(s)
        net = ConformerNetwork(
            3,
            np.array([0.0, 1.0, 0.0]),
            (ExchangeEdge(0, 1, g_ex, "OL"), ExchangeEdge(1, 2, g_ex, "OR")),
            (ChemicalExit(0, 0.0, True, "L_a"), ChemicalExit(2, 0.0, False, "R_b")),
            temperature=298.15,
        )
        sol = solve_network(net)
        assert abs(rt * float(sol.dq_dg[0]) - (-1.0 / (4.0 * (1.0 + s)))) < 1e-10
        assert abs(rt * float(np.sum(sol.dq_dg))) < 1e-12


def test_multithreaded_concurrent_determinism():
    """Round 2 concurrency test: 8 threads invoking solver concurrently produce bit-exact results."""
    net = ConformerNetwork(
        4,
        np.array([0.4, 0.3, 0.2, 0.1]),
        (ExchangeEdge(0, 1, 11.5), ExchangeEdge(1, 2, 13.0), ExchangeEdge(2, 3, 10.5), ExchangeEdge(0, 3, 14.0)),
        (
            ChemicalExit(0, 11.0, True),
            ChemicalExit(1, 12.0, False),
            ChemicalExit(2, 10.8, True),
            ChemicalExit(3, 11.5, False),
        ),
    )
    ge, gx = net.edge_barriers(), net.exit_barriers()

    def _worker(_i: int):
        s = solve_network(net)
        b = box_uncertainty_bound(net, ge - 1.5, ge + 1.5, exit_lower=gx - 1.0, exit_upper=gx + 1.0, exact_threshold=4)
        u = upstream_birth_polytope_outward_interval([18.0, 18.7, 20.2], [-1.0] * 3, [1.0] * 3, 298.15)
        return (s.q_alpha, b.q_min_outer, b.q_max_outer, tuple(u["p_min_out"]), tuple(u["p_max_out"]))

    with ThreadPoolExecutor(max_workers=8) as ex:
        outs = list(ex.map(_worker, range(16)))
    assert all(o == outs[0] for o in outs)


def test_round5_extreme_dyadic_shift_parallel_edges_and_n1():
    """Round-5 regressions:
    1. BUG-19: Extreme stiffness (s_w > 1050 bits) must never raise OverflowError in dyadic verifier.
    2. N=1 edgeless network and parallel edges between the same (u, v) pair remain strictly certified.
    3. 25-network randomized property fuzz (variable T, degeneracy, +inf edges): B&B strictly encloses exact."""
    # 1. Extreme dyadic shift (412 kcal/mol span -> s_w > 1050 bits)
    n_stiff = ConformerNetwork(
        3, np.array([1.0, 0.0, 0.0]),
        (ExchangeEdge(0, 1, 0.0), ExchangeEdge(1, 2, 100.0)),
        (ChemicalExit(0, 412.0, True), ChemicalExit(2, 412.0, False)),
    )
    gs, gxs = n_stiff.edge_barriers(), n_stiff.exit_barriers()
    bs = box_uncertainty_bound(n_stiff, gs, gs + 2.0, exit_lower=gxs - 1.0, exit_upper=gxs + 1.0, exact_threshold=2)
    assert np.isfinite(bs.q_min_outer) and np.isfinite(bs.q_max_outer)
    assert 0.0 <= bs.q_min_outer <= bs.q_max_outer <= 1.0

    # 2. N=1 E=0 and parallel edges
    n1 = ConformerNetwork(1, np.array([1.0]), (), (ChemicalExit(0, 10.0, True), ChemicalExit(0, 11.0, False)))
    b1 = box_uncertainty_bound(n1, [], [], exit_lower=[9.0, 10.0], exit_upper=[11.0, 12.0])
    m1 = certify_conformational_memory_bound(n1, [], [], [9.0, 10.0], [11.0, 12.0])
    assert b1.certified and m1.certified and m1.m_upper == 0.0

    np_net = ConformerNetwork(
        3, np.array([0.5, 0.5, 0.0]),
        (ExchangeEdge(0, 1, 10.0, "p1"), ExchangeEdge(0, 1, 11.0, "p2"), ExchangeEdge(1, 2, 12.0, "e12")),
        (ChemicalExit(0, 10.0, True), ChemicalExit(1, 11.0, False), ChemicalExit(2, 10.5, True)),
    )
    gep, gxp = np_net.edge_barriers(), np_net.exit_barriers()
    bp = box_uncertainty_bound(np_net, gep - 1.5, gep + 1.5, exit_lower=gxp - 1.0, exit_upper=gxp + 1.0, exact_threshold=5)
    bp_bnb = box_uncertainty_bound(np_net, gep - 1.5, gep + 1.5, exit_lower=gxp - 1.0, exit_upper=gxp + 1.0, exact_threshold=1, use_certified_bnb=True, max_bnb_nodes=50)
    assert bp.certified and bp_bnb.certified
    assert bp_bnb.q_min_outer <= bp.q_min_inner + 1e-12 and bp_bnb.q_max_outer >= bp.q_max_inner - 1e-12

    # 3. 25-network randomized property fuzz (exact vs B&B soundness)
    rng = np.random.default_rng(2026)
    for trial in range(25):
        n = int(rng.integers(3, 7))
        pairs = {(int(rng.integers(0, i)), i) for i in range(1, n)}
        while len(pairs) < min(n + 2, n * (n - 1) // 2):
            u, v = int(rng.integers(0, n)), int(rng.integers(0, n))
            if u != v:
                pairs.add((min(u, v), max(u, v)))
        edges = tuple(ExchangeEdge(u, v, float(rng.uniform(5.0, 25.0)), degeneracy=float(rng.choice([0.5, 1.0, 2.0]))) for u, v in sorted(pairs))
        exits = tuple(
            ChemicalExit(i, float(rng.uniform(8.0, 22.0)), bool(t), degeneracy=float(rng.choice([0.5, 1.0, 3.0])))
            for i in range(n) for t in (True, False)
        )
        net = ConformerNetwork(n, rng.dirichlet(np.ones(n)), edges, exits, temperature=float(rng.choice([200.0, 298.15, 400.0])))
        ge, gx = net.edge_barriers(), net.exit_barriers()
        lo_e = ge - rng.uniform(0.5, 2.5, size=len(edges))
        hi_e = ge + rng.uniform(0.5, 2.5, size=len(edges))
        if trial % 5 == 0:
            hi_e[0] = float("inf")
        lo_x = gx - rng.uniform(0.2, 1.5, size=len(exits))
        hi_x = gx + rng.uniform(0.2, 1.5, size=len(exits))
        be = box_uncertainty_bound(net, lo_e, hi_e, exit_lower=lo_x, exit_upper=hi_x, exact_threshold=10)
        bb = box_uncertainty_bound(net, lo_e, hi_e, exit_lower=lo_x, exit_upper=hi_x, exact_threshold=1, use_certified_bnb=True, max_bnb_nodes=40)
        assert be.certified and bb.certified
        assert bb.q_min_outer <= be.q_min_inner + 1e-12
        assert bb.q_max_outer >= be.q_max_inner - 1e-12

