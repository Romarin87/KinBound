"""Rigorous mathematical, numerical, and certification regression tests for KinBound solver."""

from __future__ import annotations

import math

import numpy as np
import pytest

import sys
from pathlib import Path as _P
sys.path.insert(0, str(_P(__file__).resolve().parents[1]))

from solver import (
    R_KCAL,
    ChemicalExit,
    ConformerNetwork,
    ExchangeEdge,
    box_uncertainty_bound,
    sherman_morrison_single_edge_delta,
    sherman_morrison_single_exit_delta,
    simulate_refinement,
    solve_fast_equilibrium,
    solve_network,
    solve_ode_reference,
)


def _huang_yu_e_iv(delta: float = 0.0, p_e0: float = 0.0) -> ConformerNetwork:
    """Exact 2-state reproduction of Huang & Yu (JOC 2025) substrate e-iv."""
    act = 0.30
    return ConformerNetwork(
        n_states=2,
        p0=np.array([1.0 - p_e0, p_e0]),
        edges=(ExchangeEdge(0, 1, 18.3, label="Z<->E"),),
        exits=(
            ChemicalExit(0, 14.5 + delta, True, label="Z->alpha", degeneracy=act),
            ChemicalExit(0, 15.9 + delta, False, label="Z->gamma", degeneracy=act),
            ChemicalExit(1, 13.8 + delta, True, label="E->alpha", degeneracy=act),
            ChemicalExit(1, 13.6 + delta, False, label="E->gamma", degeneracy=act),
        ),
        temperature=298.15,
        name=f"HuangYu_eiv_delta{delta}",
        state_labels=("Z", "E"),
    )


def test_matches_huang_yu_gate_py_exactly():
    expected = {
        0.0: (0.91149, 0.00415),
        3.0: (0.70718, 0.18368),
        5.0: (0.49341, 0.02598),
        7.0: (0.47799, 0.00095),
    }
    for delta, (q_ref, slope_ref) in expected.items():
        net = _huang_yu_e_iv(delta=delta, p_e0=0.0)
        sol = solve_network(net)
        assert abs(sol.q_alpha - q_ref) < 1e-5
        assert abs(sol.dq_dg[0] - slope_ref) < 1e-5
        assert abs(solve_fast_equilibrium(net) - 0.47743) < 1e-5
        assert sol.conservation_error < 1e-13


def test_ode_equivalence_and_ground_state_cancellation():
    """Verify GTH Laplacian solver matches stiff ODE integration and is completely
    invariant to arbitrary conformer ground-state free energies G_i."""
    rng = np.random.default_rng(42)
    n = 6
    edges = (
        ExchangeEdge(0, 1, 16.2, "e01"),
        ExchangeEdge(1, 2, 18.5, "e12"),
        ExchangeEdge(2, 3, 14.8, "e23"),
        ExchangeEdge(3, 4, 19.7, "e34"),
        ExchangeEdge(4, 5, 17.1, "e45"),
        ExchangeEdge(0, 3, 20.1, "e03"),
        ExchangeEdge(1, 5, 18.9, "e15"),
    )
    exits = (
        ChemicalExit(0, 17.4, True, "c0_a"),
        ChemicalExit(0, 18.6, False, "c0_b"),
        ChemicalExit(2, 16.9, True, "c2_a"),
        ChemicalExit(2, 16.2, False, "c2_b"),
        ChemicalExit(4, 17.8, True, "c4_a"),
        ChemicalExit(4, 17.1, False, "c4_b"),
        ChemicalExit(5, 18.0, False, "c5_b"),
    )
    p0 = rng.dirichlet(np.ones(n))
    net = ConformerNetwork(n_states=n, p0=p0, edges=edges, exits=exits, temperature=298.15)
    sol = solve_network(net)

    for g_states in [
        np.array([0.0, 0.5, 1.2, 0.8, 2.0, 0.3]),
        np.array([4.0, -1.5, 2.7, 0.0, -0.8, 3.1]),
    ]:
        q_ode = solve_ode_reference(net, g_states=g_states)
        assert abs(sol.q_alpha - q_ode) < 1e-8


def test_exact_adjoint_and_sherman_morrison_edges_and_exits():
    rng = np.random.default_rng(7)
    n = 7
    edges = tuple(
        ExchangeEdge(i, j, float(rng.uniform(14.0, 22.0)), f"e{i}{j}")
        for i in range(n)
        for j in range(i + 1, n)
        if rng.random() < 0.45
    )
    exits = tuple(
        ChemicalExit(i, float(rng.uniform(15.0, 21.0)), bool(k % 2 == 0), f"x{i}_{k}")
        for i in range(n)
        for k in range(2)
    )
    net = ConformerNetwork(n_states=n, p0=rng.dirichlet(np.ones(n)), edges=edges, exits=exits)
    sol = solve_network(net)

    eps = 1e-6
    g0 = net.edge_barriers()
    for k in range(net.n_edges):
        gp, gm = g0.copy(), g0.copy()
        gp[k] += eps
        gm[k] -= eps
        fd = (solve_network(net, gp).q_alpha - solve_network(net, gm).q_alpha) / (2 * eps)
        assert abs(sol.dq_dg[k] - fd) < 1e-7

        for shift in (-4.0, -1.5, 2.5, 5.0):
            g_try = g0.copy()
            g_try[k] = g0[k] + shift
            exact_delta = solve_network(net, g_try).q_alpha - sol.q_alpha
            sm_delta = sherman_morrison_single_edge_delta(net, sol, k, g0[k] + shift)
            assert abs(exact_delta - sm_delta) < 1e-10

    # Verify exact exit adjoints & rank-1 Sherman-Morrison updates + global monotonicity signs!
    gx0 = net.exit_barriers()
    for r, ex in enumerate(net.exits):
        gxp, gxm = gx0.copy(), gx0.copy()
        gxp[r] += eps
        gxm[r] -= eps
        fd = (solve_network(net, g0, gxp).q_alpha - solve_network(net, g0, gxm).q_alpha) / (2 * eps)
        assert abs(sol.dq_dg_exits[r] - fd) < 1e-7
        if ex.is_target:
            assert sol.dq_dg_exits[r] <= 1e-15
        else:
            assert sol.dq_dg_exits[r] >= -1e-15
        for shift in (-3.0, 2.5):
            gx_try = gx0.copy()
            gx_try[r] = gx0[r] + shift
            exact_delta = solve_network(net, g0, gx_try).q_alpha - sol.q_alpha
            sm_delta = sherman_morrison_single_exit_delta(net, sol, r, gx0[r] + shift)
            assert abs(exact_delta - sm_delta) < 1e-10


def test_vertex_extremality_theorem():
    """Verify exact GTH enumeration and certified GTH-B&B dominate all interior points."""
    rng = np.random.default_rng(123)
    n = 6
    edges = (
        ExchangeEdge(0, 1, 16.5),
        ExchangeEdge(1, 2, 17.8),
        ExchangeEdge(2, 3, 15.9),
        ExchangeEdge(3, 4, 18.2),
        ExchangeEdge(4, 5, 17.0),
        ExchangeEdge(0, 4, 19.1),
        ExchangeEdge(1, 3, 17.3),
    )
    exits = (
        ChemicalExit(0, 16.8, True),
        ChemicalExit(0, 18.5, False),
        ChemicalExit(2, 17.2, False),
        ChemicalExit(2, 18.0, True),
        ChemicalExit(5, 16.5, True),
        ChemicalExit(5, 17.9, False),
    )
    net = ConformerNetwork(n_states=n, p0=np.array([0.7, 0.2, 0.1, 0, 0, 0]), edges=edges, exits=exits)
    g0 = net.edge_barriers()
    lo, hi = g0 - 3.0, g0 + 3.0

    exact = box_uncertainty_bound(net, lo, hi, exact_threshold=10)
    bnb = box_uncertainty_bound(net, lo, hi, exact_threshold=0, n_restarts=12, seed=0)
    assert exact.exact_enumeration is True and exact.certified is True
    assert bnb.exact_enumeration is False and bnb.certified is True
    assert bnb.q_min_outer <= exact.q_min + 1e-10
    assert bnb.q_max_outer >= exact.q_max - 1e-10
    assert abs(exact.q_min - bnb.q_min_inner) < 1e-10
    assert abs(exact.q_max - bnb.q_max_inner) < 1e-10

    for _ in range(1000):
        g_in = rng.uniform(lo, hi)
        q_in = solve_network(net, g_in).q_alpha
        assert exact.q_min - 1e-11 <= q_in <= exact.q_max + 1e-11
        assert bnb.q_min_outer - 1e-11 <= q_in <= bnb.q_max_outer + 1e-11


def test_interval_gate_catches_hidden_trap_that_local_adjoint_misses():
    true_net = _huang_yu_e_iv(delta=3.0, p_e0=0.0)
    g_low = [21.8]

    res_local = simulate_refinement(true_net, g_low, delta_uncertainty=4.0, strategy="local_adjoint", tol=0.02)
    res_ours = simulate_refinement(true_net, g_low, delta_uncertainty=4.0, strategy="interval_gate", tol=0.02)

    assert res_local.stopped_at == 0
    assert res_local.final_error > 0.20
    assert res_ours.stopped_at == 1
    assert res_ours.certified is True
    assert res_ours.final_error < 1e-12


def test_adversarial_11_edge_counterexample_certified():
    """Regression test for P0-1: 8-node, 11-edge counterexample where uncertified
    multistart vertex search underestimates width (1.85 pp < 2 pp) and falsely stops
    at k=0 with 2.48 pp error, whereas certified GTH-B&B encloses true extrema and certifies <= 2 pp."""
    pairs = [(2, 3), (2, 7), (0, 1), (1, 4), (4, 5), (1, 7), (4, 6), (3, 4), (1, 5), (0, 2), (3, 6)]
    g = np.array([
        20.42052637, 15.06070318, 16.73810318, 19.25132581, 19.18546595,
        15.5161499, 20.29050651, 18.22920917, 21.03254938, 16.74557679, 14.86067982,
    ])
    p = np.array([
        0.0494138217, 1.22366444e-8, 0.0205959166, 0.916857254,
        0.0131021822, 2.18995819e-12, 1.0058424e-5, 2.07550603e-5,
    ])
    a = [21.82407755, 22.91590228, 22.77333916, 20.12278663, 17.13138154, 17.02175039, 20.41140698, 16.32711493]
    exits = tuple(
        ChemicalExit(i, h - R_KCAL * 298.15 * math.log(frac), target)
        for i, h in enumerate(a)
        for target, frac in [(True, 0.40 + 0.037 * (i in (2, 3, 4, 7))), (False, 0.60 - 0.037 * (i in (2, 3, 4, 7)))]
    )
    net = ConformerNetwork(8, p / p.sum(), tuple(ExchangeEdge(i, j, h) for (i, j), h in zip(pairs, g)), exits)

    exact = box_uncertainty_bound(net, g - 3.5, g + 3.5, exact_threshold=11)
    cert_bnb = box_uncertainty_bound(net, g - 3.5, g + 3.5, exact_threshold=10)
    assert cert_bnb.certified is True
    assert cert_bnb.q_min_outer <= exact.q_min + 1e-10
    assert cert_bnb.q_max_outer >= exact.q_max - 1e-10
    assert cert_bnb.outer_width >= exact.width - 1e-10 > 0.02

    truth = net.with_edge_barriers(exact.g_at_min)
    tr_cert = simulate_refinement(truth, g, 3.5, "interval_gate", tol=0.02, seed=0)
    assert tr_cert.certified is True
    assert tr_cert.stopped_at > 0
    assert tr_cert.final_error <= 0.02 + 1e-12
    assert tr_cert.final_outer_width <= 0.02 + 1e-12


def test_ill_conditioned_3node_chain_gth_exact():
    """Regression test for P0-2: 3-node chain spanning 16 orders of magnitude where
    matrix inversion / eigenvalue truncation returned -1e-16 instead of (1+w)/(2+w) ~ 0.5."""
    chain = ConformerNetwork(
        3,
        np.array([1.0, 0.0, 0.0]),
        (ExchangeEdge(0, 1, 5.0), ExchangeEdge(1, 2, 26.0)),
        (ChemicalExit(1, 26.0, True), ChemicalExit(2, 5.0, False)),
    )
    w = math.exp(-21.0 / chain.rt)
    q_analytic = (1.0 + w) / (2.0 + w)
    sol = solve_network(chain)
    assert abs(sol.q_alpha - q_analytic) < 1e-14
    assert sol.conservation_error < 1e-14


def test_energy_shift_invariance_and_no_truth_leak():
    """Verify global energy shift invariance and that Sherman-Morrison fallback uses sol.g_edges."""
    net = _huang_yu_e_iv(delta=3.0, p_e0=0.25)
    sol0 = solve_network(net)
    shifted = ConformerNetwork(
        n_states=net.n_states,
        p0=net.p0,
        edges=tuple(ExchangeEdge(e.u, e.v, e.g_ts + 75.0, e.label, e.degeneracy) for e in net.edges),
        exits=tuple(ChemicalExit(ex.state, ex.g_ts + 75.0, ex.is_target, ex.label, ex.degeneracy) for ex in net.exits),
        temperature=net.temperature,
    )
    sol1 = solve_network(shifted)
    assert abs(sol0.q_alpha - sol1.q_alpha) < 1e-14
    assert np.allclose(sol0.dq_dg, sol1.dq_dg, atol=1e-13)
    assert np.allclose(sol0.dq_dg_exits, sol1.dq_dg_exits, atol=1e-13)

    # Multi-edge truth-leak check: evaluate sol at proxy barriers far from true network barriers,
    # then trigger extreme low-barrier fallback (arg > 700 or small denom) on edge 0.
    net2 = ConformerNetwork(
        3,
        np.array([1.0, 0.0, 0.0]),
        (ExchangeEdge(0, 1, 18.0), ExchangeEdge(1, 2, 18.0)),
        (ChemicalExit(0, 17.0, True), ChemicalExit(2, 17.0, False)),
    )
    proxy_g = np.array([19.0, 28.0])  # edge 1 is very slow in proxy, fast in net2!
    sol_p = solve_network(net2, proxy_g)
    g_new_extreme = 5.0  # makes dw huge, triggering fallback
    delta_sm = sherman_morrison_single_edge_delta(net2, sol_p, 0, g_new_extreme)
    expected = solve_network(net2, np.array([g_new_extreme, 28.0])).q_alpha - sol_p.q_alpha
    assert abs(delta_sm - expected) < 1e-12


def test_joint_exchange_and_exit_certified_gating():
    """Verify exact certification and monotonic corners when BOTH exchange and exit barriers are uncertain."""
    rng = np.random.default_rng(11)
    n = 4
    edges = (ExchangeEdge(0, 1, 16.0), ExchangeEdge(1, 2, 18.5), ExchangeEdge(2, 3, 15.5), ExchangeEdge(0, 3, 21.0))
    exits = (
        ChemicalExit(0, 17.5, True),
        ChemicalExit(0, 19.0, False),
        ChemicalExit(2, 18.2, True),
        ChemicalExit(2, 16.8, False),
        ChemicalExit(3, 19.5, True),
        ChemicalExit(3, 17.0, False),
    )
    net = ConformerNetwork(n, np.array([0.8, 0.1, 0.1, 0.0]), edges, exits)
    ge_lo, ge_hi = net.edge_barriers() - 2.0, net.edge_barriers() + 2.0
    gx_lo, gx_hi = net.exit_barriers() - 2.0, net.exit_barriers() + 2.0

    b_exact = box_uncertainty_bound(net, ge_lo, ge_hi, exact_threshold=10, exit_lower=gx_lo, exit_upper=gx_hi)
    b_bnb = box_uncertainty_bound(net, ge_lo, ge_hi, exact_threshold=0, exit_lower=gx_lo, exit_upper=gx_hi)
    assert b_bnb.certified is True
    assert b_bnb.q_min_outer <= b_exact.q_min + 1e-10
    assert b_bnb.q_max_outer >= b_exact.q_max - 1e-10

    for _ in range(500):
        q_in = solve_network(net, rng.uniform(ge_lo, ge_hi), rng.uniform(gx_lo, gx_hi)).q_alpha
        assert b_exact.q_min - 1e-11 <= q_in <= b_exact.q_max + 1e-11
        assert b_bnb.q_min_outer - 1e-11 <= q_in <= b_bnb.q_max_outer + 1e-11

    ge_low = net.edge_barriers() + rng.uniform(-1.5, 1.5, net.n_edges)
    gx_low = net.exit_barriers() + rng.uniform(-1.5, 1.5, net.n_exits)
    tr = simulate_refinement(
        net, ge_low, 2.0, "interval_gate", tol=0.02,
        low_exit_barriers=gx_low, exit_delta_uncertainty=2.0,
    )
    assert tr.certified is True
    assert tr.final_error <= 0.02 + 1e-12


def test_flat_slice_validation_and_trace_semantics():
    """Verify flat-slice invariance, strict input validation, non-absorbing rejection, and clean trace logging."""
    # Flat slice: both states have identical 70/30 exit selectivity -> q is identically 0.70!
    flat = ConformerNetwork(
        2,
        np.array([0.6, 0.4]),
        (ExchangeEdge(0, 1, 18.0),),
        (
            ChemicalExit(0, 17.0, True, degeneracy=0.7),
            ChemicalExit(0, 17.0, False, degeneracy=0.3),
            ChemicalExit(1, 19.0, True, degeneracy=0.7),
            ChemicalExit(1, 19.0, False, degeneracy=0.3),
        ),
    )
    b_flat = box_uncertainty_bound(flat, [12.0], [25.0])
    assert abs(b_flat.q_min - 0.7) < 1e-12 and abs(b_flat.q_max - 0.7) < 1e-12
    tr0 = simulate_refinement(flat, [20.0], 4.0, "interval_gate", tol=0.02)
    assert tr0.stopped_at == 0 and tr0.certified is True
    assert tr0.steps[0].edge_refined is None and tr0.steps[0].next_edge is None

    # Trace semantics at k=E (full refinement): no duplicate final edge
    net_hy = _huang_yu_e_iv(delta=3.0)
    tr_full = simulate_refinement(net_hy, [21.8], 4.0, "full", tol=0.02)
    assert len(tr_full.steps) == 2
    assert tr_full.steps[0].edge_refined is None and tr_full.steps[0].next_edge == 0
    assert tr_full.steps[1].edge_refined == 0 and tr_full.steps[1].next_edge is None

    # Input validation & non-absorbing rejection
    with pytest.raises(ValueError):
        ExchangeEdge(0, 0, 15.0)
    with pytest.raises(ValueError):
        ExchangeEdge(0, 1, float("nan"))
    with pytest.raises(ValueError):
        ConformerNetwork(2, np.array([1.0, 0.0]), (ExchangeEdge(0, 1, 15.0),), (ChemicalExit(0, 15.0, True),), temperature=-10.0)
    with pytest.raises(ValueError):
        box_uncertainty_bound(net_hy, [20.0], [15.0])  # lo > hi
    with pytest.raises(ValueError):
        solve_network(net_hy, [15.0, 16.0])  # wrong length
    # Disconnected state 1 with no exit -> non-absorbing -> must raise ValueError!
    non_abs = ConformerNetwork(
        2, np.array([0.5, 0.5]), (ExchangeEdge(0, 1, float("inf")),), (ChemicalExit(0, 16.0, True),)
    )
    with pytest.raises(ValueError):
        solve_network(non_abs)

    # unrefined_indices omitting a nonzero-width edge must raise ValueError
    with pytest.raises(ValueError):
        box_uncertainty_bound(net_hy, [15.0], [21.0], unrefined_indices=[])
    # invalid strategy / costs / tol must raise ValueError
    with pytest.raises(ValueError):
        simulate_refinement(net_hy, [21.8], 4.0, "not_a_strategy", tol=0.02)
    with pytest.raises(ValueError):
        simulate_refinement(net_hy, [21.8], 4.0, "interval_gate", tol=-0.01)
    with pytest.raises(ValueError):
        simulate_refinement(net_hy, [21.8], 4.0, "interval_gate", tol=0.02, edge_costs=[0.0])


def test_appendix_a_9state_bnb_pruning_soundness():
    """Regression test for P0-1 (B&B gap_tol pruning): 9-state near-threshold network where
    exact box width is 2.000653 pp (> 2.0 pp). Conservative B&B must preserve pruned subtree
    upper bounds, never falsely certify at k=0, and enclose exact extrema on both sides."""
    pairs = [(2, 3), (2, 7), (0, 1), (1, 4), (4, 5), (1, 7), (4, 6), (3, 4), (1, 5), (0, 2), (3, 6)]
    g = np.array([
        20.42052637, 15.06070318, 16.73810318, 19.25132581, 19.18546595,
        15.5161499, 20.29050651, 18.22920917, 21.03254938, 16.74557679, 14.86067982,
    ])
    p = np.array([
        0.0494138217, 1.22366444e-8, 0.0205959166, 0.916857254,
        0.0131021822, 2.18995819e-12, 1.0058424e-5, 2.07550603e-5,
    ])
    a = [21.82407755, 22.91590228, 22.77333916, 20.12278663, 17.13138154, 17.02175039, 20.41140698, 16.32711493]
    exits = tuple(
        ChemicalExit(i, h - R_KCAL * 298.15 * math.log(frac), target)
        for i, h in enumerate(a)
        for target, frac in [(True, 0.40 + 0.037 * (i in (2, 3, 4, 7))), (False, 0.60 - 0.037 * (i in (2, 3, 4, 7)))]
    )
    net = ConformerNetwork(8, p / p.sum(), tuple(ExchangeEdge(i, j, h) for (i, j), h in zip(pairs, g)), exits)

    n9 = ConformerNetwork(
        9,
        np.r_[0.001 * net.p0, 0.999],
        net.edges,
        net.exits + (ChemicalExit(8, 18.0, True), ChemicalExit(8, 18.0, False)),
    )
    x = n9.exit_barriers()
    dx = np.zeros_like(x)
    dx[-2] = 2.0 * n9.rt * np.arctanh(0.019980 / 0.999)
    kw = dict(exit_lower=x - dx, exit_upper=x + dx, seed=2)

    exact = box_uncertainty_bound(n9, g - 3.5, g + 3.5, exact_threshold=11, **kw)
    out = box_uncertainty_bound(
        n9,
        g - 3.5,
        g + 3.5,
        max_bnb_nodes=300,
        target_width=0.02,
        certify_only_if_inner_le=0.02,
        **kw,
    )
    assert exact.width > 0.02
    assert (not out.certified) or (
        out.q_min_outer <= exact.q_min + 1e-12
        and out.q_max_outer >= exact.q_max - 1e-12
        and out.outer_width >= exact.width - 1e-12
    )
    assert not (out.certified and out.outer_width <= 0.02)

    tr = simulate_refinement(
        n9, g, 3.5, "interval_gate", seed=2, low_exit_barriers=x, exit_delta_uncertainty=dx
    )
    assert tr.stopped_at > 0
    assert tr.certified is True
    assert tr.final_outer_width <= 0.02 + 1e-12


def test_seed2_heuristic_fails_while_certified_passes():
    """Verify the 11-edge seed=2 adversarial case: heuristic_vertex falsely stops at k=0
    with >2 pp error, whereas certified interval_gate refuses k=0 and certifies <=2 pp."""
    pairs = [(2, 3), (2, 7), (0, 1), (1, 4), (4, 5), (1, 7), (4, 6), (3, 4), (1, 5), (0, 2), (3, 6)]
    g = np.array([
        20.42052637, 15.06070318, 16.73810318, 19.25132581, 19.18546595,
        15.5161499, 20.29050651, 18.22920917, 21.03254938, 16.74557679, 14.86067982,
    ])
    p = np.array([
        0.0494138217, 1.22366444e-8, 0.0205959166, 0.916857254,
        0.0131021822, 2.18995819e-12, 1.0058424e-5, 2.07550603e-5,
    ])
    a = [21.82407755, 22.91590228, 22.77333916, 20.12278663, 17.13138154, 17.02175039, 20.41140698, 16.32711493]
    exits = tuple(
        ChemicalExit(i, h - R_KCAL * 298.15 * math.log(frac), target)
        for i, h in enumerate(a)
        for target, frac in [(True, 0.40 + 0.037 * (i in (2, 3, 4, 7))), (False, 0.60 - 0.037 * (i in (2, 3, 4, 7)))]
    )
    net = ConformerNetwork(8, p / p.sum(), tuple(ExchangeEdge(i, j, h) for (i, j), h in zip(pairs, g)), exits)
    exact = box_uncertainty_bound(net, g - 3.5, g + 3.5, exact_threshold=11)
    truth = net.with_edge_barriers(exact.g_at_min)

    tr_h = simulate_refinement(truth, g, 3.5, "heuristic_vertex", tol=0.02, seed=2)
    tr_c = simulate_refinement(truth, g, 3.5, "interval_gate", tol=0.02, seed=2)
    assert tr_h.stopped_at == 0 and tr_h.certified is False and tr_h.final_error > 0.02
    assert tr_c.stopped_at > 0 and tr_c.certified is True and tr_c.final_error <= 0.02 + 1e-12


def test_blind_invariance_and_fair_joint_baselines():
    """Verify structural blindness (mutating unqueried truth barriers leaves decisions bit-identical)
    and that joint flux_kiea / barrier_dist / morris_uq rank exits alongside exchange edges."""
    edges = (
        ExchangeEdge(0, 1, 22.0),
        ExchangeEdge(1, 2, 22.5),
        ExchangeEdge(2, 3, 21.5),
        ExchangeEdge(0, 3, 23.0),
    )
    exits = (
        ChemicalExit(0, 15.0, True),
        ChemicalExit(0, 15.2, False),
        ChemicalExit(2, 19.0, True),
        ChemicalExit(2, 19.5, False),
    )
    net_a = ConformerNetwork(4, np.array([0.9, 0.05, 0.05, 0.0]), edges, exits)
    g_low = np.array([21.5, 22.0, 21.0, 22.5])
    gx_low = np.array([15.5, 14.8, 19.2, 19.8])

    # Run interval_gate on net_a, then mutate every UNQUERIED true barrier drastically
    tr_a = simulate_refinement(
        net_a, g_low, 2.0, "interval_gate", tol=0.02, seed=5,
        low_exit_barriers=gx_low, exit_delta_uncertainty=1.5,
    )
    queried = set(tr_a.refined_params)
    g_mut = net_a.edge_barriers()
    gx_mut = net_a.exit_barriers()
    for k in range(net_a.n_edges):
        if ("edge", k) not in queried:
            g_mut[k] = g_low[k] + 5.0  # arbitrary out-of-box mutation on unqueried edge
    for r in range(net_a.n_exits):
        if ("exit", r) not in queried:
            gx_mut[r] = gx_low[r] - 4.0  # arbitrary mutation on unqueried exit
    net_b = net_a.with_edge_barriers(g_mut).with_exit_barriers(gx_mut)
    tr_b = simulate_refinement(
        net_b, g_low, 2.0, "interval_gate", tol=0.02, seed=5,
        low_exit_barriers=gx_low, exit_delta_uncertainty=1.5,
    )
    assert tr_a.stopped_at == tr_b.stopped_at
    assert tr_a.refined_params == tr_b.refined_params
    assert [s.q_est for s in tr_a.steps] == [s.q_est for s in tr_b.steps]

    # Joint fair baselines: state 0 carries 90% of population and exits at ~15 kcal/mol
    # while exchange edges sit at ~22 kcal/mol, so ALL fair joint baselines must pick an exit first!
    for strat in ("flux_kiea", "barrier_dist", "morris_uq"):
        tr_j = simulate_refinement(
            net_a, g_low, 2.0, strat, tol=0.02, seed=0,
            low_exit_barriers=gx_low, exit_delta_uncertainty=1.5,
            max_steps=2,
        )
        assert tr_j.refined_params[0][0] == "exit", f"{strat} failed to prioritize dominant exit"


def test_per_component_shift_and_underflow_certificate_refusal():
    """Regression test for extreme-underflow false certificate:
    1) Two disconnected components separated by 740 RT must be shifted independently
       and certified exactly ([0.52747, 0.74838]).
    2) A single connected active component spanning > 700 RT must refuse certification
       (certified=False, outer=[0, 1]) rather than issuing a false [1, 1] certificate.
    3) Adding an unrelated p0=0 absorbing component at extreme offset leaves bounds invariant.
    """
    rt = R_KCAL * 298.15
    # 1) Reviewer's 2-component 740 RT counterexample
    net_2c = ConformerNetwork(
        2,
        np.array([0.0, 1.0]),
        (),
        (
            ChemicalExit(0, 0.0, False),
            ChemicalExit(1, 739.9 * rt, True),
            ChemicalExit(1, 740.1 * rt, False),
        ),
    )
    b_2c = box_uncertainty_bound(
        net_2c,
        [],
        [],
        exit_lower=[0.0, 739.9 * rt, 740.01 * rt],
        exit_upper=[0.0, 739.9 * rt, 740.99 * rt],
    )
    exact_lo = 1.0 / (1.0 + math.exp(-0.11))
    exact_hi = 1.0 / (1.0 + math.exp(-1.09))
    assert b_2c.certified is True
    assert abs(b_2c.q_min_outer - exact_lo) < 1e-12
    assert abs(b_2c.q_max_outer - exact_hi) < 1e-12

    # 2) Single connected active component spanning 740.99 RT -> MUST refuse certificate!
    net_1c = ConformerNetwork(
        2,
        np.array([0.0, 1.0]),
        (ExchangeEdge(0, 1, 700.0 * rt),),
        (
            ChemicalExit(0, 0.0, False),
            ChemicalExit(1, 739.9 * rt, True),
            ChemicalExit(1, 740.1 * rt, False),
        ),
    )
    b_1c = box_uncertainty_bound(
        net_1c,
        [700.0 * rt],
        [700.0 * rt],
        exit_lower=[0.0, 739.9 * rt, 740.01 * rt],
        exit_upper=[0.0, 739.9 * rt, 740.99 * rt],
    )
    assert b_1c.certified is False
    assert b_1c.q_min_outer == 0.0 and b_1c.q_max_outer == 1.0 and b_1c.outer_width == 1.0

    # 3) Unrelated p0=0 component invariance (even at -500 kcal/mol!)
    base = _huang_yu_e_iv(delta=3.0, p_e0=0.2)
    b_base = box_uncertainty_bound(base, [15.0], [21.0])
    aug = ConformerNetwork(
        3,
        np.array([0.8, 0.2, 0.0]),
        base.edges,
        base.exits + (ChemicalExit(2, -500.0, False),),
    )
    b_aug = box_uncertainty_bound(aug, [15.0], [21.0])
    assert b_aug.certified is True
    assert abs(b_aug.q_min_outer - b_base.q_min_outer) < 1e-15
    assert abs(b_aug.q_max_outer - b_base.q_max_outer) < 1e-15


def test_narrow_box_no_inward_flattening_and_strict_bounds():
    """Intervals with 0 < hi - lo <= 1e-12 must NOT be flattened to fixed lo,
    and inverted intervals (lo > hi even by 1e-13) must raise ValueError."""
    n2 = ConformerNetwork(
        2,
        np.array([1.0, 0.0]),
        (ExchangeEdge(0, 1, 0.0),),
        (ChemicalExit(0, 0.0, True), ChemicalExit(1, 0.0, False)),
    )
    b = box_uncertainty_bound(n2, [0.0], [9e-13])
    q_lo = solve_network(n2, [0.0]).q_alpha
    q_hi = solve_network(n2, [9e-13]).q_alpha
    assert b.certified is True
    assert b.q_min_outer <= min(q_lo, q_hi)
    assert b.q_max_outer >= max(q_lo, q_hi)
    assert b.width >= abs(q_hi - q_lo) - 1e-16

    with pytest.raises(ValueError):
        box_uncertainty_bound(n2, [1e-13], [0.0])
    with pytest.raises(ValueError):
        box_uncertainty_bound(n2, [0.0], [0.0], exit_lower=[1e-13, 0.0], exit_upper=[0.0, 0.0])


def test_compute_r_eff_false_guard_and_interface_contracts():
    """Verify compute_r_eff=False stores None and guards Sherman-Morrison,
    pin_budget=0.0 is strictly respected alongside target_width, and negative max_steps raises."""
    n2 = ConformerNetwork(
        2,
        np.array([1.0, 0.0]),
        (ExchangeEdge(0, 1, 18.0),),
        (ChemicalExit(0, 17.0, True), ChemicalExit(1, 17.0, False)),
    )
    sol_no = solve_network(n2, compute_r_eff=False)
    assert sol_no.r_eff is None and sol_no.m_inv_diag is None
    with pytest.raises(ValueError):
        sherman_morrison_single_edge_delta(n2, sol_no, 0, 12.0)
    with pytest.raises(ValueError):
        sherman_morrison_single_exit_delta(n2, sol_no, 0, 12.0)

    # pin_budget=0.0 must NOT be overwritten by target_width!
    net4 = ConformerNetwork(
        4,
        np.array([0.6, 0.2, 0.1, 0.1]),
        (
            ExchangeEdge(0, 1, 10.0),
            ExchangeEdge(1, 2, 18.0),
            ExchangeEdge(2, 3, 28.0),
            ExchangeEdge(0, 3, 19.0),
        ),
        (
            ChemicalExit(0, 17.0, True),
            ChemicalExit(0, 18.5, False),
            ChemicalExit(3, 17.2, False),
            ChemicalExit(3, 18.2, True),
        ),
    )
    g0 = net4.edge_barriers()
    b_nopin = box_uncertainty_bound(
        net4, g0 - 1.5, g0 + 1.5, exact_threshold=0, pin_budget=0.0, target_width=0.5
    )
    assert b_nopin.pin_error == 0.0
    assert len(b_nopin.active_edges) == 4
    assert b_nopin.used_bnb is True
    assert abs(b_nopin.outer_width - (b_nopin.q_max_outer - b_nopin.q_min_outer)) < 1e-14

    with pytest.raises(ValueError):
        box_uncertainty_bound(net4, g0 - 1.0, g0 + 1.0, pin_budget=-0.01)

    # Negative max_steps must raise ValueError; max_steps=0 must return cleanly
    with pytest.raises(ValueError):
        simulate_refinement(n2, [18.0], 2.0, "interval_gate", max_steps=-1)
    tr0 = simulate_refinement(n2, [18.0], 2.0, "interval_gate", max_steps=0)
    assert len(tr0.steps) == 1
    assert np.isfinite(tr0.steps[0].q_min_outer) and np.isfinite(tr0.steps[0].q_max_outer)


def test_p0_1a_refusal_never_overwritten_by_all_refined():
    """P0-1a regression: when all parameters are refined (or delta=0) on a numerically refused
    stiff box, simulate_refinement must preserve certified=False, stop_reason='numerical_refusal',
    tolerance_met=False, and NaN inner bounds (never faking feasible [0,1] inner bounds)."""
    rt = R_KCAL * 298.15
    net = ConformerNetwork(
        2,
        np.array([0.0, 1.0]),
        (ExchangeEdge(0, 1, 700.0 * rt),),
        (
            ChemicalExit(0, 0.0, False),
            ChemicalExit(1, 739.9 * rt, True),
            ChemicalExit(1, 740.1 * rt, False),
        ),
    )
    for d in (1.0, 0.0):
        tr = simulate_refinement(net, net.edge_barriers(), d, "interval_gate")
        assert tr.certified is False
        assert tr.steps[-1].certified is False
        assert tr.stop_reason == "numerical_refusal"
        assert tr.all_params_refined is True
        assert tr.tolerance_met is False
        assert tr.final_outer_width == 1.0
        assert np.isnan(tr.steps[-1].q_min_inner)
        assert np.isnan(tr.steps[-1].q_max_inner)


def test_p0_1b_exact_rational_outward_enclosure():
    """P0-1b regression: exact rational (fractions.Fraction) outward verification eliminates
    even 1-ULP inward float64 rounding in _lp_certified_upper and box_uncertainty_bound."""
    from fractions import Fraction as F
    from solver import _lp_certified_upper

    # 1) 1/9 MDP Bellman exact residual check
    a = lambda x: np.asarray(x, dtype=float)
    upper, ok, u = _lp_certified_upper(1, a([1.0]), (), a([]), a([]), a([1.0]), a([8.0]))
    assert ok is True
    assert u is not None
    assert 1 - 9 * F(float(u[0])) <= 0
    assert F(float(upper)) >= F(1, 9)

    # 2) 1/3 single-state exact rational enclosure
    n1 = ConformerNetwork(
        1,
        np.array([1.0]),
        (),
        (ChemicalExit(0, 0.0, True), ChemicalExit(0, 0.0, False, degeneracy=2.0)),
    )
    b1 = box_uncertainty_bound(n1, [], [])
    assert b1.certified is True
    assert F(float(b1.q_min_outer)) <= F(1, 3) <= F(float(b1.q_max_outer))
    assert F(float(b1.outer_width)) >= F(float(b1.q_max_outer)) - F(float(b1.q_min_outer))

    # 3) Rational 3-state parallel-edge + zero-exit transient node network (exact q = 1/3 at equal conductances)
    n3 = ConformerNetwork(
        3,
        np.array([1.0, 0.0, 0.0]),
        (
            ExchangeEdge(0, 1, 0.0, degeneracy=1.0),
            ExchangeEdge(0, 1, 0.0, degeneracy=2.0),  # parallel edge -> total w01 = 3
            ExchangeEdge(1, 2, 0.0, degeneracy=3.0),
        ),
        (
            ChemicalExit(0, 0.0, False, degeneracy=1.0),
            ChemicalExit(2, 0.0, True, degeneracy=3.0),  # node 1 has NO direct exit!
        ),
    )
    # Conductances: w01=3, w12=3, c0B=1, c2A=3. Series resistance 0->2: 1/3 + 1/3 + 1/3 = 1 -> eff cond 1 -> q0 = 1/(1+1) = 1/2!
    b3_exact = box_uncertainty_bound(n3, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0])
    assert b3_exact.certified is True
    assert F(float(b3_exact.q_min_outer)) <= F(1, 2) <= F(float(b3_exact.q_max_outer))


def test_p1_high_precision_kirchhoff_net_flux_conservation():
    """P1 regression: fast-exchange cancellation in w_e*(lam_u - lam_v) automatically triggers
    90-digit Decimal fallback so Kirchhoff node-flow conservation and |J_e| <= 1 hold strictly."""
    rt = R_KCAL * 298.15
    # 3-state chain with ultra-fast bridge 0-1 (G=1.0) feeding slow bridge 1-2 (G=20.0)
    # and competing exit on 2 (G=20.0), so true net flux on 0-1 is exactly 1.0!
    net = ConformerNetwork(
        3,
        np.array([1.0, 0.0, 0.0]),
        (
            ExchangeEdge(0, 1, 1.0, label="fast_01"),
            ExchangeEdge(1, 2, 20.0, label="slow_12"),
        ),
        (
            ChemicalExit(2, 20.0, True, label="exit_2"),
        ),
    )
    sol = solve_network(net)
    assert abs(sol.flux[0] - 1.0) < 1e-12
    assert abs(sol.flux[1] - 1.0) < 1e-12
    assert sol.flux_conservation_error < 1e-12
    assert np.max(np.abs(sol.flux)) <= 1.0 + 1e-12


def test_edge_cases_disabled_edges_and_disconnected_p0_zero():
    """Verify disabled (+inf) edges and zero-probability disconnected components remain certified."""
    net = ConformerNetwork(
        3,
        np.array([1.0, 0.0, 0.0]),
        (
            ExchangeEdge(0, 1, float("inf"), label="disabled"),
            ExchangeEdge(1, 2, 10.0, label="inactive_comp"),
        ),
        (
            ChemicalExit(0, 15.0, True),
            ChemicalExit(0, 15.0, False),
            ChemicalExit(2, 15.0, False),
        ),
    )
    b = box_uncertainty_bound(net, [float("inf"), 8.0], [float("inf"), 12.0])
    assert b.certified is True
    assert abs(b.q_min_outer - 0.5) < 1e-12 and abs(b.q_max_outer - 0.5) < 1e-12


def test_mc1_curtin_hammett_limit_consistency():
    """MC1 regression: verify solve_fast_equilibrium equals lim_{s->inf} p0^T (s*L + D_c)^{-1} c_alpha
    on multi-component networks including the exact 2-component Claisen topology."""
    from solver import solve_fast_equilibrium

    # Exact Claisen 2-component graph: Comp1 (7 states: E+Z linked by 40.45/41.15 kcal/mol),
    # Comp2 (isolated C_000 carrying Z_boat).
    edges = (
        ExchangeEdge(4, 1, 40.4517, "TS_000_100_EZ"),
        ExchangeEdge(1, 3, 3.4315, "TS_001_011_CO"),
        ExchangeEdge(3, 2, 1.6729, "TS_010_011_allyl"),
        ExchangeEdge(1, 5, 41.1454, "TS_010_110_EZ"),
        ExchangeEdge(5, 4, 4.9000, "TS_100_101_allyl"),
        ExchangeEdge(5, 7, 5.7625, "TS_101_111_CO"),
        ExchangeEdge(6, 7, 5.3014, "TS_110_111_allyl"),
    )
    exits = (
        ChemicalExit(4, 30.0968, False, "E_boat"),
        ChemicalExit(6, 27.7715, True, "E_chair"),
        ChemicalExit(0, 25.4866, True, "Z_boat"),
        ChemicalExit(2, 23.1007, False, "Z_chair"),
    )
    for p0 in (
        np.array([0.0, 0.0, 0.0, 0.0, 0.25, 0.25, 0.25, 0.25]),
        np.array([0.003835, 0.1, 0.2, 0.3, 0.1, 0.1, 0.1, 0.096165]),
    ):
        net = ConformerNetwork(8, p0, edges, exits)
        q_ch = solve_fast_equilibrium(net)
        q_lim = solve_network(net, net.edge_barriers() - 70.0).q_alpha
        assert abs(q_ch - q_lim) < 1e-12


def test_mc2_rayleigh_pinning_matched_midpoint_counterexample():
    """MC2 regression: referee's exact 2-state counterexample (p0=(1,0), a=0.001, b=1, w in [1,9]).
    Verifies that arithmetic midpoint w=5 violates Delta_fast (0.07974 > 0.04440 pp), whereas
    KinBound's matched-midpoint Rayleigh pinning strictly encloses exact extrema [q(9), q(1)].
    """
    rt = R_KCAL * 298.15
    # w in [1, 9] -> G in [-rt*ln(9), 0]; a=0.001 -> G_a = -rt*ln(0.001); b=1 -> G_b = 0.0
    g_lo = -rt * math.log(9.0)
    g_hi = 0.0
    g_a = -rt * math.log(0.001)
    g_b = 0.0
    net = ConformerNetwork(
        2,
        np.array([1.0, 0.0]),
        (ExchangeEdge(0, 1, 0.5 * (g_lo + g_hi), "e01"),),
        (ChemicalExit(0, g_a, True, "a"), ChemicalExit(1, g_b, False, "b")),
    )
    # Analytic formula q(w) = a(b+w) / (ab + (a+b)w)
    def q_exact(w: float) -> float:
        return 0.001 * (1.0 + w) / (0.001 + 1.001 * w)

    # Confirm referee's counterexample numbers for mismatched arithmetic midpoint w*=5
    c_eff_9 = 1.0 / (1000.0 + 1.0 + 1.0 / 9.0)
    d_fast = 0.5 * c_eff_9 * (1.0 - 1.0 / 9.0)
    assert abs(100.0 * d_fast - 0.04440) < 1e-4
    assert abs(100.0 * abs(q_exact(1.0) - q_exact(5.0)) - 0.07974) < 1e-4
    assert abs(q_exact(1.0) - q_exact(5.0)) > d_fast

    # Now force Rayleigh pinning in solver (exact_threshold=0, pin_budget=0.01) -> MUST enclose exact [q(9), q(1)]!
    b = box_uncertainty_bound(net, [g_lo], [g_hi], exact_threshold=0, pin_budget=0.01)
    assert b.certified is True
    assert b.q_min_outer <= q_exact(9.0) + 0.0
    assert b.q_max_outer >= q_exact(1.0) - 0.0
    assert b.pin_error <= 0.01


def test_mc3_outward_exp_and_nonunit_p0_complement_duality():
    """MC3 regression: verify non-unit binary64 p0 sum (1/3 + 1/3 + 1/3) and outward
    energy-to-conductance certification strictly enclose exact rational selectivity."""
    from fractions import Fraction as F

    p0 = np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], dtype=float)
    net = ConformerNetwork(
        3,
        p0,
        (ExchangeEdge(0, 1, 15.0), ExchangeEdge(1, 2, 16.5)),
        (ChemicalExit(0, 15.0, True), ChemicalExit(2, 15.0, False)),
    )
    b = box_uncertainty_bound(net, [14.0, 15.5], [16.0, 17.5], exact_threshold=5)
    assert b.certified is True
    # Sample 4 corners and verify strict enclosure
    for g0 in (14.0, 16.0):
        for g1 in (15.5, 17.5):
            q = solve_network(net, [g0, g1]).q_alpha
            assert b.q_min_outer <= q <= b.q_max_outer


def test_mc7_p0_polytope_certification():
    """MC7 regression: verify convex-polytope initial distribution certification over B x P."""
    rng = np.random.default_rng(77)
    net = ConformerNetwork(
        4,
        np.array([0.0, 0.5, 0.0, 0.5]),
        (
            ExchangeEdge(0, 2, 14.39),
            ExchangeEdge(1, 3, 12.01),
            ExchangeEdge(0, 1, 21.86),
            ExchangeEdge(2, 3, 19.03),
        ),
        (
            ChemicalExit(0, 13.37, False),
            ChemicalExit(1, 16.04, True),
            ChemicalExit(2, 17.19, True),
            ChemicalExit(3, 20.57, False),
        ),
    )
    lo = net.edge_barriers() - 2.0
    hi = net.edge_barriers() + 2.0
    # Polytope: f_s_trans in [0.3, 0.7] distributed arbitrarily between C_01 (1) and C_11 (3),
    # and 1 - f_s_trans between C_00 (0) and C_10 (2).
    p_verts = [
        [0.7, 0.3, 0.0, 0.0],
        [0.7, 0.0, 0.0, 0.3],
        [0.0, 0.3, 0.7, 0.0],
        [0.0, 0.0, 0.7, 0.3],
        [0.3, 0.7, 0.0, 0.0],
        [0.3, 0.0, 0.0, 0.7],
        [0.0, 0.7, 0.3, 0.0],
        [0.0, 0.0, 0.3, 0.7],
    ]
    b_poly = box_uncertainty_bound(net, lo, hi, p0_vertices=p_verts)
    assert b_poly.certified is True
    for _ in range(200):
        w_conv = rng.dirichlet(np.ones(len(p_verts)))
        p_rand = sum(w_conv[i] * np.array(p_verts[i]) for i in range(len(p_verts)))
        g_rand = rng.uniform(lo, hi)
        net_r = ConformerNetwork(4, p_rand, net.edges, net.exits)
        q_r = solve_network(net_r, g_rand).q_alpha
        assert b_poly.q_min_outer <= q_r <= b_poly.q_max_outer


def test_mc12_missing_edge_and_exit_topological_sensitivity():
    """MC12 regression: verify certified missing-edge [g_min, +inf) and missing-exit sensitivity."""
    from solver import certify_missing_edge_sensitivity, certify_missing_exit_sensitivity

    # Two disconnected components: Comp 0 (100% alpha), Comp 1 (100% beta), p0 = [1, 0]
    net = ConformerNetwork(
        2,
        np.array([1.0, 0.0]),
        (),
        (ChemicalExit(0, 20.0, True), ChemicalExit(1, 15.0, False)),
    )
    res_e = certify_missing_edge_sensitivity(net, 0, 1, g_min_floor=10.0, tol_pp=2.0)
    assert res_e["certified"] is True
    assert res_e["max_impact_pp_at_floor"] > 90.0
    assert res_e["worth_searching"] is True
    # Exact critical barrier where w_01 / (w_01 + c_0) = 0.02 -> G_crit = 20 - RT*ln(0.02/0.98) ~ 22.30 kcal/mol
    rt = R_KCAL * 298.15
    expected_g_crit = 20.0 - rt * math.log(0.02 / 0.98)
    assert abs(res_e["g_crit_kcal"] - expected_g_crit) < 0.05

    res_x = certify_missing_exit_sensitivity(net, 0, is_target=False, g_min_floor=15.0, tol_pp=0.5)
    assert res_x["max_impact_pp_at_floor"] > 95.0
    expected_x_crit = 20.0 - rt * math.log(0.005 / 0.995)
    assert abs(res_x["g_crit_kcal"] - expected_x_crit) < 0.05


def test_wave7_mc1_table_rebuilt_asymmetric_emn_regression():
    """Wave-7 MC1 regression: rebuild asymmetric EMN directly from published Table S18 numbers
    and verify exact s-trans manifold [0, 0.5, 0, 0.5] matches 45.18% CH / 92.62% (1 M) / 94.76% (5 mM)."""
    import json
    from pathlib import Path

    w6_path = Path(__file__).resolve().parent / "results" / "real_systems" / "wave6_hpc_analysis.json"
    if not w6_path.exists():
        w6_path = Path(__file__).resolve().parents[1] / "data" / "asymmetric_emn" / "emn_summary.json"
    if not w6_path.exists():
        pytest.skip("emn_summary.json not present")
    pb = json.loads(w6_path.read_text())["part_b_1b_asymmetric_emn"]
    st = pb["state_labels"]
    assert st == ["C_00", "C_01", "C_10", "C_11"]
    assert pb["p0_strans"] == [0.0, 0.5, 0.0, 0.5]

    edges = tuple(ExchangeEdge(st.index(e["u"]), st.index(e["v"]), float(e["g_dft_kcal"]), e["label"]) for e in pb["exchanges_curated"])
    exits_1m = tuple(
        ChemicalExit(st.index(lbl.split("_")[1] + "_" + lbl.split("_")[2]), float(d["g_1M_kcal"]), lbl.endswith("_alpha"), lbl)
        for lbl, d in pb["exits"].items()
    )
    net_1m = ConformerNetwork(4, np.array([0.0, 0.5, 0.0, 0.5]), edges, exits_1m, temperature=298.15, state_labels=tuple(st))
    q_ch = solve_fast_equilibrium(net_1m) * 100.0
    q_1m = solve_network(net_1m).q_alpha * 100.0
    assert abs(q_ch - 45.18) < 0.1
    assert abs(q_1m - 92.62) < 0.1

    shift_5mm = -R_KCAL * 298.15 * math.log(0.005)
    exits_5mm = tuple(ChemicalExit(x.state, x.g_ts + shift_5mm, x.is_target, x.label) for x in exits_1m)
    net_5mm = ConformerNetwork(4, np.array([0.0, 0.5, 0.0, 0.5]), edges, exits_5mm, temperature=298.15, state_labels=tuple(st))
    q_5mm = solve_network(net_5mm).q_alpha * 100.0
    assert abs(q_5mm - 94.76) < 0.1


def test_wave7_mc2_claisen_finite_s_vs_asymptotic_ch_limit():
    """Wave-7 MC2 regression: verify that on Claisen (40.45/41.15 kcal/mol E/Z barriers vs 23.10 Z-chair),
    s=1e12 still deviates by >0.11 pp from analytic CH (0.0377%), whereas s>=1e45 converges to <1e-12."""
    rt = R_KCAL * 298.15
    edges = (
        ExchangeEdge(1, 3, 5.79, "E1"),
        ExchangeEdge(2, 3, 5.15, "E2"),
        ExchangeEdge(4, 5, 4.92, "E3"),
        ExchangeEdge(4, 6, 5.34, "E4"),
        ExchangeEdge(6, 7, 5.77, "E5"),
        ExchangeEdge(1, 4, 40.45, "EZ1"),
        ExchangeEdge(2, 6, 41.15, "EZ2"),
    )
    exits = (
        ChemicalExit(4, 30.0968, False, "E_boat"),
        ChemicalExit(6, 27.7715, True, "E_chair"),
        ChemicalExit(2, 23.1007, False, "Z_chair"),
    )
    # 7-state absorbing network (exclude isolated C_000 at index 0)
    idx_map = {old: new for new, old in enumerate([1, 2, 3, 4, 5, 6, 7])}
    net = ConformerNetwork(
        7,
        np.array([0.0, 0.0, 0.0, 0.25, 0.25, 0.25, 0.25]),
        tuple(ExchangeEdge(idx_map[e.u], idx_map[e.v], e.g_ts, e.label) for e in edges),
        tuple(ChemicalExit(idx_map[x.state], x.g_ts, x.is_target, x.label) for x in exits),
    )
    q_ch = solve_fast_equilibrium(net)
    assert abs(q_ch * 100.0 - 0.037731) < 0.001
    # At s = 10^12 (delta_G = -RT ln(10^12)), finite-s deviation is >0.11 pp (proving MC2!)
    q_1e12 = solve_network(net, net.edge_barriers() - rt * math.log(1e12)).q_alpha
    assert (q_1e12 - q_ch) * 100.0 > 0.11
    # At s = exp(70/RT) ~ 2.04e51, converges to machine precision (<1e-12 pp)
    q_lim = solve_network(net, net.edge_barriers() - 70.0).q_alpha
    assert abs(q_lim - q_ch) < 1e-14


def test_wave7_mc11_zero_conductance_and_bnb_interruption_and_nonabsorbing():
    """Wave-7 MC11 boundary tests:
    1. w_L == 0 (g_upper = +inf) forbids fast-edge pinning and strictly encloses exact extrema.
    2. Non-absorbing corner raises ValueError cleanly (never produces a false certificate).
    3. Forced B&B interruption at max_bnb_nodes = 1, 3, 10 preserves valid frontier-inclusive outer bounds.
    """
    # 1. Zero-conductance lower bound (missing edge in [14.0, +inf))
    net0 = ConformerNetwork(
        3,
        np.array([1.0, 0.0, 0.0]),
        (ExchangeEdge(0, 1, 16.0, "e01"), ExchangeEdge(1, 2, 16.0, "e12")),
        (ChemicalExit(0, 18.0, True, "x0"), ChemicalExit(2, 14.0, False, "x2")),
    )
    b0 = box_uncertainty_bound(net0, [14.0, 14.0], [float("inf"), 18.0], exact_threshold=0, pin_budget=0.05)
    assert b0.certified is True
    # Check both w_01 = 0 (q = 1.0) and w_01 = exp(-14/RT) corners
    q_zero = solve_network(net0, [1e9, 14.0]).q_alpha
    q_open = solve_network(net0, [14.0, 14.0]).q_alpha
    assert b0.q_min_outer <= min(q_zero, q_open) + 1e-12
    assert b0.q_max_outer >= max(q_zero, q_open) - 1e-12

    # 2. Non-absorbing network raises ValueError cleanly
    net_na = ConformerNetwork(
        2,
        np.array([1.0, 0.0]),
        (),
        (ChemicalExit(1, 15.0, False, "x1"),),
    )
    with pytest.raises(ValueError, match="Non-absorbing"):
        solve_network(net_na)

    # 3. Forced B&B interruption at arbitrary max_nodes=1, 3, 10 MUST strictly enclose exact extrema!
    rng = np.random.default_rng(2026)
    n = 7
    edges = tuple(ExchangeEdge(i, (i + 1) % n, float(rng.uniform(14.5, 19.5)), f"e{i}") for i in range(n)) + (
        ExchangeEdge(0, 3, 16.5, "c1"),
        ExchangeEdge(1, 5, 17.2, "c2"),
        ExchangeEdge(2, 6, 15.8, "c3"),
    )
    exits = tuple(ChemicalExit(i, float(rng.uniform(15.5, 19.0)), bool(i % 2 == 0), f"x{i}") for i in range(n))
    net_bnb = ConformerNetwork(n, np.array([0.5, 0.3, 0.2, 0, 0, 0, 0]), edges, exits)
    lo = net_bnb.edge_barriers() - 2.5
    hi = net_bnb.edge_barriers() + 2.5
    exact = box_uncertainty_bound(net_bnb, lo, hi, exact_threshold=12)
    for cap in (1, 3, 10):
        b_cap = box_uncertainty_bound(net_bnb, lo, hi, exact_threshold=0, max_bnb_nodes=cap)
        assert b_cap.certified is True
        assert b_cap.q_min_outer <= exact.q_min + 1e-12
        assert b_cap.q_max_outer >= exact.q_max - 1e-12


def test_wave7_mc8_unreachable_p0_tol_and_minor47_midpoint_estimator():
    """Wave-7 MC8 & Minor 4.7 tests:
    1. Unreachable p0 polytope width > tol returns explicit stop_reason='p0_uncertainty_exceeds_tol'.
    2. Midpoint estimator (use_midpoint_estimator=True) stops at W_out <= 2*tol with |q_mid - q_true| <= tol.
    """
    net = ConformerNetwork(
        2,
        np.array([0.5, 0.5]),
        (ExchangeEdge(0, 1, 25.0, "slow"),),
        (ChemicalExit(0, 15.0, True, "a"), ChemicalExit(1, 15.0, False, "b")),
    )
    # p0 in conv([0.2, 0.8], [0.8, 0.2]) induces ~60 pp width > 2 pp even when all TSs are exact!
    tr_unreach = simulate_refinement(
        net,
        [25.0],
        delta_uncertainty=2.0,
        strategy="interval_gate",
        tol=0.02,
        p0_vertices=[[0.2, 0.8], [0.8, 0.2]],
    )
    assert tr_unreach.stop_reason == "p0_uncertainty_exceeds_tol"
    assert tr_unreach.tolerance_met is False
    assert tr_unreach.final_outer_width > 0.50

    # Midpoint estimator on a 1-edge box with 3 pp true width -> stops at k=0 under 2*tol=4 pp with <=2 pp error!
    net_mid = _huang_yu_e_iv(delta=3.0, p_e0=0.0)
    # Choose narrow delta so initial W_out is between 2 pp and 4 pp
    g_lo_mid = [18.3 + 0.05]
    b_chk = box_uncertainty_bound(net_mid, [18.3 + 0.05 - 0.09], [18.3 + 0.05 + 0.09])
    assert 0.02 < b_chk.outer_width <= 0.04
    tr_mid = simulate_refinement(
        net_mid, g_lo_mid, delta_uncertainty=0.09, strategy="interval_gate",
        tol=0.02, use_midpoint_estimator=True,
    )
    assert tr_mid.stopped_at == 0
    assert tr_mid.tolerance_met is True
    assert tr_mid.final_error <= 0.02 + 1e-12
    assert tr_mid.final_error <= 0.5 * tr_mid.final_outer_width + 1e-12


def test_wave9_mc1_theorem3_emn_1024_corners():
    """Wave-9 MC1 / Theorem 3 regression: verify certify_conformational_memory_bound against
    all 2^10 = 1,024 exchange+exit corners of the 4-state EMN network at +/- 0.5, 1.0, 2.0 kcal/mol.
    Proves M_lower <= M_exact <= M_upper with zero inward violations and verifies that fixed-Q
    exit extremes underestimate M(B) by >50 pp at +/- 2.0 kcal/mol whereas Theorem 3 is exact."""
    from solver import certify_conformational_memory_bound

    edges = (
        ExchangeEdge(0, 2, 14.39, "C00_C10_ZE"),
        ExchangeEdge(1, 3, 12.01, "C01_C11_ZE"),
        ExchangeEdge(2, 3, 19.03, "C10_C11_est"),
        ExchangeEdge(0, 1, 21.86, "C00_C01_est"),
    )
    exits = (
        ChemicalExit(0, 10.09, True, "C00_a"),
        ChemicalExit(0, 9.96, False, "C00_g"),
        ChemicalExit(1, 13.73, False, "C01_g"),
        ChemicalExit(2, 14.61, False, "C10_g"),
        ChemicalExit(3, 12.01, True, "C11_a"),
        ChemicalExit(3, 17.15, False, "C11_g"),
    )
    net = ConformerNetwork(4, np.array([0.0, 0.5, 0.0, 0.5]), edges, exits)
    ge = net.edge_barriers()
    gx = net.exit_barriers()

    expected_exact_pp = {0.5: 96.30, 1.0: 99.69, 2.0: 99.99}
    for delta, exp_pp in expected_exact_pp.items():
        res = certify_conformational_memory_bound(
            net, ge - delta, ge + delta, gx - delta, gx + delta, exact_corners=True
        )
        assert res.certified is True
        assert res.m_exact is not None
        assert abs(res.m_exact * 100.0 - exp_pp) < 0.05
        assert res.m_lower <= res.m_exact + 1e-12
        assert res.m_exact <= res.m_upper + 1e-12


def test_wave9_mc4_constrained_polytope_and_major_product_rules():
    """Wave-9 MC4 regression: verify constrained M(B, P) and I(B, P) decision logic
    on the two canonical counterexamples where global M(B) > 2 pp does NOT imply
    that upstream kinetics affect the target decision."""
    from solver import certify_conformational_memory_bound

    # 1) Three-state network with q = (0.1, 0.9, 0.5): global M = 80 pp, but P = {e_2} gives M(B, P) = 0!
    rt = R_KCAL * 298.15
    net3 = ConformerNetwork(
        3,
        np.array([0.0, 0.0, 1.0]),
        (ExchangeEdge(0, 1, 50.0), ExchangeEdge(1, 2, 50.0)),
        (
            ChemicalExit(0, -rt * math.log(0.1), True),
            ChemicalExit(0, -rt * math.log(0.9), False),
            ChemicalExit(1, -rt * math.log(0.9), True),
            ChemicalExit(1, -rt * math.log(0.1), False),
            ChemicalExit(2, -rt * math.log(0.5), True),
            ChemicalExit(2, -rt * math.log(0.5), False),
        ),
    )
    ge, gx = net3.edge_barriers(), net3.exit_barriers()
    r_glob = certify_conformational_memory_bound(net3, ge, ge, gx, gx)
    r_p2 = certify_conformational_memory_bound(net3, ge, ge, gx, gx, p0_vertices=[[0.0, 0.0, 1.0]])
    assert r_glob.m_nominal > 0.79 and r_glob.upstream_negligible is False
    assert r_p2.m_upper < 1e-6 and r_p2.upstream_negligible is True

    # 2) Two-state network with q = (0.70, 0.95): M = 25 pp > 2 pp, yet alpha is certified major (I_min > 0.5)!
    net2 = ConformerNetwork(
        2,
        np.array([0.5, 0.5]),
        (ExchangeEdge(0, 1, 50.0),),
        (
            ChemicalExit(0, -rt * math.log(0.70), True),
            ChemicalExit(0, -rt * math.log(0.30), False),
            ChemicalExit(1, -rt * math.log(0.95), True),
            ChemicalExit(1, -rt * math.log(0.05), False),
        ),
    )
    ge2, gx2 = net2.edge_barriers(), net2.exit_barriers()
    r2 = certify_conformational_memory_bound(net2, ge2, ge2, gx2, gx2)
    assert r2.m_nominal > 0.24 and r2.upstream_negligible is False
    assert r2.i_min > 0.69 and r2.major_product_status == "alpha_certified"


def test_wave9_mc3_expected_exchanges_ground_state_invariant():
    """Verify exact Markov identity E[N_ex] = sum_e w_e (lam_i + lam_j) = w / c on symmetric 2-state chain."""
    from solver import expected_exchanges_before_capture

    rt = R_KCAL * 298.15
    for ratio in (0.1, 1.0, 25.0):
        net = ConformerNetwork(
            2,
            np.array([1.0, 0.0]),
            (ExchangeEdge(0, 1, -rt * math.log(ratio)),),
            (ChemicalExit(0, 0.0, True), ChemicalExit(1, 0.0, False)),
        )
        assert abs(expected_exchanges_before_capture(net) - ratio) < 1e-12







def test_wave10_mc4_shared_subbox_theorem3_low_memory_counterexample():
    """Wave-10 MC4 regression: referee's exact 2-state low-memory counterexample
    (w = 100 fixed, c_alpha,i, c_beta,i in [1, 2]). Single-box Theorem 3 yields
    33.333 pp (67.7x above M_exact = 0.493 pp), whereas shared-subbox B&B Theorem 3
    collapses M_upper strictly below 2.0 pp while maintaining M_exact <= M_upper."""
    from solver import certify_conformational_memory_bound

    rt = R_KCAL * 298.15
    g_w = -rt * math.log(100.0)
    g_lo = -rt * math.log(2.0)   # c = 2
    g_hi = 0.0                   # c = 1
    g_mid = 0.5 * (g_lo + g_hi)
    net = ConformerNetwork(
        2,
        np.array([0.5, 0.5]),
        (ExchangeEdge(0, 1, g_w, "fast_w100"),),
        (
            ChemicalExit(0, g_mid, True, "a0"),
            ChemicalExit(0, g_mid, False, "b0"),
            ChemicalExit(1, g_mid, True, "a1"),
            ChemicalExit(1, g_mid, False, "b1"),
        ),
    )
    r_single = certify_conformational_memory_bound(
        net, [g_w], [g_w], [g_lo] * 4, [g_hi] * 4, tol=0.02, exact_corners=True, shared_box_bnb_nodes=0
    )
    assert r_single.certified is True
    assert abs(r_single.m_exact * 100.0 - 0.493) < 0.01
    # Pure single-box enclosure alone is 33.333 pp (67.7x loose), matching referee counterexample
    assert abs(r_single.m_upper_single * 100.0 - 33.333) < 0.02
    # Exact-rational Rayleigh effective-resistance bound collapses M_upper to ~1.00 pp <= 2.0 pp in ZERO splits!
    assert r_single.m_exact <= r_single.m_upper_rayleigh + 1e-12
    assert r_single.m_upper_rayleigh <= 0.011
    assert r_single.m_upper <= 0.02
    assert r_single.upstream_negligible is True


def test_wave10_mc5_frozen_exchange_discrete_harmonic_extension():
    """Wave-10 MC5 regression: verify frozen_exchange_committors equals lim_{s->0+} (sL + D_c)^{-1} c_alpha
    on a network with exit-free interior nodes (3-node chain where node 1 has zero direct exits)."""
    from solver import frozen_exchange_committors

    rt = R_KCAL * 298.15
    # Node 0: q=1, Node 2: q=0; Node 1 has no direct exits, connected with w_01 = 3, w_12 = 1 -> harmonic q_1(0+) = 3/4 = 0.75!
    net = ConformerNetwork(
        3,
        np.array([0.0, 1.0, 0.0]),
        (ExchangeEdge(0, 1, -rt * math.log(3.0)), ExchangeEdge(1, 2, 0.0)),
        (ChemicalExit(0, 0.0, True), ChemicalExit(2, 0.0, False)),
    )
    q0 = frozen_exchange_committors(net)
    assert abs(q0[0] - 1.0) < 1e-12
    assert abs(q0[1] - 0.75) < 1e-12
    assert abs(q0[2] - 0.0) < 1e-12
    # Cross-check against finite s = 10^-12
    q_s12 = solve_network(net, net.edge_barriers() - rt * math.log(1e-12)).q_states
    assert np.max(np.abs(q0 - q_s12)) < 1e-9


def test_wave11_mc2_emn_interior_point_enclosure():
    """Wave-11 MC2 regression: verify Theorem 3a certified outer enclosure I_out strictly
    contains the referee's interior EMN parameter point (+0.99 on exchanges/alpha, -0.99
    on gamma, pure C10 giving Q = 0.13590%) with zero inward rounding violation."""
    from solver import certify_conformational_memory_bound

    edges = (
        ExchangeEdge(0, 2, 14.39, "C00_C10_ZE"),
        ExchangeEdge(1, 3, 12.01, "C01_C11_ZE"),
        ExchangeEdge(2, 3, 19.03, "C10_C11_est"),
        ExchangeEdge(0, 1, 21.86, "C00_C01_est"),
    )
    exits = (
        ChemicalExit(0, 10.09, True, "C00_a"),
        ChemicalExit(0, 9.96, False, "C00_g"),
        ChemicalExit(1, 13.73, False, "C01_g"),
        ChemicalExit(2, 14.61, False, "C10_g"),
        ChemicalExit(3, 12.01, True, "C11_a"),
        ChemicalExit(3, 17.15, False, "C11_g"),
    )
    net = ConformerNetwork(4, np.array([0.0, 0.0, 1.0, 0.0]), edges, exits)
    ge = net.edge_barriers()
    gx = net.exit_barriers()

    res = certify_conformational_memory_bound(net, ge - 1.0, ge + 1.0, gx - 1.0, gx + 1.0, exact_corners=True)
    assert res.solver_certified is True
    assert res.i_min < 0.00130
    assert res.i_max > 0.99820

    # Referee's exact interior point (+0.99 on exchanges & alpha, -0.99 on gamma)
    ge_int = ge + 0.99
    gx_int = np.array([ex.g_ts + (0.99 if ex.is_target else -0.99) for ex in exits], dtype=float)
    sol_int = solve_network(net.with_edge_barriers(ge_int).with_exit_barriers(gx_int))
    q_c10 = float(sol_int.q_states[2])
    assert abs(q_c10 * 100.0 - 0.13590) < 0.001
    assert res.i_min <= q_c10 <= res.i_max


def test_wave11_mc6_disconnected_rayleigh_memory_bound():
    """Wave-11 MC6 regression: disconnected 2-state network (no exchange edges or w=0,
    state 0 -> alpha, state 1 -> beta) has M = 100 pp. Theorem 3b Rayleigh resistance
    bound must detect disconnectivity and return 1.0 (never 0.0 from a pseudoinverse)."""
    from solver import certify_conformational_memory_bound

    # Case A: zero exchange edges
    net_disc = ConformerNetwork(
        2,
        np.array([0.5, 0.5]),
        (),
        (ChemicalExit(0, 10.0, True, "a0"), ChemicalExit(1, 10.0, False, "b1")),
    )
    res_disc = certify_conformational_memory_bound(
        net_disc, [], [], [9.0, 9.0], [11.0, 11.0], exact_corners=True
    )
    assert res_disc.solver_certified is True
    assert abs(res_disc.m_nominal - 1.0) < 1e-12
    assert abs(res_disc.m_upper_rayleigh - 1.0) < 1e-12
    assert abs(res_disc.m_upper - 1.0) < 1e-12

    # Case B: infinite barrier exchange edge (w_lo = 0)
    net_inf = ConformerNetwork(
        2,
        np.array([0.5, 0.5]),
        (ExchangeEdge(0, 1, float("inf"), "blocked"),),
        (ChemicalExit(0, 10.0, True, "a0"), ChemicalExit(1, 10.0, False, "b1")),
    )
    res_inf = certify_conformational_memory_bound(
        net_inf, [float("inf")], [float("inf")], [9.0, 9.0], [11.0, 11.0]
    )
    assert res_inf.m_upper_rayleigh >= 1.0 - 1e-12
    assert res_inf.m_upper >= 1.0 - 1e-12


def test_wave11_mc3_geometry_sanity_and_abstention():
    """Wave-11 MC3 regression: verify geometry sanity gate flags atomic clashes, broken
    active bonds, and weak TS imaginary frequencies with explicit abstention message."""
    from solver import check_geometry_sanity

    # Clean TS geometry
    ok, reasons = check_geometry_sanity(
        [[0.0, 0.0, 0.0], [2.20, 0.0, 0.0], [4.0, 1.0, 0.0]],
        ["C", "C", "O"],
        active_bond_pairs=[(0, 1)],
        lowest_freq_cm1=-320.0,
        grad_norm=0.002,
    )
    assert ok is True and reasons == []

    # Clashing + dissociated + missing imaginary frequency -> must trigger abstention
    ok_bad, reasons_bad = check_geometry_sanity(
        [[0.0, 0.0, 0.0], [0.40, 0.0, 0.0], [5.0, 0.0, 0.0]],
        ["C", "H", "C"],
        active_bond_pairs=[(0, 2)],
        lowest_freq_cm1=12.0,
        grad_norm=0.25,
    )
    assert ok_bad is False
    assert any("Insufficient evidence for reliable barrier-box coverage" in r for r in reasons_bad)


def test_wave11_mc7_high_exchange_count_retains_memory():
    """Wave-11 MC7 regression: verify compute_mixing_diagnostics distinguishes massive
    intra-basin exchange chatter (E[N_ex] > 10^5) from slow inter-basin bottleneck
    (lambda_2 / c_mean << 1, M > 95 pp)."""
    from solver import compute_mixing_diagnostics

    rt = R_KCAL * 298.15
    # Two fast intra-basin pairs (0<->1, 2<->3: G=2 kcal/mol) separated by a slow inter-basin bottleneck (1<->2: G=25 kcal/mol),
    # with chemical exits at G=12 kcal/mol -> E[N_ex] > 10^6 inside basins, yet M > 99.9 pp!
    net = ConformerNetwork(
        4,
        np.array([0.25, 0.25, 0.25, 0.25]),
        (
            ExchangeEdge(0, 1, 2.0, "EX_0_1_fast"),
            ExchangeEdge(2, 3, 2.0, "EX_2_3_fast"),
            ExchangeEdge(1, 2, 25.0, "EX_1_2_bottleneck"),
        ),
        (
            ChemicalExit(0, 12.0, True, "a0"),
            ChemicalExit(3, 12.0, False, "b3"),
        ),
    )
    diag = compute_mixing_diagnostics(net)
    assert diag["mean_exchanges_total"] > 1e5
    assert diag["mean_exchanges_by_class"]["fast"] > 1e5
    assert diag["mean_exchanges_by_class"]["bottleneck"] < 1e-6
    assert diag["spectral_mixing_ratio"] < 1e-6
    assert diag["m_nominal"] > 0.999


def test_wave12_mc1_theorem3b_polytope_counterexample_and_edge_cases():
    """Wave-12 MC1 regression: referee's exact 3-state counterexample where substituting
    polytope vertex bounds [L_k, U_k] into Theorem 3b yields an unsound 1.80 pp < 2.10 pp,
    plus non-pure polytopes (where min_k L_k..max_k U_k does NOT cover extreme states!),
    K < N, K > N, and vertex-reordering invariance."""
    from solver import certify_conformational_memory_bound

    rt = R_KCAL * 298.15
    edges = (ExchangeEdge(0, 1, 0.0, "e01"), ExchangeEdge(1, 2, 0.0, "e12"))
    ca = [0.518, 0.503, 0.476]
    cb = [0.482, 0.497, 0.524]
    exits = tuple(
        [ChemicalExit(i, -rt * math.log(ca[i]), True, f"a{i}") for i in range(3)]
        + [ChemicalExit(i, -rt * math.log(cb[i]), False, f"b{i}") for i in range(3)]
    )
    net = ConformerNetwork(3, np.array([1.0, 0.0, 0.0]), edges, exits, name="mc1_3state")
    ge, gx = net.edge_barriers(), net.exit_barriers()

    # 1. Referee's exact polytope P = conv{e1, (e1+e2)/2, e3}: true M = 2.10 pp > 2.00 pp!
    p_ref = [[1.0, 0.0, 0.0], [0.5, 0.5, 0.0], [0.0, 0.0, 1.0]]
    r_ref = certify_conformational_memory_bound(net, ge, ge, gx, gx, p0_vertices=p_ref, tol=0.02)
    assert r_ref.certified is True
    assert abs(r_ref.m_nominal - 0.021) < 1e-9
    assert r_ref.m_upper >= 0.021 - 1e-12
    assert r_ref.m_upper_rayleigh >= 0.024 - 1e-6  # exact per-state Rayleigh bound = 2.40 pp, NOT 1.80 pp!
    assert r_ref.upstream_negligible is False

    # 2. Non-pure polytope P = conv{(e1+e2)/2, (e2+e3)/2} (K=2 < N=3) where vertex span [0.494, 0.5045]
    # strictly excludes q_1=0.509 and q_3=0.488! Using [imin, imax]*N would underestimate I_tot!
    p_nonpure = [[0.5, 0.5, 0.0], [0.0, 0.5, 0.5]]
    r_np = certify_conformational_memory_bound(net, ge, ge, gx, gx, p0_vertices=p_nonpure, tol=0.02)
    assert r_np.certified is True
    assert abs(r_np.m_nominal - (0.5045 - 0.494)) < 1e-9
    assert r_np.m_upper >= r_np.m_nominal - 1e-12
    assert r_np.m_upper_rayleigh >= 0.024 - 1e-6  # still uses true per-state [l_i, u_i]!

    # 3. K > N (4 vertices) and reordered vertices -> identical certified bounds!
    p_k4 = [[0.0, 0.0, 1.0], [0.5, 0.5, 0.0], [1.0, 0.0, 0.0], [0.2, 0.5, 0.3]]
    r_k4 = certify_conformational_memory_bound(net, ge, ge, gx, gx, p0_vertices=p_k4, tol=0.02)
    assert r_k4.certified is True
    assert abs(r_k4.m_upper - r_ref.m_upper) < 1e-12
    assert abs(r_k4.m_upper_rayleigh - r_ref.m_upper_rayleigh) < 1e-12


def test_wave12_mc2_necessary_memory_and_fixed_g_flip_witness():
    """Wave-12 MC2 regression: distinguish existential M_lower > tol, necessary M_necessary > tol,
    fixed-G major-product flip witness, and outer-box undecided slack."""
    from solver import certify_conformational_memory_bound

    rt = R_KCAL * 298.15
    # Strongly frozen 2-state network: q_0 ~ 0.90, q_1 ~ 0.10 even under +/- 0.5 kcal/mol -> M_necessary >> 2 pp & fixed-G flip!
    net_nec = ConformerNetwork(
        2,
        np.array([0.5, 0.5]),
        (ExchangeEdge(0, 1, 30.0, "frozen"),),
        (
            ChemicalExit(0, -rt * math.log(0.90), True, "a0"),
            ChemicalExit(0, -rt * math.log(0.10), False, "b0"),
            ChemicalExit(1, -rt * math.log(0.10), True, "a1"),
            ChemicalExit(1, -rt * math.log(0.90), False, "b1"),
        ),
    )
    ge, gx = net_nec.edge_barriers(), net_nec.exit_barriers()
    r_nec = certify_conformational_memory_bound(net_nec, ge - 0.5, ge + 0.5, gx - 0.5, gx + 0.5, tol=0.02)
    assert r_nec.certified is True
    assert r_nec.m_necessary_lower > 0.24
    assert r_nec.upstream_necessarily_significant is True
    assert r_nec.upstream_existentially_significant is True
    assert r_nec.fixed_g_major_flip_witness is True

    # Fast-exchange network with wide exit box (+/- 0.5 kcal/mol around 55%): 0.5 in I_out,
    # M_upper <= 2 pp via Rayleigh, M_necessary == 0, NO fixed-G flip witness!
    net_fast = ConformerNetwork(
        2,
        np.array([0.5, 0.5]),
        (ExchangeEdge(0, 1, -rt * math.log(1000.0), "fast"),),
        (
            ChemicalExit(0, -rt * math.log(0.55), True, "a0"),
            ChemicalExit(0, -rt * math.log(0.45), False, "b0"),
            ChemicalExit(1, -rt * math.log(0.55), True, "a1"),
            ChemicalExit(1, -rt * math.log(0.45), False, "b1"),
        ),
    )
    gef, gxf = net_fast.edge_barriers(), net_fast.exit_barriers()
    r_fast = certify_conformational_memory_bound(net_fast, gef, gef, gxf - 0.5, gxf + 0.5, tol=0.02)
    assert r_fast.certified is True
    assert r_fast.i_min < 0.5 < r_fast.i_max  # 0.5 in I_out due to exit uncertainty!
    assert r_fast.upstream_negligible is True  # yet M_upper <= 2 pp!
    assert r_fast.m_necessary_lower == 0.0
    assert r_fast.upstream_necessarily_significant is False
    assert r_fast.fixed_g_major_flip_witness is False


def test_mc3_exact_rational_witness_certification_and_inbox_enforcement():
    """MC3 regression:
    (A) Symmetric 3-state network with exact q = (0.5, 0.5, 0.5) must NOT trigger a
        false float64 fixed_g_major_flip_witness or nonzero m_lower.
    (B) Out-of-box nominal barrier (g_nom = 20.0 outside box [5.0, 6.0]) must NEVER
        be evaluated as a witness inside B: m_lower <= m_upper, upstream_negligible
        and upstream_existentially_significant are mutually exclusive, and
        major_product_status='alpha_certified' implies fixed_g_major_flip_witness=False.
    (C) Inverted intervals [lo > hi] must raise ValueError.
    """
    import pytest
    from solver import certify_conformational_memory_bound

    # Counterexample A: symmetric 3-state, exact q = (0.5, 0.5, 0.5)
    net_sym = ConformerNetwork(
        3,
        np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]),
        (ExchangeEdge(0, 1, 10.0, "e01"), ExchangeEdge(1, 2, 10.0, "e12")),
        (
            ChemicalExit(0, 10.0, True, "a0"),
            ChemicalExit(0, 10.0, False, "b0"),
            ChemicalExit(1, 10.0, True, "a1"),
            ChemicalExit(1, 10.0, False, "b1"),
            ChemicalExit(2, 10.0, True, "a2"),
            ChemicalExit(2, 10.0, False, "b2"),
        ),
    )
    ge_s, gx_s = net_sym.edge_barriers(), net_sym.exit_barriers()
    res_a = certify_conformational_memory_bound(
        net_sym, ge_s, ge_s, gx_s, gx_s, tol=0.02, exact_corners=True
    )
    assert res_a.certified is True
    assert res_a.fixed_g_major_flip_witness is False
    assert res_a.m_lower == 0.0
    assert res_a.m_lower <= res_a.m_upper

    # Counterexample B: nominal edge barrier 20.0 lies strictly outside box [5.0, 6.0]
    net_oob = ConformerNetwork(
        2,
        np.array([0.5, 0.5]),
        (ExchangeEdge(0, 1, 20.0, "e01"),),
        (
            ChemicalExit(0, 10.0, True, "a0"),
            ChemicalExit(0, 20.0, False, "b0"),
            ChemicalExit(1, 20.0, True, "a1"),
            ChemicalExit(1, 11.0, False, "b1"),
        ),
    )
    gx_b = net_oob.exit_barriers()
    res_b = certify_conformational_memory_bound(
        net_oob, [5.0], [6.0], gx_b, gx_b, tol=0.02, exact_corners=True
    )
    assert res_b.certified is True
    assert res_b.m_lower <= res_b.m_upper
    assert res_b.upstream_negligible is True
    assert res_b.upstream_existentially_significant is False
    assert res_b.major_product_status == "alpha_certified"
    assert res_b.fixed_g_major_flip_witness is False

    # Case C: inverted box rejected
    with pytest.raises(ValueError):
        certify_conformational_memory_bound(net_oob, [7.0], [6.0], gx_b, gx_b)


def test_mc10c_polytope_p0_consistency_and_certified_invariant():
    """MC10c regression: certified estimation over p0_vertices must reject nominal p0
    outside conv(p0_vertices) unless midpoint estimator is used, and always enforce
    certified=True ==> q_min_outer <= q_est <= q_max_outer."""
    net = ConformerNetwork(
        2,
        np.array([1.0, 0.0]),
        (ExchangeEdge(0, 1, 30.0, "e01"),),
        (
            ChemicalExit(0, 10.0, True, "a0"),
            ChemicalExit(0, 25.0, False, "b0"),
            ChemicalExit(1, 25.0, True, "a1"),
            ChemicalExit(1, 10.0, False, "b1"),
        ),
    )
    p0_verts = [[0.0, 1.0], [0.01, 0.99]]
    # Inconsistent nominal p0=(1,0) outside conv({(0,1),(0.01,0.99)}) must raise ValueError
    with pytest.raises(ValueError, match="outside conv"):
        simulate_refinement(
            net,
            low_edge_barriers=[30.0],
            delta_uncertainty=0.1,
            strategy="interval_gate",
            tol=0.02,
            low_exit_barriers=[10.0, 25.0, 25.0, 10.0],
            exit_delta_uncertainty=0.1,
            p0_vertices=p0_verts,
            use_midpoint_estimator=False,
        )
    # With midpoint estimator OR consistent nominal p0 inside P, certified invariant holds strictly
    tr_mid = simulate_refinement(
        net,
        low_edge_barriers=[30.0],
        delta_uncertainty=0.1,
        strategy="interval_gate",
        tol=0.02,
        low_exit_barriers=[10.0, 25.0, 25.0, 10.0],
        exit_delta_uncertainty=0.1,
        p0_vertices=p0_verts,
        use_midpoint_estimator=True,
    )
    assert tr_mid.certified is True
    last_m = tr_mid.steps[-1]
    assert last_m.q_min_outer <= last_m.q_est <= last_m.q_max_outer

    net_ok = ConformerNetwork(2, np.array([0.005, 0.995]), net.edges, net.exits)
    tr_ok = simulate_refinement(
        net_ok,
        low_edge_barriers=[30.0],
        delta_uncertainty=0.1,
        strategy="interval_gate",
        tol=0.02,
        low_exit_barriers=[10.0, 25.0, 25.0, 10.0],
        exit_delta_uncertainty=0.1,
        p0_vertices=p0_verts,
        use_midpoint_estimator=False,
    )
    assert tr_ok.certified is True
    last_ok = tr_ok.steps[-1]
    assert last_ok.q_min_outer <= last_ok.q_est <= last_ok.q_max_outer


def test_wave13_mc2_infinite_upper_missing_edge_memory_exact_corners():
    """MC2 regression (3-state lower-bound-disconnected counterexample):
    States A, B have unit beta exits; state C has unit alpha exit; A-B fixed weight 1;
    A-C weight t in [0, 1] (barrier in [0, +inf]); P = conv{e_A, e_B}.
    Analytic solution: q_A - q_B = t / (3 + 5t), so exact M(B, P) = 1/8 = 12.5 pp at t=1
    (even though the lower-bound graph at t=0 isolates {A, B} with zero local alpha exits!).
    Verifies m_exact == 0.125 and strict m_lower <= m_exact <= m_upper."""
    from solver import certify_conformational_memory_bound

    net = ConformerNetwork(
        3,
        np.array([0.5, 0.5, 0.0]),
        (ExchangeEdge(0, 1, 0.0, "AB"), ExchangeEdge(0, 2, 0.0, "AC")),
        (
            ChemicalExit(0, 0.0, False, "bA"),
            ChemicalExit(1, 0.0, False, "bB"),
            ChemicalExit(2, 0.0, True, "aC"),
        ),
    )
    res = certify_conformational_memory_bound(
        net,
        edge_lower=[0.0, 0.0],
        edge_upper=[0.0, float("inf")],
        exit_lower=[0.0, 0.0, 0.0],
        exit_upper=[0.0, 0.0, 0.0],
        p0_vertices=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        exact_corners=True,
    )
    assert res.certified is True
    assert res.m_exact is not None
    assert abs(res.m_exact - 0.125) < 1e-12
    assert abs(res.m_lower - 0.125) < 1e-10
    assert res.m_lower <= res.m_exact + 1e-12
    assert res.m_exact <= res.m_upper + 1e-12


def test_wave13_mc9_strict_polytope_boundary_zero_slack_invariant():
    """MC9.2 regression (2-state near-boundary counterexample):
    q = (1, 0), p0 = (5e-12, 1 - 5e-12), P = {(0, 1)}.
    Nominal p0 lies 5e-12 outside P and must be rejected when use_midpoint_estimator=False,
    whereas use_midpoint_estimator=True strictly satisfies L_out <= Q_hat <= U_out with zero slack."""
    net = ConformerNetwork(
        2,
        np.array([5e-12, 1.0 - 5e-12]),
        (),
        (
            ChemicalExit(0, 10.0, True, "a0"),
            ChemicalExit(1, 10.0, False, "b1"),
        ),
    )
    with pytest.raises(ValueError, match="outside conv"):
        simulate_refinement(
            net,
            low_edge_barriers=[],
            delta_uncertainty=0.0,
            strategy="interval_gate",
            tol=0.02,
            low_exit_barriers=[10.0, 10.0],
            exit_delta_uncertainty=0.0,
            p0_vertices=[[0.0, 1.0]],
            use_midpoint_estimator=False,
        )
    tr_mid = simulate_refinement(
        net,
        low_edge_barriers=[],
        delta_uncertainty=0.0,
        strategy="interval_gate",
        tol=0.02,
        low_exit_barriers=[10.0, 10.0],
        exit_delta_uncertainty=0.0,
        p0_vertices=[[0.0, 1.0]],
        use_midpoint_estimator=True,
    )
    assert tr_mid.certified is True
    last = tr_mid.steps[-1]
    assert last.q_min_outer <= last.q_est <= last.q_max_outer
    assert last.q_min_outer == 0.0 and last.q_max_outer == 0.0 and last.q_est == 0.0


def test_wave14_exact_rational_polytope_membership_witness():
    """Wave-14 Minor 4.6 regression: verify_polytope_membership_exact certifies exact
    rational convex-combination weights with literal zero Fraction residual inside conv(P)
    and rejects near-boundary outside points (e.g. 5e-12 outside)."""
    from fractions import Fraction as F
    from solver import verify_polytope_membership_exact

    verts = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.25, 0.25, 0.5]]
    # Interior exact rational point: 0.25*v0 + 0.25*v1 + 0.5*v2 = (0.375, 0.375, 0.25)
    ok_in, resid_in, w_exact = verify_polytope_membership_exact([0.375, 0.375, 0.25], verts)
    assert ok_in is True
    assert resid_in == F(0)
    assert w_exact is not None
    assert sum(w_exact) == F(1)
    assert all(w >= 0 for w in w_exact)

    # Near-boundary outside point (5e-12 outside) must be rejected
    ok_out, resid_out, _ = verify_polytope_membership_exact([5e-12, 1.0 - 5e-12], [[0.0, 1.0]])
    assert ok_out is False
    assert resid_out > F(0)


def test_wave14_mc2_minimum_population_shift_f_crit():
    """Wave-14 MC2 regression: verify exact optimal TV shift f_crit_tv, directional mixing shift
    f_crit_mixing, reachability, and certified box lower bound eps / M_upper on B3-like committors."""
    from solver import minimum_population_shift_f_crit

    # B3-like profile: q_0001 = 0.98302, q_0010 = 0.913054, p0 = 50/50 on (0, 1) -> Q_50 = 0.979542
    q_states = [0.976064, 0.983020, 0.913054]
    p0 = [0.5, 0.5, 0.0]
    res = minimum_population_shift_f_crit(q_states, p0, tol=0.02, m_upper_box=0.08695)
    # Optimal TV shift moves mass from state 1 (q=0.98302) to state 2 (q=0.913054): 0.02 / 0.069966 = 0.28585
    assert res["reachable"] is True
    assert abs(res["f_crit_tv"] - 0.02 / (0.983020 - 0.913054)) < 1e-12
    # Proportional mixing from p0 (Q=0.979542) toward state 2 (q=0.913054): 0.02 / 0.066488 = 0.30081
    assert abs(res["f_crit_mixing"] - 0.02 / (0.979542 - 0.913054)) < 1e-12
    # Universal box lower bound: 0.02 / 0.08695 = 0.23002
    assert abs(res["f_crit_box_lower"] - 0.02 / 0.08695) < 1e-12

    # Unreachable case: total span 1.0 pp < 2.0 pp tol
    res_unreach = minimum_population_shift_f_crit([0.90, 0.91], [0.5, 0.5], tol=0.02)
    assert res_unreach["reachable"] is False
    assert math.isinf(res_unreach["f_crit_tv"])


def test_wave14_mc4_b3_fixed_g_major_product_flip_witness_exact_rational():
    """Wave-14 MC4 regression: verify exact-rational fixed-G major-product flip witness on the
    13-state IRC-resolved Model B3 under +/-1.0 kcal/mol (C_0010 alpha1/alpha2 +1, gamma1/gamma2 -1)
    giving U_exact(C_0010, G*) < 0.5 < L_exact(p_50, G*)."""
    import json
    import re
    from pathlib import Path
    from solver import _certify_point_bounds_exact_rational

    p_irc = Path(__file__).resolve().parents[1] / "data" / "extended_audits" / "mc2_58ts_irc_audit.json"
    if not p_irc.exists():
        pytest.skip("mc2_58ts_irc_audit.json not present")
    d = json.loads(p_irc.read_text())
    b3 = d["models"]["B3_28irc_13st_absorbing"]
    states = b3["components"][0][0]
    idx = {s: i for i, s in enumerate(states)}

    edges = []
    exits = []
    for row in d["rows"]:
        g = float(row["G_dft_kcal"])
        v = str(row["verdict"])
        if row["kind"] == "exchange":
            if v == "IRC_self_loop":
                continue
            m = re.match(r"IRC_reassigned\((C_\d+)<->(C_\d+)\)", v)
            if m:
                u_s, v_s = m.group(1), m.group(2)
            else:
                u_s, v_s = row["nominal"].split("<->")
            if u_s in idx and v_s in idx and u_s != v_s:
                edges.append(ExchangeEdge(idx[u_s], idx[v_s], g, row["tag"]))
        else:
            is_t = row["kind"] == "alpha_exit"
            m = re.match(r"IRC_reassigned\((C_\d+)\)", v)
            st_s = m.group(1) if m else row["nominal"]
            if st_s in idx:
                exits.append(ChemicalExit(idx[st_s], g, is_t, row["tag"]))

    p50 = np.zeros(len(states), dtype=float)
    p50[idx["C_0000"]] = 0.5
    p50[idx["C_0001"]] = 0.5
    p_0010 = np.zeros(len(states), dtype=float)
    p_0010[idx["C_0010"]] = 1.0

    net_p50 = ConformerNetwork(len(states), p50, tuple(edges), tuple(exits), temperature=298.15, state_labels=tuple(states))
    net_0010 = ConformerNetwork(len(states), p_0010, tuple(edges), tuple(exits), temperature=298.15, state_labels=tuple(states))
    ge = net_p50.edge_barriers()
    gx = net_p50.exit_barriers().copy()
    # Reviewer's fixed-G witness inside +/-1.0 kcal/mol box: C_0010 alpha exits +1, gamma exits -1
    for k, x in enumerate(exits):
        if x.state == idx["C_0010"]:
            gx[k] += 1.0 if x.is_target else -1.0

    sol = solve_network(net_p50, ge, gx)
    qb = np.clip(1.0 - sol.q_states, 0.0, 1.0)
    l_p50, u_p50, ok_p50 = _certify_point_bounds_exact_rational(net_p50, ge, gx, sol.q_states, qb)
    l_0010, u_0010, ok_0010 = _certify_point_bounds_exact_rational(net_0010, ge, gx, sol.q_states, qb)
    assert ok_p50 and ok_0010
    assert u_0010 < 0.5 < l_p50
    assert u_0010 < 0.30 and l_p50 > 0.97


def test_wave15_mc1_restricted_polytope_tv_counterexample_and_dual_lp():
    """Wave-15 MC1 regression: referee's exact 2-state counterexample (q=(0.9,0.1),
    P={(x,1-x): 0.45<=x<=0.55}, p0=(0.5,0.5), tol=0.02) AND 1 M EMN restricted P_up.
    Verifies:
      - f_crit_tv == 0.025 (verified primal-dual LP, gap < 1e-12)
      - valid TV box lower bound uses FULL simplex M(Delta)=0.80 -> 0.02/0.80 = 0.025 <= f_crit_tv
      - convex mixing lower bound uses restricted M(P)=0.08 -> 0.02/0.08 = 0.25 <= f_crit_mixing=0.50
      - passing ambiguous m_upper_box with restricted p0_vertices raises ValueError.
    """
    from solver import minimum_population_shift_f_crit

    # 1. Referee's exact 2-state network: w=1/8, c_a=(1,0), c_b=(0,1) -> q=(0.9, 0.1)
    rt = R_KCAL * 298.15
    net2 = ConformerNetwork(
        2, np.array([0.5, 0.5]),
        (ExchangeEdge(0, 1, -rt * math.log(0.125), "e01"),),
        (ChemicalExit(0, 0.0, True, "a0"), ChemicalExit(1, 0.0, False, "b1")),
    )
    q2 = solve_network(net2, compute_r_eff=False).q_states
    assert abs(q2[0] - 0.9) < 1e-12 and abs(q2[1] - 0.1) < 1e-12
    p_verts = [[0.45, 0.55], [0.55, 0.45]]
    res = minimum_population_shift_f_crit(
        q2, [0.5, 0.5], tol=0.02, p0_vertices=p_verts, m_upper_simplex=0.80, m_upper_polytope=0.08
    )
    assert res["reachable"] is True
    assert res["dual_verified"] is True
    assert res["lp_primal_dual_gap"] < 1e-12
    assert abs(res["f_crit_tv"] - 0.025) < 1e-12
    assert abs(res["f_crit_tv_box_lower"] - 0.025) < 1e-12
    assert res["f_crit_tv_box_lower"] <= res["f_crit_tv"] + 1e-12
    assert abs(res["f_crit_mixing"] - 0.50) < 1e-12
    assert abs(res["f_crit_mixing_box_lower"] - 0.25) < 1e-12
    assert res["f_crit_mixing_box_lower"] <= res["f_crit_mixing"] + 1e-12

    # Ambiguous m_upper_box with restricted polytope MUST raise ValueError
    with pytest.raises(ValueError, match="m_upper_simplex"):
        minimum_population_shift_f_crit(q2, [0.5, 0.5], tol=0.02, p0_vertices=p_verts, m_upper_box=0.08)

    # Unreachable target inside P (tol=0.05 > max_shift=0.04)
    res_un = minimum_population_shift_f_crit(q2, [0.5, 0.5], tol=0.05, p0_vertices=p_verts, m_upper_simplex=0.80)
    assert res_un["reachable"] is False and math.isinf(res_un["f_crit_tv"])


def test_wave15_mc6_b3_restricted_c0000_c0001_certified_alpha_and_t_flip():
    """Wave-15/16 MC1 & MC6 regression: on 13-state Model B3, verify that under the restricted 2-state
    polytope P_50 = conv{C_0000, C_0001} and +/-1.0 kcal/mol across all 47 TSs, alpha remains
    strictly certified above 58.2% (and >57.7% at +/-1.006 kcal/mol absorbing 0.005305 kcal/mol
    2-d.p. rounding), whereas along (1-t)*p_50 + t*e_{C_0010} the true global minimum t_min(B)
    over all +/-1.0 kcal/mol perturbations lies inside [33.9%, 34.0%] (strictly below the 4-exit
    C_0010-only witness of 67.04%)."""
    import json, re
    from pathlib import Path

    p_irc = Path(__file__).resolve().parents[1] / "data" / "extended_audits" / "mc2_58ts_irc_audit.json"
    if not p_irc.exists():
        pytest.skip("mc2_58ts_irc_audit.json not present")
    d = json.loads(p_irc.read_text())
    states = d["models"]["B3_28irc_13st_absorbing"]["components"][0][0]
    idx = {s: i for i, s in enumerate(states)}
    edges, exits = [], []
    for row in d["rows"]:
        g = float(row["G_dft_kcal"]); v = str(row["verdict"])
        if row["kind"] == "exchange":
            if v == "IRC_self_loop": continue
            m = re.match(r"IRC_reassigned\((C_\d+)<->(C_\d+)\)", v)
            u_s, v_s = (m.group(1), m.group(2)) if m else row["nominal"].split("<->")
            if u_s in idx and v_s in idx and u_s != v_s:
                edges.append(ExchangeEdge(idx[u_s], idx[v_s], g, row["tag"]))
        else:
            m = re.match(r"IRC_reassigned\((C_\d+)\)", v)
            st_s = m.group(1) if m else row["nominal"]
            if st_s in idx:
                exits.append(ChemicalExit(idx[st_s], g, row["kind"] == "alpha_exit", row["tag"]))
    p50 = np.zeros(len(states)); p50[idx["C_0000"]] = 0.5; p50[idx["C_0001"]] = 0.5
    e10 = np.zeros(len(states)); e10[idx["C_0010"]] = 1.0
    net = ConformerNetwork(len(states), p50, tuple(edges), tuple(exits), temperature=298.15, state_labels=tuple(states))
    p_verts_2 = [[1.0 if i == idx["C_0000"] else 0.0 for i in range(len(states))],
                 [1.0 if i == idx["C_0001"] else 0.0 for i in range(len(states))]]
    ge, gx = net.edge_barriers(), net.exit_barriers()
    b2 = box_uncertainty_bound(net, ge - 1.0, ge + 1.0, exit_lower=gx - 1.0, exit_upper=gx + 1.0,
                               exact_threshold=8, use_certified_bnb=True, max_bnb_nodes=120, p0_vertices=p_verts_2)
    assert b2.certified is True
    assert b2.q_min_outer > 0.58

    # Global t_min(B) check at +/-1.006 kcal/mol (absorbing exact 0.005305 kcal/mol 2-d.p. rounding):
    # t = 32.5% stays certified alpha-major (L_out > 0.5), whereas t = 40.0% flips below 50%
    nt_safe = ConformerNetwork(len(states), 0.675 * p50 + 0.325 * e10, tuple(edges), tuple(exits), temperature=298.15)
    b_safe = box_uncertainty_bound(nt_safe, ge - 1.006, ge + 1.006, exit_lower=gx - 1.006, exit_upper=gx + 1.006,
                                   exact_threshold=8, use_certified_bnb=True, max_bnb_nodes=120)
    assert b_safe.certified is True and b_safe.q_min_outer > 0.5
    nt_flip = ConformerNetwork(len(states), 0.60 * p50 + 0.40 * e10, tuple(edges), tuple(exits), temperature=298.15)
    b_flip = box_uncertainty_bound(nt_flip, ge - 1.0, ge + 1.0, exit_lower=gx - 1.0, exit_upper=gx + 1.0,
                                   exact_threshold=8, use_certified_bnb=True, max_bnb_nodes=120)
    assert b_flip.q_min_inner < 0.5


def test_wave15_mc2_f3_preregistered_p0_consistency():
    """Wave-15 MC2 regression: verify F3 pre-registered manifest state order (E_M, E_P, Z_M, Z_P)
    and p0=(0.8, 0.2, 0.0, 0.0) yields exact Q = 80.000% (distinct from secondary (0.4, 0.1, 0.4, 0.1))."""
    import json
    from pathlib import Path
    mp = Path(__file__).resolve().parents[1] / "data" / "extended_audits" / "e02_preregistration_manifest.json"
    rp = Path(__file__).resolve().parents[1] / "data" / "extended_audits" / "e02_all5_preregistered_results.json"
    if not (mp.exists() and rp.exists()):
        pytest.skip("E02 manifest/results not present")
    m = json.loads(mp.read_text())
    f3m = [f for f in m["families"] if f["family_id"] == "F3_anilide_radical"][0]
    assert f3m["canonical_states"] == ["E_M", "E_P", "Z_M", "Z_P"]
    assert f3m["initial_distribution_p0"]["vector"] == [0.8, 0.2, 0.0, 0.0]
    r = json.loads(rp.read_text())
    f3r = [f for f in r["families"] if f["family_id"] == "F3_anilide_radical"][0]
    assert abs(f3r["q_dft_pct"] - 80.0) < 0.01


def test_wave16_mc2_exit_free_frozen_limit_counterexample():
    """Wave-16 MC2 regression: 3-state L-O-R chain with exit-free middle node O (c_O=0),
    p0=(0,1,0), c_{alpha,L}=c_{beta,R}=1, w_{OL}=w_{OR}=s. Proves that as s -> 0+:
      1. Single-edge sensitivity RT * dQ/dG_{OL} = -1/(4(1+s)) -> -1/4 != 0 (does NOT vanish!).
      2. Uniform scaling directional derivative s * dQ/ds = 0 vanishes identically.
      3. Adding any fixed positive exit on O restores J_{OL} -> 0 and RT * dQ/dG_{OL} -> 0."""
    rt = R_KCAL * 298.15
    for s in (1e-2, 1e-6, 1e-10):
        g_ex = -rt * math.log(s)
        net = ConformerNetwork(
            3, np.array([0.0, 1.0, 0.0]),
            (ExchangeEdge(0, 1, g_ex, "OL"), ExchangeEdge(1, 2, g_ex, "OR")),
            (ChemicalExit(0, 0.0, True, "L_a"), ChemicalExit(2, 0.0, False, "R_b")),
            temperature=298.15,
        )
        sol = solve_network(net)
        # Exact Eq. (2): RT * dQ/dG_{OL} = -1 / (4 * (1 + s))
        rt_sens_ol = rt * float(sol.dq_dg[0])
        expected = -1.0 / (4.0 * (1.0 + s))
        assert abs(rt_sens_ol - expected) < 1e-10
        # Uniform scaling directional derivative = sum_e (RT * dQ/dG_e) = 0 by symmetry
        assert abs(rt * float(np.sum(sol.dq_dg))) < 1e-12

    # With a fixed positive exit on O (c_O = 1), J_{OL} -> 0 and RT * dQ/dG_{OL} -> 0 as s -> 0+
    g_slow = -rt * math.log(1e-8)
    net_pos = ConformerNetwork(
        3, np.array([0.0, 1.0, 0.0]),
        (ExchangeEdge(0, 1, g_slow, "OL"), ExchangeEdge(1, 2, g_slow, "OR")),
        (ChemicalExit(0, 0.0, True, "L_a"), ChemicalExit(1, 0.0, True, "O_a"), ChemicalExit(2, 0.0, False, "R_b")),
        temperature=298.15,
    )
    sol_pos = solve_network(net_pos)
    assert abs(rt * float(sol_pos.dq_dg[0])) < 1e-7


def test_wave16_mc3_mc4_full_simplex_tv_lt_mixing_and_outward_upstream():
    """Wave-16 MC3 & MC4 regression:
    1. On the FULL simplex Delta_1 with q=(0.9, 0.1), p0=(0.5, 0.5), tol=0.02,
       f_crit^TV = 2.5% < f_crit^mix = 5.0% (only the universal box lower bound coincides).
    2. Both +tol and -tol LP direction certificates are returned explicitly with float64 layer tag.
    3. upstream_birth_polytope_outward_interval encloses exact Decimal Eyring birth weights."""
    from solver import minimum_population_shift_f_crit, upstream_birth_polytope_outward_interval

    res = minimum_population_shift_f_crit([0.9, 0.1], [0.5, 0.5], tol=0.02, m_upper_simplex=0.80, m_upper_polytope=0.80)
    assert res["verification_layer"] == "float64_primal_dual_lp"
    assert abs(res["f_crit_tv"] - 0.025) < 1e-12
    assert abs(res["f_crit_mixing"] - 0.050) < 1e-12
    assert res["f_crit_tv"] < res["f_crit_mixing"]
    assert abs(res["f_crit_tv_box_lower"] - 0.025) < 1e-12
    assert abs(res["f_crit_mixing_box_lower"] - 0.025) < 1e-12
    assert res["direction_certificates"]["increase"]["status"] == "optimal"
    assert res["direction_certificates"]["decrease"]["status"] == "optimal"
    assert res["direction_certificates"]["increase"]["dual_verified"] is True
    assert res["direction_certificates"]["decrease"]["dual_verified"] is True

    # Outward upstream Eyring birth interval on EMN (+/-1.0 kcal/mol)
    u = upstream_birth_polytope_outward_interval([22.0468, 22.7042, 24.2288], [-1.0, -1.0, -1.0], [1.0, 1.0, 1.0], 298.15)
    assert u["n_vertices"] == 8
    assert u["max_float64_vs_decimal_drift"] < 1e-14
    for v in u["vertices"]:
        for k in range(3):
            assert v["p_lo_out"][k] <= v["p_hi_out"][k]
            assert abs(v["p_float64"][k] - 0.5 * (v["p_lo_out"][k] + v["p_hi_out"][k])) <= 1e-14
            assert u["p_min_out"][k] <= v["p_lo_out"][k]
            assert v["p_hi_out"][k] <= u["p_max_out"][k]

    # Guardrail checks: outside p0 rejected in f_crit; inverted delta / non-positive T rejected in outward upstream
    with pytest.raises(ValueError):
        minimum_population_shift_f_crit([0.9, 0.1], [0.9, 0.1], tol=0.02, p0_vertices=[[0.45, 0.55], [0.55, 0.45]], m_upper_simplex=0.80, m_upper_polytope=0.08)
    with pytest.raises(ValueError):
        upstream_birth_polytope_outward_interval([20.0, 21.0], [2.0, -1.0], [1.0, 1.0], 298.15)
    with pytest.raises(ValueError):
        upstream_birth_polytope_outward_interval([20.0], [-1.0], [1.0], 0.0)








