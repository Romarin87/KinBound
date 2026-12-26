"""Independent Pure-Fraction Exact Rational & Taylor-Interval Cross-Verifier (MC3, MC9, MC11).

The reference mathematical kernel (`independent_exp_interval_fraction`, `exact_exp_fraction`,
`solve_exact_fraction_network`) uses strictly Python stdlib `fractions.Fraction` with ZERO
imports from `solver.py`, ZERO `Decimal.exp()` calls, and ZERO NumPy float64 linear solves:
  1. Pure-Fraction argument-halving Taylor-series interval arithmetic for exp(x) with a
     proven Lagrange remainder bound (completely independent of Decimal.exp() and IEEE 754).
  2. High-precision (60-digit Taylor-midpoint rational) exact Fraction Gaussian elimination at
     every vertex of 25 test networks (576 vertices).
The comparison harness (`verify_solver_outward_exp_against_taylor`, `run_verification_suite`)
imports `solver.py` solely to cross-check solver outputs against this independent reference:
verifying BOTH that `solver._outward_exp_bounds` encloses the full Taylor interval [lo, hi]
and that `solver.box_uncertainty_bound` encloses all 576 60-digit rational vertex solutions
with zero inward gaps.
"""
from __future__ import annotations

import json
import math
import sys
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

R_KCAL = 0.00198720425864083


def independent_exp_interval_fraction(x: Fraction, n_terms: int = 36) -> tuple[Fraction, Fraction]:
    """Rigorous pure-Fraction interval [lo, hi] enclosing exp(x) with ZERO Decimal/float64 exp.

    Uses exact halving x = r * 2^m with |r| <= 1/4, then Taylor polynomial sum_{k=0}^N r^k/k!
    with proven Lagrange remainder |R_N| <= 2 * |r|^{N+1} / (N+1)! (since e^{1/4} < 2),
    followed by exact rational interval squaring m times (and exact reciprocal for x < 0).
    """
    zero = Fraction(0)
    one = Fraction(1)
    if x == zero:
        return one, one
    neg = x < zero
    ax = -x if neg else x
    # Halve until r <= 1/4
    m = 0
    r = ax
    quarter = Fraction(1, 4)
    while r > quarter:
        r /= 2
        m += 1
    # Evaluate Taylor sum in exact Fraction for r >= 0
    s = one
    term = one
    for k in range(1, n_terms + 1):
        term = term * r / k
        s += term
    # Proven remainder for 0 <= r <= 1/4: 0 <= exp(r) - s <= 2 * r^{N+1} / (N+1)!
    rem = 2 * term * r / (n_terms + 1)
    BASE = 10**90

    def _floor_f(f: Fraction) -> Fraction:
        return Fraction((f.numerator * BASE) // f.denominator, BASE)

    def _ceil_f(f: Fraction) -> Fraction:
        return Fraction((f.numerator * BASE + f.denominator - 1) // f.denominator, BASE)

    lo, hi = _floor_f(s), _ceil_f(s + rem)
    for _ in range(m):
        lo = _floor_f(lo * lo)
        hi = _ceil_f(hi * hi)
    if neg:
        return _floor_f(one / hi), _ceil_f(one / lo)
    return lo, hi


def exact_exp_fraction(g: float, g_ref: float, rt: float, deg: float) -> Fraction:
    """Midpoint of independent pure-Fraction Taylor interval for deg * exp(-(g - g_ref) / rt)."""
    if not math.isfinite(g):
        return Fraction(0)
    x = -(Fraction(float(g)) - Fraction(float(g_ref))) / Fraction(float(rt))
    lo, hi = independent_exp_interval_fraction(x, n_terms=48)
    # Round midpoint to 10^-60 rational so Gaussian elimination stays fast while accurate to 60 digits
    B60 = 10**60
    mid = Fraction(float(deg)) * (lo + hi) / 2
    return Fraction((mid.numerator * B60) // mid.denominator, B60)


def verify_solver_outward_exp_against_taylor() -> dict:
    """Independently audit solver._outward_exp_bounds against pure-Fraction Taylor intervals."""
    import solver as kb
    rt = R_KCAL * 298.15
    test_points = [
        (0.0, 0.0, 1.0),
        (1.0, 0.0, 1.0),
        (15.75, 10.0, 1.0),
        (41.1454, 1.6729, 1.0),
        (10.0, 41.1454, 2.0),
        (25.0, 5.0, 0.5),
        (-3.5, 12.2, 3.0),
    ]
    exp_failures = 0
    for g, g_ref, deg in test_points:
        _, _, w_lo_s, w_hi_s, uf = kb._outward_exp_bounds(g, g_ref, rt, deg)
        assert not uf
        x = -(Fraction(float(g)) - Fraction(float(g_ref))) / Fraction(float(rt))
        t_lo, t_hi = independent_exp_interval_fraction(x, n_terms=48)
        t_lo *= Fraction(float(deg))
        t_hi *= Fraction(float(deg))
        # Solver's outward [w_lo_s, w_hi_s] MUST enclose the entire Taylor interval [t_lo, t_hi]!
        if not (w_lo_s <= t_lo and t_hi <= w_hi_s):
            exp_failures += 1
    return {"n_exp_points_checked": len(test_points), "outward_exp_enclosure_failures": exp_failures}


def solve_exact_fraction_network(
    n_states: int,
    p0: list[float],
    edges: list[tuple[int, int, float, float]],  # (u, v, g_ts, deg)
    exits: list[tuple[int, float, bool, float]],  # (state, g_ts, is_target, deg)
    temperature: float = 298.15,
) -> Fraction:
    """Exact arbitrary-precision rational Gaussian elimination of (L(w) + D_c) q = c_alpha."""
    rt = R_KCAL * temperature
    finite_gs = [g for _, _, g, _ in edges if math.isfinite(g)] + [g for _, g, _, _ in exits if math.isfinite(g)]
    g_ref = min(finite_gs)
    zero = Fraction(0)

    M = [[zero for _ in range(n_states)] for _ in range(n_states)]
    rhs = [zero for _ in range(n_states)]
    for u, v, g, deg in edges:
        w = exact_exp_fraction(g, g_ref, rt, deg)
        if w > zero:
            M[u][u] += w
            M[v][v] += w
            M[u][v] -= w
            M[v][u] -= w
    for s, g, is_t, deg in exits:
        c = exact_exp_fraction(g, g_ref, rt, deg)
        M[s][s] += c
        if is_t:
            rhs[s] += c

    # Exact Fraction Gaussian elimination with partial pivoting
    A = [M[i][:] + [rhs[i]] for i in range(n_states)]
    for col in range(n_states):
        piv = max(range(col, n_states), key=lambda r: abs(A[r][col]))
        if A[piv][col] == zero:
            raise ZeroDivisionError("Singular exact rational Laplacian")
        if piv != col:
            A[col], A[piv] = A[piv], A[col]
        pv = A[col][col]
        for r in range(col + 1, n_states):
            fac = A[r][col] / pv
            if fac != zero:
                for c_idx in range(col, n_states + 1):
                    A[r][c_idx] -= fac * A[col][c_idx]
    q = [zero] * n_states
    for i in range(n_states - 1, -1, -1):
        s_val = A[i][n_states]
        for j in range(i + 1, n_states):
            s_val -= A[i][j] * q[j]
        q[i] = s_val / A[i][i]

    return sum((Fraction(float(p0[i])) * q[i] for i in range(n_states)), zero)


def main() -> None:
    import numpy as np
    import solver as kb

    rng = np.random.default_rng(20261216)
    n_cases = 25
    total_vertices_checked = 0
    inward_gaps = 0
    max_gap_vs_exact = 0.0

    # Include stiff 3-state chain, rational 1/9 & 1/3 cases, referee 2-state counterexample,
    # and 22 random 4-6 state networks with 3-5 uncertain edges + uncertain exits!
    test_specs = []
    # 1. Referee 2-state counterexample
    rt = R_KCAL * 298.15
    test_specs.append((
        "referee_mc2_2state",
        2, [1.0, 0.0],
        [(0, 1, -rt * math.log(9.0), 0.0, 1.0)],
        [(0, -rt * math.log(0.001), -rt * math.log(0.001), True, 1.0), (1, 0.0, 0.0, False, 1.0)],
    ))
    # 2. Exact rational 1/9 case
    test_specs.append((
        "rational_1_9",
        2, [1.0, 0.0],
        [(0, 1, 0.0, 0.0, 2.0)],
        [(0, 0.0, 0.0, False, 4.0), (1, 0.0, 0.0, True, 1.0), (1, 0.0, 0.0, False, 1.0)],
    ))
    # 3. Stiff 3-state chain (21 kcal/mol span!)
    test_specs.append((
        "stiff_chain_21kcal",
        3, [1.0, 0.0, 0.0],
        [(0, 1, 4.5, 5.5, 1.0), (1, 2, 25.5, 26.5, 1.0)],
        [(1, 26.0, 26.0, True, 1.0), (2, 5.0, 5.0, False, 1.0)],
    ))
    # 4..25. 22 random 4-6 state networks with 3-5 edges + exit uncertainty
    for idx in range(n_cases - 3):
        n = int(rng.integers(4, 7))
        p0 = rng.dirichlet(np.ones(n)).tolist()
        m_e = int(rng.integers(n - 1, min(6, n + 2)))
        edges_s = []
        # Spanning chain so every state is connected
        for i in range(n - 1):
            g0 = float(rng.uniform(12.0, 24.0))
            d = float(rng.uniform(0.5, 2.5))
            edges_s.append((i, i + 1, g0 - d, g0 + d, 1.0))
        while len(edges_s) < m_e:
            u, v = sorted(rng.choice(n, size=2, replace=False).tolist())
            g0 = float(rng.uniform(12.0, 24.0))
            d = float(rng.uniform(0.5, 2.5))
            edges_s.append((u, v, g0 - d, g0 + d, 1.0))
        exits_s = []
        for s in range(n):
            if rng.random() < 0.7 or s in (0, n - 1):
                g0 = float(rng.uniform(14.0, 22.0))
                dx = float(rng.uniform(0.0, 1.2))
                exits_s.append((s, g0 - dx, g0 + dx, bool(s % 2 == 0), 1.0))
        test_specs.append((f"rand_{idx}", n, p0, edges_s, exits_s))

    for name, n, p0, edges_s, exits_s in test_specs:
        kb_edges = tuple(kb.ExchangeEdge(u, v, 0.5 * (gl + gh), f"e{k}", deg) for k, (u, v, gl, gh, deg) in enumerate(edges_s))
        kb_exits = tuple(kb.ChemicalExit(s, 0.5 * (gl + gh), is_t, f"x{r}", deg) for r, (s, gl, gh, is_t, deg) in enumerate(exits_s))
        net = kb.ConformerNetwork(n, np.array(p0, dtype=float), kb_edges, kb_exits)
        lo = [gl for _, _, gl, _, _ in edges_s]
        hi = [gh for _, _, _, gh, _ in edges_s]
        ex_lo = [gl for _, gl, _, _, _ in exits_s]
        ex_hi = [gh for _, _, gh, _, _ in exits_s]

        # Test BOTH exact all-vertex enum mode AND B&B+pinning mode!
        b_enum = kb.box_uncertainty_bound(net, lo, hi, exit_lower=ex_lo, exit_upper=ex_hi, exact_threshold=10)
        b_bnb = kb.box_uncertainty_bound(net, lo, hi, exit_lower=ex_lo, exit_upper=ex_hi, exact_threshold=0, pin_budget=0.002)
        assert b_enum.certified and b_bnb.certified, f"{name} failed certification"

        # Independent exact Fraction vertex enumeration (exits at monotone corners)
        m = len(edges_s)
        ex_at_max = [(s, gl if is_t else gh, is_t, deg) for s, gl, gh, is_t, deg in exits_s]
        ex_at_min = [(s, gh if is_t else gl, is_t, deg) for s, gl, gh, is_t, deg in exits_s]

        true_max_f = Fraction(-1)
        true_min_f = Fraction(2)
        for mask in range(1 << m):
            ed_v = [(u, v, gh if (mask >> k) & 1 else gl, deg) for k, (u, v, gl, gh, deg) in enumerate(edges_s)]
            q_hi_f = solve_exact_fraction_network(n, p0, ed_v, ex_at_max)
            q_lo_f = solve_exact_fraction_network(n, p0, ed_v, ex_at_min)
            if q_hi_f > true_max_f:
                true_max_f = q_hi_f
            if q_lo_f < true_min_f:
                true_min_f = q_lo_f
            total_vertices_checked += 1

        # STRICT EXACT FRACTION ENCLOSURE CHECK (ZERO TOLERANCE, NOT EVEN 1 ULP!)
        for mode_name, b in (("enum", b_enum), ("bnb_pin", b_bnb)):
            if Fraction(float(b.q_min_outer)) > true_min_f or Fraction(float(b.q_max_outer)) < true_max_f:
                inward_gaps += 1
                print(f"INWARD GAP on {name} ({mode_name})!")
            if mode_name == "enum":
                gap = max(float(Fraction(float(b.q_max_outer)) - true_max_f), float(true_min_f - Fraction(float(b.q_min_outer))))
                max_gap_vs_exact = max(max_gap_vs_exact, gap)

    exp_audit = verify_solver_outward_exp_against_taylor()
    out = {
        "n_networks_checked": len(test_specs),
        "total_vertices_solved_in_pure_fraction": total_vertices_checked,
        "inward_gaps_zero_ulp_tolerance": inward_gaps,
        "max_enum_outward_slack": max_gap_vs_exact,
        "independent_taylor_exp_audit": exp_audit,
        "status": "PASS" if (inward_gaps == 0 and exp_audit["outward_exp_enclosure_failures"] == 0) else "FAIL",
    }
    print(json.dumps(out, indent=2))
    (ROOT / "data" / "synthetic" / "independent_exact_rational_audit.json").write_text(json.dumps(out, indent=2) + "\n")
    assert inward_gaps == 0 and exp_audit["outward_exp_enclosure_failures"] == 0


if __name__ == "__main__":
    main()
