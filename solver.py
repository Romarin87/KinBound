"""Certified N-state conformer-exchange absorbing network solver and interval-gating engine.

Mathematical foundation:
  For an N-state reversible conformer-exchange graph E with shared undirected
  transition-state free energies G_e (kcal/mol) and irreversible chemical exits
  leading to target product alpha (weights c_{i,alpha}) and competing products
  (weights c_{i,beta}, total c_i = c_{i,alpha} + c_{i,beta}):

    1. Detailed-balance cancellation: dividing each backward absorption row i by
       nu * exp(G_i / RT) eliminates ground-state conformer energies G_i exactly
       (for a fixed initial distribution p_0, shared free-energy zero, shared
       forward/reverse exchange TSs, irreversible exits, and absorbing graph),
       yielding a symmetric M-matrix (grounded Laplacian) linear system:
           (L(w) + D_c) q = c_alpha,     q_alpha = p_0^T q
       where w_e = deg_e * exp(-(G_e - G_ref) / RT) and
       c_r = deg_r * exp(-(G_r - G_ref) / RT).

    2. Subtraction-free Grassmann-Taksar-Heyman (GTH) LDL^T factorization:
       Eliminating transient states using off-diagonal weights and nonnegative
       sink surpluses involves ONLY addition, multiplication, and division of
       nonnegative numbers—eliminating catastrophic cancellation even when
       Boltzmann conductances span 30+ orders of magnitude.

    3. Exact adjoint sensitivities & rank-1 Sherman-Morrison updates:
       - Exchange edge e = (i, j):
           dq_alpha / dG_e = (w_e / RT) * (lambda_i - lambda_j) * (q_i - q_j)
           delta q_alpha(w_e + dw) = -dw * (lambda_i - lambda_j) * (q_i - q_j) / (1 + dw * R_eff(e))
       - Chemical exit r at state i:
           dq_alpha / dG_r = -(c_r / RT) * lambda_i * (1 - q_i)   [target exit, <= 0]
           dq_alpha / dG_r = +(c_r / RT) * lambda_i * q_i         [competing exit, >= 0]

    4. Vertex Extremality Theorem & Certified LP Branch-and-Bound:
       - Because q_alpha is monotonic in every exchange barrier G_e individually
         and globally monotonic in every chemical exit barrier G_r, over any
         absorbing uncertainty box B = prod_e [L_e, U_e] x prod_r [L_r, U_r],
         global extrema are attained at vertices of B (with exits fixed at
         (c_alpha^U, c_beta^L) for max and (c_alpha^L, c_beta^U) for min).
       - For any partial vertex assignment, the robust-MDP linear program
           min p_0^T u  s.t.  u in [0, 1]^N,
           c_{alpha,i}^U (1 - u_i) - c_{beta,i}^L u_i
             + sum_{e=(i,j)} max{w_e^L (u_j - u_i), w_e^U (u_j - u_i)} <= 0
         yields a mathematically sound outer upper bound (by the discrete
         maximum principle for grounded Laplacians, M(w, c)^{-1} >= 0), which is
         verified post-hoc on the exact unscaled inequalities.
       - Binary branch-and-bound on shared undirected edges (w_e = w_e^L vs w_e^U)
         closes the relaxation gap while maintaining certified outer bounds at
         every node. Stopping certificates are issued ONLY from verified outer
         bounds (or exact GTH vertex enumeration), never from uncertified search.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field
from decimal import Decimal, localcontext
from fractions import Fraction
from typing import Sequence

import numpy as np

R_KCAL = 1.98720425864083e-3  # kcal mol^-1 K^-1


@dataclass(frozen=True)
class ExchangeEdge:
    """Undirected conformer-exchange edge (u <-> v) with a shared transition state."""

    u: int
    v: int
    g_ts: float  # kcal/mol on a common free-energy zero (+inf disables edge)
    label: str = ""
    degeneracy: float = 1.0  # path degeneracy / symmetry factor (> 0)

    def __post_init__(self) -> None:
        if isinstance(self.u, bool) or isinstance(self.v, bool) or not isinstance(self.u, (int, np.integer)) or not isinstance(self.v, (int, np.integer)):
            raise ValueError("ExchangeEdge endpoints u, v must be non-boolean integers")
        object.__setattr__(self, "u", int(self.u))
        object.__setattr__(self, "v", int(self.v))
        if self.u == self.v:
            raise ValueError(f"ExchangeEdge self-loop not allowed: u=v={self.u}")
        if not np.isfinite(self.degeneracy) or self.degeneracy <= 0.0:
            raise ValueError(f"ExchangeEdge degeneracy must be finite and > 0, got {self.degeneracy}")
        if np.isnan(self.g_ts) or self.g_ts == float("-inf"):
            raise ValueError(f"ExchangeEdge g_ts must not be NaN or -inf, got {self.g_ts}")


@dataclass(frozen=True)
class ChemicalExit:
    """Irreversible chemical exit from state `state`."""

    state: int
    g_ts: float  # kcal/mol on the same common free-energy zero
    is_target: bool
    label: str = ""
    degeneracy: float = 1.0  # path degeneracy or activity factor (> 0)

    def __post_init__(self) -> None:
        if isinstance(self.state, bool) or not isinstance(self.state, (int, np.integer)):
            raise ValueError("ChemicalExit state must be a non-boolean integer")
        object.__setattr__(self, "state", int(self.state))
        if not np.isfinite(self.degeneracy) or self.degeneracy <= 0.0:
            raise ValueError(f"ChemicalExit degeneracy must be finite and > 0, got {self.degeneracy}")
        if not np.isfinite(self.g_ts):
            raise ValueError(f"ChemicalExit g_ts must be finite, got {self.g_ts}")


@dataclass(frozen=True)
class ConformerNetwork:
    """N-state conformer-exchange reaction network with irreversible exits."""

    n_states: int
    p0: np.ndarray  # initial conformer distribution, shape (n_states,), sums to 1
    edges: tuple[ExchangeEdge, ...]
    exits: tuple[ChemicalExit, ...]
    temperature: float = 298.15
    name: str = "unnamed"
    state_labels: tuple[str, ...] = ()
    _edge_u: np.ndarray = field(init=False, repr=False, compare=False)
    _edge_v: np.ndarray = field(init=False, repr=False, compare=False)
    _edge_log_deg: np.ndarray = field(init=False, repr=False, compare=False)
    _exit_state: np.ndarray = field(init=False, repr=False, compare=False)
    _exit_log_deg: np.ndarray = field(init=False, repr=False, compare=False)
    _exit_is_target: np.ndarray = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if isinstance(self.n_states, bool) or not isinstance(self.n_states, (int, np.integer)) or int(self.n_states) < 1:
            raise ValueError(f"n_states must be an integer >= 1, got {self.n_states}")
        object.__setattr__(self, "n_states", int(self.n_states))
        if not np.isfinite(self.temperature) or self.temperature <= 0.0:
            raise ValueError(f"temperature must be finite and > 0 K, got {self.temperature}")
        p0 = np.asarray(self.p0, dtype=float)
        if p0.shape != (self.n_states,):
            raise ValueError(f"p0 must have shape ({self.n_states},), got {p0.shape}")
        if not np.all(np.isfinite(p0)):
            raise ValueError("p0 contains NaN or Inf")
        if np.any(p0 < -1e-12) or not np.isclose(p0.sum(), 1.0, atol=1e-9):
            raise ValueError(f"p0 must be nonnegative and sum to 1, got sum={p0.sum()}")
        p0 = np.clip(p0, 0.0, None)
        p0_norm = p0 / p0.sum()
        p0_norm.setflags(write=False)
        object.__setattr__(self, "p0", p0_norm)

        edges = tuple(self.edges)
        exits = tuple(self.exits)
        object.__setattr__(self, "edges", edges)
        object.__setattr__(self, "exits", exits)

        for e in edges:
            if not (0 <= e.u < self.n_states and 0 <= e.v < self.n_states):
                raise ValueError(f"Edge ({e.u}, {e.v}) out of range for n_states={self.n_states}")
        if not exits:
            raise ValueError("Network must have at least one ChemicalExit")
        for ex in exits:
            if not (0 <= ex.state < self.n_states):
                raise ValueError(f"Exit state {ex.state} out of range for n_states={self.n_states}")

        if not self.state_labels:
            object.__setattr__(
                self, "state_labels", tuple(f"C{i}" for i in range(self.n_states))
            )
        elif len(self.state_labels) != self.n_states:
            raise ValueError(
                f"state_labels length {len(self.state_labels)} != n_states {self.n_states}"
            )

        # Precompute read-only topology arrays once for fast vectorized Boltzmann weights & GTH
        eu = np.array([e.u for e in edges], dtype=np.intp)
        ev = np.array([e.v for e in edges], dtype=np.intp)
        el = np.array([math.log(e.degeneracy) for e in edges], dtype=float)
        xs = np.array([ex.state for ex in exits], dtype=np.intp)
        xl = np.array([math.log(ex.degeneracy) for ex in exits], dtype=float)
        xt = np.array([bool(ex.is_target) for ex in exits], dtype=bool)
        for arr in (eu, ev, el, xs, xl, xt):
            arr.setflags(write=False)
        object.__setattr__(self, "_edge_u", eu)
        object.__setattr__(self, "_edge_v", ev)
        object.__setattr__(self, "_edge_log_deg", el)
        object.__setattr__(self, "_exit_state", xs)
        object.__setattr__(self, "_exit_log_deg", xl)
        object.__setattr__(self, "_exit_is_target", xt)

    @property
    def rt(self) -> float:
        return R_KCAL * self.temperature

    @property
    def n_edges(self) -> int:
        return len(self.edges)

    @property
    def n_exits(self) -> int:
        return len(self.exits)

    def edge_barriers(self) -> np.ndarray:
        return np.array([e.g_ts for e in self.edges], dtype=float)

    def exit_barriers(self) -> np.ndarray:
        return np.array([ex.g_ts for ex in self.exits], dtype=float)

    def with_edge_barriers(self, g_edges: Sequence[float]) -> "ConformerNetwork":
        if len(g_edges) != len(self.edges):
            raise ValueError("Length of g_edges must match number of edges")
        new_edges = tuple(
            ExchangeEdge(e.u, e.v, float(g), e.label, e.degeneracy)
            for e, g in zip(self.edges, g_edges)
        )
        return ConformerNetwork(
            n_states=self.n_states,
            p0=self.p0,
            edges=new_edges,
            exits=self.exits,
            temperature=self.temperature,
            name=self.name,
            state_labels=self.state_labels,
        )

    def with_exit_barriers(self, g_exits: Sequence[float]) -> "ConformerNetwork":
        if len(g_exits) != len(self.exits):
            raise ValueError("Length of g_exits must match number of exits")
        new_exits = tuple(
            ChemicalExit(ex.state, float(g), ex.is_target, ex.label, ex.degeneracy)
            for ex, g in zip(self.exits, g_exits)
        )
        return ConformerNetwork(
            n_states=self.n_states,
            p0=self.p0,
            edges=self.edges,
            exits=new_exits,
            temperature=self.temperature,
            name=self.name,
            state_labels=self.state_labels,
        )


@dataclass(frozen=True)
class NetworkSolution:
    """Full absorbing-network solution, adjoints, sensitivities, and resistances."""

    q_alpha: float  # final target fraction p0^T q
    q_states: np.ndarray  # shape (N,), target fraction starting at state i
    lam: np.ndarray  # shape (N,), scaled-system adjoint M^{-1} p0
    dq_dg: np.ndarray  # shape (E,), exact partial dq_alpha / dG_e [fraction per kcal/mol]
    flux: np.ndarray  # shape (E,), net dimensionless flux w_e * (lam_i - lam_j)
    r_eff: np.ndarray | None  # shape (E,), effective resistance b_e^T M^{-1} b_e >= 0 (None if compute_r_eff=False)
    w_edges: np.ndarray  # shape (E,), scaled edge weights deg_e * exp(-(G_e - G_ref_C)/RT)
    g_ref: float  # minimum component reference energy shift kcal/mol
    cond_number: float  # pivot scale ratio max(d)/min(d) of GTH factorization (not exact spectral kappa_2)
    # Extended fields (with defaults for full backward compatibility):
    g_edges: np.ndarray = None  # type: ignore[assignment]
    g_exits: np.ndarray = None  # type: ignore[assignment]
    c_exits: np.ndarray = None  # type: ignore[assignment]
    dq_dg_exits: np.ndarray = None  # type: ignore[assignment]
    m_inv_diag: np.ndarray | None = None
    conservation_error: float = 0.0  # max_i |q_alpha_i + q_beta_i - 1|
    g_ref_state: np.ndarray | None = None  # per-state (per-component) reference shift kcal/mol
    underflow_detected: bool = False  # True if any finite barrier in an active component underflowed
    flux_conservation_error: float = 0.0  # max_i |sum_j J_{i->j} + c_i*lam_i - p0_i|

    @property
    def pivot_ratio(self) -> float:
        """GTH diagonal pivot scale ratio max(d) / min(d) (alias for cond_number)."""
        return self.cond_number


def _validate_barriers(
    arr: Sequence[float], expected_len: int, name: str, allow_pos_inf: bool = False
) -> np.ndarray:
    g = np.asarray(arr, dtype=float)
    if g.ndim != 1 or g.shape[0] != expected_len:
        raise ValueError(f"{name} must have length {expected_len}, got shape {g.shape}")
    if np.any(np.isnan(g)) or np.any(g == float("-inf")):
        raise ValueError(f"{name} contains NaN or -inf")
    if not allow_pos_inf and np.any(g == float("inf")):
        raise ValueError(f"{name} contains +inf where finite values are required")
    return g


_UNDERFLOW_ARG_LIMIT = -700.0
_OVERFLOW_ARG_LIMIT = 700.0


def _connected_component_ids(
    n_states: int,
    edges: tuple[ExchangeEdge, ...],
    g_edges: np.ndarray,
) -> np.ndarray:
    """Return component root id for each state using edges with finite barriers."""
    parent = list(range(n_states))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for edge, g in zip(edges, g_edges):
        if np.isfinite(g):
            ra, rb = find(edge.u), find(edge.v)
            if ra != rb:
                parent[rb] = ra
    return np.array([find(i) for i in range(n_states)], dtype=int)


def _component_g_ref_state(
    network: ConformerNetwork,
    g_edges: np.ndarray,
    g_exits: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-connected-component minimum effective barrier G_eff = G - RT*ln(deg)."""
    rt = network.rt
    n = network.n_states
    comp = _connected_component_ids(n, network.edges, g_edges)
    g_ref_comp = np.full(n, np.inf, dtype=float)

    if network.n_exits > 0:
        x_eff = g_exits - rt * network._exit_log_deg
        np.minimum.at(g_ref_comp, comp[network._exit_state], x_eff)
    if network.n_edges > 0:
        fin = np.isfinite(g_edges)
        if np.any(fin):
            e_eff = g_edges[fin] - rt * network._edge_log_deg[fin]
            np.minimum.at(g_ref_comp, comp[network._edge_u[fin]], e_eff)

    finite_vals = g_ref_comp[np.isfinite(g_ref_comp)]
    if finite_vals.size == 0:
        raise ValueError("Network has no finite exits or edges")
    fallback = float(finite_vals.min())
    g_ref_state = np.where(np.isfinite(g_ref_comp[comp]), g_ref_comp[comp], fallback)
    return g_ref_state, comp


def _active_component_mask(p0: np.ndarray, comp: np.ndarray) -> np.ndarray:
    """True for states belonging to a connected component with positive initial probability."""
    active_comps = np.unique(comp[p0 > 0.0])
    return np.isin(comp, active_comps)


def _boltzmann_weights_ex(
    network: ConformerNetwork,
    g_edges: np.ndarray,
    g_exits: np.ndarray | None = None,
    g_ref_override: float | None = None,
    g_ref_by_state_override: np.ndarray | None = None,
    comp_override: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, np.ndarray, bool]:
    """Compute per-component shifted Boltzmann weights with degeneracy folded into the exponent
    and explicit detection of finite-barrier float64 underflow in active components."""
    rt = network.rt
    ge = network.exit_barriers() if g_exits is None else g_exits

    if g_ref_by_state_override is not None:
        g_ref_state = np.asarray(g_ref_by_state_override, dtype=float)
        comp = (
            _connected_component_ids(network.n_states, network.edges, g_edges)
            if comp_override is None
            else comp_override
        )
    elif g_ref_override is not None:
        g_ref_state = np.full(network.n_states, float(g_ref_override), dtype=float)
        comp = (
            _connected_component_ids(network.n_states, network.edges, g_edges)
            if comp_override is None
            else comp_override
        )
    else:
        g_ref_state, comp = _component_g_ref_state(network, g_edges, ge)

    g_ref = float(g_ref_state.min())
    active_mask = _active_component_mask(network.p0, comp)
    underflow_active = False

    w_edges = np.zeros(network.n_edges, dtype=float)
    if network.n_edges > 0:
        fin = np.isfinite(g_edges)
        if np.any(fin):
            eu_f = network._edge_u[fin]
            ev_f = network._edge_v[fin]
            arg_e = -(g_edges[fin] - g_ref_state[eu_f]) / rt + network._edge_log_deg[fin]
            if np.any(arg_e > _OVERFLOW_ARG_LIMIT):
                bad = int(np.flatnonzero(fin)[int(np.argmax(arg_e))])
                raise OverflowError(f"Edge {bad} Boltzmann weight overflow (arg={float(arg_e.max()):.1f})")
            uf_e = arg_e < _UNDERFLOW_ARG_LIMIT
            if np.any(uf_e) and np.any(active_mask[eu_f[uf_e]] | active_mask[ev_f[uf_e]]):
                underflow_active = True
            w_fin = np.where(arg_e < -745.0, 0.0, np.exp(np.maximum(arg_e, -745.0)))
            w_edges[fin] = w_fin

    xs = network._exit_state
    arg_x = -(ge - g_ref_state[xs]) / rt + network._exit_log_deg
    if np.any(arg_x > _OVERFLOW_ARG_LIMIT):
        bad_r = int(np.argmax(arg_x))
        raise OverflowError(f"Exit {bad_r} Boltzmann weight overflow (arg={float(arg_x[bad_r]):.1f})")
    uf_x = arg_x < _UNDERFLOW_ARG_LIMIT
    if np.any(uf_x) and np.any(active_mask[xs[uf_x]]):
        underflow_active = True
    c_exits = np.where(arg_x < -745.0, 0.0, np.exp(np.maximum(arg_x, -745.0)))

    n_s = network.n_states
    c_total = np.zeros(n_s, dtype=float)
    c_alpha = np.zeros(n_s, dtype=float)
    c_beta = np.zeros(n_s, dtype=float)
    np.add.at(c_total, xs, c_exits)
    t_mask = network._exit_is_target
    if np.any(t_mask):
        np.add.at(c_alpha, xs[t_mask], c_exits[t_mask])
    if not np.all(t_mask):
        b_mask = ~t_mask
        np.add.at(c_beta, xs[b_mask], c_exits[b_mask])

    return w_edges, c_exits, c_total, c_alpha, c_beta, g_ref, g_ref_state, underflow_active


def _boltzmann_weights(
    network: ConformerNetwork,
    g_edges: np.ndarray,
    g_exits: np.ndarray | None = None,
    g_ref_override: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Compute shifted Boltzmann weights (w_edges, c_exits, c_total, c_alpha, c_beta, g_ref)."""
    w_edges, c_exits, c_total, c_alpha, c_beta, g_ref, _, _ = _boltzmann_weights_ex(
        network, g_edges, g_exits, g_ref_override=g_ref_override
    )
    return w_edges, c_exits, c_total, c_alpha, c_beta, g_ref


def _check_absorbing(
    n_states: int,
    edges: tuple[ExchangeEdge, ...],
    w_edges: np.ndarray,
    c_total: np.ndarray,
    p0: np.ndarray | None = None,
) -> None:
    """Verify every state can reach a strictly positive exit along positive-weight edges."""
    adj: list[list[int]] = [[] for _ in range(n_states)]
    for k, e in enumerate(edges):
        if w_edges[k] > 0.0:
            adj[e.u].append(e.v)
            adj[e.v].append(e.u)

    visited = [False] * n_states
    stack = [i for i in range(n_states) if c_total[i] > 0.0]
    for i in stack:
        visited[i] = True
    while stack:
        cur = stack.pop()
        for nb in adj[cur]:
            if not visited[nb]:
                visited[nb] = True
                stack.append(nb)

    non_abs = [i for i in range(n_states) if not visited[i]]
    if non_abs:
        raise ValueError(
            f"Non-absorbing state(s) {non_abs} cannot reach any positive-weight exit "
            f"(either disconnected or Boltzmann weight underflowed to zero)."
        )


def _gth_ldlt_factor(
    n_states: int,
    edges: tuple[ExchangeEdge, ...],
    w_edges: np.ndarray,
    c_total: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Subtraction-free Grassmann-Taksar-Heyman (GTH) LDL^T factorization of M = L(w) + D_c.

    Stores strictly positive pivots d[k] and nonnegative multipliers L_pos[i, k] >= 0 (i > k)
    such that M = (I - L_pos) @ diag(d) @ (I - L_pos)^T.
    Every floating-point operation is addition, multiplication, or division of nonnegative
    numbers, guaranteeing entrywise high relative accuracy even at condition numbers > 1e30.
    """
    A = np.zeros((n_states, n_states), dtype=float)
    for k, e in enumerate(edges):
        w = float(w_edges[k])
        if w > 0.0:
            A[e.u, e.v] += w
            A[e.v, e.u] += w
    s = c_total.astype(float, copy=True)

    L_pos = np.zeros((n_states, n_states), dtype=float)
    d = np.zeros(n_states, dtype=float)

    for k in range(n_states):
        row_k = A[k, k + 1 :]
        piv = float(s[k]) + float(row_k.sum())
        if piv <= 0.0 or not math.isfinite(piv):
            _check_absorbing(n_states, edges, w_edges, c_total)
            raise ValueError(f"Zero or non-finite GTH pivot at state {k}: piv={piv}")
        d[k] = piv
        if k + 1 < n_states:
            col = A[k + 1 :, k]
            mult = col / piv
            L_pos[k + 1 :, k] = mult
            if s[k] != 0.0:
                s[k + 1 :] += mult * s[k]
            sub = A[k + 1 :, k + 1 :]
            sub += mult[:, None] * row_k[None, :]
            m = n_states - k - 1
            sub.flat[:: m + 1] = 0.0

    return L_pos, d


def _gth_solve_nonneg(L_pos: np.ndarray, d: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    """Solve M x = rhs for nonnegative rhs >= 0 using pure nonnegative additions."""
    n = len(d)
    y = rhs.astype(float, copy=True)
    for k in range(n - 1):
        if y[k] != 0.0:
            y[k + 1 :] += L_pos[k + 1 :, k] * y[k]
    x = y / d
    for k in range(n - 2, -1, -1):
        x[k] += float(np.dot(L_pos[k + 1 :, k], x[k + 1 :]))
    return x


def _gth_solve_general_forward(L_pos: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    """Solve (I - L_pos) y = rhs for arbitrary vector rhs (used for R_eff = ||D^{-1/2} y||^2)."""
    n = L_pos.shape[0]
    y = rhs.astype(float, copy=True)
    for k in range(n - 1):
        if y[k] != 0.0:
            y[k + 1 :] += L_pos[k + 1 :, k] * y[k]
    return y


def _gth_inv_lower_nonneg(L_pos: np.ndarray) -> np.ndarray:
    """Compute Y = (I - L_pos)^{-1} >= 0 via pure nonnegative vectorized forward substitution."""
    n = L_pos.shape[0]
    Y = np.eye(n, dtype=float)
    for k in range(n - 1):
        col = L_pos[k + 1 :, k]
        if col.any():
            Y[k + 1 :, : k + 1] += col[:, None] * Y[k : k + 1, : k + 1]
    return Y


def _gth_m_inv_diag(L_pos: np.ndarray, d: np.ndarray) -> np.ndarray:
    """Compute exact diagonal entries (M^{-1})_{ii} = sum_k ((L^{-1})_{ki})^2 / d_k >= 0."""
    Y = _gth_inv_lower_nonneg(L_pos)
    return np.sum((Y * Y) / d[:, None], axis=0)


def solve_q_only(
    network: ConformerNetwork,
    g_edges: Sequence[float] | None = None,
    g_exits: Sequence[float] | None = None,
) -> float:
    """Fast exact subtraction-free GTH absorption probability q_alpha (skips adjoint & R_eff)."""
    g_arr = (
        network.edge_barriers()
        if g_edges is None
        else _validate_barriers(g_edges, network.n_edges, "g_edges", allow_pos_inf=True)
    )
    gx_arr = (
        network.exit_barriers()
        if g_exits is None
        else _validate_barriers(g_exits, network.n_exits, "g_exits", allow_pos_inf=False)
    )
    w_edges, _, c_total, c_alpha, _, _ = _boltzmann_weights(network, g_arr, gx_arr)
    L_pos, d = _gth_ldlt_factor(network.n_states, network.edges, w_edges, c_total)
    q_states = _gth_solve_nonneg(L_pos, d, c_alpha)
    return float(np.dot(network.p0, q_states))


def _fraction_to_float_up(val: Fraction) -> float:
    """Convert exact Fraction to float64 rounded strictly UPWARD (Fraction(out) >= val)."""
    f = float(val)
    while Fraction(f) < val:
        f = math.nextafter(f, math.inf)
    return f


def _fraction_to_float_down(val: Fraction) -> float:
    """Convert exact Fraction to float64 rounded strictly DOWNWARD (Fraction(out) <= val)."""
    f = float(val)
    while Fraction(f) > val:
        f = math.nextafter(f, -math.inf)
    return f


def _outward_exp_bounds(
    g: float, g_ref: float, rt: float, deg: float
) -> tuple[float, float, Fraction, Fraction, bool]:
    """Compute strictly outward binary64 & exact Fraction bounds [w_lo, w_hi] enclosing
    deg * exp(-(g - g_ref) / rt) using 95-digit stdlib Decimal arithmetic.
    Returns (w_lo_f64, w_hi_f64, w_lo_frac, w_hi_frac, underflow_flag).
    """
    if not np.isfinite(g):
        z = Fraction(0)
        return 0.0, 0.0, z, z, False
    arg_approx = -(float(g) - float(g_ref)) / float(rt) + math.log(float(deg))
    if arg_approx > _OVERFLOW_ARG_LIMIT:
        raise OverflowError(f"Boltzmann weight overflow (arg={arg_approx:.1f})")
    uf = bool(arg_approx < _UNDERFLOW_ARG_LIMIT)
    if arg_approx < -746.0:
        z = Fraction(0)
        tiny = math.nextafter(0.0, 1.0)
        return 0.0, tiny, z, Fraction(tiny), True
    with localcontext() as ctx:
        ctx.prec = 95
        g_d = Decimal(float(g))
        gref_d = Decimal(float(g_ref))
        rt_d = Decimal(float(rt))
        deg_d = Decimal(float(deg))
        val_d = deg_d * (-(g_d - gref_d) / rt_d).exp()
        eps_d = Decimal("1e-75")
        lo_d = val_d * (Decimal(1) - eps_d)
        hi_d = val_d * (Decimal(1) + eps_d)
        w_lo = 0.0 if lo_d <= 0 else max(0.0, _fraction_to_float_down(Fraction(lo_d)))
        w_hi = _fraction_to_float_up(Fraction(hi_d))
    return w_lo, w_hi, Fraction(w_lo), Fraction(w_hi), uf


def _outward_boltzmann_box(
    network: ConformerNetwork,
    g_edges_lo: np.ndarray,
    g_edges_hi: np.ndarray,
    g_exits_lo: np.ndarray,
    g_exits_hi: np.ndarray,
    g_ref_state: np.ndarray,
    comp: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool]:
    """Compute strictly outward binary64 conductance boxes enclosing the true Boltzmann
    weights over energy intervals [g_edges_lo, g_edges_hi] x [g_exits_lo, g_exits_hi].
    Returns (w_lo, w_hi, c_alpha_lo, c_alpha_hi, c_beta_lo, c_beta_hi, underflow_active).
    """
    rt = network.rt
    n_states = network.n_states
    active_mask = _active_component_mask(network.p0, comp)
    uf_active = False

    w_lo = np.zeros(network.n_edges, dtype=float)
    w_hi = np.zeros(network.n_edges, dtype=float)
    for k, edge in enumerate(network.edges):
        g_ref_e = float(g_ref_state[edge.u])
        _, wh, _, _, uf_h = _outward_exp_bounds(float(g_edges_lo[k]), g_ref_e, rt, edge.degeneracy)
        wl, _, _, _, uf_l = _outward_exp_bounds(float(g_edges_hi[k]), g_ref_e, rt, edge.degeneracy)
        if (uf_h or uf_l) and (active_mask[edge.u] or active_mask[edge.v]):
            uf_active = True
        w_lo[k] = min(wl, wh)
        w_hi[k] = max(wl, wh)

    zero = Fraction(0)
    ca_lo_f = [zero] * n_states
    ca_hi_f = [zero] * n_states
    cb_lo_f = [zero] * n_states
    cb_hi_f = [zero] * n_states
    for r, ex in enumerate(network.exits):
        g_ref_s = float(g_ref_state[ex.state])
        _, _, _, ch_f, uf_h = _outward_exp_bounds(float(g_exits_lo[r]), g_ref_s, rt, ex.degeneracy)
        _, _, cl_f, _, uf_l = _outward_exp_bounds(float(g_exits_hi[r]), g_ref_s, rt, ex.degeneracy)
        if (uf_h or uf_l) and active_mask[ex.state]:
            uf_active = True
        lo_f = min(cl_f, ch_f)
        hi_f = max(cl_f, ch_f)
        if ex.is_target:
            ca_lo_f[ex.state] += lo_f
            ca_hi_f[ex.state] += hi_f
        else:
            cb_lo_f[ex.state] += lo_f
            cb_hi_f[ex.state] += hi_f

    c_alpha_lo = np.array([max(0.0, _fraction_to_float_down(x)) for x in ca_lo_f], dtype=float)
    c_alpha_hi = np.array([_fraction_to_float_up(x) for x in ca_hi_f], dtype=float)
    c_beta_lo = np.array([max(0.0, _fraction_to_float_down(x)) for x in cb_lo_f], dtype=float)
    c_beta_hi = np.array([_fraction_to_float_up(x) for x in cb_hi_f], dtype=float)
    return w_lo, w_hi, c_alpha_lo, c_alpha_hi, c_beta_lo, c_beta_hi, uf_active


def _dyadic_int_to_float(val_int: int, shift: int) -> float:
    """Convert val_int / 2^shift to float64 without intermediate float(val_int) overflow."""
    if val_int == 0:
        return 0.0
    bl = abs(val_int).bit_length()
    if bl <= 64:
        return math.ldexp(float(val_int), -shift)
    drop = bl - 64
    return math.ldexp(float(val_int >> drop), drop - shift)


def _dyadic_scale_floats(vals: Sequence[float], max_shift: int = 4096) -> tuple[list[int], int] | None:
    """Convert finite IEEE-754 float64 values exactly to integers scaled by 2^shift:
    vals[k] == ints[k] / (1 << shift) with zero approximation and zero gcd calls.
    Returns None if required shift exceeds max_shift (caller falls back to Fraction)."""
    ratios = [float(x).as_integer_ratio() for x in vals]
    shifts = [d.bit_length() - 1 for _, d in ratios]
    s_max = max(shifts) if shifts else 0
    if s_max > max_shift:
        return None
    ints = [n << (s_max - sh) for (n, _), sh in zip(ratios, shifts)]
    return ints, s_max


def _verify_mdp_upper_exact_rational_ex(
    n_states: int,
    p0: np.ndarray,
    edges: tuple[ExchangeEdge, ...],
    w_lo: np.ndarray,
    w_hi: np.ndarray,
    c_alpha_hi: np.ndarray,
    c_beta_lo: np.ndarray,
    u_init: np.ndarray,
    need_fracs: bool = True,
) -> tuple[float, bool, np.ndarray, list[Fraction] | None]:
    """Exact rational (dyadic exact integer / fractions.Fraction) outward verification of the
    Robust-MDP Bellman inequality on strictly outward IEEE-754 float64 conductance boxes:
        cA_i (1 - u_i) - cB_i u_i + sum_{e=(i,j)} max{wL_e (u_j - u_i), wU_e (u_j - u_i)} <= 0  for all i.
    Returns (upper_f64, ok, u_f64, u_exact_fracs). Every accepted witness (including the 95-digit
    Decimal fallback) is strictly verified in exact integer/rational arithmetic.
    """
    u = np.clip(np.asarray(u_init, dtype=float), 0.0, 1.0).copy()
    if not np.all(np.isfinite(u)):
        return 1.0, False, u, None

    edge_uv = [(e.u, e.v) for e in edges]
    n_edges = len(edges)
    zero = Fraction(0)
    one = Fraction(1)

    # Exact dyadic integer representation of all IEEE-754 weights (bit-identical to Fraction, zero gcd!)
    w_pack = _dyadic_scale_floats(
        [float(c_alpha_hi[i]) for i in range(n_states)]
        + [float(c_beta_lo[i]) for i in range(n_states)]
        + [float(w_lo[k]) for k in range(n_edges)]
        + [float(w_hi[k]) for k in range(n_edges)]
    )
    p0_pack = _dyadic_scale_floats([float(p0[i]) for i in range(n_states)])

    if w_pack is not None and p0_pack is not None:
        all_w_int, s_w = w_pack
        cA_int = all_w_int[:n_states]
        cB_int = all_w_int[n_states : 2 * n_states]
        wL_int = all_w_int[2 * n_states : 2 * n_states + n_edges]
        wU_int = all_w_int[2 * n_states + n_edges :]
        p0_int, s_p = p0_pack

        def _check_dyadic(u_arr: np.ndarray) -> tuple[bool, list[int], list[int], int] | None:
            u_pack = _dyadic_scale_floats([float(u_arr[i]) for i in range(n_states)])
            if u_pack is None:
                return None
            u_int, s_u = u_pack
            one_u = 1 << s_u
            res_i = [cA_int[i] * (one_u - u_int[i]) - cB_int[i] * u_int[i] for i in range(n_states)]
            diag_i = [cA_int[i] + cB_int[i] for i in range(n_states)]
            for k, (i, j) in enumerate(edge_uv):
                wU = wU_int[k]
                if wU <= 0:
                    continue
                wL = wL_int[k]
                diff = u_int[j] - u_int[i]
                if diff >= 0:
                    res_i[i] += wU * diff
                    res_i[j] -= wL * diff
                    diag_i[i] += wU
                    diag_i[j] += wL
                else:
                    res_i[i] += wL * diff
                    res_i[j] -= wU * diff
                    diag_i[i] += wL
                    diag_i[j] += wU
            ok_d = all(ri <= 0 for ri in res_i)
            return ok_d, res_i, diag_i, s_u

        def _finish_dyadic(u_arr: np.ndarray) -> tuple[float, bool, np.ndarray, list[Fraction] | None]:
            u_pack = _dyadic_scale_floats([float(u_arr[i]) for i in range(n_states)])
            assert u_pack is not None
            u_int, s_u = u_pack
            dot_int = sum(p0_int[i] * u_int[i] for i in range(n_states))
            dot_exact = Fraction(dot_int, 1 << (s_p + s_u))
            u_f_out = [Fraction(float(u_arr[i])) for i in range(n_states)] if need_fracs else None
            return min(1.0, _fraction_to_float_up(dot_exact)), True, u_arr, u_f_out

        chk0 = _check_dyadic(u)
        if chk0 is not None:
            ok0, res0, diag0, s_u0 = chk0
            if ok0:
                return _finish_dyadic(u)
            # Fast 1-ULP single-state bump in exact dyadic integers
            u_bump = u.copy()
            for i in range(n_states):
                if res0[i] > 0 and u_bump[i] < 1.0:
                    nxt = math.nextafter(float(u_bump[i]), 1.0)
                    if diag0[i] > 0:
                        cand = min(1.0, float(u_bump[i]) + _fraction_to_float_up(Fraction(res0[i], diag0[i] << s_u0)))
                        if cand > nxt:
                            nxt = cand
                    u_bump[i] = nxt
            chk1 = _check_dyadic(u_bump)
            if chk1 is not None and chk1[0]:
                return _finish_dyadic(u_bump)

            # Fast Step 2 in exact dyadic integers (zero Fraction/gcd overhead!)
            scale_d = np.asarray(c_alpha_hi, dtype=float) + np.asarray(c_beta_lo, dtype=float)
            for k, (i, j) in enumerate(edge_uv):
                wk = float(w_hi[k])
                if wk > 0.0:
                    scale_d[i] += wk
                    scale_d[j] += wk
            base_val_d = float(np.dot(p0, u))
            u_cur_d = u.copy()
            res_cur_d, s_u_cur = res0, s_u0
            tot_shift_cur = s_w + s_u_cur
            for mult in (0.0, 0.5, 4.0):
                W_dir = np.zeros((n_states, n_states), dtype=float)
                for k, (i, j) in enumerate(edge_uv):
                    d_ij = u_cur_d[j] - u_cur_d[i]
                    w_ij = float(w_hi[k]) if d_ij >= 0.0 else float(w_lo[k])
                    w_ji = float(w_hi[k]) if d_ij <= 0.0 else float(w_lo[k])
                    if w_ij > 0.0:
                        W_dir[i, j] += w_ij
                    if w_ji > 0.0:
                        W_dir[j, i] += w_ji
                try:
                    P_cur, L_cur, piv_cur = _directed_gth_factor(W_dir, c_alpha_hi, c_beta_lo)
                except ValueError:
                    break
                r_pos_d = np.array(
                    [_dyadic_int_to_float(ri, tot_shift_cur) if ri > 0 else 0.0 for ri in res_cur_d],
                    dtype=float,
                )
                rhs_d = r_pos_d + mult * np.finfo(float).eps * scale_d
                delta_d = _directed_gth_solve_rhs(P_cur, L_cur, piv_cur, rhs_d)
                if not np.all(np.isfinite(delta_d)):
                    break
                u_try_d = np.minimum(1.0, u_cur_d + delta_d)
                if float(np.dot(p0, u_try_d)) > base_val_d + 1e-11:
                    break
                for i in range(n_states):
                    if res_cur_d[i] > 0 and u_try_d[i] <= u_cur_d[i] and u_cur_d[i] < 1.0:
                        u_try_d[i] = math.nextafter(float(u_cur_d[i]), 1.0)
                chk_try = _check_dyadic(u_try_d)
                if chk_try is None:
                    break
                if chk_try[0]:
                    return _finish_dyadic(u_try_d)
                u_cur_d = u_try_d
                res_cur_d, s_u_cur = chk_try[1], chk_try[3]
                tot_shift_cur = s_w + s_u_cur

    cA_f = [Fraction(float(c_alpha_hi[i])) for i in range(n_states)]
    cB_f = [Fraction(float(c_beta_lo[i])) for i in range(n_states)]
    p0_f = [Fraction(float(p0[i])) for i in range(n_states)]
    wL_f = [Fraction(float(w_lo[k])) for k in range(n_edges)]
    wU_f = [Fraction(float(w_hi[k])) for k in range(n_edges)]

    scale = np.asarray(c_alpha_hi, dtype=float) + np.asarray(c_beta_lo, dtype=float)
    for k, (i, j) in enumerate(edge_uv):
        wk = float(w_hi[k])
        if wk > 0.0:
            scale[i] += wk
            scale[j] += wk

    def _exact_res(u_arr: np.ndarray) -> tuple[list[Fraction], list[Fraction]]:
        u_f = [Fraction(float(u_arr[i])) for i in range(n_states)]
        res = [cA_f[i] * (one - u_f[i]) - cB_f[i] * u_f[i] for i in range(n_states)]
        diag = [cA_f[i] + cB_f[i] for i in range(n_states)]
        for k, (i, j) in enumerate(edge_uv):
            wU = wU_f[k]
            if wU <= zero:
                continue
            wL = wL_f[k]
            diff = u_f[j] - u_f[i]
            if diff >= zero:
                res[i] += wU * diff
                res[j] -= wL * diff
                diag[i] += wU
                diag[j] += wL
            else:
                res[i] += wL * diff
                res[j] -= wU * diff
                diag[i] += wL
                diag[j] += wU
        return res, diag

    def _finish(u_arr: np.ndarray) -> tuple[float, bool, np.ndarray, list[Fraction]]:
        u_f = [Fraction(float(u_arr[i])) for i in range(n_states)]
        dot_exact = sum((p0_f[i] * u_f[i] for i in range(n_states)), zero)
        return min(1.0, _fraction_to_float_up(dot_exact)), True, u_arr, u_f

    res, diag = _exact_res(u)
    if all(ri <= zero for ri in res):
        return _finish(u)

    # 1) Fast 1-ULP single-state bump (handles 1-node 1/9 and 1/3 cases in microseconds)
    u_bump = u.copy()
    for i in range(n_states):
        if res[i] > zero and u_bump[i] < 1.0:
            nxt = math.nextafter(float(u_bump[i]), 1.0)
            if diag[i] > zero:
                cand = min(1.0, float(u_bump[i]) + _fraction_to_float_up(res[i] / diag[i]))
                if cand > nxt:
                    nxt = cand
            u_bump[i] = nxt
    res_b, _ = _exact_res(u_bump)
    if all(ri <= zero for ri in res_b):
        return _finish(u_bump)

    # 2) Coupled directed-GTH outward absorption (only accept if inflation stays <= 1e-11;
    #    otherwise fall through to exact 95-digit Decimal witness in Step 3!)
    base_val = float(np.dot(p0, u))
    u_cur = u.copy()
    res_cur = res
    for mult in (0.0, 0.5, 4.0):
        W_dir = np.zeros((n_states, n_states), dtype=float)
        for k, (i, j) in enumerate(edge_uv):
            d_ij = u_cur[j] - u_cur[i]
            w_ij = float(w_hi[k]) if d_ij >= 0.0 else float(w_lo[k])
            w_ji = float(w_hi[k]) if d_ij <= 0.0 else float(w_lo[k])
            if w_ij > 0.0:
                W_dir[i, j] += w_ij
            if w_ji > 0.0:
                W_dir[j, i] += w_ji
        try:
            P_cur, L_cur, piv_cur = _directed_gth_factor(W_dir, c_alpha_hi, c_beta_lo)
        except ValueError:
            break
        r_pos = np.array([max(0.0, float(ri)) for ri in res_cur], dtype=float)
        rhs = r_pos + mult * np.finfo(float).eps * scale
        delta = _directed_gth_solve_rhs(P_cur, L_cur, piv_cur, rhs)
        if not np.all(np.isfinite(delta)):
            break
        u_try = np.minimum(1.0, u_cur + delta)
        if float(np.dot(p0, u_try)) > base_val + 1e-11:
            break
        # Ensure at least 1-ULP move for any active positive residual
        for i in range(n_states):
            if res_cur[i] > zero and u_try[i] <= u_cur[i] and u_cur[i] < 1.0:
                u_try[i] = math.nextafter(float(u_cur[i]), 1.0)
        res_try, _ = _exact_res(u_try)
        if all(ri <= zero for ri in res_try):
            return _finish(u_try)
        u_cur, res_cur = u_try, res_try

    # 3) 90-digit Decimal exact-witness fallback (handles >10^15 stiffness where float64 u cannot
    #    resolve 1e-30 exit conductances alongside w=1 fast bridges; proves exact M_dir u_hp >= cA!)
    try:
        with localcontext() as ctx:
            ctx.prec = 95
            cA_d = [Decimal(float(c_alpha_hi[i])) for i in range(n_states)]
            cB_d = [Decimal(float(c_beta_lo[i])) for i in range(n_states)]
            p0_d = [Decimal(float(p0[i])) for i in range(n_states)]
            wL_d = [Decimal(float(w_lo[k])) for k in range(len(edges))]
            wU_d = [Decimal(float(w_hi[k])) for k in range(len(edges))]
            d0, d1 = Decimal(0), Decimal(1)

            # Solve M_dir u_d = cA_d + eps_exp * scale_d so exact residual r_i = -eps_exp * scale_d < 0
            # strictly on EVERY state (even states with cB_i == 0!), guaranteeing exact Fraction verification!
            scale_d = [cA_d[i] + cB_d[i] for i in range(n_states)]
            for k, (i, j) in enumerate(edge_uv):
                if wU_d[k] > d0:
                    scale_d[i] += wU_d[k]
                    scale_d[j] += wU_d[k]

            pi_uv = [bool(u_cur[j] >= u_cur[i]) for i, j in edge_uv]
            pi_vu = [bool(u_cur[i] >= u_cur[j]) for i, j in edge_uv]

            def _solve_dec_policy(eps_rhs: Decimal) -> list[Decimal]:
                A = [[d0 for _ in range(n_states + 1)] for _ in range(n_states)]
                for i in range(n_states):
                    A[i][i] = cA_d[i] + cB_d[i]
                    A[i][n_states] = cA_d[i] + eps_rhs * scale_d[i]
                for k, (i, j) in enumerate(edge_uv):
                    wij = wU_d[k] if pi_uv[k] else wL_d[k]
                    wji = wU_d[k] if pi_vu[k] else wL_d[k]
                    if wij > d0:
                        A[i][i] += wij
                        A[i][j] -= wij
                    if wji > d0:
                        A[j][j] += wji
                        A[j][i] -= wji
                for col in range(n_states):
                    piv = max(range(col, n_states), key=lambda r: abs(A[r][col]))
                    if A[piv][col] == d0:
                        raise ZeroDivisionError("Singular directed M-matrix")
                    if piv != col:
                        A[col], A[piv] = A[piv], A[col]
                    pv = A[col][col]
                    for r in range(col + 1, n_states):
                        fac = A[r][col] / pv
                        if fac != d0:
                            for c in range(col, n_states + 1):
                                A[r][c] -= fac * A[col][c]
                u_sol = [d0 for _ in range(n_states)]
                for i in range(n_states - 1, -1, -1):
                    s_val = A[i][n_states]
                    for j in range(i + 1, n_states):
                        s_val -= A[i][j] * u_sol[j]
                    val_i = s_val / A[i][i]
                    u_sol[i] = d0 if val_i < d0 else (d1 if val_i > d1 else val_i)
                return u_sol

            # Polish policy in 95-digit Decimal (up to 6 Howard steps)
            for _it in range(6):
                u_d = _solve_dec_policy(d0)
                n_uv = [bool(u_d[j] >= u_d[i]) for i, j in edge_uv]
                n_vu = [bool(u_d[i] >= u_d[j]) for i, j in edge_uv]
                if n_uv == pi_uv and n_vu == pi_vu:
                    break
                pi_uv, pi_vu = n_uv, n_vu

            # Verify exact rational Bellman residuals with tiny positive RHS margin (zero blowup!)
            for eps_exp in (d0, Decimal("1e-75"), Decimal("1e-60"), Decimal("1e-45"), Decimal("1e-30")):
                cand_d = u_d if eps_exp == d0 else _solve_dec_policy(eps_exp)
                u_f = [Fraction(x) for x in cand_d]
                res_f = [cA_f[i] * (one - u_f[i]) - cB_f[i] * u_f[i] for i in range(n_states)]
                for k, (i, j) in enumerate(edge_uv):
                    wU = wU_f[k]
                    if wU <= zero:
                        continue
                    wL = wL_f[k]
                    diff = u_f[j] - u_f[i]
                    if diff >= zero:
                        res_f[i] += wU * diff
                        res_f[j] -= wL * diff
                    else:
                        res_f[i] += wL * diff
                        res_f[j] -= wU * diff
                if all(ri <= zero for ri in res_f):
                    dot_exact = sum((p0_f[i] * u_f[i] for i in range(n_states)), zero)
                    u_out_f64 = np.array([min(1.0, max(0.0, float(x))) for x in cand_d], dtype=float)
                    return min(1.0, _fraction_to_float_up(dot_exact)), True, u_out_f64, u_f
    except Exception:
        pass

    return 1.0, False, u, None


def _verify_mdp_upper_exact_rational(
    n_states: int,
    p0: np.ndarray,
    edges: tuple[ExchangeEdge, ...],
    w_lo: np.ndarray,
    w_hi: np.ndarray,
    c_alpha_hi: np.ndarray,
    c_beta_lo: np.ndarray,
    u_init: np.ndarray,
) -> tuple[float, bool, np.ndarray]:
    ub, ok, u_out, _ = _verify_mdp_upper_exact_rational_ex(
        n_states, p0, edges, w_lo, w_hi, c_alpha_hi, c_beta_lo, u_init, need_fracs=False
    )
    return ub, ok, u_out


def _certify_point_bounds_exact_rational(
    network: ConformerNetwork,
    g_edges: np.ndarray,
    g_exits: np.ndarray,
    q_states: np.ndarray,
    q_beta_states: np.ndarray,
) -> tuple[float, float, bool]:
    """Certify exact outward float64 bounds [q_lo, q_hi] enclosing the true absorbing
    selectivity at energy point (g_edges, g_exits), accounting for outward energy-to-conductance
    conversion and exact p0 sum normalization.
    """
    g_ref_state, comp = _component_g_ref_state(network, g_edges, g_exits)
    w_lo, w_hi, c_a_lo, c_a_hi, c_b_lo, c_b_hi, uf = _outward_boltzmann_box(
        network, g_edges, g_edges, g_exits, g_exits, g_ref_state, comp
    )
    if uf:
        return 0.0, 1.0, False
    q_hi, ok_hi, _ = _verify_mdp_upper_exact_rational(
        network.n_states, network.p0, network.edges, w_lo, w_hi, c_a_hi, c_b_lo, q_states
    )
    qb_hi, ok_lo, _ = _verify_mdp_upper_exact_rational(
        network.n_states, network.p0, network.edges, w_lo, w_hi, c_b_hi, c_a_lo, q_beta_states
    )
    if not (ok_hi and ok_lo):
        return 0.0, 1.0, False
    p0_sum_f = sum((Fraction(float(x)) for x in network.p0), Fraction(0))
    q_lo = max(0.0, _fraction_to_float_down(p0_sum_f - Fraction(qb_hi)))
    q_hi = min(1.0, max(q_lo, q_hi))
    return q_lo, q_hi, True


def _solve_high_precision_flux(
    network: ConformerNetwork,
    g_edges: np.ndarray,
    g_exits: np.ndarray,
    digits: int = 90,
) -> tuple[np.ndarray, np.ndarray, float]:
    """90-digit stdlib Decimal fallback for adjoint lambda and net edge flux w_e*(lam_u - lam_v)
    when float64 subtraction loses precision on ultra-fast exchange bridges.
    Returns (lam_float64, flux_float64, max_node_conservation_residual).
    """
    n = network.n_states
    with localcontext() as ctx:
        ctx.prec = digits
        rt_d = Decimal(float(network.rt))
        g_ref_state, _ = _component_g_ref_state(network, g_edges, g_exits)
        M = [[Decimal(0) for _ in range(n)] for _ in range(n)]
        ws: list[Decimal] = []
        for edge, g in zip(network.edges, g_edges):
            if np.isfinite(g):
                g_shift = Decimal(float(g_ref_state[edge.u]))
                arg = -(Decimal(float(g)) - g_shift) / rt_d
                w = Decimal(float(edge.degeneracy)) * arg.exp()
            else:
                w = Decimal(0)
            ws.append(w)
            M[edge.u][edge.u] += w
            M[edge.v][edge.v] += w
            M[edge.u][edge.v] -= w
            M[edge.v][edge.u] -= w
        c_tot_d = [Decimal(0) for _ in range(n)]
        for ex, g in zip(network.exits, g_exits):
            g_shift = Decimal(float(g_ref_state[ex.state]))
            arg = -(Decimal(float(g)) - g_shift) / rt_d
            c = Decimal(float(ex.degeneracy)) * arg.exp()
            c_tot_d[ex.state] += c
            M[ex.state][ex.state] += c

        b = [Decimal(float(network.p0[i])) for i in range(n)]
        # Gaussian elimination with partial pivoting in 90-digit Decimal
        A = [row[:] + [b[i]] for i, row in enumerate(M)]
        for col in range(n):
            piv = max(range(col, n), key=lambda r: abs(A[r][col]))
            if A[piv][col] == 0:
                raise RuntimeError("Singular matrix in high-precision flux solve")
            if piv != col:
                A[col], A[piv] = A[piv], A[col]
            pv = A[col][col]
            for r in range(col + 1, n):
                fac = A[r][col] / pv
                if fac != 0:
                    for c in range(col, n + 1):
                        A[r][c] -= fac * A[col][c]
        lam_d = [Decimal(0) for _ in range(n)]
        for i in range(n - 1, -1, -1):
            s = A[i][n]
            for j in range(i + 1, n):
                s -= A[i][j] * lam_d[j]
            lam_d[i] = s / A[i][i]

        flux_d = [ws[k] * (lam_d[e.u] - lam_d[e.v]) for k, e in enumerate(network.edges)]
        flow_out = [Decimal(0) for _ in range(n)]
        for k, e in enumerate(network.edges):
            flow_out[e.u] += flux_d[k]
            flow_out[e.v] -= flux_d[k]
        max_res = max(abs(flow_out[i] + c_tot_d[i] * lam_d[i] - b[i]) for i in range(n))
        return (
            np.array([float(x) for x in lam_d], dtype=float),
            np.array([float(x) for x in flux_d], dtype=float),
            float(max_res),
        )


def solve_network(
    network: ConformerNetwork,
    g_edges: Sequence[float] | None = None,
    g_exits: Sequence[float] | None = None,
    compute_r_eff: bool = True,
    accurate_flux: bool = True,
) -> NetworkSolution:
    """Solve the exact N-state absorbing network via subtraction-free GTH LDL^T."""
    g_arr = (
        network.edge_barriers()
        if g_edges is None
        else _validate_barriers(g_edges, network.n_edges, "g_edges", allow_pos_inf=True)
    )
    gx_arr = (
        network.exit_barriers()
        if g_exits is None
        else _validate_barriers(g_exits, network.n_exits, "g_exits", allow_pos_inf=False)
    )
    w_edges, c_exits, c_total, c_alpha, c_beta, g_ref, g_ref_state, underflow_active = _boltzmann_weights_ex(
        network, g_arr, gx_arr
    )
    L_pos, d = _gth_ldlt_factor(network.n_states, network.edges, w_edges, c_total)

    q_states = _gth_solve_nonneg(L_pos, d, c_alpha)
    q_beta_states = _gth_solve_nonneg(L_pos, d, c_beta)
    cons_err = float(np.max(np.abs(q_states + q_beta_states - 1.0)))
    if cons_err > 1e-8 or not np.isfinite(cons_err):
        raise RuntimeError(
            f"Probability conservation violated in GTH solve: max|q_a + q_b - 1| = {cons_err:.3e}"
        )

    lam = _gth_solve_nonneg(L_pos, d, network.p0)
    q_alpha = float(np.dot(network.p0, q_states))

    n_e = network.n_edges
    u_idx = network._edge_u
    v_idx = network._edge_v
    dlam = lam[u_idx] - lam[v_idx]
    dq = q_states[u_idx] - q_states[v_idx]
    rt = network.rt
    flux = w_edges * dlam

    # Verify Kirchhoff node-flow conservation & |J_e| <= 1; fall back to 90-digit Decimal if cancellation occurs
    flow_out = np.zeros(network.n_states, dtype=float)
    if n_e > 0:
        np.add.at(flow_out, u_idx, flux)
        np.add.at(flow_out, v_idx, -flux)
    flux_cons_err = float(np.max(np.abs(flow_out + c_total * lam - network.p0)))
    max_abs_flux = float(np.max(np.abs(flux))) if n_e > 0 else 0.0
    if accurate_flux and ((not np.isfinite(flux_cons_err)) or flux_cons_err > 1e-6 or max_abs_flux > 1.0 + 1e-9):
        if not underflow_active:
            try:
                lam_hp, flux_hp, hp_res = _solve_high_precision_flux(network, g_arr, gx_arr, digits=90)
                if np.all(np.isfinite(flux_hp)) and ((not np.isfinite(flux_cons_err)) or hp_res < flux_cons_err):
                    lam = lam_hp
                    flux = flux_hp
                    flux_cons_err = hp_res
            except Exception:
                pass
    dq_dg = (flux / rt) * dq

    if compute_r_eff:
        Y = _gth_inv_lower_nonneg(L_pos)
        inv_d = 1.0 / d
        m_inv_diag: np.ndarray | None = np.sum((Y * Y) * inv_d[:, None], axis=0)
        if n_e > 0:
            Y_diff = Y[:, u_idx] - Y[:, v_idx]
            r_eff: np.ndarray | None = np.sum((Y_diff * Y_diff) * inv_d[:, None], axis=0)
        else:
            r_eff = np.zeros(0, dtype=float)
    else:
        m_inv_diag = None
        r_eff = None

    dq_dg_exits = np.zeros(network.n_exits, dtype=float)
    for r, ex in enumerate(network.exits):
        i = ex.state
        if ex.is_target:
            dq_dg_exits[r] = -(c_exits[r] / rt) * lam[i] * (1.0 - q_states[i])
        else:
            dq_dg_exits[r] = (c_exits[r] / rt) * lam[i] * q_states[i]

    cond = float(np.max(d) / max(float(np.min(d)), 1e-300))
    return NetworkSolution(
        q_alpha=q_alpha,
        q_states=q_states,
        lam=lam,
        dq_dg=dq_dg,
        flux=flux,
        r_eff=r_eff,
        w_edges=w_edges,
        g_ref=g_ref,
        cond_number=cond,
        g_edges=g_arr.copy(),
        g_exits=gx_arr.copy(),
        c_exits=c_exits,
        dq_dg_exits=dq_dg_exits,
        m_inv_diag=m_inv_diag,
        conservation_error=cons_err,
        g_ref_state=g_ref_state,
        underflow_detected=underflow_active,
        flux_conservation_error=flux_cons_err,
    )


def solve_fast_equilibrium(
    network: ConformerNetwork, g_exits: Sequence[float] | None = None
) -> float:
    """Curtin-Hammett limit: infinitely fast exchange across every finite-barrier edge."""
    g_edge_arr = network.edge_barriers()
    comp = _connected_component_ids(network.n_states, network.edges, g_edge_arr)
    gx_arr = (
        network.exit_barriers()
        if g_exits is None
        else _validate_barriers(g_exits, network.n_exits, "g_exits", allow_pos_inf=False)
    )
    rt = network.rt
    comp_min: dict[int, float] = {}
    for ex, g in zip(network.exits, gx_arr):
        c = int(comp[ex.state])
        g_eff = float(g) - rt * math.log(ex.degeneracy)
        if c not in comp_min or g_eff < comp_min[c]:
            comp_min[c] = g_eff
    fallback = min(comp_min.values())
    g_ref_state = np.array([comp_min.get(int(comp[i]), fallback) for i in range(network.n_states)], dtype=float)
    _, _, c_total, c_alpha, _, _, _, _ = _boltzmann_weights_ex(
        network, np.full(network.n_edges, np.inf), gx_arr, g_ref_by_state_override=g_ref_state, comp_override=comp
    )
    comp_tot: dict[int, float] = {}
    comp_alp: dict[int, float] = {}
    for i in range(network.n_states):
        r = int(comp[i])
        comp_tot[r] = comp_tot.get(r, 0.0) + c_total[i]
        comp_alp[r] = comp_alp.get(r, 0.0) + c_alpha[i]

    q_fast = 0.0
    for i in range(network.n_states):
        r = int(comp[i])
        if comp_tot[r] <= 0.0:
            if network.p0[i] > 0.0:
                raise ValueError(f"Component of state {i} has zero exit conductance")
            continue
        q_fast += float(network.p0[i]) * (comp_alp[r] / comp_tot[r])
    return q_fast


def sherman_morrison_single_edge_delta(
    network: ConformerNetwork,
    sol: NetworkSolution,
    edge_idx: int,
    g_new: float,
) -> float:
    """Exact change q_alpha(G_e = g_new) - q_alpha(G_e) via rank-1 Sherman-Morrison.

    Falls back to a direct GTH solve using sol.g_edges (NEVER network.edge_barriers(),
    preventing any truth leakage when sol was evaluated at proxy barriers).
    """
    if sol.r_eff is None:
        raise ValueError(
            "sherman_morrison_single_edge_delta requires a NetworkSolution computed with compute_r_eff=True"
        )
    edge = network.edges[edge_idx]
    i, j = edge.u, edge.v
    # If endpoints belong to differently shifted components (e.g. edge was +inf in sol), solve directly
    g_ref_i = float(sol.g_ref_state[i]) if sol.g_ref_state is not None else float(sol.g_ref)
    g_ref_j = float(sol.g_ref_state[j]) if sol.g_ref_state is not None else float(sol.g_ref)
    if g_ref_i != g_ref_j:
        g_vec = sol.g_edges.copy()
        g_vec[edge_idx] = float(g_new)
        return solve_network(network, g_vec, sol.g_exits, compute_r_eff=False, accurate_flux=False).q_alpha - sol.q_alpha

    if not np.isfinite(g_new):
        if g_new == float("inf"):
            w_new = 0.0
        else:
            raise ValueError(f"Invalid g_new={g_new}")
    else:
        arg = -(float(g_new) - g_ref_i) / network.rt + math.log(edge.degeneracy)
        if arg > _OVERFLOW_ARG_LIMIT or arg < _UNDERFLOW_ARG_LIMIT:
            g_vec = sol.g_edges.copy()
            g_vec[edge_idx] = float(g_new)
            return solve_network(network, g_vec, sol.g_exits, compute_r_eff=False, accurate_flux=False).q_alpha - sol.q_alpha
        w_new = math.exp(arg)

    w_old = float(sol.w_edges[edge_idx])
    dw = w_new - w_old
    denom = 1.0 + dw * sol.r_eff[edge_idx]
    dq_ij = float(sol.q_states[i] - sol.q_states[j])
    # Guard against catastrophic 0/eps cancellation on ultra-fast bridges where q_i == q_j in float64
    if denom <= 1e-12 or not np.isfinite(denom) or (denom < 1e-3 and abs(dq_ij) <= 1e-12):
        g_vec = sol.g_edges.copy()
        g_vec[edge_idx] = float(g_new)
        return solve_q_only(network, g_vec, sol.g_exits) - sol.q_alpha
    # Use high-precision flux J_e = w_e * (lam_i - lam_j) when w_old > 0 to prevent lam_i - lam_j cancellation
    dw_dlam = (dw / w_old) * float(sol.flux[edge_idx]) if w_old > 0.0 else dw * (sol.lam[i] - sol.lam[j])
    return -(dw_dlam * dq_ij) / denom


def sherman_morrison_single_exit_delta(
    network: ConformerNetwork,
    sol: NetworkSolution,
    exit_idx: int,
    g_new: float,
) -> float:
    """Exact change q_alpha(G_r = g_new) - q_alpha(G_r) for a single chemical exit."""
    if sol.m_inv_diag is None:
        raise ValueError(
            "sherman_morrison_single_exit_delta requires a NetworkSolution computed with compute_r_eff=True"
        )
    ex = network.exits[exit_idx]
    i = ex.state
    if not np.isfinite(g_new):
        raise ValueError(f"Chemical exit barrier must be finite, got {g_new}")
    g_ref_i = float(sol.g_ref_state[i]) if sol.g_ref_state is not None else float(sol.g_ref)
    arg = -(float(g_new) - g_ref_i) / network.rt + math.log(ex.degeneracy)
    if arg > _OVERFLOW_ARG_LIMIT or arg < _UNDERFLOW_ARG_LIMIT:
        gx_vec = sol.g_exits.copy()
        gx_vec[exit_idx] = float(g_new)
        return solve_network(network, sol.g_edges, gx_vec, compute_r_eff=False, accurate_flux=False).q_alpha - sol.q_alpha
    c_new = math.exp(arg)
    dc = c_new - sol.c_exits[exit_idx]
    denom = 1.0 + dc * sol.m_inv_diag[i]
    if denom <= 1e-12 or not np.isfinite(denom):
        gx_vec = sol.g_exits.copy()
        gx_vec[exit_idx] = float(g_new)
        return solve_network(network, sol.g_edges, gx_vec, compute_r_eff=False, accurate_flux=False).q_alpha - sol.q_alpha
    if ex.is_target:
        return (dc * sol.lam[i] * (1.0 - sol.q_states[i])) / denom
    return -(dc * sol.lam[i] * sol.q_states[i]) / denom


def single_edge_interval_swing(
    network: ConformerNetwork,
    sol: NetworkSolution,
    edge_idx: int,
    g_low: float,
    g_high: float,
) -> float:
    """Exact 1D swing |q_alpha(g_low) - q_alpha(g_high)| holding all other barriers fixed."""
    dq_lo = sherman_morrison_single_edge_delta(network, sol, edge_idx, g_low)
    dq_hi = sherman_morrison_single_edge_delta(network, sol, edge_idx, g_high)
    return abs(dq_hi - dq_lo)


def single_exit_interval_swing(
    network: ConformerNetwork,
    sol: NetworkSolution,
    exit_idx: int,
    g_low: float,
    g_high: float,
) -> float:
    """Exact 1D swing |q_alpha(g_low) - q_alpha(g_high)| for a single chemical exit."""
    dq_lo = sherman_morrison_single_exit_delta(network, sol, exit_idx, g_low)
    dq_hi = sherman_morrison_single_exit_delta(network, sol, exit_idx, g_high)
    return abs(dq_hi - dq_lo)


# ---------------------------------------------------------------------------
# Certified Robust-MDP Outer Bound (Howard Policy Iteration + Directed GTH)
# + Binary Branch-and-Bound Engine
# ---------------------------------------------------------------------------
def _directed_gth_factor(
    W_dir: np.ndarray,
    c_alpha: np.ndarray,
    c_beta: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Subtraction-free directed GTH elimination for M_dir = L_dir(W) + diag(c_a + c_b).

    W_dir[i, j] >= 0 is the directed conductance i -> j (zero diagonal).
    Returns (P_upper, L_mult, pivs) so that:
      - u_alpha (M_dir u = c_alpha) is obtained purely by nonnegative back-substitution
      - M_dir delta = r_pos (for any nonnegative r_pos >= 0) is obtained purely by
        nonnegative forward + backward substitution!
    """
    n = len(c_alpha)
    A = np.zeros((n, n + 2), dtype=float)
    A[:, :n] = W_dir
    np.fill_diagonal(A[:, :n], 0.0)
    A[:, n] = c_alpha
    A[:, n + 1] = c_beta

    P = np.zeros((n, n + 2), dtype=float)
    L_mult = np.zeros((n, n), dtype=float)
    pivs = np.zeros(n, dtype=float)

    for k in range(n):
        row = A[k, k + 1 :]
        piv = float(np.sum(row))
        if piv <= 0.0 or not np.isfinite(piv):
            raise ValueError(f"Zero or non-finite directed GTH pivot at state {k}: piv={piv}")
        pivs[k] = piv
        probs = row / piv
        P[k, k + 1 :] = probs
        if k + 1 < n:
            col = A[k + 1 :, k]
            L_mult[k + 1 :, k] = col / piv
            A[k + 1 :, k + 1 :] += col[:, None] * probs[None, :]
            idx = np.arange(k + 1, n)
            A[idx, idx] = 0.0

    return P, L_mult, pivs


def _directed_gth_solve_absorption(P: np.ndarray) -> np.ndarray:
    """Back-substitution for absorption probability u (pure nonnegative additions)."""
    n = P.shape[0]
    u = np.zeros(n, dtype=float)
    for k in range(n - 1, -1, -1):
        u[k] = P[k, n] + float(np.dot(P[k, k + 1 : n], u[k + 1 :]))
    return u


def _directed_gth_solve_rhs(P: np.ndarray, L_mult: np.ndarray, pivs: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    """Solve M_dir x = rhs for nonnegative rhs >= 0 via pure nonnegative additions."""
    n = len(pivs)
    y = rhs.astype(float, copy=True)
    for k in range(n - 1):
        if y[k] != 0.0:
            y[k + 1 :] += L_mult[k + 1 :, k] * y[k]
    x = y / pivs
    for k in range(n - 2, -1, -1):
        x[k] += float(np.dot(P[k, k + 1 : n], x[k + 1 :]))
    return x


def _lp_certified_upper(
    n_states: int,
    p0: np.ndarray,
    edges: tuple[ExchangeEdge, ...],
    w_lo: np.ndarray,
    w_hi: np.ndarray,
    c_alpha_hi: np.ndarray,
    c_beta_lo: np.ndarray,
) -> tuple[float, bool, np.ndarray | None]:
    """Compute a mathematically verified outer upper bound on max_{w in [w_lo, w_hi]} q_alpha.

    Solves the exact Robust-MDP Bellman equation (equivalent to the grounded-Laplacian
    outer-bound LP) via Howard Policy Iteration with subtraction-free directed GTH:
        min  p0^T u
        s.t. u in [0, 1]^N,
             c_{a,i}^U (1 - u_i) - c_{b,i}^L u_i
               + sum_{e=(i,j)} max{w_e^L (u_j - u_i), w_e^U (u_j - u_i)} <= 0  for all i.

    Performs a strict post-hoc residual check on the exact unscaled inequalities (with
    outward GTH inflation if needed so every single state satisfies r_i(u) <= 0.0 in
    float64). If verification fails for any reason, returns (1.0, False, None).
    """
    n_edges = len(edges)
    # Check absorbing reachability even under minimum conductances (w_lo) — note if w_lo == 0
    # disconnects a component without exits, policy iteration can still use w_hi when needed;
    # start with pi_uv = pi_vu = True (all w_hi) so the initial policy is always absorbing!
    pi_uv = np.ones(n_edges, dtype=bool)
    pi_vu = np.ones(n_edges, dtype=bool)

    u = np.ones(n_states, dtype=float)
    P = L_mult = pivs = None
    converged = False

    for _ in range(60):
        W = np.zeros((n_states, n_states), dtype=float)
        for k, e in enumerate(edges):
            w_ij = w_hi[k] if pi_uv[k] else w_lo[k]
            w_ji = w_hi[k] if pi_vu[k] else w_lo[k]
            if w_ij > 0.0:
                W[e.u, e.v] += w_ij
            if w_ji > 0.0:
                W[e.v, e.u] += w_ji
        try:
            P, L_mult, pivs = _directed_gth_factor(W, c_alpha_hi, c_beta_lo)
        except ValueError:
            return 1.0, False, None
        u = _directed_gth_solve_absorption(P)

        # Strict-improvement hysteresis (Puterman Ch. 6.4.1) prevents cycling on float64 near-ties
        new_uv = pi_uv.copy()
        new_vu = pi_vu.copy()
        for k, e in enumerate(edges):
            diff = u[e.v] - u[e.u]
            if not pi_uv[k] and diff > 1e-14:
                new_uv[k] = True
            elif pi_uv[k] and diff < -1e-14:
                new_uv[k] = False
            if not pi_vu[k] and (-diff) > 1e-14:
                new_vu[k] = True
            elif pi_vu[k] and (-diff) < -1e-14:
                new_vu[k] = False
        if np.array_equal(new_uv, pi_uv) and np.array_equal(new_vu, pi_vu):
            converged = True
            break
        pi_uv, pi_vu = new_uv, new_vu

    if not converged or P is None or L_mult is None or pivs is None:
        return 1.0, False, None

    if not np.all(np.isfinite(u)):
        return 1.0, False, None
    u = np.clip(u, 0.0, 1.0)

    def _exact_residuals(u_vec: np.ndarray) -> np.ndarray:
        r = c_alpha_hi * (1.0 - u_vec) - c_beta_lo * u_vec
        for k, e in enumerate(edges):
            if w_hi[k] <= 0.0:
                continue
            i, j = e.u, e.v
            diff_ij = u_vec[j] - u_vec[i]
            r[i] += (w_hi[k] if diff_ij >= 0.0 else w_lo[k]) * diff_ij
            r[j] += (w_hi[k] if diff_ij <= 0.0 else w_lo[k]) * (-diff_ij)
        return r

    r = _exact_residuals(u)
    if (not np.all(np.isfinite(r))) or np.any(r > 0.0):
        scale = c_alpha_hi + c_beta_lo
        for k, e in enumerate(edges):
            if w_hi[k] > 0.0:
                scale[e.u] += w_hi[k]
                scale[e.v] += w_hi[k]
        # Iterative exact GTH outward absorption (handles rare sign flips on near-ties cleanly!)
        u_cur = u.copy()
        P_cur, L_cur, piv_cur = P, L_mult, pivs
        for mult in (4.0, 64.0, 1024.0, 16384.0, 1e6):
            if not np.all(np.isfinite(r)):
                break
            r_pos = np.maximum(0.0, r) + mult * np.finfo(float).eps * scale
            delta = _directed_gth_solve_rhs(P_cur, L_cur, piv_cur, r_pos)
            if not np.all(np.isfinite(delta)):
                break
            u_try = np.minimum(1.0, u_cur + delta)
            r_try = _exact_residuals(u_try)
            if np.all(np.isfinite(u_try)) and np.all(np.isfinite(r_try)) and not np.any(r_try > 0.0):
                u = u_try
                r = r_try
                break
            # Rebuild directed M-matrix for u_try's exact active signs and continue
            W_try = np.zeros((n_states, n_states), dtype=float)
            for k, e in enumerate(edges):
                d_ij = u_try[e.v] - u_try[e.u]
                w_ij = w_hi[k] if d_ij >= 0.0 else w_lo[k]
                w_ji = w_hi[k] if d_ij <= 0.0 else w_lo[k]
                if w_ij > 0.0:
                    W_try[e.u, e.v] += w_ij
                if w_ji > 0.0:
                    W_try[e.v, e.u] += w_ji
            try:
                P_cur, L_cur, piv_cur = _directed_gth_factor(W_try, c_alpha_hi, c_beta_lo)
                u_cur, r = u_try, r_try
            except ValueError:
                break
        if (not np.all(np.isfinite(r))) or np.any(r > 0.0):
            for eta in (1e-11, 1e-9, 1e-7, 1e-5):
                u_try = (1.0 - eta) * u_cur + eta
                r_try = _exact_residuals(u_try)
                if np.all(np.isfinite(u_try)) and np.all(np.isfinite(r_try)) and not np.any(r_try > 0.0):
                    u = u_try
                    r = r_try
                    break

    if (not np.all(np.isfinite(u))) or (not np.all(np.isfinite(r))) or np.any(r > 0.0):
        return 1.0, False, u

    # Independent exact-rational outward verification (prevents even 1-ULP float64 inward rounding)
    return _verify_mdp_upper_exact_rational(
        n_states, p0, edges, w_lo, w_hi, c_alpha_hi, c_beta_lo, u
    )


def _directed_adjoint_heuristic(
    W_dir: np.ndarray,
    c_alpha: np.ndarray,
    c_beta: np.ndarray,
    p0: np.ndarray,
) -> np.ndarray:
    """Equilibrated solve of M_dir^T lam = p0 used ONLY for B&B branching prioritization
    (never affects outer-bound soundness!)."""
    n = len(c_alpha)
    M = np.diag(c_alpha + c_beta + np.sum(W_dir, axis=1)) - W_dir
    d = np.diag(M)
    if np.any(d <= 0.0):
        return np.ones(n, dtype=float)
    try:
        lam = np.linalg.solve(M.T / d[None, :], p0) / d
        if np.all(np.isfinite(lam)):
            return np.maximum(0.0, lam)
    except np.linalg.LinAlgError:
        pass
    return np.ones(n, dtype=float)


def _choose_branch_edge(
    n_states: int,
    p0: np.ndarray,
    edges: tuple[ExchangeEdge, ...],
    free_edges: list[int],
    w_lo: np.ndarray,
    w_hi: np.ndarray,
    c_alpha_hi: np.ndarray,
    c_beta_lo: np.ndarray,
    u: np.ndarray | None,
) -> int:
    """Pick the free undirected edge with the largest adjoint-weighted relaxation gap."""
    if u is None:
        return free_edges[0]
    W = np.zeros((n_states, n_states), dtype=float)
    for k, e in enumerate(edges):
        d_ij = u[e.v] - u[e.u]
        W[e.u, e.v] += w_hi[k] if d_ij >= 0.0 else w_lo[k]
        W[e.v, e.u] += w_hi[k] if d_ij <= 0.0 else w_lo[k]
    lam = _directed_adjoint_heuristic(W, c_alpha_hi, c_beta_lo, p0)

    best_e = free_edges[0]
    best_gap = -1.0
    for k in free_edges:
        e = edges[k]
        du = abs(float(u[e.u] - u[e.v]))
        dw = float(w_hi[k] - w_lo[k])
        # Both children drop the bound proportionally to min(lam_u, lam_v) * dw * du
        weight = min(float(lam[e.u]), float(lam[e.v])) + 1e-3 * (float(lam[e.u]) + float(lam[e.v]))
        gap = weight * dw * du
        if gap > best_gap:
            best_gap = gap
            best_e = k
    return best_e


def _certify_m_inv_diag_exact_rational(
    n_states: int,
    edges: tuple[ExchangeEdge, ...],
    w_lo: np.ndarray,
    c_tot_lo: np.ndarray,
) -> list[Fraction | None]:
    """Certify exact rational upper bounds R_i_cert >= (M(w_lo, c_tot_lo)^{-1})_{ii}
    for each state i via M-matrix witness verification:
      If r_hat >= 0 satisfies M_f r_hat >= e_i componentwise in exact fractions.Fraction,
      then since M_f is a nonsingular symmetric M-matrix (M_f^{-1} >= 0), r_hat[i] >= (M_f^{-1})_{ii}.
    Returns None (conservative +infinity) for any state that cannot be verified in exact Fraction.
    """
    zero = Fraction(0)
    one = Fraction(1)
    try:
        Ll, dl = _gth_ldlt_factor(n_states, edges, w_lo, c_tot_lo)
        z_f64 = _gth_solve_nonneg(Ll, dl, np.ones(n_states, dtype=float))
        if not np.all(np.isfinite(z_f64)) or np.any(z_f64 < 0.0):
            return [None] * n_states
    except ValueError:
        return [None] * n_states

    w_f = [Fraction(float(w_lo[k])) for k in range(len(edges))]
    c_f = [Fraction(float(c_tot_lo[i])) for i in range(n_states)]
    edge_uv = [(e.u, e.v) for e in edges]

    def _matvec_f(x_f: list[Fraction]) -> list[Fraction]:
        y = [c_f[i] * x_f[i] for i in range(n_states)]
        for k, (u, v) in enumerate(edge_uv):
            wk = w_f[k]
            if wk > zero:
                diff = x_f[u] - x_f[v]
                y[u] += wk * diff
                y[v] -= wk * diff
        return y

    z_f = [Fraction(float(z_f64[i])) for i in range(n_states)]
    Mz = _matvec_f(z_f)
    min_Mz = min(Mz) if Mz else zero
    out: list[Fraction | None] = [None] * n_states

    for i in range(n_states):
        ei = np.zeros(n_states, dtype=float)
        ei[i] = 1.0
        r_f64 = _gth_solve_nonneg(Ll, dl, ei)
        if not np.all(np.isfinite(r_f64)) or np.any(r_f64 < 0.0):
            continue
        r_f = [Fraction(float(r_f64[j])) for j in range(n_states)]
        Mr = _matvec_f(r_f)
        deficits = [((one if j == i else zero) - Mr[j]) for j in range(n_states)]
        max_def = max(deficits)
        if max_def <= zero:
            out[i] = r_f[i]
        elif min_Mz > zero:
            # Exact M-matrix bump: M (r + eta * z) = M r + eta * M z >= e_i on EVERY row!
            eta = (max_def / min_Mz) * Fraction(1001, 1000)
            r_hat_i = r_f[i] + eta * z_f[i]
            # Confirm exact row positivity (guards against any unexpected cancellation)
            if all(Mr[j] + eta * Mz[j] >= (one if j == i else zero) for j in range(n_states)):
                out[i] = r_hat_i
    return out


def _universal_symmetric_pinning(
    network: ConformerNetwork,
    lo: np.ndarray,
    hi: np.ndarray,
    free: list[int],
    g_exits: np.ndarray,
    pin_budget: float,
) -> tuple[np.ndarray, np.ndarray, list[int], float, Fraction]:
    """Rayleigh-Based Uniform Edge-Pinning with Exact Rational Certification:

    For each undirected exchange edge e = (i, j) with exact outward conductance interval
    w_e in [w_e^L, w_e^U]:
      1. Fast-edge bound (certified C_eff(w^U) in exact Fraction via M(w^U) u_beta >= c_beta):
         |dq/dw_e| <= C_eff^{cert}(w^U) / w_e^2 -> pinned to harmonic midpoint w_H, with exact
         worst-endpoint error evaluated over the realized outward conductance interval [w_pin^L, w_pin^U].
      2. Slow-edge bound (certified R_i^{max} >= (M(w^L)^{-1})_{ii} in exact Fraction):
         |dq/dw_e| <= max(R_i^{cert}, R_j^{cert}) -> pinned to arithmetic midpoint w_A, with exact
         worst-endpoint error evaluated over [w_pin^L, w_pin^U].
      3. Matched midpoint selection: w_H iff Delta_fast <= Delta_slow, else w_A.
      4. Multi-edge telescoping error delta_pin accumulated strictly in exact fractions.Fraction.
    """
    zero = Fraction(0)
    if not free or pin_budget <= 0.0:
        return lo.copy(), hi.copy(), list(free), 0.0, zero

    g_ref_state, comp = _component_g_ref_state(network, lo, g_exits)
    w_lo, w_hi, ca_lo, ca_hi, cb_lo, cb_hi, uf = _outward_boltzmann_box(
        network, lo, hi, g_exits, g_exits, g_ref_state, comp
    )
    if uf:
        return lo.copy(), hi.copy(), list(free), 0.0, zero
    rt = network.rt

    # 1. Exact rational per-component upper bound on C_eff(w^U)
    unique_comps = {int(c) for c in comp}
    comp_members = {c: np.where(comp == c)[0] for c in unique_comps}
    comp_p0 = {c: float(np.sum(network.p0[idx])) for c, idx in comp_members.items()}
    ca_hi_f = [Fraction(float(ca_hi[i])) for i in range(network.n_states)]
    cb_hi_f = [Fraction(float(cb_hi[i])) for i in range(network.n_states)]
    c_eff_comp_f: dict[int, Fraction] = {
        c: min(sum((ca_hi_f[int(i)] for i in idx), zero), sum((cb_hi_f[int(i)] for i in idx), zero))
        for c, idx in comp_members.items()
    }
    try:
        c_tot_u = ca_lo + cb_hi
        Lu, du = _gth_ldlt_factor(network.n_states, network.edges, w_hi, c_tot_u)
        qb_u = _gth_solve_nonneg(Lu, du, cb_hi)
        _, ok_ub, _, ub_f = _verify_mdp_upper_exact_rational_ex(
            network.n_states, network.p0, network.edges, w_hi, w_hi, cb_hi, ca_lo, qb_u
        )
        if ok_ub and ub_f is not None:
            for c, idx in comp_members.items():
                val_f = sum((ca_hi_f[int(i)] * ub_f[int(i)] for i in idx), zero)
                if val_f < c_eff_comp_f[c]:
                    c_eff_comp_f[c] = val_f
    except ValueError:
        pass

    # 2. Exact rational upper bound on escape resistance diag(M(w^L)^{-1})
    c_tot_l = ca_lo + cb_lo
    r_max_f = _certify_m_inv_diag_exact_rational(network.n_states, network.edges, w_lo, c_tot_l)

    scored: list[tuple[Fraction, int, float]] = []
    for k in free:
        e = network.edges[k]
        c_id = int(comp[e.u])
        if comp_p0[c_id] <= 0.0:
            scored.append((zero, k, float(lo[k])))
            continue
        wl, wh = float(w_lo[k]), float(w_hi[k])
        wl_f, wh_f = Fraction(wl), Fraction(wh)
        g_ref_e = float(g_ref_state[e.u])
        c_eff_f = c_eff_comp_f[c_id]

        # Fast-edge matched harmonic midpoint + exact realized outward conductance error bound
        d_fast_f: Fraction | None = None
        g_pin_fast = float(lo[k])
        if wl > 0.0 and wh > 0.0:
            w_mid_fast = 2.0 / ((1.0 / wl) + (1.0 / wh))
            g_pin_fast = float(np.clip(g_ref_e - rt * math.log(w_mid_fast / e.degeneracy), lo[k], hi[k]))
            _, _, wp_lo_f, wp_hi_f, uf_p = _outward_exp_bounds(g_pin_fast, g_ref_e, rt, e.degeneracy)
            if (not uf_p) and wp_lo_f > zero and wp_hi_f > zero:
                inv_span = max(
                    abs(Fraction(1) / wl_f - Fraction(1) / wp_lo_f),
                    abs(Fraction(1) / wl_f - Fraction(1) / wp_hi_f),
                    abs(Fraction(1) / wh_f - Fraction(1) / wp_lo_f),
                    abs(Fraction(1) / wh_f - Fraction(1) / wp_hi_f),
                )
                d_fast_f = c_eff_f * inv_span

        # Slow-edge matched arithmetic midpoint + exact realized outward conductance error bound
        d_slow_f: Fraction | None = None
        g_pin_slow = float(hi[k])
        ru_f, rv_f = r_max_f[e.u], r_max_f[e.v]
        if ru_f is not None and rv_f is not None:
            rm_f = ru_f if ru_f >= rv_f else rv_f
            w_mid_slow = 0.5 * (wl + wh)
            if w_mid_slow > 0.0:
                g_pin_slow = float(np.clip(g_ref_e - rt * math.log(w_mid_slow / e.degeneracy), lo[k], hi[k]))
            else:
                g_pin_slow = float(hi[k])
            _, _, wp_lo_f, wp_hi_f, uf_p = _outward_exp_bounds(g_pin_slow, g_ref_e, rt, e.degeneracy)
            if not uf_p:
                w_span = max(
                    abs(wh_f - wp_lo_f),
                    abs(wh_f - wp_hi_f),
                    abs(wl_f - wp_lo_f),
                    abs(wl_f - wp_hi_f),
                )
                d_slow_f = rm_f * w_span

        if d_fast_f is not None and (d_slow_f is None or d_fast_f <= d_slow_f):
            scored.append((d_fast_f, k, g_pin_fast))
        elif d_slow_f is not None:
            scored.append((d_slow_f, k, g_pin_slow))

    scored.sort(key=lambda x: x[0])
    lo_p = lo.copy()
    hi_p = hi.copy()
    budget_f = Fraction(float(pin_budget))
    pin_err_f = zero
    pinned_set: set[int] = set()
    for d_k_f, k, g_pin in scored:
        if pin_err_f + d_k_f <= budget_f:
            lo_p[k] = g_pin
            hi_p[k] = g_pin
            pin_err_f += d_k_f
            pinned_set.add(k)
    active = [k for k in free if k not in pinned_set]
    return lo_p, hi_p, active, _fraction_to_float_up(pin_err_f), pin_err_f


def _heuristic_vertex_extreme(
    network: ConformerNetwork,
    lo: np.ndarray,
    hi: np.ndarray,
    free: list[int],
    g_exits: np.ndarray,
    maximize: bool,
    n_restarts: int = 8,
    seed: int = 0,
    extra_starts: Sequence[np.ndarray] = (),
) -> tuple[float, np.ndarray]:
    """Fast multi-start steepest single-bit vertex search (provides feasible INNER bound)."""
    sign = 1.0 if maximize else -1.0
    rng = np.random.default_rng(seed)
    # Safe finite midpoint for [finite, +inf] missing-edge intervals (avoids inf - inf NaN)
    fin_lo = np.isfinite(lo)
    fin_hi = np.isfinite(hi)
    mid = np.where(fin_lo & fin_hi, 0.5 * (lo + hi), np.where(fin_lo, lo + 5.0, lo))
    q75 = np.where(fin_lo & fin_hi, 0.25 * lo + 0.75 * hi, np.where(fin_lo, lo + 10.0, lo))
    sol_mid = solve_network(network, mid, g_exits, compute_r_eff=False, accurate_flux=False)

    starts: list[np.ndarray] = [
        lo.copy(),
        hi.copy(),
        np.where(sign * sol_mid.dq_dg >= 0.0, hi, lo),
    ]
    for s0 in extra_starts:
        starts.append(np.asarray(s0, dtype=float).copy())

    # Box-projected ascent from 3 continuous seeds before vertex rounding
    for g0 in (lo.copy(), mid.copy(), q75.copy()):
        g_c = g0.copy()
        for step_sz in (2.0, 1.5, 1.0, 0.5):
            sol_c = solve_network(network, g_c, g_exits, compute_r_eff=False, accurate_flux=False)
            grad = sign * sol_c.dq_dg
            for idx in free:
                if abs(grad[idx]) > 1e-12 and math.isfinite(g_c[idx]):
                    g_c[idx] = float(np.clip(g_c[idx] + step_sz * np.sign(grad[idx]), lo[idx], hi[idx]))
        sol_c = solve_network(network, g_c, g_exits, compute_r_eff=False, accurate_flux=False)
        v_round = lo.copy()
        for idx in free:
            if abs(sol_c.dq_dg[idx]) > 1e-12:
                v_round[idx] = hi[idx] if (sign * sol_c.dq_dg[idx] > 0.0) else lo[idx]
            elif not math.isfinite(hi[idx]):
                v_round[idx] = hi[idx] if not math.isfinite(g_c[idx]) else lo[idx]
            else:
                v_round[idx] = hi[idx] if (g_c[idx] - lo[idx] > hi[idx] - g_c[idx]) else lo[idx]
        starts.append(v_round)

    m = len(free)
    for _ in range(n_restarts):
        v = lo.copy()
        bits = rng.integers(0, 2, size=m)
        for b, idx in zip(bits, free):
            v[idx] = hi[idx] if b else lo[idx]
        starts.append(v)

    free_set = set(free)
    for s in starts:
        for k in range(network.n_edges):
            if k not in free_set:
                s[k] = lo[k]

    free_arr = np.asarray(free, dtype=np.intp)
    eu_f = network._edge_u[free_arr] if m > 0 else np.empty(0, dtype=np.intp)
    ev_f = network._edge_v[free_arr] if m > 0 else np.empty(0, dtype=np.intp)
    elog_f = network._edge_log_deg[free_arr] if m > 0 else np.empty(0, dtype=float)
    lo_f = lo[free_arr] if m > 0 else np.empty(0, dtype=float)
    hi_f = hi[free_arr] if m > 0 else np.empty(0, dtype=float)
    rt = network.rt

    best_val = -float("inf")
    best_g = lo.copy()
    for g_cur in starts:
        sol = solve_network(network, g_cur, g_exits, accurate_flux=False)
        for _ in range(40):
            if m == 0:
                break
            other_f = np.where(g_cur[free_arr] == hi_f, lo_f, hi_f)
            gref_s = sol.g_ref_state if sol.g_ref_state is not None else np.full(network.n_states, sol.g_ref)
            gref_u = gref_s[eu_f]
            gref_v = gref_s[ev_f]
            same_ref = gref_u == gref_v
            fin_oth = np.isfinite(other_f)
            # Vectorized fast Sherman-Morrison across all free edges
            arg = np.where(fin_oth, -(other_f - gref_u) / rt + elog_f, -1e9)
            ok_arg = (~fin_oth) | ((arg >= _UNDERFLOW_ARG_LIMIT) & (arg <= _OVERFLOW_ARG_LIMIT))
            w_new = np.where(fin_oth & ok_arg, np.exp(np.clip(arg, -700.0, 700.0)), 0.0)
            w_old = sol.w_edges[free_arr]
            dw = w_new - w_old
            r_eff_f = sol.r_eff[free_arr]
            denom = 1.0 + dw * r_eff_f
            fast_ok = same_ref & ok_arg & (denom > 1e-12) & np.isfinite(denom)
            dlam = sol.lam[eu_f] - sol.lam[ev_f]
            dq = sol.q_states[eu_f] - sol.q_states[ev_f]
            gains = np.where(fast_ok, -sign * (dw * dlam * dq) / np.where(fast_ok, denom, 1.0), -float("inf"))
            # Exact fallback only for edges failing fast_ok
            if not np.all(fast_ok):
                for pos in np.flatnonzero(~fast_ok):
                    idx_e = int(free_arr[pos])
                    gains[pos] = sign * sherman_morrison_single_edge_delta(network, sol, idx_e, float(other_f[pos]))
            best_pos = int(np.argmax(gains))
            if gains[best_pos] > 1e-12:
                best_idx = int(free_arr[best_pos])
                g_cur[best_idx] = float(other_f[best_pos])
                sol = solve_network(network, g_cur, g_exits, accurate_flux=False)
            else:
                break
        val = sign * sol.q_alpha
        if val > best_val:
            best_val = val
            best_g = g_cur.copy()

    return sign * best_val, best_g


def _bnb_certified_max(
    network: ConformerNetwork,
    lo: np.ndarray,
    hi: np.ndarray,
    free: list[int],
    g_exits_opt: np.ndarray,
    maximize_target: bool,
    gap_tol: float = 1e-5,
    max_nodes: int = 300,
    n_restarts: int = 8,
    seed: int = 0,
    stop_outer_below: float | None = None,
    initial_incumbent: tuple[float, np.ndarray] | None = None,
) -> tuple[float, float, np.ndarray, bool, int]:
    """Certified binary Branch-and-Bound for max q_alpha (if maximize_target=True)
    or max q_beta = 1 - min q_alpha (if maximize_target=False).

    Returns (inner_max, outer_max, g_at_inner_max, outer_valid, n_nodes_expanded),
    guaranteeing inner_max <= true_max <= outer_max whenever outer_valid is True.
    """
    # Build complementary network if minimizing q_alpha (maximizing q_beta)
    if maximize_target:
        work_net = network
    else:
        comp_exits = tuple(
            ChemicalExit(ex.state, ex.g_ts, not ex.is_target, ex.label, ex.degeneracy)
            for ex in network.exits
        )
        work_net = ConformerNetwork(
            n_states=network.n_states,
            p0=network.p0,
            edges=network.edges,
            exits=comp_exits,
            temperature=network.temperature,
            name=network.name,
            state_labels=network.state_labels,
        )

    # Compute strictly outward binary64 weight bounds across [lo, hi] AND individually
    # at each fixed corner (lo -> [w_fast_lo, w_fast_hi], hi -> [w_slow_lo, w_slow_hi])
    # so fixing an edge in B&B ALWAYS encloses its true exponential conductance!
    g_ref_state, comp = _component_g_ref_state(work_net, lo, g_exits_opt)
    w_fast_lo, w_fast_hi, _, c_alpha_hi, c_beta_lo, _, uf_f = _outward_boltzmann_box(
        work_net, lo, lo, g_exits_opt, g_exits_opt, g_ref_state, comp
    )
    w_slow_lo, w_slow_hi, _, _, _, _, uf_s = _outward_boltzmann_box(
        work_net, hi, hi, g_exits_opt, g_exits_opt, g_ref_state, comp
    )
    if uf_f or uf_s:
        return 0.0, 1.0, lo.copy(), False, 0
    w_lo_all = np.minimum(w_slow_lo, w_fast_lo)
    w_hi_all = np.maximum(w_slow_hi, w_fast_hi)

    # 1. Strong feasible inner incumbent (reuse clipped caller incumbent if provided to avoid redundant search!)
    if initial_incumbent is not None:
        g_seed = np.clip(np.asarray(initial_incumbent[1], dtype=float), lo, hi)
        inc_val = solve_q_only(work_net, g_seed, g_exits_opt)
        inc_g = g_seed
    else:
        inc_val, inc_g = _heuristic_vertex_extreme(
            work_net, lo, hi, free, g_exits_opt, maximize=True, n_restarts=n_restarts, seed=seed
        )

    # 2. Root LP outer bound
    root_ub, root_ok, root_u = _lp_certified_upper(
        work_net.n_states, work_net.p0, work_net.edges, w_lo_all, w_hi_all, c_alpha_hi, c_beta_lo
    )
    if root_ok and root_ub < inc_val - 1e-9:
        # Sanity guard: mathematically impossible unless numerical anomaly
        root_ok = False
        root_ub = 1.0

    if not root_ok:
        return inc_val, 1.0, inc_g, False, 1

    # Also test vertex rounded from LP solution u (often hits the exact global optimum immediately!)
    if root_u is not None:
        v_lp = lo.copy()
        for k in free:
            e = work_net.edges[k]
            # Try setting edge according to u gradient sign? Test both LP-rounded vertex & polish
            v_lp[k] = lo[k] if (root_u[e.u] - root_u[e.v]) >= 0.0 else hi[k]
        q_lp_v = solve_network(work_net, v_lp, g_exits_opt, compute_r_eff=False, accurate_flux=False).q_alpha
        if q_lp_v > inc_val:
            inc_val, inc_g = q_lp_v, v_lp

    if (stop_outer_below is not None and root_ub <= stop_outer_below) or (
        root_ub - inc_val <= gap_tol
        and (stop_outer_below is None or root_ub <= stop_outer_below or inc_val > stop_outer_below)
    ):
        return inc_val, max(inc_val, root_ub), inc_g, True, 1

    # Priority queue (max-heap by -ub): entries are (-ub, node_id, fixed_dict, u_vec)
    # fixed_dict maps edge_idx -> 0 (fixed to lo => w_hi) or 1 (fixed to hi => w_lo)
    counter = 0
    heap: list[tuple[float, int, dict[int, int], np.ndarray | None]] = [
        (-root_ub, counter, {}, root_u)
    ]
    nodes_expanded = 1
    outer_valid = True
    # Conservative accumulator for upper bounds of any subtrees pruned by gap_tol
    pruned_ub = -1.0

    while heap and nodes_expanded < max_nodes:
        neg_ub, _, fixed, u_vec = heapq.heappop(heap)
        cur_ub = -neg_ub
        eff_ub = max(cur_ub, pruned_ub)

        if stop_outer_below is not None and eff_ub <= stop_outer_below:
            # Sufficient to certify tolerance without expanding further!
            return inc_val, max(inc_val, eff_ub), inc_g, outer_valid, nodes_expanded

        if cur_ub <= inc_val + 1e-12:
            # Remaining nodes all have ub <= cur_ub <= inc_val (+eps) -> globally optimal!
            return inc_val, max(inc_val, eff_ub), inc_g, outer_valid, nodes_expanded

        if cur_ub <= inc_val + gap_tol and (
            stop_outer_below is None or eff_ub <= stop_outer_below or inc_val > stop_outer_below
        ):
            # All open nodes <= cur_ub <= inc_val + gap_tol, and pruned_ub is preserved!
            return inc_val, max(inc_val, eff_ub), inc_g, outer_valid, nodes_expanded

        rem = [k for k in free if k not in fixed]
        if not rem:
            # Leaf: certify in exact rational arithmetic on its exact outward conductance box!
            w_lo_lf = w_lo_all.copy()
            w_hi_lf = w_hi_all.copy()
            g_leaf = lo.copy()
            for k, bit in fixed.items():
                if bit == 0:
                    g_leaf[k] = lo[k]
                    w_lo_lf[k] = w_fast_lo[k]
                    w_hi_lf[k] = w_fast_hi[k]
                else:
                    g_leaf[k] = hi[k]
                    w_lo_lf[k] = w_slow_lo[k]
                    w_hi_lf[k] = w_slow_hi[k]
            lf_ub, lf_ok, _ = _lp_certified_upper(
                work_net.n_states, work_net.p0, work_net.edges, w_lo_lf, w_hi_lf, c_alpha_hi, c_beta_lo
            )
            if not lf_ok:
                outer_valid = False
                lf_ub = 1.0
            if lf_ub > pruned_ub:
                pruned_ub = lf_ub
            q_leaf = solve_network(work_net, g_leaf, g_exits_opt, compute_r_eff=False, accurate_flux=False).q_alpha
            if q_leaf > inc_val:
                inc_val, inc_g = q_leaf, g_leaf
            continue

        # Select branching edge with largest adjoint-weighted relaxation slack
        w_lo_cur = w_lo_all.copy()
        w_hi_cur = w_hi_all.copy()
        for k, b in fixed.items():
            if b == 0:
                w_lo_cur[k] = w_fast_lo[k]
                w_hi_cur[k] = w_fast_hi[k]
            else:
                w_lo_cur[k] = w_slow_lo[k]
                w_hi_cur[k] = w_slow_hi[k]
        b_edge = _choose_branch_edge(
            work_net.n_states,
            work_net.p0,
            work_net.edges,
            rem,
            w_lo_cur,
            w_hi_cur,
            c_alpha_hi,
            c_beta_lo,
            u_vec,
        )

        for bit in (0, 1):
            child_fixed = dict(fixed)
            child_fixed[b_edge] = bit
            child_rem = [k for k in rem if k != b_edge]

            w_lo_c = w_lo_all.copy()
            w_hi_c = w_hi_all.copy()
            for k, b in child_fixed.items():
                if b == 0:
                    w_lo_c[k] = w_fast_lo[k]  # fixed to G_lo => exact outward [w_fast_lo, w_fast_hi]
                    w_hi_c[k] = w_fast_hi[k]
                else:
                    w_lo_c[k] = w_slow_lo[k]  # fixed to G_hi => exact outward [w_slow_lo, w_slow_hi]
                    w_hi_c[k] = w_slow_hi[k]

            c_ub, c_ok, c_u = _lp_certified_upper(
                work_net.n_states, work_net.p0, work_net.edges, w_lo_c, w_hi_c, c_alpha_hi, c_beta_lo
            )
            nodes_expanded += 1
            if not c_ok:
                outer_valid = False
                c_ub = 1.0
                c_u = None

            if not child_rem:
                if c_ub > pruned_ub:
                    pruned_ub = c_ub
                g_leaf = lo.copy()
                for k, b in child_fixed.items():
                    g_leaf[k] = hi[k] if b else lo[k]
                q_leaf = solve_q_only(work_net, g_leaf, g_exits_opt)
                if q_leaf > inc_val:
                    inc_val, inc_g = q_leaf, g_leaf
                continue

            # Update incumbent with child's LP-corner feasible vertex if promising
            if c_ub > inc_val:
                g_try = lo.copy()
                for k, b in child_fixed.items():
                    g_try[k] = hi[k] if b else lo[k]
                if c_u is not None:
                    for k in child_rem:
                        e = work_net.edges[k]
                        g_try[k] = lo[k] if (c_u[e.u] - c_u[e.v]) >= 0.0 else hi[k]
                q_try = solve_q_only(work_net, g_try, g_exits_opt)
                if q_try > inc_val:
                    inc_val, inc_g = q_try, g_try

            # Keep subtree if gap > gap_tol OR if it exceeds stop_outer_below while
            # incumbent is still <= stop_outer_below; otherwise record c_ub conservatively!
            need_expand = (c_ub > inc_val + gap_tol) or (
                stop_outer_below is not None
                and c_ub > stop_outer_below
                and c_ub > inc_val + 1e-12
                and inc_val <= stop_outer_below
            )
            if need_expand:
                counter += 1
                heapq.heappush(heap, (-c_ub, counter, child_fixed, c_u))
            else:
                if c_ub > pruned_ub:
                    pruned_ub = c_ub

    # Global certified upper bound is max(inc_val, max remaining open node ub, max pruned ub)
    if heap:
        global_ub = max(inc_val, -heap[0][0], pruned_ub)
    else:
        global_ub = max(inc_val, pruned_ub)
    return inc_val, global_ub, inc_g, outer_valid, nodes_expanded


@dataclass(frozen=True)
class BoxBoundResult:
    """Global min/max of q_alpha over uncertainty box B = prod_e [L_e, U_e] x prod_r [L_r, U_r].

    Fields `q_min`, `q_max`, `width` ALWAYS report the conservative outer bound
    when certified (or exact enumeration), NEVER an uncertified underestimate.
    Inner feasible vertex bounds are reported separately in `q_min_inner`,
    `q_max_inner`, `inner_width`, `g_at_min`, `g_at_max`.
    """

    q_min: float
    q_max: float
    width: float
    g_at_min: np.ndarray
    g_at_max: np.ndarray
    exact_enumeration: bool
    # Extended certification diagnostics:
    q_min_inner: float = 0.0
    q_max_inner: float = 1.0
    inner_width: float = 1.0
    q_min_outer: float = 0.0
    q_max_outer: float = 1.0
    outer_width: float = 1.0
    certified: bool = False
    bnb_nodes: int = 0
    optimality_gap: float = 0.0
    g_exits_at_min: np.ndarray | None = None
    g_exits_at_max: np.ndarray | None = None
    active_edges: tuple[int, ...] = ()
    pin_error: float = 0.0
    used_bnb: bool = False
    coverage_verified: bool | None = None
    abstention_reason: str | None = None

    @property
    def solver_certified(self) -> bool:
        """Mathematical certification over the stated barrier box B (distinct from physical coverage)."""
        return self.certified


def _box_has_active_underflow(
    network: ConformerNetwork,
    lo: np.ndarray,
    hi: np.ndarray,
    ex_lo: np.ndarray,
    ex_hi: np.ndarray,
) -> bool:
    """Detect if any active connected component spans > 700 RT across finite box barriers,
    which would cause finite Boltzmann weights to underflow into float64 subnormal/zero."""
    rt = network.rt
    comp = _connected_component_ids(network.n_states, network.edges, lo)
    active_comps = {int(comp[i]) for i in range(network.n_states) if float(network.p0[i]) > 0.0}
    comp_min: dict[int, float] = {}
    comp_max: dict[int, float] = {}

    def _upd(c: int, val: float) -> None:
        if c not in active_comps:
            return
        if c not in comp_min or val < comp_min[c]:
            comp_min[c] = val
        if c not in comp_max or val > comp_max[c]:
            comp_max[c] = val

    for r, ex in enumerate(network.exits):
        c = int(comp[ex.state])
        shift = rt * math.log(ex.degeneracy)
        _upd(c, float(ex_lo[r]) - shift)
        _upd(c, float(ex_hi[r]) - shift)

    for k, e in enumerate(network.edges):
        c = int(comp[e.u])
        shift = rt * math.log(e.degeneracy)
        if np.isfinite(lo[k]):
            _upd(c, float(lo[k]) - shift)
        if np.isfinite(hi[k]):
            _upd(c, float(hi[k]) - shift)

    for c in active_comps:
        if c in comp_min and c in comp_max:
            if (comp_max[c] - comp_min[c]) / rt > abs(_UNDERFLOW_ARG_LIMIT):
                return True
    return False


def _exact_enum_one_side(
    network: ConformerNetwork,
    lo: np.ndarray,
    hi: np.ndarray,
    free: list[int],
    g_exits: np.ndarray,
    maximize: bool,
) -> tuple[float, np.ndarray]:
    """Exact 2^|free| GTH enumeration for a single extreme (max or min)."""
    m = len(free)
    if m == 0:
        return solve_q_only(network, lo, g_exits), lo.copy()
    g_try = lo.copy()
    best_q = -float("inf") if maximize else float("inf")
    best_g = lo.copy()
    for mask in range(1 << m):
        for bit, idx in enumerate(free):
            g_try[idx] = hi[idx] if (mask >> bit) & 1 else lo[idx]
        q = solve_q_only(network, g_try, g_exits)
        if (maximize and q > best_q) or (not maximize and q < best_q):
            best_q = q
            best_g = g_try.copy()
    return best_q, best_g


def _certify_enum_all_vertices_one_side(
    network: ConformerNetwork,
    lo: np.ndarray,
    hi: np.ndarray,
    free: list[int],
    g_exits: np.ndarray,
    maximize: bool,
) -> tuple[float, float, np.ndarray, bool]:
    """Certify ALL 2^|free| vertices individually in exact rational arithmetic (no reliance
    on float64 ordering across unverified vertices!). Precomputes exact outward energy-to-conductance
    intervals once for lo and hi corners so certifying all 2^m vertices stays fast.
    Returns (best_inner_f64, certified_outer_f64, best_g, ok).
    """
    m = len(free)
    g_ref_state, comp = _component_g_ref_state(network, lo, g_exits)
    # Precompute exact outward conductance intervals for lo-corner (fast) and hi-corner (slow)
    w_fast_lo, w_fast_hi, ca_lo, ca_hi, cb_lo, cb_hi, uf_f = _outward_boltzmann_box(
        network, lo, lo, g_exits, g_exits, g_ref_state, comp
    )
    w_slow_lo, w_slow_hi, _, _, _, _, uf_s = _outward_boltzmann_box(
        network, hi, hi, g_exits, g_exits, g_ref_state, comp
    )
    if uf_f or uf_s:
        return (0.0 if maximize else 1.0), (1.0 if maximize else 0.0), lo.copy(), False

    p0_sum_f = sum((Fraction(float(x)) for x in network.p0), Fraction(0))
    g_try = lo.copy()
    w_v_lo = w_fast_lo.copy()
    w_v_hi = w_fast_hi.copy()
    c_tot_mid = 0.5 * (ca_lo + ca_hi + cb_lo + cb_hi)
    ca_mid = 0.5 * (ca_lo + ca_hi)
    cb_mid = 0.5 * (cb_lo + cb_hi)
    # Use extreme exit box directly for the candidate witness so Bellman residual <= 0 on Check #1!
    c_tot_ext = (ca_hi + cb_lo) if maximize else (cb_hi + ca_lo)
    c_rhs_ext = ca_hi if maximize else cb_hi
    c_opp_ext = cb_lo if maximize else ca_lo
    eps_f64 = np.finfo(float).eps

    best_in = -float("inf") if maximize else float("inf")
    best_out_f: Fraction | None = None
    best_g = lo.copy()
    for mask in range(1 << m):
        for bit, idx in enumerate(free):
            if (mask >> bit) & 1:
                g_try[idx] = hi[idx]
                w_v_lo[idx] = w_slow_lo[idx]
                w_v_hi[idx] = w_slow_hi[idx]
            else:
                g_try[idx] = lo[idx]
                w_v_lo[idx] = w_fast_lo[idx]
                w_v_hi[idx] = w_fast_hi[idx]
        w_mid = 0.5 * (w_v_lo + w_v_hi)
        try:
            L_pos, d = _gth_ldlt_factor(network.n_states, network.edges, w_mid, c_tot_ext)
            q_st = _gth_solve_nonneg(L_pos, d, c_rhs_ext)
            q_in = float(np.dot(network.p0, q_st)) if maximize else float(1.0 - np.dot(network.p0, q_st))
            # Always apply a tiny symmetric outward nudge using the ALREADY-FACTORED (L_pos, d) so exact
            # dyadic verification succeeds immediately on Check #1 without extra directed-GTH solves!
            u_cand = np.clip(q_st, 0.0, 1.0)
            r_est = c_rhs_ext * (1.0 - u_cand) - c_opp_ext * u_cand
            scale_v = c_tot_ext.copy()
            for k_e, e_obj in enumerate(network.edges):
                wh_k = w_v_hi[k_e]
                if wh_k <= 0.0:
                    continue
                scale_v[e_obj.u] += wh_k
                scale_v[e_obj.v] += wh_k
                diff_ij = u_cand[e_obj.v] - u_cand[e_obj.u]
                wl_k = w_v_lo[k_e]
                r_est[e_obj.u] += (wh_k if diff_ij >= 0.0 else wl_k) * diff_ij
                r_est[e_obj.v] += (wh_k if diff_ij <= 0.0 else wl_k) * (-diff_ij)
            delta_u = _gth_solve_nonneg(L_pos, d, np.maximum(0.0, r_est) + 16.0 * eps_f64 * scale_v)
            if np.all(np.isfinite(delta_u)) and float(np.dot(network.p0, delta_u)) <= 1e-11:
                u_cand = np.minimum(1.0, u_cand + delta_u)
            q_hi_v, ok_v, _ = _verify_mdp_upper_exact_rational(
                network.n_states, network.p0, network.edges, w_v_lo, w_v_hi, c_rhs_ext, c_opp_ext, u_cand
            )
        except ValueError:
            return (0.0 if maximize else 1.0), (1.0 if maximize else 0.0), best_g, False
        if not ok_v:
            return (0.0 if maximize else 1.0), (1.0 if maximize else 0.0), best_g, False
        if maximize:
            if q_in > best_in:
                best_in = q_in
                best_g = g_try.copy()
            cand_f = Fraction(q_hi_v)
            if best_out_f is None or cand_f > best_out_f:
                best_out_f = cand_f
        else:
            if q_in < best_in:
                best_in = q_in
                best_g = g_try.copy()
            cand_f = max(Fraction(0), p0_sum_f - Fraction(q_hi_v))
            if best_out_f is None or cand_f < best_out_f:
                best_out_f = cand_f
    if best_out_f is None:
        return (0.0 if maximize else 1.0), (1.0 if maximize else 0.0), best_g, False
    out_f64 = min(1.0, _fraction_to_float_up(best_out_f)) if maximize else max(0.0, _fraction_to_float_down(best_out_f))
    return best_in, out_f64, best_g, True


def box_uncertainty_bound(
    network: ConformerNetwork,
    lower: Sequence[float],
    upper: Sequence[float],
    unrefined_indices: Sequence[int] | None = None,
    exact_threshold: int = 10,
    n_restarts: int = 12,
    seed: int = 0,
    exit_lower: Sequence[float] | None = None,
    exit_upper: Sequence[float] | None = None,
    use_certified_bnb: bool = True,
    bnb_gap_tol: float = 1e-5,
    max_bnb_nodes: int = 200,
    pin_budget: float | None = None,
    target_width: float | None = None,
    certify_only_if_inner_le: float | None = None,
    p0_vertices: Sequence[Sequence[float]] | None = None,
) -> BoxBoundResult:
    """Compute certified outer bounds and feasible inner vertex bounds of q_alpha over B.

    - Supports uncertain exchange barriers [lower, upper] AND optional uncertain
      chemical exit barriers [exit_lower, exit_upper].
    - Because q_alpha is globally monotonic in every chemical exit barrier:
        * Max q_alpha sets target exits to exit_lower and competing exits to exit_upper.
        * Min q_alpha sets target exits to exit_upper and competing exits to exit_lower.
    - For exchange edges:
        * If m <= exact_threshold: enumerates all 2^m vertices via GTH (100% exact).
        * If m > exact_threshold and use_certified_bnb=True: runs LP-certified binary
          branch-and-bound, returning mathematically verified outer bounds [q_min_outer,
          q_max_outer] alongside feasible vertex inner bounds [q_min_inner, q_max_inner].
        * If use_certified_bnb=False: runs uncertified heuristic vertex search ONLY
          (for ablation benchmarks), marking certified=False and outer=[0, 1].
    - If pin_budget is None (default), uses an adaptive budget when target_width is set
      and 0.002 otherwise; passing an explicit non-negative float (including 0.0) is
      strictly respected without overriding.
    """
    if exact_threshold < 0:
        raise ValueError(f"exact_threshold must be >= 0, got {exact_threshold}")
    if max_bnb_nodes < 1:
        raise ValueError(f"max_bnb_nodes must be >= 1, got {max_bnb_nodes}")
    if not np.isfinite(bnb_gap_tol) or bnb_gap_tol < 0.0:
        raise ValueError(f"bnb_gap_tol must be finite and >= 0, got {bnb_gap_tol}")
    if pin_budget is not None and (not np.isfinite(pin_budget) or float(pin_budget) < 0.0):
        raise ValueError(f"pin_budget must be finite and >= 0, got {pin_budget}")

    # Optional convex-polytope initial distribution certification (p0 in conv(p0_vertices)):
    # Since q_alpha = p0^T q(w, c) is linear in p0, global extrema over B x P lie at vertices of P!
    if p0_vertices is not None:
        verts = [np.asarray(v, dtype=float) for v in p0_vertices]
        if not verts:
            raise ValueError("p0_vertices must be non-empty when provided")
        sub_results: list[BoxBoundResult] = []
        for p_v in verts:
            net_v = ConformerNetwork(
                n_states=network.n_states,
                p0=p_v,
                edges=network.edges,
                exits=network.exits,
                temperature=network.temperature,
                name=network.name,
                state_labels=network.state_labels,
            )
            sub_results.append(
                box_uncertainty_bound(
                    net_v,
                    lower=lower,
                    upper=upper,
                    unrefined_indices=unrefined_indices,
                    exact_threshold=exact_threshold,
                    n_restarts=n_restarts,
                    seed=seed,
                    exit_lower=exit_lower,
                    exit_upper=exit_upper,
                    use_certified_bnb=use_certified_bnb,
                    bnb_gap_tol=bnb_gap_tol,
                    max_bnb_nodes=max_bnb_nodes,
                    pin_budget=pin_budget,
                    target_width=target_width,
                    certify_only_if_inner_le=None,
                    p0_vertices=None,
                )
            )
        all_cert = all(r.certified for r in sub_results)
        min_in_r = min(sub_results, key=lambda r: r.q_min_inner)
        max_in_r = max(sub_results, key=lambda r: r.q_max_inner)
        q_min_in = min_in_r.q_min_inner
        q_max_in = max_in_r.q_max_inner
        in_w = max(0.0, q_max_in - q_min_in) if (np.isfinite(q_min_in) and np.isfinite(q_max_in)) else float("nan")
        q_min_out = min(r.q_min_outer for r in sub_results) if all_cert else 0.0
        q_max_out = max(r.q_max_outer for r in sub_results) if all_cert else 1.0
        out_w = _fraction_to_float_up(Fraction(q_max_out) - Fraction(q_min_out)) if all_cert else 1.0
        return BoxBoundResult(
            q_min=q_min_out if all_cert else q_min_in,
            q_max=q_max_out if all_cert else q_max_in,
            width=out_w if all_cert else in_w,
            g_at_min=min_in_r.g_at_min,
            g_at_max=max_in_r.g_at_max,
            exact_enumeration=all(r.exact_enumeration for r in sub_results),
            q_min_inner=q_min_in,
            q_max_inner=q_max_in,
            inner_width=in_w,
            q_min_outer=q_min_out,
            q_max_outer=q_max_out,
            outer_width=out_w,
            certified=all_cert,
            bnb_nodes=sum(r.bnb_nodes for r in sub_results),
            optimality_gap=max(0.0, out_w - in_w) if np.isfinite(in_w) else 1.0,
            g_exits_at_min=min_in_r.g_exits_at_min,
            g_exits_at_max=max_in_r.g_exits_at_max,
            active_edges=tuple(sorted({k for r in sub_results for k in r.active_edges})),
            pin_error=max(r.pin_error for r in sub_results),
            used_bnb=any(r.used_bnb for r in sub_results),
        )

    lo = _validate_barriers(lower, network.n_edges, "lower", allow_pos_inf=True)
    hi = _validate_barriers(upper, network.n_edges, "upper", allow_pos_inf=True)
    if np.any(lo > hi):
        raise ValueError("Invalid exchange interval: found lower[k] > upper[k]")

    if exit_lower is None and exit_upper is None:
        ex_lo = network.exit_barriers()
        ex_hi = ex_lo.copy()
    else:
        if exit_lower is None or exit_upper is None:
            raise ValueError("Both exit_lower and exit_upper must be provided together")
        ex_lo = _validate_barriers(exit_lower, network.n_exits, "exit_lower", allow_pos_inf=False)
        ex_hi = _validate_barriers(exit_upper, network.n_exits, "exit_upper", allow_pos_inf=False)
        if np.any(ex_lo > ex_hi):
            raise ValueError("Invalid exit interval: found exit_lower[r] > exit_upper[r]")

    # Monotone exit corners for maximizing vs minimizing q_alpha
    g_ex_max = np.array(
        [ex_lo[r] if ex.is_target else ex_hi[r] for r, ex in enumerate(network.exits)],
        dtype=float,
    )
    g_ex_min = np.array(
        [ex_hi[r] if ex.is_target else ex_lo[r] for r, ex in enumerate(network.exits)],
        dtype=float,
    )

    nonzero_edges = [k for k in range(network.n_edges) if hi[k] > lo[k]]
    if unrefined_indices is None:
        free = nonzero_edges
    else:
        seen_idx: set[int] = set()
        free = []
        for raw_k in unrefined_indices:
            k = int(raw_k)
            if not (0 <= k < network.n_edges):
                raise ValueError(f"unrefined_indices contains out-of-range edge index {k}")
            if k not in seen_idx:
                seen_idx.add(k)
                if hi[k] > lo[k]:
                    free.append(k)
        omitted = [k for k in nonzero_edges if k not in seen_idx]
        if omitted:
            raise ValueError(
                f"unrefined_indices omits edge(s) {omitted} that have nonzero interval width"
            )

    # Hard soundness guard: if any active connected component spans > 700 RT across finite
    # barriers in the uncertainty box, refuse to issue a float64 certificate!
    if _box_has_active_underflow(network, lo, hi, ex_lo, ex_hi):
        return BoxBoundResult(
            q_min=0.0,
            q_max=1.0,
            width=1.0,
            g_at_min=lo.copy(),
            g_at_max=hi.copy(),
            exact_enumeration=False,
            q_min_inner=float("nan"),
            q_max_inner=float("nan"),
            inner_width=float("nan"),
            q_min_outer=0.0,
            q_max_outer=1.0,
            outer_width=1.0,
            certified=False,
            bnb_nodes=0,
            optimality_gap=1.0,
            g_exits_at_min=g_ex_min,
            g_exits_at_max=g_ex_max,
            active_edges=tuple(free),
            used_bnb=False,
        )

    m = len(free)
    if m == 0:
        sol_min = solve_network(network, lo, g_ex_min, compute_r_eff=False, accurate_flux=False)
        sol_max = solve_network(network, lo, g_ex_max, compute_r_eff=False, accurate_flux=False)
        if sol_min.underflow_detected or sol_max.underflow_detected:
            return BoxBoundResult(
                q_min=0.0,
                q_max=1.0,
                width=1.0,
                g_at_min=lo.copy(),
                g_at_max=lo.copy(),
                exact_enumeration=False,
                q_min_inner=float("nan"),
                q_max_inner=float("nan"),
                inner_width=float("nan"),
                q_min_outer=0.0,
                q_max_outer=1.0,
                outer_width=1.0,
                certified=False,
                bnb_nodes=1,
                optimality_gap=1.0,
                g_exits_at_min=g_ex_min,
                g_exits_at_max=g_ex_max,
            )
        q_min_in = sol_min.q_alpha
        q_max_in = sol_max.q_alpha
        in_w = max(0.0, q_max_in - q_min_in)
        q_min_out, _, ok_lo = _certify_point_bounds_exact_rational(
            network, lo, g_ex_min, sol_min.q_states, 1.0 - sol_min.q_states
        )
        _, q_max_out, ok_hi = _certify_point_bounds_exact_rational(
            network, lo, g_ex_max, sol_max.q_states, 1.0 - sol_max.q_states
        )
        if not (ok_lo and ok_hi):
            return BoxBoundResult(
                q_min=0.0,
                q_max=1.0,
                width=1.0,
                g_at_min=lo.copy(),
                g_at_max=lo.copy(),
                exact_enumeration=False,
                q_min_inner=q_min_in,
                q_max_inner=q_max_in,
                inner_width=in_w,
                q_min_outer=0.0,
                q_max_outer=1.0,
                outer_width=1.0,
                certified=False,
                bnb_nodes=1,
                optimality_gap=1.0 - in_w,
                g_exits_at_min=g_ex_min,
                g_exits_at_max=g_ex_max,
            )
        q_min_out = min(q_min_out, q_min_in)
        q_max_out = max(q_max_out, q_max_in)
        out_w = _fraction_to_float_up(Fraction(q_max_out) - Fraction(q_min_out))
        return BoxBoundResult(
            q_min=q_min_out,
            q_max=q_max_out,
            width=out_w,
            g_at_min=lo.copy(),
            g_at_max=lo.copy(),
            exact_enumeration=True,
            q_min_inner=q_min_in,
            q_max_inner=q_max_in,
            inner_width=in_w,
            q_min_outer=q_min_out,
            q_max_outer=q_max_out,
            outer_width=out_w,
            certified=True,
            bnb_nodes=1,
            optimality_gap=max(0.0, out_w - in_w),
            g_exits_at_min=g_ex_min,
            g_exits_at_max=g_ex_max,
        )

    # Exact rational all-vertex enumeration (certifying EVERY ONE of the 2^m vertices in exact
    # Fraction with precomputed outward conductance intervals — zero reliance on float64 ordering!).
    if m <= exact_threshold:
        q_min_in, q_min_out, g_min, ok_lo = _certify_enum_all_vertices_one_side(
            network, lo, hi, free, g_ex_min, maximize=False
        )
        q_max_in, q_max_out, g_max, ok_hi = _certify_enum_all_vertices_one_side(
            network, lo, hi, free, g_ex_max, maximize=True
        )
        in_w = max(0.0, q_max_in - q_min_in)
        if not (ok_lo and ok_hi):
            return BoxBoundResult(
                q_min=0.0,
                q_max=1.0,
                width=1.0,
                g_at_min=g_min,
                g_at_max=g_max,
                exact_enumeration=False,
                q_min_inner=float("nan"),
                q_max_inner=float("nan"),
                inner_width=float("nan"),
                q_min_outer=0.0,
                q_max_outer=1.0,
                outer_width=1.0,
                certified=False,
                bnb_nodes=1 << m,
                optimality_gap=1.0,
                g_exits_at_min=g_ex_min,
                g_exits_at_max=g_ex_max,
                active_edges=tuple(free),
            )
        q_min_out = min(q_min_out, q_min_in)
        q_max_out = max(q_max_out, q_max_in)
        out_w = _fraction_to_float_up(Fraction(q_max_out) - Fraction(q_min_out))
        return BoxBoundResult(
            q_min=q_min_out,
            q_max=q_max_out,
            width=out_w,
            g_at_min=g_min,
            g_at_max=g_max,
            exact_enumeration=True,
            q_min_inner=q_min_in,
            q_max_inner=q_max_in,
            inner_width=in_w,
            q_min_outer=q_min_out,
            q_max_outer=q_max_out,
            outer_width=out_w,
            certified=True,
            bnb_nodes=1 << m,
            optimality_gap=max(0.0, out_w - in_w),
            g_exits_at_min=g_ex_min,
            g_exits_at_max=g_ex_max,
        )

    # Fast feasible inner vertex bounds (also used for early B&B skip when inner_width > tol)
    q_max_in, g_max = _heuristic_vertex_extreme(
        network, lo, hi, free, g_ex_max, maximize=True, n_restarts=n_restarts, seed=seed
    )
    q_min_in, g_min = _heuristic_vertex_extreme(
        network, lo, hi, free, g_ex_min, maximize=False, n_restarts=n_restarts, seed=seed + 17
    )
    in_w = max(0.0, q_max_in - q_min_in)

    if not use_certified_bnb:
        return BoxBoundResult(
            q_min=q_min_in,
            q_max=q_max_in,
            width=in_w,
            g_at_min=g_min,
            g_at_max=g_max,
            exact_enumeration=False,
            q_min_inner=q_min_in,
            q_max_inner=q_max_in,
            inner_width=in_w,
            q_min_outer=0.0,
            q_max_outer=1.0,
            outer_width=1.0,
            certified=False,
            bnb_nodes=0,
            optimality_gap=1.0 - in_w,
            g_exits_at_min=g_ex_min,
            g_exits_at_max=g_ex_max,
            active_edges=tuple(free),
        )

    # Fast exit during iterative refinement: if two feasible vertices ALREADY prove
    # true_width >= inner_width > target, no need to run B&B at this step!
    if certify_only_if_inner_le is not None and in_w > certify_only_if_inner_le:
        return BoxBoundResult(
            q_min=q_min_in,
            q_max=q_max_in,
            width=in_w,
            g_at_min=g_min,
            g_at_max=g_max,
            exact_enumeration=False,
            q_min_inner=q_min_in,
            q_max_inner=q_max_in,
            inner_width=in_w,
            q_min_outer=0.0,
            q_max_outer=1.0,
            outer_width=1.0,
            certified=False,
            bnb_nodes=0,
            optimality_gap=1.0 - in_w,
            g_exits_at_min=g_ex_min,
            g_exits_at_max=g_ex_max,
            active_edges=tuple(free),
        )

    # Certified Stage 1: Universal Rayleigh Edge-Pinning Theorem (eliminates fast/slow edges
    # without breaking undirected detailed balance!)
    if pin_budget is not None:
        eff_pin_budget = float(pin_budget)
    elif target_width is not None:
        slack_tot = max(0.0, target_width - in_w)
        # Use up to 55% of available certification slack to pin non-critical fast/slow edges
        eff_pin_budget = max(1e-5, 0.55 * slack_tot)
    else:
        eff_pin_budget = 0.002
    side_pin = 0.5 * eff_pin_budget

    lo_max_p, hi_max_p, act_max, pin_max, pin_max_f = _universal_symmetric_pinning(
        network, lo, hi, free, g_ex_max, pin_budget=side_pin
    )
    lo_min_p, hi_min_p, act_min, pin_min, pin_min_f = _universal_symmetric_pinning(
        network, lo, hi, free, g_ex_min, pin_budget=side_pin
    )
    act_union = tuple(sorted(set(act_max) | set(act_min)))
    p0_sum_f = sum((Fraction(float(x)) for x in network.p0), Fraction(0))

    # Certified Stage 2: Exact rational all-vertex enumeration if |active| <= 5, else Adjoint GTH-B&B
    stop_ub_max = None
    if target_width is not None:
        stop_ub_max = q_max_in + 0.5 * max(0.0, target_width - in_w - pin_max - pin_min)

    used_bnb = False
    if len(act_max) <= exact_threshold:
        qm_p_in, qm_p_hi, gm_p, ok_max = _certify_enum_all_vertices_one_side(
            network, lo_max_p, hi_max_p, act_max, g_ex_max, maximize=True
        )
        q_max_out = min(1.0, _fraction_to_float_up(Fraction(qm_p_hi) + pin_max_f)) if ok_max else 1.0
        n_max = 1 << len(act_max)
        if qm_p_in > q_max_in:
            q_max_in, g_max = qm_p_in, gm_p
    else:
        used_bnb = True
        qm_in_b, qm_out_b, gm_b, ok_max, n_max = _bnb_certified_max(
            network,
            lo_max_p,
            hi_max_p,
            act_max,
            g_ex_max,
            maximize_target=True,
            gap_tol=bnb_gap_tol,
            max_nodes=max_bnb_nodes,
            n_restarts=max(4, n_restarts // 2),
            seed=seed,
            stop_outer_below=stop_ub_max,
            initial_incumbent=(q_max_in, g_max),
        )
        q_max_out = min(1.0, _fraction_to_float_up(Fraction(float(qm_out_b)) + pin_max_f)) if ok_max else 1.0
        q_gm_full = solve_network(network, gm_b, g_ex_max, compute_r_eff=False, accurate_flux=False).q_alpha
        if q_gm_full > q_max_in:
            q_max_in, g_max = q_gm_full, gm_b

    # Fast early exit if max-side outer bound ALREADY makes outer_width > target_width
    if ok_max:
        q_max_out = min(1.0, max(q_max_out, q_max_in))
    if certify_only_if_inner_le is not None and target_width is not None:
        if (not ok_max) or (q_max_out - q_min_in > target_width):
            q_max_out_val = q_max_out if ok_max else 1.0
            out_w_early = max(in_w, q_max_out_val)
            return BoxBoundResult(
                q_min=0.0,
                q_max=q_max_out_val,
                width=out_w_early,
                g_at_min=g_min,
                g_at_max=g_max,
                exact_enumeration=False,
                q_min_inner=q_min_in,
                q_max_inner=q_max_in,
                inner_width=in_w,
                q_min_outer=0.0,
                q_max_outer=q_max_out_val,
                outer_width=out_w_early,
                certified=False,
                bnb_nodes=n_max,
                optimality_gap=max(0.0, out_w_early - in_w),
                g_exits_at_min=g_ex_min,
                g_exits_at_max=g_ex_max,
                active_edges=act_union,
                pin_error=pin_max + pin_min,
                used_bnb=used_bnb,
            )

    stop_ub_beta = None
    if target_width is not None and ok_max:
        rem_slack = target_width - (q_max_out - q_min_in) - pin_min
        if rem_slack >= 0.0:
            stop_ub_beta = (1.0 - q_min_in) + rem_slack

    if len(act_min) <= exact_threshold:
        qn_p_in, qn_p_lo, gn_p, ok_min = _certify_enum_all_vertices_one_side(
            network, lo_min_p, hi_min_p, act_min, g_ex_min, maximize=False
        )
        q_min_out = max(0.0, _fraction_to_float_down(Fraction(qn_p_lo) - pin_min_f)) if ok_min else 0.0
        n_min = 1 << len(act_min)
        if qn_p_in < q_min_in:
            q_min_in, g_min = qn_p_in, gn_p
    else:
        used_bnb = True
        qb_in_b, qb_out_b, gn_b, ok_min, n_min = _bnb_certified_max(
            network,
            lo_min_p,
            hi_min_p,
            act_min,
            g_ex_min,
            maximize_target=False,
            gap_tol=bnb_gap_tol,
            max_nodes=max_bnb_nodes,
            n_restarts=max(4, n_restarts // 2),
            seed=seed + 17,
            stop_outer_below=stop_ub_beta,
            initial_incumbent=(1.0 - q_min_in, g_min),
        )
        q_min_out = (
            max(0.0, _fraction_to_float_down(p0_sum_f - Fraction(float(qb_out_b)) - pin_min_f))
            if ok_min
            else 0.0
        )
        q_gn_full = solve_network(network, gn_b, g_ex_min, compute_r_eff=False, accurate_flux=False).q_alpha
        if q_gn_full < q_min_in:
            q_min_in, g_min = q_gn_full, gn_b

    cert = bool(ok_max and ok_min)
    if ok_max:
        q_max_out = min(1.0, max(q_max_out, q_max_in))
    if ok_min:
        q_min_out = max(0.0, min(q_min_out, q_min_in))
    in_w = max(0.0, q_max_in - q_min_in)
    if not cert:
        q_min_out = q_min_out if ok_min else 0.0
        q_max_out = q_max_out if ok_max else 1.0
    out_w = max(in_w, _fraction_to_float_up(Fraction(q_max_out) - Fraction(q_min_out)))
    return BoxBoundResult(
        q_min=q_min_out,
        q_max=q_max_out,
        width=out_w,
        g_at_min=g_min,
        g_at_max=g_max,
        exact_enumeration=False,
        q_min_inner=q_min_in,
        q_max_inner=q_max_in,
        inner_width=in_w,
        q_min_outer=q_min_out,
        q_max_outer=q_max_out,
        outer_width=out_w,
        certified=cert,
        bnb_nodes=n_max + n_min,
        optimality_gap=max(0.0, out_w - in_w),
        g_exits_at_min=g_ex_min,
        g_exits_at_max=g_ex_max,
        active_edges=act_union,
        pin_error=pin_max + pin_min,
        used_bnb=used_bnb,
    )


def solve_ode_reference(
    network: ConformerNetwork,
    g_states: Sequence[float],
    g_edges: Sequence[float] | None = None,
    g_exits: Sequence[float] | None = None,
    t_span_factor: float = 1e6,
) -> float:
    """Independent ODE verification via scipy.integrate.solve_ivp (Radau stiff solver).

    Explicitly includes ground-state free energies g_states (kcal/mol) to prove
    numerically that ground-state conformer energies cancel identically.
    """
    from scipy.integrate import solve_ivp

    g_s = _validate_barriers(g_states, network.n_states, "g_states", allow_pos_inf=False)
    g_e = (
        network.edge_barriers()
        if g_edges is None
        else _validate_barriers(g_edges, network.n_edges, "g_edges", allow_pos_inf=True)
    )
    g_x = (
        network.exit_barriers()
        if g_exits is None
        else _validate_barriers(g_exits, network.n_exits, "g_exits", allow_pos_inf=False)
    )
    rt = network.rt
    n = network.n_states

    K = np.zeros((n + 2, n + 2), dtype=float)
    for edge, g_ts in zip(network.edges, g_e):
        if not np.isfinite(g_ts):
            continue
        i, j = edge.u, edge.v
        k_ij = edge.degeneracy * np.exp(-(g_ts - g_s[i]) / rt)
        k_ji = edge.degeneracy * np.exp(-(g_ts - g_s[j]) / rt)
        K[j, i] += k_ij
        K[i, i] -= k_ij
        K[i, j] += k_ji
        K[j, j] -= k_ji

    min_pos_exit = float("inf")
    for ex, g_ts in zip(network.exits, g_x):
        i = ex.state
        k_ex = ex.degeneracy * np.exp(-(g_ts - g_s[i]) / rt)
        if k_ex > 0.0:
            min_pos_exit = min(min_pos_exit, k_ex)
        target_idx = n if ex.is_target else n + 1
        K[target_idx, i] += k_ex
        K[i, i] -= k_ex

    y0 = np.zeros(n + 2, dtype=float)
    y0[:n] = network.p0
    t_end = t_span_factor / max(min_pos_exit, 1e-30)

    res = solve_ivp(
        lambda _t, y: K @ y,
        (0.0, t_end),
        y0,
        method="Radau",
        jac=lambda _t, _y: K,
        rtol=1e-11,
        atol=1e-13,
    )
    if not res.success:
        raise RuntimeError(f"ODE solver failed: {res.message}")
    y_end = res.y[:, -1]
    rem = float(np.sum(y_end[:n]))
    if rem > 1e-6:
        raise RuntimeError(f"Reactant not fully absorbed at t_end={t_end:.3e}: remaining={rem:.3e}")
    return float(y_end[n] / (y_end[n] + y_end[n + 1]))


@dataclass
class RefinementStep:
    step: int
    edge_refined: int | None  # Parameter JUST revealed to produce this step (None at step 0)
    q_est: float
    abs_error: float
    box_width: float  # Certified outer width (or inner width for uncertified heuristic)
    n_refined: int
    # Extended diagnostics:
    next_edge: int | None = None
    param_kind: str = "edge"  # 'edge' or 'exit'
    inner_width: float = float("nan")
    outer_width: float = float("nan")
    certified: bool = False
    box_covers_truth: bool = True
    q_min_outer: float = float("nan")
    q_max_outer: float = float("nan")
    q_min_inner: float = float("nan")
    q_max_inner: float = float("nan")


@dataclass
class RefinementTrace:
    strategy: str
    steps: list[RefinementStep]
    stopped_at: int
    final_error: float
    final_box_width: float
    # Extended diagnostics:
    certified: bool = False
    stop_reason: str = ""
    final_inner_width: float = float("nan")
    final_outer_width: float = float("nan")
    box_covered_truth_at_stop: bool = True
    n_edges_refined: int = 0
    n_exits_refined: int = 0
    refined_params: tuple[tuple[str, int], ...] = ()
    all_params_refined: bool = False
    tolerance_met: bool = False


def _morris_scores(
    network: ConformerNetwork,
    lower: np.ndarray,
    upper: np.ndarray,
    unrefined_edges: list[int],
    n_trajectories: int = 24,
    seed: int = 0,
    g_exits: np.ndarray | None = None,
    exit_lower: np.ndarray | None = None,
    exit_upper: np.ndarray | None = None,
    unrefined_exits: list[int] | None = None,
) -> dict[tuple[str, int], float]:
    """Morris-inspired elementary-effect screening over exchange edges and (optionally) exits."""
    rng = np.random.default_rng(seed)
    u_exits = list(unrefined_exits) if unrefined_exits else []
    params: list[tuple[str, int]] = [("edge", int(k)) for k in unrefined_edges] + [
        ("exit", int(r)) for r in u_exits
    ]
    if not params:
        return {}
    sums = {p: 0.0 for p in params}
    g_base = 0.5 * (lower + upper)
    if u_exits:
        assert exit_lower is not None and exit_upper is not None
        gx_base = 0.5 * (exit_lower + exit_upper)
    else:
        gx_base = network.exit_barriers() if g_exits is None else np.asarray(g_exits, dtype=float)

    for _ in range(n_trajectories):
        g = g_base.copy()
        for idx in unrefined_edges:
            g[idx] = rng.uniform(lower[idx], upper[idx])
        gx = gx_base.copy()
        if u_exits:
            assert exit_lower is not None and exit_upper is not None
            for idx in u_exits:
                gx[idx] = rng.uniform(exit_lower[idx], exit_upper[idx])
        q_prev = solve_q_only(network, g, gx)
        perm_idx = rng.permutation(len(params))
        for p_i in perm_idx:
            kind, idx = params[int(p_i)]
            if kind == "edge":
                span = upper[idx] - lower[idx]
                if span <= 0.0:
                    continue
                delta = 0.5 * span
                g[idx] = g[idx] + delta if g[idx] + delta <= upper[idx] else g[idx] - delta
            else:
                assert exit_lower is not None and exit_upper is not None
                span = exit_upper[idx] - exit_lower[idx]
                if span <= 0.0:
                    continue
                delta = 0.5 * span
                gx[idx] = gx[idx] + delta if gx[idx] + delta <= exit_upper[idx] else gx[idx] - delta
            q_next = solve_q_only(network, g, gx)
            sums[(kind, idx)] += abs(q_next - q_prev)
            q_prev = q_next
    return {p: sums[p] / n_trajectories for p in params}


VALID_STRATEGIES = frozenset(
    {
        "interval_gate",
        "heuristic_vertex",
        "local_adjoint",
        "flux_kiea",
        "barrier_dist",
        "morris_uq",
        "random",
        "full",
    }
)


def select_next_parameter(
    proxy_network: ConformerNetwork,
    strategy: str,
    sol_cur: NetworkSolution,
    g_cur: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    deltas: np.ndarray,
    unrefined_edges: list[int],
    gx_cur: np.ndarray,
    ex_lo: np.ndarray,
    ex_hi: np.ndarray,
    ex_deltas: np.ndarray,
    unrefined_exits: list[int],
    e_cost: np.ndarray,
    x_cost: np.ndarray,
    tol: float,
    box: BoxBoundResult | None = None,
    morris_scores: dict[tuple[str, int], float] | None = None,
    rng: np.random.Generator | None = None,
) -> tuple[str, int]:
    """Blind parameter selector using ONLY proxy network, intervals, costs, and topology."""
    if not unrefined_edges and not unrefined_exits:
        raise ValueError("No unrefined parameters remaining to select")
    if strategy in ("interval_gate", "heuristic_vertex"):
        assert box is not None
        sol_lo = solve_network(proxy_network, box.g_at_min, box.g_exits_at_min)
        sol_hi = solve_network(proxy_network, box.g_at_max, box.g_exits_at_max)
        # If inner_width <= tol but outer_width > tol, focus strictly on unpinned active edges
        # so every extra refinement directly collapses the certification gap!
        edge_pool = (
            [k for k in unrefined_edges if k in box.active_edges]
            if (strategy == "interval_gate" and box.inner_width <= tol and box.active_edges)
            else unrefined_edges
        )
        if not edge_pool:
            edge_pool = unrefined_edges
        best_score = -1.0
        chosen_kind, chosen_idx = "edge", -1
        for k in edge_pool:
            s_nom = single_edge_interval_swing(proxy_network, sol_cur, k, lo[k], hi[k])
            s_min = single_edge_interval_swing(proxy_network, sol_lo, k, lo[k], hi[k])
            s_max = single_edge_interval_swing(proxy_network, sol_hi, k, lo[k], hi[k])
            score = max(s_nom, s_min, s_max) / float(e_cost[k])
            if score > best_score:
                best_score = score
                chosen_kind, chosen_idx = "edge", k
        for r in unrefined_exits:
            s_nom = single_exit_interval_swing(proxy_network, sol_cur, r, ex_lo[r], ex_hi[r])
            s_min = single_exit_interval_swing(proxy_network, sol_lo, r, ex_lo[r], ex_hi[r])
            s_max = single_exit_interval_swing(proxy_network, sol_hi, r, ex_lo[r], ex_hi[r])
            score = max(s_nom, s_min, s_max) / float(x_cost[r])
            if score > best_score:
                best_score = score
                chosen_kind, chosen_idx = "exit", r
        return chosen_kind, chosen_idx

    if strategy == "local_adjoint":
        cands = [
            ("edge", k, abs(sol_cur.dq_dg[k]) * deltas[k] / float(e_cost[k]))
            for k in unrefined_edges
        ] + [
            ("exit", r, abs(sol_cur.dq_dg_exits[r]) * ex_deltas[r] / float(x_cost[r]))
            for r in unrefined_exits
        ]
        chosen_kind, chosen_idx, _ = max(cands, key=lambda x: x[2])
        return chosen_kind, chosen_idx

    if strategy == "flux_kiea":
        # Unified dimensionless kinetic flux pool: |w_e (lam_i - lam_j)| for edges
        # vs c_r * lam_{state(r)} for exits (identical probability-flux units),
        # with deterministic tie tolerance so numerical noise on equal-flux paths does not flip order.
        cands = [("edge", k, abs(float(sol_cur.flux[k]))) for k in unrefined_edges] + [
            (
                "exit",
                r,
                float(sol_cur.c_exits[r] * sol_cur.lam[proxy_network.exits[r].state]),
            )
            for r in unrefined_exits
        ]
        top_score = max(x[2] for x in cands)
        tie_tol = 1e-12 * max(1.0, top_score)
        for kind, idx, sc in cands:
            if abs(sc - top_score) <= tie_tol:
                return kind, idx
        chosen_kind, chosen_idx, _ = max(cands, key=lambda x: x[2])
        return chosen_kind, chosen_idx

    if strategy == "barrier_dist":
        # Unified energy-proximity heuristic relative to lowest nominal chemical exit barrier
        g_exit_min = float(np.min(gx_cur))
        cands = [
            ("edge", k, abs(float(g_cur[k]) - g_exit_min)) for k in unrefined_edges
        ] + [
            ("exit", r, abs(float(gx_cur[r]) - g_exit_min)) for r in unrefined_exits
        ]
        chosen_kind, chosen_idx, _ = min(cands, key=lambda x: x[2])
        return chosen_kind, chosen_idx

    if strategy == "morris_uq":
        assert morris_scores is not None
        chosen_kind, chosen_idx = max(morris_scores.keys(), key=lambda key: morris_scores[key])
        return chosen_kind, chosen_idx

    if strategy in ("random", "full"):
        pool = [("edge", k) for k in unrefined_edges] + [("exit", r) for r in unrefined_exits]
        if strategy == "random":
            assert rng is not None
            pick = int(rng.integers(0, len(pool)))
        else:
            pick = 0
        return pool[pick]

    raise ValueError(f"Unknown strategy: {strategy}")


def simulate_refinement(
    true_network: ConformerNetwork,
    low_edge_barriers: Sequence[float],
    delta_uncertainty: float | Sequence[float],
    strategy: str,
    tol: float = 0.02,
    seed: int = 0,
    exact_box_threshold: int = 10,
    max_bnb_nodes: int = 300,
    low_exit_barriers: Sequence[float] | None = None,
    exit_delta_uncertainty: float | Sequence[float] | None = None,
    edge_costs: Sequence[float] | None = None,
    exit_costs: Sequence[float] | None = None,
    max_steps: int | None = None,
    use_shared_certified_stopper: bool = False,
    pin_budget: float | None = None,
    p0_vertices: Sequence[Sequence[float]] | None = None,
    use_midpoint_estimator: bool = False,
) -> RefinementTrace:
    """Simulate iterative DFT refinement of exchange edges (and optionally chemical exits).

    Blindness is enforced structurally: all stopping and parameter-selection calls receive
    only a scrubbed `proxy_network` initialized from surrogate barriers, never `true_network`.

    Strategies:
      - 'interval_gate':    Certified KinBound. Stops ONLY when the verified outer bound
                            (from exact GTH enumeration or LP-certified binary B&B) has
                            outer_width <= tol. Prioritizes parameters by worst-case
                            1D nonlinear swing (divided by cost if cost weights given).
      - 'heuristic_vertex': Ablation baseline using uncertified multi-start vertex search
                            (explicitly marks certified=False).
      - 'local_adjoint':    Local linear derivative |dq/dG| * delta stopping (<= tol/2).
      - 'flux_kiea':        Unified kinetic flux ranking (|w_e (lam_i - lam_j)| for edges,
                            c_r lam_i for exits; no early stop unless max_steps or
                            use_shared_certified_stopper is set).
      - 'barrier_dist':     Unified barrier-proximity heuristic ranking parameters closest
                            to the lowest nominal chemical exit barrier.
      - 'morris_uq':        Joint Morris elementary-effect screening over edges and exits
                            (<= tol/4).
      - 'random':           Random permutation over edges and exits.
      - 'full':             Sequential full refinement (no early stop).
    """
    if strategy not in VALID_STRATEGIES:
        raise ValueError(f"Unknown strategy: {strategy!r}; expected one of {sorted(VALID_STRATEGIES)}")
    if not np.isfinite(tol) or tol < 0.0:
        raise ValueError(f"tol must be finite and >= 0, got {tol}")
    if max_steps is not None:
        if isinstance(max_steps, bool) or not isinstance(max_steps, (int, np.integer)) or int(max_steps) < 0:
            raise ValueError(f"max_steps must be a non-negative integer, got {max_steps!r}")

    # Validate p0_vertices compatibility with nominal estimator (MC10c invariant: certified => L_out <= Q_hat <= U_out)
    if p0_vertices is not None:
        v_arr = np.asarray(p0_vertices, dtype=float)
        if v_arr.ndim != 2 or v_arr.shape[0] < 1 or v_arr.shape[1] != true_network.n_states:
            raise ValueError(f"p0_vertices must have shape (K, {true_network.n_states}), got {v_arr.shape}")
        if not np.all(np.isfinite(v_arr)) or np.any(v_arr < -1e-12):
            raise ValueError("p0_vertices must be finite and non-negative")
        v_sums = np.sum(v_arr, axis=1)
        if not np.allclose(v_sums, 1.0, atol=1e-6):
            raise ValueError("Each row of p0_vertices must sum to 1")
        if not use_midpoint_estimator:
            # Verify true_network.p0 lies inside conv(p0_vertices) via float LP + exact-Fraction residual witness
            # (MC9.2 & Minor 4.6: distinguishes float LP solve from exact-Fraction feasibility verification)
            is_in, l1_exact_f, _ = verify_polytope_membership_exact(true_network.p0, v_arr, tol=1e-14)
            if not is_in:
                raise ValueError(
                    f"Nominal true_network.p0 lies outside conv(p0_vertices) (exact-Fraction L1 residual={float(l1_exact_f):.3e}); "
                    "pass a consistent p0 inside the certified polytope P or set use_midpoint_estimator=True"
                )

    n_edges = true_network.n_edges
    n_exits = true_network.n_exits
    g_true = true_network.edge_barriers()
    gx_true = true_network.exit_barriers()
    q_true = solve_network(true_network, g_true, gx_true, compute_r_eff=False, accurate_flux=False).q_alpha

    g_cur = _validate_barriers(low_edge_barriers, n_edges, "low_edge_barriers", allow_pos_inf=True).copy()
    if np.ndim(delta_uncertainty) == 0:
        d_val = float(delta_uncertainty)
        if not np.isfinite(d_val) or d_val < 0.0:
            raise ValueError(f"delta_uncertainty must be finite and >= 0, got {d_val}")
        deltas = np.full(n_edges, d_val, dtype=float)
    else:
        deltas = _validate_barriers(delta_uncertainty, n_edges, "delta_uncertainty", allow_pos_inf=False).copy()
    if np.any(deltas < 0.0):
        raise ValueError("delta_uncertainty must be >= 0")

    lo = g_cur - deltas
    hi = g_cur + deltas
    # Disabled edges (+inf) have zero finite interval width and must not enter unrefined_edges
    unrefined_edges = [k for k in range(n_edges) if deltas[k] > 0.0 and math.isfinite(float(g_cur[k]))]

    # Optional chemical exit uncertainty (joint exchange + exit gating!)
    joint_exits = low_exit_barriers is not None
    if joint_exits:
        if exit_delta_uncertainty is None:
            raise ValueError("exit_delta_uncertainty required when low_exit_barriers is set")
        gx_cur = _validate_barriers(low_exit_barriers, n_exits, "low_exit_barriers", allow_pos_inf=False).copy()
        if np.ndim(exit_delta_uncertainty) == 0:
            ex_d_val = float(exit_delta_uncertainty)
            if not np.isfinite(ex_d_val) or ex_d_val < 0.0:
                raise ValueError(f"exit_delta_uncertainty must be finite and >= 0, got {ex_d_val}")
            ex_deltas = np.full(n_exits, ex_d_val, dtype=float)
        else:
            ex_deltas = _validate_barriers(exit_delta_uncertainty, n_exits, "exit_delta_uncertainty", allow_pos_inf=False).copy()
        if np.any(ex_deltas < 0.0):
            raise ValueError("exit_delta_uncertainty must be >= 0")
        ex_lo = gx_cur - ex_deltas
        ex_hi = gx_cur + ex_deltas
        unrefined_exits = [r for r in range(n_exits) if ex_deltas[r] > 0.0]
    else:
        gx_cur = gx_true.copy()
        ex_deltas = np.zeros(n_exits, dtype=float)
        ex_lo = gx_true.copy()
        ex_hi = gx_true.copy()
        unrefined_exits = []

    if edge_costs is None:
        e_cost = np.ones(n_edges, dtype=float)
    else:
        e_cost = _validate_barriers(edge_costs, n_edges, "edge_costs", allow_pos_inf=False)
        if np.any(e_cost <= 0.0):
            raise ValueError("edge_costs must be strictly positive")
    if exit_costs is None:
        x_cost = np.ones(n_exits, dtype=float)
    else:
        x_cost = _validate_barriers(exit_costs, n_exits, "exit_costs", allow_pos_inf=False)
        if np.any(x_cost <= 0.0):
            raise ValueError("exit_costs must be strictly positive")

    # Scrubbed proxy network: structurally prevents any selector/stopper from reading true barriers
    proxy_network = true_network.with_edge_barriers(g_cur).with_exit_barriers(gx_cur)

    rng = np.random.default_rng(seed)
    steps: list[RefinementStep] = []
    refined_list: list[tuple[str, int]] = []
    total_params = len(unrefined_edges) + len(unrefined_exits)
    stopped_at = total_params
    stop_reason = "all_refined"
    final_certified = False

    just_refined_kind = "edge"
    just_refined_idx: int | None = None

    eff_tol = (2.0 * tol) if use_midpoint_estimator else tol
    step_limit = total_params if max_steps is None else min(total_params, int(max_steps))
    for step in range(step_limit + 1):
        sol_cur = solve_network(proxy_network, g_cur, gx_cur)
        need_box = (strategy in ("interval_gate", "heuristic_vertex")) or use_shared_certified_stopper
        use_cert_mode = (strategy == "interval_gate") or use_shared_certified_stopper
        box = (
            box_uncertainty_bound(
                proxy_network,
                lo,
                hi,
                unrefined_indices=unrefined_edges,
                exact_threshold=exact_box_threshold,
                seed=seed + step,
                exit_lower=ex_lo if joint_exits else None,
                exit_upper=ex_hi if joint_exits else None,
                use_certified_bnb=use_cert_mode,
                max_bnb_nodes=max_bnb_nodes,
                pin_budget=pin_budget,
                target_width=eff_tol if use_cert_mode else None,
                certify_only_if_inner_le=eff_tol if use_cert_mode else None,
                p0_vertices=p0_vertices,
            )
            if need_box
            else None
        )

        covers = bool(
            np.all(lo <= g_true + 1e-12)
            and np.all(g_true <= hi + 1e-12)
            and np.all(ex_lo <= gx_true + 1e-12)
            and np.all(gx_true <= ex_hi + 1e-12)
        )
        box_w = box.width if box is not None else float("nan")
        in_w = box.inner_width if box is not None else float("nan")
        out_w = box.outer_width if box is not None else float("nan")
        is_cert = bool(box is not None and box.certified and box.outer_width <= eff_tol)
        q_est_val = (
            0.5 * (box.q_min_outer + box.q_max_outer)
            if (use_midpoint_estimator and box is not None and box.certified)
            else sol_cur.q_alpha
        )
        if is_cert and not (box.q_min_outer <= q_est_val <= box.q_max_outer):
            # If float64 linear solve drifted by <= 1e-12 outside the exact-rational outer box on a valid
            # interior point, re-evaluate q_est strictly in exact rational arithmetic; otherwise fail hard.
            if (not use_midpoint_estimator) and (box.q_min_outer - 1e-12 <= q_est_val <= box.q_max_outer + 1e-12):
                qb_cur = np.clip(1.0 - sol_cur.q_states, 0.0, 1.0)
                ql_ex, qh_ex, ok_ex = _certify_point_bounds_exact_rational(
                    proxy_network, g_cur, gx_cur, sol_cur.q_states, qb_cur
                )
                if ok_ex:
                    q_mid_ex = 0.5 * (ql_ex + qh_ex)
                    if box.q_min_outer <= q_mid_ex <= box.q_max_outer:
                        q_est_val = q_mid_ex
            if not (box.q_min_outer <= q_est_val <= box.q_max_outer):
                raise AssertionError(
                    f"Certified estimator invariant violated: q_est={q_est_val:.17g} outside "
                    f"[{box.q_min_outer:.17g}, {box.q_max_outer:.17g}]"
                )
        err = abs(q_est_val - q_true)

        step_rec = RefinementStep(
            step=step,
            edge_refined=just_refined_idx,
            q_est=q_est_val,
            abs_error=err,
            box_width=box_w,
            n_refined=step,
            next_edge=None,
            param_kind=just_refined_kind,
            inner_width=in_w,
            outer_width=out_w,
            certified=is_cert,
            box_covers_truth=covers,
            q_min_outer=box.q_min_outer if box is not None else float("nan"),
            q_max_outer=box.q_max_outer if box is not None else float("nan"),
            q_min_inner=box.q_min_inner if box is not None else float("nan"),
            q_max_inner=box.q_max_inner if box is not None else float("nan"),
        )
        steps.append(step_rec)

        # Stopping criteria (strictly blind to true barriers)
        if use_cert_mode and box is not None and box.certified and box.outer_width <= eff_tol:
            stopped_at = step
            final_certified = True
            if box.exact_enumeration:
                stop_reason = "certified_exact"
            elif not box.used_bnb:
                stop_reason = "certified_pin_enum"
            else:
                stop_reason = "certified_lp_bnb"
            break
        if (not use_shared_certified_stopper) and strategy == "heuristic_vertex" and box is not None and box.inner_width <= tol:
            stopped_at = step
            final_certified = bool(box.exact_enumeration)
            stop_reason = "certified_exact" if box.exact_enumeration else "uncertified_heuristic"
            break
        if (not use_shared_certified_stopper) and strategy == "local_adjoint":
            local_bound = sum(abs(sol_cur.dq_dg[k]) * deltas[k] for k in unrefined_edges) + sum(
                abs(sol_cur.dq_dg_exits[r]) * ex_deltas[r] for r in unrefined_exits
            )
            if local_bound <= 0.5 * tol:
                stopped_at = step
                stop_reason = "local_adjoint_tol"
                break
        m_scores: dict[tuple[str, int], float] | None = None
        if strategy == "morris_uq":
            if unrefined_edges or unrefined_exits:
                m_scores = _morris_scores(
                    proxy_network,
                    lo,
                    hi,
                    unrefined_edges,
                    seed=seed + 100 * step,
                    g_exits=gx_cur,
                    exit_lower=ex_lo if joint_exits else None,
                    exit_upper=ex_hi if joint_exits else None,
                    unrefined_exits=unrefined_exits if joint_exits else None,
                )
                if (not use_shared_certified_stopper) and max(m_scores.values()) <= 0.25 * tol:
                    stopped_at = step
                    stop_reason = "morris_tol"
                    break
            else:
                m_scores = {}

        if step == step_limit or (not unrefined_edges and not unrefined_exits):
            stopped_at = step
            all_ref = bool(not unrefined_edges and not unrefined_exits)
            if use_cert_mode:
                # Never overwrite a numerical refusal (last step certified=False) with True!
                final_certified = bool(step_rec.certified)
                if all_ref and not final_certified:
                    if box is not None and box.certified and p0_vertices is not None and box.outer_width > eff_tol:
                        stop_reason = "p0_uncertainty_exceeds_tol"
                    else:
                        stop_reason = "numerical_refusal"
                else:
                    stop_reason = "all_refined" if all_ref else "max_steps"
            else:
                final_certified = bool(
                    strategy == "heuristic_vertex"
                    and box is not None
                    and box.exact_enumeration
                    and box.certified
                    and box.outer_width <= tol
                )
                stop_reason = "all_refined" if all_ref else "max_steps"
            break

        # Choose next parameter blindly using ONLY proxy_network, intervals, and costs
        chosen_kind, chosen_idx = select_next_parameter(
            proxy_network=proxy_network,
            strategy=strategy,
            sol_cur=sol_cur,
            g_cur=g_cur,
            lo=lo,
            hi=hi,
            deltas=deltas,
            unrefined_edges=unrefined_edges,
            gx_cur=gx_cur,
            ex_lo=ex_lo,
            ex_hi=ex_hi,
            ex_deltas=ex_deltas,
            unrefined_exits=unrefined_exits,
            e_cost=e_cost,
            x_cost=x_cost,
            tol=tol,
            box=box,
            morris_scores=m_scores,
            rng=rng,
        )

        step_rec.next_edge = chosen_idx
        # Oracle reveal step: ONLY the single queried parameter is revealed from truth
        if chosen_kind == "edge":
            g_cur[chosen_idx] = g_true[chosen_idx]
            lo[chosen_idx] = g_true[chosen_idx]
            hi[chosen_idx] = g_true[chosen_idx]
            deltas[chosen_idx] = 0.0
            unrefined_edges.remove(chosen_idx)
        else:
            gx_cur[chosen_idx] = gx_true[chosen_idx]
            ex_lo[chosen_idx] = gx_true[chosen_idx]
            ex_hi[chosen_idx] = gx_true[chosen_idx]
            ex_deltas[chosen_idx] = 0.0
            unrefined_exits.remove(chosen_idx)

        refined_list.append((chosen_kind, chosen_idx))
        just_refined_kind, just_refined_idx = chosen_kind, chosen_idx

    last = steps[-1]
    all_ref_final = bool(not unrefined_edges and not unrefined_exits)
    tol_met_final = bool(final_certified and np.isfinite(last.outer_width) and last.outer_width <= eff_tol)
    return RefinementTrace(
        strategy=strategy,
        steps=steps,
        stopped_at=stopped_at,
        final_error=last.abs_error,
        final_box_width=last.box_width,
        certified=final_certified,
        stop_reason=stop_reason,
        final_inner_width=last.inner_width,
        final_outer_width=last.outer_width,
        box_covered_truth_at_stop=last.box_covers_truth,
        n_edges_refined=sum(1 for k, _ in refined_list if k == "edge"),
        n_exits_refined=sum(1 for k, _ in refined_list if k == "exit"),
        refined_params=tuple(refined_list),
        all_params_refined=all_ref_final,
        tolerance_met=tol_met_final,
    )


def certify_missing_edge_sensitivity(
    network: ConformerNetwork,
    u: int,
    v: int,
    g_min_floor: float = 0.0,
    tol_pp: float = 2.0,
    g_search_range: tuple[float, float] = (-5.0, 60.0),
) -> dict[str, float | bool]:
    """Certify maximum selectivity perturbation from an unlocated/missing exchange edge (u, v)
    with barrier G_missing in [g_min_floor, +inf) (conductance w_missing in [0, w_max]), and
    bisect for the critical invalidation barrier G_crit below which impact exceeds tol_pp."""
    base_q = solve_network(network).q_alpha
    aug_net = ConformerNetwork(
        n_states=network.n_states,
        p0=network.p0,
        edges=network.edges + (ExchangeEdge(u=u, v=v, g_ts=float(g_min_floor), label=f"MISSING_{u}_{v}"),),
        exits=network.exits,
        temperature=network.temperature,
        name=network.name,
        state_labels=network.state_labels,
    )
    base_g = network.edge_barriers()

    def _impact_at(g_fl: float) -> tuple[float, bool]:
        lo = np.append(base_g, float(g_fl))
        hi = np.append(base_g, float("inf"))
        b = box_uncertainty_bound(aug_net, lo, hi, exact_threshold=5, use_certified_bnb=True)
        imp = max(abs(b.q_max_outer - base_q), abs(base_q - b.q_min_outer))
        return 100.0 * imp, b.certified

    max_imp_pp, cert_fl = _impact_at(g_min_floor)
    imp_lo_pp, _ = _impact_at(g_search_range[0])
    imp_hi_pp, _ = _impact_at(g_search_range[1])
    if imp_lo_pp <= tol_pp:
        g_crit = float("-inf")
    elif imp_hi_pp > tol_pp:
        g_crit = float("inf")
    else:
        lo_g, hi_g = g_search_range
        for _ in range(32):
            mid = 0.5 * (lo_g + hi_g)
            imp_m, _ = _impact_at(mid)
            if imp_m > tol_pp:
                lo_g = mid
            else:
                hi_g = mid
        g_crit = hi_g

    return {
        "base_q_pct": round(100.0 * base_q, 6),
        "g_min_floor_kcal": float(g_min_floor),
        "max_impact_pp_at_floor": round(max_imp_pp, 6),
        "certified": bool(cert_fl),
        "tol_pp": float(tol_pp),
        "g_crit_kcal": round(g_crit, 4) if np.isfinite(g_crit) else g_crit,
        "worth_searching": bool(max_imp_pp > tol_pp),
    }


def certify_missing_exit_sensitivity(
    network: ConformerNetwork,
    state: int,
    is_target: bool,
    g_min_floor: float = 10.0,
    tol_pp: float = 0.5,
    g_search_range: tuple[float, float] = (0.0, 50.0),
) -> dict[str, float | bool]:
    """Certify maximum selectivity perturbation from an unlocated chemical exit on `state`
    with barrier G_exit in [g_min_floor, +inf) (i.e. conductance in [0, c_max]), and bisect
    for the critical invalidation barrier G_crit below which impact exceeds tol_pp."""
    base_q = solve_network(network).q_alpha
    aug_net = ConformerNetwork(
        n_states=network.n_states,
        p0=network.p0,
        edges=network.edges,
        exits=network.exits + (ChemicalExit(state=state, g_ts=float(g_min_floor), is_target=is_target, label=f"MISSING_EXIT_{state}"),),
        temperature=network.temperature,
        name=network.name,
        state_labels=network.state_labels,
    )
    base_ex = network.edge_barriers()
    base_xt = network.exit_barriers()

    def _impact_at(g_fl: float) -> float:
        gx_with = np.append(base_xt, float(g_fl))
        q_with = solve_q_only(aug_net, base_ex, gx_with)
        return 100.0 * abs(q_with - base_q)

    max_imp_pp = _impact_at(g_min_floor)
    if _impact_at(g_search_range[0]) <= tol_pp:
        g_crit = float("-inf")
    elif _impact_at(g_search_range[1]) > tol_pp:
        g_crit = float("inf")
    else:
        lo_g, hi_g = g_search_range
        for _ in range(32):
            mid = 0.5 * (lo_g + hi_g)
            if _impact_at(mid) > tol_pp:
                lo_g = mid
            else:
                hi_g = mid
        g_crit = hi_g

    return {
        "base_q_pct": round(100.0 * base_q, 6),
        "g_min_floor_kcal": float(g_min_floor),
        "max_impact_pp_at_floor": round(max_imp_pp, 6),
        "tol_pp": float(tol_pp),
        "g_crit_kcal": round(g_crit, 4) if np.isfinite(g_crit) else g_crit,
    }


@dataclass(frozen=True)
class MemoryBoundResult:
    """Certified conformational-memory and constrained-polytope decision result (Theorem 3).

    Over barrier box B and convex initial-distribution polytope P = conv{p^(1), ..., p^(K)}
    (defaulting to the full simplex Delta_{N-1} = conv{e_1, ..., e_N}):
      - M_frozen:  span_{p in P} p^T q(s=0) under frozen exchange (local exit branching span)
      - M_nominal: span_{p in P} p^T q(G_nom) at nominal barriers
      - M_lower:   verified lower bound on M(B, P) = max_{G in B} span_{p in P} p^T q(G)
                   (witnessed across nominal, per-vertex extreme boxes, and indefinite-sign
                   coordinate ascent allowing every exchange and exit barrier to vary independently)
      - M_upper:   strictly certified upper bound max_k U_out(p^(k)) - min_k L_out(p^(k))
      - M_exact:   exact global optimum over all 2^(E+R) box corners when exact_corners=True
      - I_min, I_max: certified joint selectivity enclosure I(B, P) = [min_k L_k, max_k U_k]
      - mean_exchanges_before_capture: exact ground-state-invariant E[N_ex] = sum_e w_e(lam_i + lam_j)
      - major_product_status: 'alpha_certified' | 'gamma_certified' | 'undecided'
      - upstream_negligible: True iff certified and M_upper <= tol
    """

    m_frozen: float
    m_nominal: float
    m_lower: float
    m_upper: float
    m_exact: float | None
    i_min: float
    i_max: float
    vertex_intervals: tuple[tuple[float, float], ...]
    certified: bool
    upstream_negligible: bool
    major_product_status: str
    mean_exchanges_before_capture: float
    n_p0_vertices: int
    m_upper_single: float = 0.0
    m_upper_rayleigh: float = 1.0
    n_shared_subboxes: int = 1
    m_necessary_lower: float = 0.0
    upstream_necessarily_significant: bool = False
    upstream_existentially_significant: bool = False
    fixed_g_major_flip_witness: bool = False
    state_intervals: tuple[tuple[float, float], ...] = ()
    coverage_verified: bool | None = None
    abstention_reason: str | None = None

    @property
    def solver_certified(self) -> bool:
        """Mathematical certification over the stated barrier box B (distinct from physical coverage)."""
        return self.certified


def frozen_exchange_committors(
    network: ConformerNetwork,
    g_edges: Sequence[float] | None = None,
    g_exits: Sequence[float] | None = None,
) -> np.ndarray:
    """Exact discrete harmonic extension for the frozen-exchange limit q(0+) = lim_{s->0+} (s*L + D_c)^{-1} c_alpha.

    Partition states into:
      - D = {i : c_alpha,i + c_beta,i > 0} (states carrying direct chemical exits), where
        q_i(0+) = c_alpha,i / (c_alpha,i + c_beta,i) computed with per-state energy shifting.
      - Z = {i : c_alpha,i + c_beta,i = 0} (exit-free interior states), where q_Z(0+) solves
        the strictly positive-definite discrete Dirichlet problem L_ZZ q_Z(0+) = -L_ZD q_D(0+)
        via subtraction-free GTH elimination on the Z-subgraph (guaranteed absorbing whenever
        every connected component reaches at least one state in D).
    """
    n = network.n_states
    ge = network.edge_barriers() if g_edges is None else np.asarray(g_edges, dtype=float)
    gx = network.exit_barriers() if g_exits is None else np.asarray(g_exits, dtype=float)
    rt = network.rt

    exits_by_state: list[list[tuple[float, bool, float]]] = [[] for _ in range(n)]
    for idx, ex in enumerate(network.exits):
        exits_by_state[ex.state].append((float(gx[idx]), bool(ex.is_target), float(ex.degeneracy)))

    q0 = np.zeros(n, dtype=float)
    has_exit = np.zeros(n, dtype=bool)
    for i in range(n):
        if exits_by_state[i]:
            has_exit[i] = True
            g_min_i = min(g - rt * math.log(deg) for g, _, deg in exits_by_state[i])
            ca_i = sum(
                math.exp(max(-745.0, -(g - g_min_i) / rt + math.log(deg)))
                for g, is_t, deg in exits_by_state[i]
                if is_t
            )
            cb_i = sum(
                math.exp(max(-745.0, -(g - g_min_i) / rt + math.log(deg)))
                for g, is_t, deg in exits_by_state[i]
                if not is_t
            )
            q0[i] = ca_i / (ca_i + cb_i)

    z_states = [i for i in range(n) if not has_exit[i]]
    if not z_states:
        return q0

    # Solve L_ZZ q_Z = -L_ZD q_D using subtraction-free GTH on the Z-subgraph!
    # Every edge (z, d) with z in Z, d in D acts as an effective target exit w*q0[d] and
    # competing exit w*(1 - q0[d]) at node z, preserving exact M-matrix positivity.
    z_map = {s: idx for idx, s in enumerate(z_states)}
    nz = len(z_states)

    # Shift exchange barriers per connected component of Z to prevent underflow (finite edges only)
    adj_z: list[list[tuple[int, int]]] = [[] for _ in range(nz)]
    for k, e in enumerate(network.edges):
        if not math.isfinite(float(ge[k])):
            continue
        in_u = e.u in z_map
        in_v = e.v in z_map
        if in_u and in_v:
            adj_z[z_map[e.u]].append((z_map[e.v], k))
            adj_z[z_map[e.v]].append((z_map[e.u], k))

    comp_z = [-1] * nz
    cid = 0
    for start in range(nz):
        if comp_z[start] != -1:
            continue
        stack = [start]
        comp_z[start] = cid
        while stack:
            u = stack.pop()
            for v, _ in adj_z[u]:
                if comp_z[v] == -1:
                    comp_z[v] = cid
                    stack.append(v)
        cid += 1

    # Per-Z-component reference effective barrier (folding degeneracy; skip +inf disabled edges)
    comp_gref = [float("inf")] * cid
    for k, e in enumerate(network.edges):
        if not math.isfinite(float(ge[k])):
            continue
        g_eff = float(ge[k]) - rt * math.log(float(e.degeneracy))
        if e.u in z_map:
            c_u = comp_z[z_map[e.u]]
            if g_eff < comp_gref[c_u]:
                comp_gref[c_u] = g_eff
        if e.v in z_map:
            c_v = comp_z[z_map[e.v]]
            if g_eff < comp_gref[c_v]:
                comp_gref[c_v] = g_eff

    sub_edges: list[ExchangeEdge] = []
    sub_w: list[float] = []
    ca_eff = np.zeros(nz, dtype=float)
    cb_eff = np.zeros(nz, dtype=float)

    for k, e in enumerate(network.edges):
        if not math.isfinite(float(ge[k])):
            continue
        in_u = e.u in z_map
        in_v = e.v in z_map
        if in_u and in_v:
            iu, iv = z_map[e.u], z_map[e.v]
            gref = comp_gref[comp_z[iu]]
            arg = -(float(ge[k]) - gref) / rt + math.log(float(e.degeneracy))
            w = 0.0 if arg < -745.0 else math.exp(arg)
            sub_edges.append(ExchangeEdge(iu, iv, float(ge[k]), e.label, e.degeneracy))
            sub_w.append(w)
        elif in_u and has_exit[e.v]:
            iu = z_map[e.u]
            gref = comp_gref[comp_z[iu]]
            arg = -(float(ge[k]) - gref) / rt + math.log(float(e.degeneracy))
            w = 0.0 if arg < -745.0 else math.exp(arg)
            ca_eff[iu] += w * q0[e.v]
            cb_eff[iu] += w * (1.0 - q0[e.v])
        elif in_v and has_exit[e.u]:
            iv = z_map[e.v]
            gref = comp_gref[comp_z[iv]]
            arg = -(float(ge[k]) - gref) / rt + math.log(float(e.degeneracy))
            w = 0.0 if arg < -745.0 else math.exp(arg)
            ca_eff[iv] += w * q0[e.u]
            cb_eff[iv] += w * (1.0 - q0[e.u])

    # Solve each connected Z-component with GTH (falling back to Decimal if extremely stiff)
    w_arr = np.asarray(sub_w, dtype=float)
    c_tot = ca_eff + cb_eff
    if np.all(c_tot >= 0.0):
        try:
            Lz, dz = _gth_ldlt_factor(nz, tuple(sub_edges), w_arr, c_tot)
            qz = _gth_solve_nonneg(Lz, dz, ca_eff)
            for idx, s in enumerate(z_states):
                q0[s] = float(np.clip(qz[idx], 0.0, 1.0))
            return q0
        except ValueError:
            pass
    # Fallback via small s scaling if disconnected Z-component has no path to D
    sol_fb = solve_network(network, ge + 40.0, gx, compute_r_eff=False)
    for s in z_states:
        q0[s] = float(sol_fb.q_states[s])
    return q0


def expected_exchanges_before_capture(network: ConformerNetwork) -> float:
    """Exact expected number of reversible exchange jumps before irreversible capture:
    E[N_ex] = sum_{e=(i,j)} w_e * (lam_i + lam_j), invariant to conformer ground-state energies G_i."""
    sol = solve_network(network)
    total = 0.0
    for idx, edge in enumerate(network.edges):
        total += float(sol.w_edges[idx]) * (float(sol.lam[edge.u]) + float(sol.lam[edge.v]))
    return total


def _certify_rayleigh_resistance_memory_bound(
    network: ConformerNetwork,
    e_lo: np.ndarray,
    e_hi: np.ndarray,
    x_lo: np.ndarray,
    x_hi: np.ndarray,
    state_intervals: Sequence[tuple[float, float]] | None = None,
) -> float:
    """Exact-rational Rayleigh Effective-Resistance Upper Bound on Conformational Memory M(B):

        M(B) <= I_tot^{max}(B) * R_diam^{ex}(w^L),

    proved from Kirchhoff current balance L(w) q = c_alpha (1 - q) - c_beta q,
    the discrete maximum principle on resistor networks (|v_i - v_j| <= R_{ab}^{ex}(w)),
    and Rayleigh monotonicity (R_{ab}^{ex}(w) <= R_{ab}^{ex}(w^L)).

    All quantities (w^L, c_alpha^{L/U}, c_beta^{L/U}, R_{i0}^{ex}(w^L) = (M_0^{-1})_{ii} - 1/w_scale,
    and I_tot^{max}) are certified outward in exact fractions.Fraction arithmetic.
    Returns 1.0 conservatively whenever the lower-bound exchange graph w^L is disconnected.
    """
    n = network.n_states
    if n <= 1:
        return 0.0
    zero = Fraction(0)
    one = Fraction(1)

    # Shift all barriers by a single global reference g_ref so all conductances share one scale
    g_all = list(e_lo) + list(x_lo)
    if not g_all:
        return 1.0
    g_ref = float(min(g_all))
    comp = np.zeros(n, dtype=int)
    g_ref_state = np.full(n, g_ref, dtype=float)
    w_lo, _, ca_lo, ca_hi, cb_lo, cb_hi, uf = _outward_boltzmann_box(
        network, e_lo, e_hi, x_lo, x_hi, g_ref_state, comp
    )
    if uf:
        return 1.0

    # Check connectivity of lower-bound exchange graph w_lo > 0
    adj: list[list[int]] = [[] for _ in range(n)]
    pos_w: list[float] = []
    for k, e in enumerate(network.edges):
        if w_lo[k] > 0.0:
            adj[e.u].append(e.v)
            adj[e.v].append(e.u)
            pos_w.append(float(w_lo[k]))
    visited = [False] * n
    stack = [0]
    visited[0] = True
    while stack:
        u = stack.pop()
        for v in adj[u]:
            if not visited[v]:
                visited[v] = True
                stack.append(v)
    if not all(visited) or not pos_w:
        return 1.0

    # Ground node 0 with conductance w_scale -> M_0 = L(w^L) + w_scale * e_0 e_0^T
    # Exact identity: (M_0^{-1})_{ii} = 1/w_scale + R_{i0}^{ex}(w^L)
    w_scale = float(np.median(pos_w))
    c_ground = np.zeros(n, dtype=float)
    c_ground[0] = w_scale
    r_diag_f = _certify_m_inv_diag_exact_rational(n, network.edges, w_lo, c_ground)
    if any(r is None for r in r_diag_f):
        return 1.0

    inv_ws_f = one / Fraction(w_scale)
    r_i0_f = [zero] + [max(zero, r_diag_f[i] - inv_ws_f) for i in range(1, n)]
    # Triangle inequality of effective resistance: R_{ab}^{ex} <= R_{a0}^{ex} + R_{b0}^{ex}
    # For N=2 this is exact (R_{10} + 0); for N>=3 it is sum of top two R_{i0}.
    r_sorted = sorted(r_i0_f, reverse=True)
    r_diam_f = r_sorted[0] + (r_sorted[1] if len(r_sorted) >= 2 else zero)

    # Exact-rational bound on total net injection I_tot = (1/2) sum_k |I_k|
    # using certified state enclosures [L_k, U_k] (defaulting to [0, 1])
    sum_pos = zero
    sum_neg = zero
    sum_max = zero
    for k in range(n):
        lk = Fraction(float(state_intervals[k][0])) if state_intervals is not None else zero
        uk = Fraction(float(state_intervals[k][1])) if state_intervals is not None else one
        lk = max(zero, min(one, lk))
        uk = max(zero, min(one, uk))
        ca_lo_k = Fraction(float(ca_lo[k]))
        ca_hi_k = Fraction(float(ca_hi[k]))
        cb_lo_k = Fraction(float(cb_lo[k]))
        cb_hi_k = Fraction(float(cb_hi[k]))
        ip = max(zero, ca_hi_k * (one - lk) - cb_lo_k * lk)
        im = max(zero, cb_hi_k * uk - ca_lo_k * (one - uk))
        sum_pos += ip
        sum_neg += im
        sum_max += max(ip, im)

    i_tot_f = min(sum_pos, sum_neg, sum_max * Fraction(1, 2))
    m_res_f = i_tot_f * r_diam_f
    if m_res_f >= one:
        return 1.0
    # Outward binary64 rounding
    val = float(m_res_f)
    if Fraction(val) < m_res_f:
        val = float(np.nextafter(val, np.inf))
    return min(1.0, max(0.0, val))


def certify_conformational_memory_bound(
    network: ConformerNetwork,
    edge_lower: Sequence[float],
    edge_upper: Sequence[float],
    exit_lower: Sequence[float] | None = None,
    exit_upper: Sequence[float] | None = None,
    p0_vertices: Sequence[Sequence[float]] | None = None,
    tol: float = 0.02,
    max_bnb_nodes: int = 300,
    pin_budget: float | None = 0.005,
    exact_corners: bool = False,
    n_ascent_restarts: int = 8,
    seed: int = 0,
    shared_box_bnb_nodes: int = 0,
) -> MemoryBoundResult:
    """Theorem 3: Certified bounds on constrained conformational memory M(B, P) and
    joint selectivity enclosure I(B, P) over barrier box B and polytope P.

    Single-box bound:
        M(B, P) <= M_upper_single = max_k U_k(B) - min_k L_k(B).
    Shared-subbox branch-and-bound (when shared_box_bnb_nodes > 0):
        Partitions B into exact certified sub-boxes {B_l} and bounds
        M(B, P) <= max_l [max_k U_k(B_l) - min_k L_k(B_l)],
        eliminating looseness when barrier uncertainty shifts absolute selectivity
        uniformly across rapid-equilibration conformers.
    """
    import heapq

    n = network.n_states
    e_lo = np.asarray(edge_lower, dtype=float)
    e_hi = np.asarray(edge_upper, dtype=float)
    x_nom = network.exit_barriers()
    x_lo = x_nom.copy() if exit_lower is None else np.asarray(exit_lower, dtype=float)
    x_hi = x_nom.copy() if exit_upper is None else np.asarray(exit_upper, dtype=float)
    e_nom = network.edge_barriers()

    if e_lo.shape != (len(network.edges),) or e_hi.shape != (len(network.edges),):
        raise ValueError("edge_lower/edge_upper shape mismatch with network.edges")
    if x_lo.shape != (len(network.exits),) or x_hi.shape != (len(network.exits),):
        raise ValueError("exit_lower/exit_upper shape mismatch with network.exits")
    if np.any(np.isnan(e_lo)) or np.any(np.isnan(e_hi)) or np.any(np.isneginf(e_lo)) or np.any(np.isneginf(e_hi)) or np.any(e_lo > e_hi):
        raise ValueError("Invalid edge barrier interval: require finite or +inf with edge_lower <= edge_upper")
    if (not np.all(np.isfinite(x_lo))) or (not np.all(np.isfinite(x_hi))) or np.any(x_lo > x_hi):
        raise ValueError("Invalid exit barrier interval: require finite exit_lower <= exit_upper")

    def _safe_edge_mid(elo_a: np.ndarray, ehi_a: np.ndarray) -> np.ndarray:
        fin_l = np.isfinite(elo_a)
        fin_h = np.isfinite(ehi_a)
        return np.where(fin_l & fin_h, 0.5 * (elo_a + ehi_a), np.where(fin_l, elo_a + 5.0, elo_a))

    e_mid = _safe_edge_mid(e_lo, e_hi)
    x_mid = 0.5 * (x_lo + x_hi)

    def _in_box(ge: np.ndarray, gx: np.ndarray) -> bool:
        return bool(
            np.all((ge >= e_lo) & (ge <= e_hi))
            and np.all((gx >= x_lo) & (gx <= x_hi))
        )

    nom_in_box = _in_box(e_nom, x_nom)

    if p0_vertices is None:
        verts = [np.eye(n)[i] for i in range(n)]
    else:
        verts_raw = [np.asarray(v, dtype=float) for v in p0_vertices]
        if not verts_raw:
            raise ValueError("p0_vertices must be non-empty when provided")
        verts = []
        for idx_v, v in enumerate(verts_raw):
            if v.shape != (n,) or (not np.all(np.isfinite(v))) or np.any(v < -1e-12):
                raise ValueError(f"p0_vertices[{idx_v}] must be finite, non-negative, length {n}")
            v_c = np.clip(v, 0.0, None)
            s_v = float(v_c.sum())
            if s_v <= 0.0:
                raise ValueError(f"p0_vertices[{idx_v}] has zero sum")
            verts.append(v_c / s_v)

    vert_nets = [
        ConformerNetwork(n, v, network.edges, network.exits, network.temperature, network.name, network.state_labels)
        for v in verts
    ]

    # 1. Nominal M(s=1) and exact discrete harmonic extension M_frozen = lim_{s->0+} M(s)
    sol_nom = solve_network(network, e_nom, x_nom)
    q_nom_v = [float(v @ sol_nom.q_states) for v in verts]
    m_nom = max(q_nom_v) - min(q_nom_v)

    q_froz = frozen_exchange_committors(network, e_nom, x_nom)
    q_froz_v = [float(v @ q_froz) for v in verts]
    m_froz = max(q_froz_v) - min(q_froz_v)

    mean_ex = expected_exchanges_before_capture(network)

    def _eval_subbox(
        elo: np.ndarray, ehi: np.ndarray, xlo: np.ndarray, xhi: np.ndarray
    ) -> tuple[float, float, float, float, float, list[tuple[float, float]], list[tuple[float, float]], bool, list[tuple[np.ndarray, np.ndarray]]]:
        ivs: list[tuple[float, float]] = []
        sub_emid = _safe_edge_mid(elo, ehi)
        sub_xmid = 0.5 * (xlo + xhi)
        wpts: list[tuple[np.ndarray, np.ndarray]] = [(sub_emid, sub_xmid)]
        cert_ok = True
        for nv in vert_nets:
            bv = box_uncertainty_bound(
                nv, elo, ehi, exit_lower=xlo, exit_upper=xhi,
                use_certified_bnb=True, max_bnb_nodes=max_bnb_nodes, pin_budget=pin_budget,
            )
            ivs.append((float(bv.q_min_outer), float(bv.q_max_outer)))
            if not bv.certified:
                cert_ok = False
            if bv.g_at_min is not None:
                ge_w = np.clip(np.asarray(bv.g_at_min, dtype=float), elo, ehi)
                gx_w = np.clip(
                    np.asarray(bv.g_exits_at_min, dtype=float) if bv.g_exits_at_min is not None else sub_xmid,
                    xlo, xhi,
                )
                wpts.append((ge_w, gx_w))
            if bv.g_at_max is not None:
                ge_w = np.clip(np.asarray(bv.g_at_max, dtype=float), elo, ehi)
                gx_w = np.clip(
                    np.asarray(bv.g_exits_at_max, dtype=float) if bv.g_exits_at_max is not None else sub_xmid,
                    xlo, xhi,
                )
                wpts.append((ge_w, gx_w))
        imin = min(iv[0] for iv in ivs)
        imax = max(iv[1] for iv in ivs)
        # Outward rounding of difference imax - imin
        m_enc = min(1.0, max(0.0, float(np.nextafter(imax - imin, np.inf)))) if cert_ok else 1.0
        # Theorem 3b strictly requires per-state enclosures [l_i, u_i] over e_i^T q(G),
        # NEVER polytope vertex enclosures [L_k, U_k] over (p_0^(k))^T q(G)!
        if p0_vertices is None and len(ivs) == n:
            st_ivs = list(ivs)
            st_cert = cert_ok
        else:
            st_ivs = []
            st_cert = cert_ok
            for si in range(n):
                ei_vec = np.zeros(n, dtype=float)
                ei_vec[si] = 1.0
                nsi = ConformerNetwork(n, ei_vec, network.edges, network.exits, network.temperature, network.name, network.state_labels)
                bsi = box_uncertainty_bound(
                    nsi, elo, ehi, exit_lower=xlo, exit_upper=xhi,
                    use_certified_bnb=True, max_bnb_nodes=max_bnb_nodes, pin_budget=pin_budget,
                )
                if bsi.certified:
                    st_ivs.append((float(bsi.q_min_outer), float(bsi.q_max_outer)))
                else:
                    st_ivs.append((0.0, 1.0))
                    st_cert = False
        m_res = _certify_rayleigh_resistance_memory_bound(network, elo, ehi, xlo, xhi, st_ivs) if st_cert else 1.0
        return min(m_enc, m_res), m_enc, m_res, imin, imax, ivs, st_ivs, cert_ok, wpts

    # 2. Root single-box certified per-vertex enclosures [L_k, U_k], per-state [l_i, u_i], + Rayleigh resistance bound
    m_root, m_upper_single, m_upper_rayleigh, i_min, i_max, vert_intervals, root_state_intervals, all_cert, witness_pts = _eval_subbox(e_lo, e_hi, x_lo, x_hi)
    if nom_in_box:
        witness_pts.insert(0, (e_nom.copy(), x_nom.copy()))
    m_upper = m_root
    n_subboxes = 1

    # Certified lower bound on M_necessary(B, P) = min_{G in B} span_{p in P} p^T q(G) >= max(0, max_{a,b} (L_a - U_b))
    m_nec_lo = 0.0
    if all_cert and len(vert_intervals) >= 2:
        for la, _ in vert_intervals:
            for _, ub in vert_intervals:
                diff = _fraction_to_float_down(Fraction(la) - Fraction(ub))
                if diff > m_nec_lo:
                    m_nec_lo = diff

    # 3. Indefinite-sign witness lower bound M_lower + fixed-G major-product flip witness
    #    Every witness point G MUST satisfy G in [e_lo, e_hi] x [x_lo, x_hi], and every
    #    claimed lower bound or fixed-G flip witness MUST be certified by exact-rational
    #    outward enclosures [L_k(G), U_k(G)] (eliminating float64 false positives at 0.5).
    best_span_f64 = -1.0
    best_span_pt: tuple[np.ndarray, np.ndarray] = (e_mid.copy(), x_mid.copy())
    best_flip_margin = -1.0
    best_flip_pt: tuple[np.ndarray, np.ndarray] | None = None
    cert_candidate_pts: list[tuple[np.ndarray, np.ndarray]] = []

    def _probe_span_f64(ge: np.ndarray, gx: np.ndarray) -> float:
        nonlocal best_span_f64, best_span_pt, best_flip_margin, best_flip_pt
        if not _in_box(ge, gx):
            raise AssertionError("Witness point escaped barrier uncertainty box B")
        qv = solve_network(network, ge, gx, compute_r_eff=False).q_states
        vals = [float(v @ qv) for v in verts]
        vmin, vmax = min(vals), max(vals)
        span = vmax - vmin
        if span > best_span_f64:
            best_span_f64 = span
            best_span_pt = (ge.copy(), gx.copy())
        if vmin < 0.5 < vmax:
            margin = min(0.5 - vmin, vmax - 0.5)
            if margin > best_flip_margin:
                best_flip_margin = margin
                best_flip_pt = (ge.copy(), gx.copy())
        return span

    def _certify_witness_exact(ge: np.ndarray, gx: np.ndarray) -> tuple[float, bool]:
        if not _in_box(ge, gx):
            raise AssertionError("Certified witness point escaped barrier uncertainty box B")
        sol_g = solve_network(network, ge, gx, compute_r_eff=False)
        qb_s = np.clip(1.0 - sol_g.q_states, 0.0, 1.0)
        bounds_g: list[tuple[float, float]] = []
        for nv in vert_nets:
            q_lo_k, q_hi_k, ok_k = _certify_point_bounds_exact_rational(
                nv, ge, gx, sol_g.q_states, qb_s
            )
            if not ok_k:
                return 0.0, False
            bounds_g.append((q_lo_k, q_hi_k))
        cert_span = 0.0
        for la, _ in bounds_g:
            for _, ub in bounds_g:
                diff = _fraction_to_float_down(Fraction(la) - Fraction(ub))
                if diff > cert_span:
                    cert_span = diff
        cert_flip = any(ub < 0.5 for _, ub in bounds_g) and any(la > 0.5 for la, _ in bounds_g)
        return cert_span, cert_flip

    for ge_w, gx_w in witness_pts:
        if _in_box(ge_w, gx_w):
            _probe_span_f64(ge_w, gx_w)
            cert_candidate_pts.append((ge_w.copy(), gx_w.copy()))

    def _param_varies(lo_v: float, hi_v: float) -> bool:
        """True iff conductance interval is non-degenerate, including missing-edge [finite, +inf]."""
        return bool(np.isfinite(lo_v) and (np.isposinf(hi_v) or (np.isfinite(hi_v) and hi_v - lo_v > 1e-12)))

    rng = np.random.default_rng(seed)
    n_e, n_x = len(e_nom), len(x_nom)
    e_var_mask = np.array([_param_varies(float(e_lo[i]), float(e_hi[i])) for i in range(n_e)], dtype=bool)
    x_var_mask = np.array([_param_varies(float(x_lo[i]), float(x_hi[i])) for i in range(n_x)], dtype=bool)
    for r in range(n_ascent_restarts):
        if r == 0 and nom_in_box:
            ge = e_nom.copy()
            gx = x_nom.copy()
        elif r == 0:
            ge = e_mid.copy()
            gx = x_mid.copy()
        else:
            ge = np.where(
                e_var_mask,
                np.where(rng.random(n_e) < 0.5, e_lo, e_hi),
                e_mid,
            )
            gx = np.where(
                x_var_mask,
                np.where(rng.random(n_x) < 0.5, x_lo, x_hi),
                x_mid,
            )
        cur = _probe_span_f64(ge, gx)
        for _ in range(4):
            improved = False
            for idx in range(n_e):
                if not e_var_mask[idx]:
                    continue
                old = ge[idx]
                best_val, best_g = cur, old
                for cand in (e_lo[idx], e_hi[idx]):
                    ge[idx] = cand
                    val = _probe_span_f64(ge, gx)
                    if val > best_val + 1e-12:
                        best_val, best_g = val, cand
                ge[idx] = best_g
                if best_val > cur + 1e-12:
                    cur = best_val
                    improved = True
            for idx in range(n_x):
                if not x_var_mask[idx]:
                    continue
                old = gx[idx]
                best_val, best_g = cur, old
                for cand in (x_lo[idx], x_hi[idx]):
                    gx[idx] = cand
                    val = _probe_span_f64(ge, gx)
                    if val > best_val + 1e-12:
                        best_val, best_g = val, cand
                gx[idx] = best_g
                if best_val > cur + 1e-12:
                    cur = best_val
                    improved = True
            if not improved:
                break

    m_lower = 0.0
    fixed_g_flip = False

    def _absorb_certified_candidates() -> None:
        nonlocal m_lower, fixed_g_flip
        pts = list(cert_candidate_pts)
        pts.append(best_span_pt)
        if best_flip_pt is not None:
            pts.append(best_flip_pt)
        seen: set[bytes] = set()
        for ge_c, gx_c in pts:
            key = ge_c.tobytes() + gx_c.tobytes()
            if key in seen:
                continue
            seen.add(key)
            sp_c, fl_c = _certify_witness_exact(ge_c, gx_c)
            if sp_c > m_lower:
                m_lower = sp_c
            if fl_c:
                fixed_g_flip = True
        cert_candidate_pts.clear()

    _absorb_certified_candidates()

    # 3b. Optional shared-subbox branch-and-bound tightening of M_upper
    if shared_box_bnb_nodes > 0 and all_cert and m_upper > max(tol, m_lower + 1e-4):
        # Max-heap storing (-subbox_m_upper, counter, elo, ehi, xlo, xhi)
        ctr = 0
        heap: list[tuple[float, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = [
            (-m_root, ctr, e_lo.copy(), e_hi.copy(), x_lo.copy(), x_hi.copy())
        ]
        all_sub_cert = True
        for _ in range(shared_box_bnb_nodes):
            neg_u, _, slo_e, shi_e, slo_x, shi_x = heap[0]
            cur_top = -neg_u
            if cur_top <= max(tol, m_lower + 1e-4):
                break
            # Choose coordinate (across exits and exchanges) maximizing midpoint selectivity swing * width
            mid_e = _safe_edge_mid(slo_e, shi_e)
            mid_x = 0.5 * (slo_x + shi_x)
            # Average p0 across vertices to gauge which parameter most drives common-mode Q shift
            p_avg = np.mean(np.vstack(verts), axis=0)
            p_avg = p_avg / float(p_avg.sum())
            net_mid = ConformerNetwork(n, p_avg, network.edges, network.exits, network.temperature, network.name, network.state_labels)
            sol_m = solve_network(net_mid, mid_e, mid_x, compute_r_eff=False)
            best_kind = None
            best_idx = -1
            best_score = -1.0
            for xi in range(n_x):
                w_x = float(shi_x[xi] - slo_x[xi])
                if w_x <= 1e-9:
                    continue
                ex_obj = network.exits[xi]
                c_i = float(ex_obj.degeneracy) * math.exp(-(float(mid_x[xi]) - float(sol_m.g_ref)) / network.rt)
                q_s = float(sol_m.q_states[ex_obj.state])
                sens = abs(float(sol_m.lam[ex_obj.state]) * ((1.0 - q_s) if ex_obj.is_target else q_s) * c_i)
                sc = w_x * (sens + 1e-6)
                if sc > best_score:
                    best_score, best_kind, best_idx = sc, "exit", xi
            for ei in range(n_e):
                if not math.isfinite(float(slo_e[ei])):
                    continue
                if math.isfinite(float(shi_e[ei])):
                    w_e = float(shi_e[ei] - slo_e[ei])
                    if w_e <= 1e-9:
                        continue
                else:
                    # Finite lower bound with +inf upper bound: cap effective width to prevent inf split loop
                    w_e = 10.0
                ed_obj = network.edges[ei]
                sens = abs(float(sol_m.w_edges[ei]) * float(sol_m.lam[ed_obj.u] - sol_m.lam[ed_obj.v]) * float(sol_m.q_states[ed_obj.u] - sol_m.q_states[ed_obj.v]))
                sc = w_e * (sens + 1e-6)
                if sc > best_score:
                    best_score, best_kind, best_idx = sc, "edge", ei
            if best_kind is None:
                break

            heapq.heappop(heap)
            children = []
            if best_kind == "exit":
                xm = 0.5 * (slo_x[best_idx] + shi_x[best_idx])
                xhi1 = shi_x.copy(); xhi1[best_idx] = xm
                xlo2 = slo_x.copy(); xlo2[best_idx] = xm
                children = [(slo_e, shi_e, slo_x, xhi1), (slo_e, shi_e, xlo2, shi_x)]
            else:
                if math.isfinite(float(shi_e[best_idx])):
                    em = 0.5 * (slo_e[best_idx] + shi_e[best_idx])
                else:
                    # Split [lo, +inf] cleanly into [lo, lo + 10] and [lo + 10, +inf]
                    em = float(slo_e[best_idx]) + 10.0
                ehi1 = shi_e.copy(); ehi1[best_idx] = em
                elo2 = slo_e.copy(); elo2[best_idx] = em
                children = [(slo_e, ehi1, slo_x, shi_x), (elo2, shi_e, slo_x, shi_x)]

            for ce_lo, ce_hi, cx_lo, cx_hi in children:
                mu_c, _, _, _, _, _, _, ok_c, wpts_c = _eval_subbox(ce_lo, ce_hi, cx_lo, cx_hi)
                if not ok_c:
                    all_sub_cert = False
                for ge_w, gx_w in wpts_c:
                    if _in_box(ge_w, gx_w):
                        _probe_span_f64(ge_w, gx_w)
                ctr += 1
                heapq.heappush(heap, (-mu_c, ctr, ce_lo, ce_hi, cx_lo, cx_hi))

            _absorb_certified_candidates()

        if all_sub_cert:
            m_upper = min(m_root, max(-item[0] for item in heap))
        n_subboxes = len(heap)

    # 4. Optional exact 2^(E+R) conductance-space corner enumeration for small networks (<= 14 varying parameters)
    #    Explicitly includes missing-edge / removable-exit intervals [finite, +inf] (conductance [0, w_U]).
    m_exact: float | None = None
    if exact_corners:
        var_e = [i for i in range(n_e) if e_var_mask[i]]
        var_x = [i for i in range(n_x) if x_var_mask[i]]
        n_var = len(var_e) + len(var_x)
        if n_var > 14:
            raise ValueError(f"exact_corners requires <= 14 varying parameters, got {n_var}")
        best_exact = 0.0
        ge_c = e_mid.copy()
        gx_c = x_mid.copy()
        for mask in range(1 << n_var):
            for bit, ei in enumerate(var_e):
                ge_c[ei] = e_hi[ei] if ((mask >> bit) & 1) else e_lo[ei]
            for bit, xi in enumerate(var_x):
                gx_c[xi] = x_hi[xi] if ((mask >> (len(var_e) + bit)) & 1) else x_lo[xi]
            val = _probe_span_f64(ge_c, gx_c)
            if val > best_exact:
                best_exact = val
        m_exact = best_exact
        _absorb_certified_candidates()

    if all_cert and i_min > 0.5:
        maj = "alpha_certified"
    elif all_cert and i_max < 0.5:
        maj = "gamma_certified"
    else:
        maj = "undecided"

    upstream_negligible = bool(all_cert and m_upper <= tol)
    upstream_existential = bool(m_lower > tol)
    if all_cert:
        if m_lower > m_upper + 1e-12:
            raise AssertionError(f"Certified memory invariant violated: m_lower={m_lower} > m_upper={m_upper}")
        if m_exact is not None and not (m_lower - 1e-12 <= m_exact <= m_upper + 1e-12):
            raise AssertionError(
                f"Certified exact-corner invariant violated: m_exact={m_exact} outside [{m_lower}, {m_upper}]"
            )
        if upstream_negligible and upstream_existential:
            raise AssertionError("Certified memory invariant violated: upstream_negligible and upstream_existentially_significant both True")
        if maj != "undecided" and fixed_g_flip:
            raise AssertionError(f"Certified memory invariant violated: major_product_status={maj} yet fixed_g_major_flip_witness=True")

    return MemoryBoundResult(
        m_frozen=float(m_froz),
        m_nominal=float(m_nom),
        m_lower=float(m_lower),
        m_upper=float(m_upper),
        m_exact=m_exact,
        i_min=float(i_min),
        i_max=float(i_max),
        vertex_intervals=tuple(vert_intervals),
        certified=all_cert,
        upstream_negligible=upstream_negligible,
        major_product_status=maj,
        mean_exchanges_before_capture=float(mean_ex),
        n_p0_vertices=len(verts),
        m_upper_single=float(m_upper_single),
        m_upper_rayleigh=float(m_upper_rayleigh),
        n_shared_subboxes=int(n_subboxes),
        m_necessary_lower=float(m_nec_lo),
        upstream_necessarily_significant=bool(all_cert and m_nec_lo > tol),
        upstream_existentially_significant=upstream_existential,
        fixed_g_major_flip_witness=bool(fixed_g_flip),
        state_intervals=tuple(root_state_intervals),
    )


def check_geometry_sanity(
    coords: Sequence[Sequence[float]],
    symbols: Sequence[str],
    active_bond_pairs: Sequence[tuple[int, int]] | None = None,
    lowest_freq_cm1: float | None = None,
    grad_norm: float | None = None,
    min_clash_angstrom: float = 0.75,
    active_bond_range: tuple[float, float] = (1.30, 3.30),
    max_grad_norm: float = 0.05,
) -> tuple[bool, list[str]]:
    """Geometry quality gate for blind cross-geometry candidate structures (abstention guard).

    Checks minimum non-bonded interatomic distance, active forming/breaking bond
    lengths, imaginary frequency magnitude (when provided), and surrogate gradient
    norm (when provided). Any failure triggers an abstention recommendation
    ('Insufficient evidence for reliable barrier-box coverage') instead of allowing
    zero-query certification on a physically corrupted candidate structure.
    """
    pts = np.asarray(coords, dtype=float)
    reasons: list[str] = []
    if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) != len(symbols):
        return False, ["Invalid coordinate/symbol dimensions"]
    if not np.all(np.isfinite(pts)):
        return False, ["Non-finite atomic coordinates detected"]

    n = len(pts)
    if n >= 2:
        diff = pts[:, None, :] - pts[None, :, :]
        dist = np.linalg.norm(diff, axis=-1)
        np.fill_diagonal(dist, np.inf)
        dmin = float(np.min(dist))
        if dmin < min_clash_angstrom:
            i_min, j_min = np.unravel_index(int(np.argmin(dist)), dist.shape)
            reasons.append(
                f"Atomic clash r({symbols[i_min]}{i_min}-{symbols[j_min]}{j_min})={dmin:.3f} A < {min_clash_angstrom:.2f} A"
            )

    for pair in active_bond_pairs or ():
        i, j = int(pair[0]), int(pair[1])
        if not (0 <= i < n and 0 <= j < n) or i == j:
            reasons.append(f"Invalid active bond atom indices ({i}, {j}) for n_atoms={n}")
            continue
        r = float(np.linalg.norm(pts[i] - pts[j]))
        if not (active_bond_range[0] <= r <= active_bond_range[1]):
            reasons.append(
                f"Active bond r({symbols[i]}{i}-{symbols[j]}{j})={r:.3f} A outside [{active_bond_range[0]:.2f}, {active_bond_range[1]:.2f}] A"
            )

    if lowest_freq_cm1 is not None:
        lf = float(lowest_freq_cm1)
        if not math.isfinite(lf):
            reasons.append(f"Non-finite lowest frequency ({lowest_freq_cm1})")
        elif lf > -15.0:
            reasons.append(f"Missing/weak imaginary TS mode (lowest_freq={lf:.1f} cm^-1)")

    if grad_norm is not None:
        gn = float(grad_norm)
        if not math.isfinite(gn):
            reasons.append(f"Non-finite surrogate gradient norm ({grad_norm})")
        elif gn > max_grad_norm:
            reasons.append(f"Large surrogate gradient norm ({gn:.4f} > {max_grad_norm:.4f})")

    if reasons:
        reasons.append("Insufficient evidence for reliable barrier-box coverage")
    return len(reasons) == 0, reasons


def compute_mixing_diagnostics(
    network: ConformerNetwork,
    g_edges: Sequence[float] | None = None,
    g_exits: Sequence[float] | None = None,
    edge_classes: Sequence[str] | None = None,
) -> dict[str, object]:
    """Independent conformational-mixing diagnostics separating global mixing from intra-basin chatter.

    Computes:
      - lambda2_exchange: algebraic connectivity (Fiedler value) of the scaled exchange Laplacian L
      - mean_capture_weight: mean diagonal chemical exit weight (1/N) * sum_i c_i on the same energy scale
      - spectral_mixing_ratio: lambda2_exchange / mean_capture_weight (dimensionless global mixing vs capture)
      - mean_exchanges_total: exact ground-state-invariant E[N_ex] = sum_e w_e * (lam_i + lam_j)
      - mean_exchanges_by_class: breakdown of E[N_ex] by exchange class (e.g. ZE, est, PC, Ar)
      - m_nominal: exact conformational-memory span max_i q_i - min_i q_i
      - m_frozen: frozen-exchange exit-preference span max_i q_i(0+) - min_i q_i(0+)
    """
    net_eff = network
    if g_edges is not None:
        net_eff = net_eff.with_edge_barriers(g_edges)
    if g_exits is not None:
        net_eff = net_eff.with_exit_barriers(g_exits)

    if edge_classes is not None and len(edge_classes) != net_eff.n_edges:
        raise ValueError(
            f"edge_classes length ({len(edge_classes)}) must match n_edges ({net_eff.n_edges})"
        )

    sol = solve_network(net_eff, compute_r_eff=False)
    n = net_eff.n_states

    L = np.zeros((n, n), dtype=float)
    c_tot = np.zeros(n, dtype=float)
    # Reuse sol.c_exits (same per-component g_ref_state shift as sol.w_edges; prevents overflow/scale mismatch)
    for idx, ex in enumerate(net_eff.exits):
        c_tot[ex.state] += float(sol.c_exits[idx])

    ex_by_class: dict[str, float] = {}
    total_ex = 0.0
    for idx, e in enumerate(net_eff.edges):
        w = float(sol.w_edges[idx])
        L[e.u, e.u] += w
        L[e.v, e.v] += w
        L[e.u, e.v] -= w
        L[e.v, e.u] -= w
        n_e = w * (float(sol.lam[e.u]) + float(sol.lam[e.v]))
        total_ex += n_e
        cls = edge_classes[idx] if edge_classes is not None else (e.label.split("_")[-1] if "_" in e.label else "all")
        ex_by_class[cls] = ex_by_class.get(cls, 0.0) + n_e

    eigvals = np.sort(np.linalg.eigvalsh(L))
    lambda2 = float(max(0.0, eigvals[1])) if n >= 2 else 0.0
    mean_c = float(np.mean(c_tot)) if n > 0 else 0.0
    mixing_ratio = float(lambda2 / mean_c) if mean_c > 0.0 else float("inf")

    q_froz = frozen_exchange_committors(net_eff)
    return {
        "lambda2_exchange": lambda2,
        "mean_capture_weight": mean_c,
        "spectral_mixing_ratio": mixing_ratio,
        "mean_exchanges_total": float(total_ex),
        "mean_exchanges_by_class": {k: float(v) for k, v in ex_by_class.items()},
        "m_nominal": float(np.max(sol.q_states) - np.min(sol.q_states)),
        "m_frozen": float(np.max(q_froz) - np.min(q_froz)),
        "q_states": [float(x) for x in sol.q_states],
    }


def verify_polytope_membership_exact(
    p0: Sequence[float],
    p0_vertices: Sequence[Sequence[float]],
    tol: float = 1e-14,
) -> tuple[bool, Fraction, tuple[Fraction, ...]]:
    """Verify p0 in conv(p0_vertices) using float LP solve followed by exact-Fraction witness check.

    Distinguishes the floating-point LP search from independent exact rational verification:
    converts vertex matrix V, target p0, and nonnegative normalized convex-combination weights
    alpha into exact `fractions.Fraction` values and computes the exact rational L1 residual
    ||V^T alpha - p0||_1. When a basic feasible support yields an exact square linear system,
    attempts exact rational Gaussian elimination to recover a literal zero-residual rational witness.

    Returns (is_member, exact_l1_residual_fraction, rational_weights_tuple).
    """
    from scipy.optimize import linprog

    v_arr = np.asarray(p0_vertices, dtype=float)
    p0_vec = np.asarray(p0, dtype=float)
    if v_arr.ndim != 2 or v_arr.shape[0] < 1:
        raise ValueError(f"p0_vertices must be a non-empty 2D array (K, N), got shape {v_arr.shape}")
    if p0_vec.ndim != 1 or p0_vec.shape[0] != v_arr.shape[1]:
        raise ValueError(f"p0 must be 1D of length {v_arr.shape[1]}, got shape {p0_vec.shape}")
    if not (np.all(np.isfinite(v_arr)) and np.all(np.isfinite(p0_vec))):
        raise ValueError("p0 and p0_vertices must contain only finite values")
    if not (math.isfinite(float(tol)) and float(tol) >= 0.0):
        raise ValueError(f"tol must be finite and >= 0, got {tol}")
    k_v, n_s = v_arr.shape

    c_obj = np.concatenate([np.zeros(k_v, dtype=float), np.ones(n_s, dtype=float)])
    A_ub = np.vstack([
        np.hstack([v_arr.T, -np.eye(n_s, dtype=float)]),
        np.hstack([-v_arr.T, -np.eye(n_s, dtype=float)]),
    ])
    b_ub = np.concatenate([p0_vec, -p0_vec])
    A_eq = np.hstack([np.ones((1, k_v), dtype=float), np.zeros((1, n_s), dtype=float)])
    b_eq = np.array([1.0], dtype=float)
    bounds = [(0.0, 1.0)] * k_v + [(0.0, None)] * n_s
    lp_chk = linprog(c=c_obj, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")

    if (not lp_chk.success) or (lp_chk.x is None):
        return False, Fraction(10**9), tuple(Fraction(0) for _ in range(k_v))

    alpha_raw = np.maximum(0.0, lp_chk.x[:k_v])
    s_raw = float(np.sum(alpha_raw))
    if s_raw <= 0.0:
        return False, Fraction(10**9), tuple(Fraction(0) for _ in range(k_v))
    alpha_f = [Fraction(float(a)) for a in alpha_raw]
    s_f = sum(alpha_f, Fraction(0))
    alpha_f = [a / s_f for a in alpha_f]

    v_f = [[Fraction(float(v_arr[k, i])) for i in range(n_s)] for k in range(k_v)]
    p0_f = [Fraction(float(p0_vec[i])) for i in range(n_s)]

    def _exact_l1(weights: list[Fraction]) -> Fraction:
        err = Fraction(0)
        for i in range(n_s):
            pred = sum(weights[k] * v_f[k][i] for k in range(k_v))
            err += abs(pred - p0_f[i])
        return err

    best_alpha = alpha_f
    best_l1 = _exact_l1(alpha_f)

    # Attempt exact rational basis solve on active support to recover literal zero-residual witness
    supp = [k for k, a in enumerate(alpha_raw) if a > 1e-13]
    if 1 <= len(supp) <= n_s + 1:
        # Build augmented linear system [V_supp^T; 1^T] alpha_supp = [p0; 1] in exact Fraction
        m_sup = len(supp)
        rows = []
        for i in range(n_s):
            rows.append([v_f[k][i] for k in supp] + [p0_f[i]])
        rows.append([Fraction(1)] * m_sup + [Fraction(1)])
        # Gaussian elimination to RREF
        r_idx = 0
        piv_cols = []
        for col in range(m_sup):
            piv = None
            for rr in range(r_idx, len(rows)):
                if rows[rr][col] != 0:
                    piv = rr
                    break
            if piv is None:
                continue
            rows[r_idx], rows[piv] = rows[piv], rows[r_idx]
            pv = rows[r_idx][col]
            rows[r_idx] = [x / pv for x in rows[r_idx]]
            for rr in range(len(rows)):
                if rr != r_idx and rows[rr][col] != 0:
                    fac = rows[rr][col]
                    rows[rr] = [rows[rr][c] - fac * rows[r_idx][c] for c in range(m_sup + 1)]
            piv_cols.append(col)
            r_idx += 1
        if len(piv_cols) == m_sup and all(rows[rr][m_sup] == 0 for rr in range(m_sup, len(rows))):
            cand_sub = [rows[rr][m_sup] for rr in range(m_sup)]
            if all(x >= 0 for x in cand_sub) and sum(cand_sub, Fraction(0)) == 1:
                cand_full = [Fraction(0)] * k_v
                for pos, k_idx in enumerate(supp):
                    cand_full[k_idx] = cand_sub[pos]
                cand_l1 = _exact_l1(cand_full)
                if cand_l1 <= best_l1:
                    best_alpha = cand_full
                    best_l1 = cand_l1

    return best_l1 <= Fraction(float(tol)), best_l1, tuple(best_alpha)


def minimum_population_shift_f_crit(
    q_states: Sequence[float],
    p0: Sequence[float],
    tol: float = 0.02,
    p0_vertices: Sequence[Sequence[float]] | None = None,
    m_upper_simplex: float | None = None,
    m_upper_polytope: float | None = None,
    m_upper_box: float | None = None,
) -> dict[str, object]:
    """Compute the minimum initial-state population redistribution f_crit(tol) required to shift
    product selectivity by at least `tol` from nominal `p0`:

        f_crit^TV(tol; p0, P) = min_{p in P} { 0.5 * ||p - p0||_1 : |(p - p0)^T q| >= tol }

    Correct mathematical lower bounds (strictly separating TV distance from convex mixing):
      - For ANY p, p0 in P subset Delta_{N-1}, the Jordan decomposition p - p0 = f (r - s)
        with f = TV(p, p0) yields probability vectors r, s in the FULL simplex Delta_{N-1}
        (not necessarily in P!). Therefore:
            |(p - p0)^T q(G)| <= TV(p, p0) * M(G, Delta_{N-1}) <= TV(p, p0) * M_upper(B, Delta_{N-1}),
        so the valid universal TV box lower bound uses the FULL-SIMPLEX upper bound:
            `f_crit_tv_box_lower = tol / m_upper_simplex`.
      - By contrast, along convex mixing paths p = (1 - f) p0 + f r with r in P,
        |(p - p0)^T q(G)| = f |(r - p0)^T q(G)| <= f * M(B, P), so:
            `f_crit_mixing_box_lower = tol / m_upper_polytope`.
      - At fixed q_states, `f_crit_tv` is solved by primal-dual LP over P = conv(V) with explicit
        primal feasibility and strong-duality gap verification (`dual_verified`).
    """
    if m_upper_box is not None:
        if p0_vertices is not None and m_upper_simplex is None:
            raise ValueError(
                "Restricted polytope p0_vertices supplied with ambiguous m_upper_box: "
                "pass m_upper_simplex (full-simplex M_upper(B, Delta)) for the valid TV lower bound "
                "and/or m_upper_polytope (M_upper(B, P)) for the convex-mixing lower bound."
            )
        if m_upper_simplex is None:
            m_upper_simplex = m_upper_box

    q = np.asarray(q_states, dtype=float)
    p0_v = np.asarray(p0, dtype=float)
    n = len(q)
    if q.ndim != 1 or p0_v.ndim != 1 or len(p0_v) != n or n < 1:
        raise ValueError("q_states and p0 must be non-empty 1D arrays of identical length")
    if not (np.all(np.isfinite(q)) and np.all(np.isfinite(p0_v))):
        raise ValueError("q_states and p0 must contain only finite values")
    if not (math.isfinite(float(tol)) and float(tol) >= 0.0):
        raise ValueError("tol must be finite and >= 0")
    if np.any(p0_v < -1e-12) or abs(float(np.sum(p0_v)) - 1.0) > 1e-9:
        raise ValueError("p0 must be a valid probability distribution on the simplex")
    if m_upper_simplex is not None and (not math.isfinite(float(m_upper_simplex)) or float(m_upper_simplex) < 0.0):
        raise ValueError(f"m_upper_simplex must be finite and >= 0, got {m_upper_simplex}")
    if m_upper_polytope is not None and (not math.isfinite(float(m_upper_polytope)) or float(m_upper_polytope) < 0.0):
        raise ValueError(f"m_upper_polytope must be finite and >= 0, got {m_upper_polytope}")

    q_nom = float(p0_v @ q)
    if p0_vertices is None:
        v_arr = np.eye(n, dtype=float)
    else:
        v_arr = np.asarray(p0_vertices, dtype=float)
        if v_arr.ndim != 2 or v_arr.shape[0] < 1 or v_arr.shape[1] != n:
            raise ValueError(f"p0_vertices must have shape (K >= 1, {n})")
        if not np.all(np.isfinite(v_arr)) or np.any(v_arr < -1e-12) or not np.allclose(np.sum(v_arr, axis=1), 1.0, atol=1e-6):
            raise ValueError("Each row of p0_vertices must be a valid non-negative probability distribution summing to 1")
        is_member, exact_l1_res, _ = verify_polytope_membership_exact(p0_v, v_arr)
        if not is_member:
            raise ValueError(
                f"Nominal p0 lies outside conv(p0_vertices) "
                f"(exact L1 residual {float(exact_l1_res):.3e} > tol); "
                f"f_crit requires p0 in P."
            )

    q_verts = v_arr @ q
    max_up = float(np.max(q_verts) - q_nom)
    max_dn = float(q_nom - np.min(q_verts))
    max_shift = max(0.0, max_up, max_dn)
    f_mix = float(tol / max_shift) if (max_shift > 0.0 and max_shift >= tol - 1e-15) else float("inf")
    if tol == 0.0:
        f_mix = 0.0

    # Optimal TV shift f_crit^TV via two-sense float64 primal-dual LP over P = conv(V)
    # Note: In general f_crit^TV(tol) <= f_crit^mix(tol), even on the full simplex Delta_{N-1}
    # (only the universal box lower bound tol / M_upper(B, Delta) coincides on P = Delta).
    best_tv = float("inf")
    best_dir = "unreachable"
    best_p = None
    best_dual_gap = 0.0
    dual_verified = False
    dir_certs: dict[str, dict[str, object]] = {}
    if tol == 0.0:
        best_tv = 0.0
        best_dir = "zero"
        best_p = p0_v.copy()
        dual_verified = True
        for direction in ("increase", "decrease"):
            dir_certs[direction] = {"status": "trivial_zero", "primal_obj": 0.0, "dual_obj": 0.0, "dual_gap": 0.0, "dual_verified": True}
    else:
        from scipy.optimize import linprog
        k_v = v_arr.shape[0]
        c_obj = np.concatenate([np.zeros(k_v, dtype=float), np.full(n, 0.5, dtype=float)])
        A_eq = np.hstack([np.ones((1, k_v), dtype=float), np.zeros((1, n), dtype=float)])
        b_eq = np.array([1.0], dtype=float)
        bounds = [(0.0, 1.0)] * k_v + [(0.0, None)] * n
        A_tv = np.vstack([
            np.hstack([v_arr.T, -np.eye(n, dtype=float)]),
            np.hstack([-v_arr.T, -np.eye(n, dtype=float)]),
        ])
        b_tv = np.concatenate([p0_v, -p0_v])

        for direction, sign in (("increase", 1.0), ("decrease", -1.0)):
            avail_shift = max_up if sign > 0 else max_dn
            if avail_shift < tol - 1e-12:
                dir_certs[direction] = {
                    "status": "infeasible_by_vertex_bound",
                    "max_achievable_shift": float(avail_shift),
                    "infeasibility_margin": float(tol - avail_shift),
                    "dual_verified": True,
                }
                continue
            a_shift = np.hstack([(-sign * q_verts).reshape(1, k_v), np.zeros((1, n), dtype=float)])
            b_shift = np.array([-(tol + sign * q_nom)], dtype=float)
            A_ub_all = np.vstack([A_tv, a_shift])
            b_ub_all = np.concatenate([b_tv, b_shift])
            lp = linprog(
                c=c_obj,
                A_ub=A_ub_all,
                b_ub=b_ub_all,
                A_eq=A_eq,
                b_eq=b_eq,
                bounds=bounds,
                method="highs",
            )
            if lp.success and lp.x is not None:
                alpha_sol = np.clip(lp.x[:k_v], 0.0, 1.0)
                alpha_sol /= float(alpha_sol.sum())
                p_cand = v_arr.T @ alpha_sol
                tv_val = 0.5 * float(np.sum(np.abs(p_cand - p0_v)))
                primal_shift_ok = (sign * float((p_cand - p0_v) @ q)) >= tol - 1e-12
                y_ub = np.asarray(lp.ineqlin.marginals, dtype=float)
                y_eq = np.asarray(lp.eqlin.marginals, dtype=float)
                dual_obj = float(y_ub @ b_ub_all + y_eq @ b_eq)
                dual_resid = float(np.max(A_ub_all.T @ y_ub + A_eq.T @ y_eq - c_obj))
                dual_sign_ok = bool(np.all(y_ub <= 1e-11) and dual_resid <= 1e-11)
                gap = abs(tv_val - dual_obj)
                d_ok = bool(primal_shift_ok and dual_sign_ok and gap <= 1e-11)
                dir_certs[direction] = {
                    "status": "optimal",
                    "primal_obj": float(tv_val),
                    "dual_obj": float(dual_obj),
                    "dual_gap": float(gap),
                    "dual_resid": float(dual_resid),
                    "dual_verified": d_ok,
                }
                if primal_shift_ok and tv_val < best_tv:
                    best_tv = tv_val
                    best_dir = direction
                    best_p = p_cand
                    best_dual_gap = gap
                    dual_verified = d_ok
            else:
                dir_certs[direction] = {
                    "status": "infeasible_lp",
                    "lp_status": int(lp.status),
                    "lp_message": str(lp.message),
                    "dual_verified": bool(lp.status == 2),
                }

        # When neither direction is reachable, top-level dual_verified holds iff BOTH infeasibility
        # certificates are verified (preventing false negative dual_verified=False on unreachable shifts).
        if not np.isfinite(best_tv):
            dual_verified = bool(
                all(dir_certs.get(d, {}).get("dual_verified", False) for d in ("increase", "decrease"))
            )

    f_tv_box_lo = None
    if m_upper_simplex is not None:
        f_tv_box_lo = float(tol / m_upper_simplex) if m_upper_simplex > 0.0 else float("inf")
    f_mix_box_lo = None
    if m_upper_polytope is not None:
        f_mix_box_lo = float(tol / m_upper_polytope) if m_upper_polytope > 0.0 else float("inf")

    return {
        "tol": float(tol),
        "verification_layer": "float64_primal_dual_lp",
        "q_nominal": q_nom,
        "max_shift_in_P": max_shift,
        "reachable": bool(np.isfinite(best_tv)),
        "f_crit_tv": best_tv,
        "f_crit_mixing": f_mix,
        "optimal_direction": best_dir,
        "optimal_p": [float(x) for x in best_p] if best_p is not None else None,
        "lp_primal_dual_gap": float(best_dual_gap),
        "dual_verified": bool(dual_verified),
        "direction_certificates": dir_certs,
        "f_crit_tv_box_lower": f_tv_box_lo,
        "f_crit_mixing_box_lower": f_mix_box_lo,
        "f_crit_box_lower": f_tv_box_lo,  # alias strictly equal to valid full-simplex TV bound
    }


def upstream_birth_polytope_outward_interval(
    g_upstream_kcal: Sequence[float],
    delta_lower_kcal: Sequence[float],
    delta_upper_kcal: Sequence[float],
    temperature: float = 298.15,
    audit_vertices: bool = True,
) -> dict[str, object]:
    """Compute strict outward interval enclosures [p_lo_out, p_hi_out] for Eyring kinetic-birth
    probabilities p_k(G) = exp(-G_k / RT) / sum_m exp(-G_m / RT) across a continuous upstream
    barrier box G_k in [g_k + delta_lo_k, g_k + delta_hi_k], using 95-digit Decimal outward
    exponential arithmetic (matching solver.py's exact outward margin 1 +/- 1e-75).

    Because p_k is strictly decreasing in G_k and strictly increasing in G_m (m != k), exact
    componentwise extrema over the continuous box are attained at the two opposing corners:
      - p_k^max at G_k = G_k^L and G_m = G_m^U (m != k)
      - p_k^min at G_k = G_k^U and G_m = G_m^L (m != k)
    Also returns all 2^M outward-enclosed vertex intervals and the maximum float64 vs Decimal
    normalization drift.
    """
    from decimal import Decimal, localcontext

    g_arr = [float(x) for x in g_upstream_kcal]
    dl_arr = [float(x) for x in delta_lower_kcal]
    du_arr = [float(x) for x in delta_upper_kcal]
    m = len(g_arr)
    if not (len(dl_arr) == m and len(du_arr) == m and m >= 1):
        raise ValueError("g_upstream_kcal, delta_lower_kcal, delta_upper_kcal must have equal positive length")
    if not (math.isfinite(float(temperature)) and float(temperature) > 0.0):
        raise ValueError(f"temperature must be finite and positive, got {temperature}")
    for k in range(m):
        if not (math.isfinite(g_arr[k]) and math.isfinite(dl_arr[k]) and math.isfinite(du_arr[k])):
            raise ValueError(f"Non-finite barrier or delta entry at index {k}")
        if dl_arr[k] > du_arr[k]:
            raise ValueError(f"delta_lower_kcal[{k}]={dl_arr[k]} exceeds delta_upper_kcal[{k}]={du_arr[k]}")
    if audit_vertices and m > 16:
        raise ValueError(
            f"audit_vertices=True enumerates 2^M vertices and is capped at M <= 16 (got M={m}); "
            "pass audit_vertices=False to compute O(M^2) exact outward [p_min_out, p_max_out] directly."
        )

    with localcontext() as ctx:
        ctx.prec = 95
        rt_dec = Decimal(str(R_KCAL)) * Decimal(str(float(temperature)))
        g_ref = Decimal(str(min(g_arr[k] + dl_arr[k] for k in range(m))))
        margin_lo = Decimal("1") - Decimal("1e-75")
        margin_hi = Decimal("1") + Decimal("1e-75")

        def _w_out(g_val: Decimal) -> tuple[Decimal, Decimal]:
            z = -(g_val - g_ref) / rt_dec
            ev = z.exp()
            return ev * margin_lo, ev * margin_hi

        g_lo_d = [Decimal(str(g_arr[k])) + Decimal(str(dl_arr[k])) for k in range(m)]
        g_hi_d = [Decimal(str(g_arr[k])) + Decimal(str(du_arr[k])) for k in range(m)]

        p_min_out: list[float] = []
        p_max_out: list[float] = []
        for k in range(m):
            # Minimize p_k: G_k = G_k^U (smallest numerator), G_j = G_j^L (largest other terms)
            num_lo, _ = _w_out(g_hi_d[k])
            den_hi = _w_out(g_hi_d[k])[1] + sum(_w_out(g_lo_d[j])[1] for j in range(m) if j != k)
            p_lo_val = float(num_lo / den_hi)
            # Round down 1 ULP for strict outward binary64 enclosure
            p_min_out.append(max(0.0, float(np.nextafter(p_lo_val, 0.0))))

            # Maximize p_k: G_k = G_k^L (largest numerator), G_j = G_j^U (smallest other terms)
            _, num_hi = _w_out(g_lo_d[k])
            den_lo = _w_out(g_lo_d[k])[0] + sum(_w_out(g_hi_d[j])[0] for j in range(m) if j != k)
            p_hi_val = float(num_hi / den_lo)
            p_max_out.append(min(1.0, float(np.nextafter(p_hi_val, 1.0))))

        # Audit all 2^m vertices when audit_vertices=True: exact Decimal vs float64 normalization drift
        max_f64_drift = 0.0
        vertex_intervals = []
        if audit_vertices:
            for mask in range(1 << m):
                g_v_d = [g_hi_d[k] if ((mask >> k) & 1) else g_lo_d[k] for k in range(m)]
                w_lo = [_w_out(gv)[0] for gv in g_v_d]
                w_hi = [_w_out(gv)[1] for gv in g_v_d]
                p_v_lo = [max(0.0, float(np.nextafter(float(w_lo[k] / (w_lo[k] + sum(w_hi[j] for j in range(m) if j != k))), 0.0))) for k in range(m)]
                p_v_hi = [min(1.0, float(np.nextafter(float(w_hi[k] / (w_hi[k] + sum(w_lo[j] for j in range(m) if j != k))), 1.0))) for k in range(m)]
                # Float64 comparison
                g_v_f = np.array([float(gv) for gv in g_v_d], dtype=float)
                w_f = np.exp(-(g_v_f - float(g_ref)) / (R_KCAL * float(temperature)))
                p_f = w_f / float(np.sum(w_f))
                p_dec_mid = [float((w_lo[k] + w_hi[k]) / sum(w_lo[j] + w_hi[j] for j in range(m))) for k in range(m)]
                drift = float(np.max(np.abs(p_f - np.array(p_dec_mid))))
                if drift > max_f64_drift:
                    max_f64_drift = drift
                vertex_intervals.append({
                    "mask": mask,
                    "p_lo_out": p_v_lo,
                    "p_hi_out": p_v_hi,
                    "p_float64": [float(x) for x in p_f],
                })

    return {
        "verification_layer": "95digit_decimal_outward_interval_to_binary64",
        "temperature_K": float(temperature),
        "p_min_out": p_min_out,
        "p_max_out": p_max_out,
        "max_float64_vs_decimal_drift": max_f64_drift,
        "n_vertices": len(vertex_intervals),
        "vertices": vertex_intervals,
    }
