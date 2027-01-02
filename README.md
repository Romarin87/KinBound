# KinBound

**When Does Conformational Memory Control Chemical Selectivity? Bounding Initial-State Effects in Reaction Networks**

`KinBound` is a conditionally certified kinetic framework for non-Curtin–Hammett chemical selectivity on absorbing conformer networks. It combines:

- **Rayleigh-Based Uniform Edge-Pinning (Theorem 2)** to bound the worst-case selectivity impact of fast and slow reversible conformational bridges uniformly over all other uncertain barriers.
- **Shared-Transition-State Branch-and-Bound & Exact Rational Verification (`fractions.Fraction`)** built on subtraction-free GTH $LDL^\top$ elimination, exact-rational polytope membership checking (`verify_polytope_membership_exact`), and independent pure-`Fraction` cross-checking (`tests/independent_exact_rational.py`: 576 exact-elimination vertices + 7 transcendental exponential Taylor-interval checkpoints).
- **Certified Conformational-Memory, $f_{\mathrm{crit}}(\varepsilon)$, and Major-Product Bounds (Theorem 3a–c)** separating existential ($M_{\mathrm{lower}} > \varepsilon$) from necessary ($M_{\mathrm{nec,lo}} > \varepsilon$) upstream-control regimes, including the connected-graph Rayleigh effective-resistance memory bound and minimum population-redistribution threshold `minimum_population_shift_f_crit`.

## Repository Structure

```text
KinBound/
├── solver.py                     # Core absorbing-network solver, Rayleigh pinning, B&B, Theorem 3a–c, f_crit, outward upstream intervals
├── tests/
│   ├── test_solver.py            # 52 automated mathematical and regression tests (incl. MC2 exit-free limit, MC3/MC4 LP & outward upstream, B3 global t_min)
│   ├── test_audit_regressions.py # 13 deep-audit regression, edge-case, concurrency, and randomized soundness tests
│   └── independent_exact_rational.py  # Independent pure-Fraction verification (576 vertices + 7 exp checkpoints)
├── benchmarks/
│   ├── run_synthetic_suite.py    # 750-trial synthetic benchmark suite
│   ├── run_ablations_and_scaling.py   # Parameter lifting, pinning, and scaling up to N=256
│   ├── run_real_systems.py       # 6 curated 1 M networks (91 TSs) + 121-point [1e-5, 3 M] sweep
│   ├── run_phosphine_and_3int.py # Uniform-DFT 5-phosphine series + 7-state 3-int model
│   ├── run_16state_and_calibration.py # 16-state PMe2(o-Tol) replay & calibration Pareto
│   ├── run_14state_composite.py  # 14-state 53-TS composite benchmark
│   ├── run_robust_radius_and_ablations.py # EMN robustness radii & curated pinning ablation
│   ├── run_stress_motifs.py      # Adversarial coupled motifs vs local adjoint & Morris
│   ├── run_wave14_closures.py    # Three-tier memory/f_crit, B3 exact-rational witness & rewiring,
│   │                             # two-sided bracketed 4-st/7-st radii, and 4-class paired ablation
│   └── verify_p0_chemical_science.py # Reproduces B3_P0_updated upstream birth-distribution joint certification
├── workflows/                    # ORCA 6.1.1 / GFN2-xTB / MACE-OMol calculation workflows
└── data/
    ├── synthetic/                # 750-trial synthetic suite, stress motifs, ablations, scaling
    ├── curated_networks/         # 6 curated 1 M networks (incl. 16-exit L-Proline) + 130-TS audit
    ├── prospective_pilots/       # Blind prospective pilots (Claisen, Germacrene A, L-Proline, Lu, Cope)
    ├── asymmetric_emn/           # 58-atom asymmetric EMN, upstream p0, alpha-cyclization, 3-int, DLPNO-CCSD(T)
    ├── phosphine_series/         # 5 uniform-DFT phosphines + 14-state composite + 16-state 58-TS full DFT
    └── extended_audits/          # 58-TS/36-IRC B3 audit, upstream additions, competitive gamma exits,
                                  # frozen E02 manifests (v1-v3, F1-F7), 124-TS cost ledger, p0_chemical_science_audit.json
```

## Benchmark Protocol Summary

| Benchmark Suite | Uncertainty Box ($\pm\delta$) | Online Inflation Rule | Wall-Clock / Query Metric | Script / Archive |
| :--- | :--- | :--- | :--- | :--- |
| Synthetic & 4-class ablations | Fixed $\delta = 2.0\text{--}2.5\ \mathrm{kcal\ mol^{-1}}$ | None (fixed synthetic noise) | Equal-cost query count & solver time | `benchmarks/run_ablations_and_scaling.py`, `benchmarks/run_wave14_closures.py` |
| Curated 6-network suite (1 M, 91 TSs) | LOSO MACE-OMol+ALPB calibrated $\delta_{\mathrm{ex}}, \delta_{\mathrm{exit}}$ | `1.15x` online inflation (`min_delta = 1.0`) when residual exceeds prior $\delta$ | Equal-cost query count + ORCA 6.1.1 hours (with & without Hayashi) | `benchmarks/run_real_systems.py` |
| Pre-registered E02 families (F1–F7) | Same-geometry & strictly zero-leakage blind-seed dual-surrogate boxes | `1.5x` max-observed-error inflation (cap `12 kcal/mol`); pre-locked $\tau_{\mathrm{dis}}=15.0\ \mathrm{kcal\ mol^{-1}}$ abstention | Core-hour ledger (`H_full` vs `H_policy`), resolved (F1, F2, F4, F6, F7) vs unresolved (F3, F5), `C` / `S` / `C_Q`, IRC/displacement audits | `data/extended_audits/e02_preregistration_manifest.json`, `e02_wave14_f4_f5_manifest.json`, `e02_wave17_f6_f11_manifest.json`, `p0_chemical_science_audit.json` |
| 16-state `PMe2(o-Tol)` & five-phosphine series | Uniform $\pm 0.5, \pm 1.0, \pm 1.006, \pm 2.0\ \mathrm{kcal\ mol^{-1}}$ & LOSO surrogate | None (fixed box certification) | All-state & 3-domain $I_{\mathrm{out}}$, $M(B)$, $f_{\mathrm{crit}}$, 36-IRC (`B3_P0_updated`), upstream P–C birth distribution $p_0^{\mathrm{up}}$ & joint certification | `benchmarks/run_16state_and_calibration.py`, `benchmarks/run_wave14_closures.py`, `benchmarks/verify_p0_chemical_science.py` |

## Quick Start & Verification

```bash
pip install -r requirements.txt
pytest -q tests/
python tests/independent_exact_rational.py
python benchmarks/verify_p0_chemical_science.py
```
