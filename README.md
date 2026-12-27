# KinBound

**When Does Conformational Memory Control Chemical Selectivity? Bounding Initial-State Effects in Reaction Networks**

`KinBound` is a deterministic certification and adaptive DFT refinement framework for non-Curtin–Hammett chemical kinetics on absorbing conformer networks. It combines:

- **Rayleigh-Based Uniform Edge-Pinning (Theorem 2)** to bound the worst-case selectivity impact of fast and slow reversible conformational bridges uniformly over all other uncertain barriers.
- **Shared-Transition-State Branch-and-Bound & Exact Rational Verification (`fractions.Fraction`)** built on subtraction-free GTH $LDL^\top$ elimination, cross-checked against an independent pure-`Fraction` Taylor-interval reference solver (`tests/independent_exact_rational.py`).
- **Certified Conformational-Memory and Major-Product Bounds (Theorem 3a–c)** separating existential ($M_{\mathrm{lower}} > \varepsilon$) from necessary ($M_{\mathrm{nec,lo}} > \varepsilon$) upstream-control regimes, including a connected-graph Rayleigh effective-resistance memory bound.

## Repository Structure

```text
KinBound/
├── solver.py                     # Core absorbing-network solver, Rayleigh pinning, B&B, Theorem 3a–c
├── tests/
│   ├── test_solver.py            # 44 automated mathematical and regression tests
│   └── independent_exact_rational.py  # Independent pure-Fraction Taylor-interval cross-check
├── benchmarks/                   # Synthetic, curated, prospective, and five-phosphine evaluations
├── workflows/                    # ORCA 6.1.1 / GFN2-xTB / MACE-OMol calculation workflows
└── data/
    ├── synthetic/                # 750-trial synthetic suite, stress motifs, ablations, scaling
    ├── curated_networks/         # 6 curated 1 M networks (incl. 16-exit L-Proline) + 130-TS audit
    ├── prospective_pilots/       # Blind prospective pilots (Claisen, Germacrene A, L-Proline, Lu, Cope)
    ├── asymmetric_emn/           # 58-atom asymmetric EMN, upstream p0, alpha-cyclization, 3-int, DLPNO-CCSD(T)
    ├── phosphine_series/         # 5 uniform-DFT phosphines + 14-state composite + 16-state 58-TS full DFT
    └── extended_audits/          # 58-TS coverage/IRC, pre-registered E02, 15-protocol EMN, SCIP 10.0
```

## Benchmark Protocol Summary

| Benchmark Suite | Uncertainty Box ($\pm\delta$) | Online Inflation Rule | Wall-Clock / Query Metric | Script |
| :--- | :--- | :--- | :--- | :--- |
| Synthetic & ablations (750 trials + motifs) | Fixed $\delta = 2.0\text{--}2.5\ \mathrm{kcal\ mol^{-1}}$ | None (fixed synthetic noise) | Equal-cost query count & solver time | `benchmarks/run_ablations_and_scaling.py` |
| Curated 6-network suite (1 M, 91 TSs) | LOSO MACE-OMol+ALPB calibrated $\delta_{\mathrm{ex}}, \delta_{\mathrm{exit}}$ | `1.15x` online inflation (`min_delta = 1.0`) when residual exceeds prior $\delta$ | Equal-cost query count + actual ORCA 6.1.1 wall-clock (`Table 1` / `Table S5`) | `benchmarks/run_real_systems.py` |
| Pre-registered E02 families (F1–F3, 28 TSs) | Same-geometry (`2.5 kcal/mol`) & blind-seed (`max(2.5, 1.5|MACE-xTB|)`) | `1.5x` max-observed-error inflation on surprise; abstention flag at $\tau_{\mathrm{dis}}$ | Query count & `C` / `S` / `C_Q` coverage (`Table 2` / `Table S32`) | `data/extended_audits/e02_preregistered_3families.json` |
| 16-state `PMe2(o-Tol)` & five-phosphine series | Uniform $\pm 0.5, \pm 1.0, \pm 2.0\ \mathrm{kcal\ mol^{-1}}$ & LOSO surrogate | None (fixed box certification) | All-state $I_{\mathrm{out}}$, $M(B)$, and 28-IRC topological audit | `benchmarks/run_16state_and_calibration.py`, `benchmarks/run_phosphine_and_3int.py` |

## Quick Start & Verification

```bash
pip install -r requirements.txt
pytest -q tests/test_solver.py
python tests/independent_exact_rational.py
```
