# KinBound

**When Does Conformational Memory Control Chemical Selectivity? A Certified Kinetic Framework**

`KinBound` is a deterministic certification and adaptive DFT refinement framework for non-Curtin–Hammett chemical kinetics on absorbing conformer networks. It combines:

- **Rayleigh-Based Uniform Edge-Pinning (Theorem 2)** to bound the worst-case selectivity impact of fast and slow reversible conformational bridges uniformly over all other uncertain barriers.
- **Shared-Transition-State Branch-and-Bound & Exact Rational Verification (`fractions.Fraction`)** built on subtraction-free GTH $LDL^\top$ elimination, independently verified by a pure-`Fraction` Taylor-interval checker (`tests/independent_exact_rational.py`).
- **Certified Conformational-Memory and Major-Product Bounds (Theorem 3a–c)** separating existential ($M_{\mathrm{lower}} > \varepsilon$) from necessary ($M_{\mathrm{nec,lo}} > \varepsilon$) upstream-control regimes, including a connected-graph Rayleigh effective-resistance memory bound.

## Repository Structure

```text
KinBound/
├── solver.py                     # Core absorbing-network solver, Rayleigh pinning, B&B, Theorem 3a–c
├── tests/
│   ├── test_solver.py            # 41 automated mathematical and regression tests
│   └── independent_exact_rational.py  # Independent pure-Fraction Taylor-interval verifier
├── benchmarks/                   # Synthetic, curated, prospective, and five-phosphine evaluations
├── workflows/                    # ORCA 6.1.1 / GFN2-xTB / MACE-OMol calculation workflows
└── data/
    ├── synthetic/                # 750-trial synthetic suite, stress motifs, ablations, scaling
    ├── curated_networks/         # 6 curated 1 M networks (incl. 16-exit L-Proline) + 130-TS audit
    ├── prospective_pilots/       # Blind prospective pilots (Claisen, Germacrene A, L-Proline, Lu, Cope)
    ├── asymmetric_emn/           # 58-atom asymmetric EMN, upstream p0, alpha-cyclization, 3-int, DLPNO-CCSD(T)
    ├── phosphine_series/         # 5 uniform-DFT phosphines + 14-state composite + 16-state 58-TS full DFT
    └── extended_audits/          # 58-TS coverage/IRC, pre-registered E02, 19-protocol EMN, SCIP 10.0
```

## Quick Start & Verification

```bash
pip install -r requirements.txt
pytest -q tests/test_solver.py
python tests/independent_exact_rational.py
```
