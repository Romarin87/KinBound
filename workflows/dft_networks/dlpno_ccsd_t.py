#!/usr/bin/env python3
"""Wave-9 Plan B (MC8): High-Level DLPNO-CCSD(T)/def2-TZVP CPCM(Toluene) TightPNO
Single-Point Benchmark on Asymmetric PPh3-Lu + EMN Key Stationary Points.

Directly audits the critical energy differences governing regioselectivity:
  - Downstream: ddG(C_00_alpha - C_00_gamma), CHEM_C_11_alpha, CHEM_C_01_gamma
  - Upstream:   ddG(TS_add_C_01 - TS_add_C_00), TS_add_C_10, plus PPh3, allenoate_scis, C_00, MON_emn
All geometries and qRRHO G_corr are taken identically from the converged wB97X-3c(Tol) archives.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

RS = Path(__file__).resolve().parent
ROOT = RS.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(RS))

os.environ.setdefault("ORCA_NPROCS", "16")
os.environ.setdefault("ORCA_MAXCORE", "5000")

from orca_mpi_env import atomic_write_json
from repair_43_tasks import parse_orca, run_orca

OUT_DIR = RS / "wave9_dlpno_orca"
OUT_DIR.mkdir(parents=True, exist_ok=True)
EMN_DIR = RS / "pph3_lu_1b_orca" / "asym_ethylidene_malononitrile"
UP_DIR = RS / "wave7_1b_orca" / "upstream_p0"


def read_xyz(p: Path) -> tuple[list[str], np.ndarray]:
    lines = [l.strip().split() for l in Path(p).read_text().splitlines()[2:] if l.strip()]
    return [l[0] for l in lines], np.array([[float(x) for x in l[1:4]] for l in lines], dtype=float)


def load_species_list() -> list[tuple[str, list[str], np.ndarray]]:
    specs: list[tuple[str, list[str], np.ndarray]] = []
    # 1. C_00 zwitterion (from pph3_lu_orca/C_00/wb97x3c/job.xyz)
    c00_xyz = RS / "pph3_lu_orca" / "C_00" / "wb97x3c" / "job.xyz"
    if c00_xyz.exists():
        s, c = read_xyz(c00_xyz)
        specs.append(("C_00", s, c))
    # 2. EMN monomer & key 4 EMN exits
    for tag, fname in [
        ("MON_emn", "monomer.json"),
        ("CHEM_C_00_alpha", "CHEM_C_00_alpha.json"),
        ("CHEM_C_00_gamma", "CHEM_C_00_gamma.json"),
        ("CHEM_C_11_alpha", "CHEM_C_11_alpha.json"),
        ("CHEM_C_01_gamma", "CHEM_C_01_gamma.json"),
    ]:
        fp = EMN_DIR / fname
        if fp.exists():
            d = json.loads(fp.read_text())
            specs.append((tag, d["symbols"], np.array(d["coords"], dtype=float)))
    # 3. Upstream monomers & 3 distinct addition TSs
    for tag in ("PPh3", "allenoate_scis", "TS_add_C_00", "TS_add_C_01", "TS_add_C_10"):
        fp = UP_DIR / f"{tag}.json"
        if fp.exists():
            d = json.loads(fp.read_text())
            specs.append((tag, d["symbols"], np.array(d["coords"], dtype=float)))
    return specs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker-id", type=int, default=0)
    ap.add_argument("--n-workers", type=int, default=2)
    ap.add_argument("--scratch-suffix", default="")
    args = ap.parse_args()

    specs = load_species_list()
    my_specs = [s for idx, s in enumerate(specs) if idx % args.n_workers == args.worker_id]
    print(f"DLPNO Worker {args.worker_id}/{args.n_workers}: {len(my_specs)}/{len(specs)} species: {[x[0] for x in my_specs]}", flush=True)

    kw = "DLPNO-CCSD(T) def2-TZVP def2-TZVP/C def2/J RIJCOSX TightPNO TightSCF CPCM(Toluene)"
    for tag, syms, coords in my_specs:
        out_f = OUT_DIR / f"{tag}.json"
        if out_f.exists():
            print(f"  SKIP {tag}", flush=True)
            continue
        t0 = time.perf_counter()
        log_f, _, _ = run_orca(OUT_DIR / f"{tag}{args.scratch_suffix}", syms, coords, kw)
        p = parse_orca(log_f)
        # Also parse explicit DLPNO-CCSD(T) total energy line
        e_cc = p.get("e_eh")
        rec = {
            "tag": tag,
            "n_atoms": len(syms),
            "method": kw,
            "terminated": p.get("terminated"),
            "e_dlpno_ccsdt_tzvp_tol_eh": e_cc,
            "wall_sec": round(time.perf_counter() - t0, 2),
        }
        atomic_write_json(out_f, rec)
        print(f"  DONE DLPNO {tag:18s} ({len(syms):2d} at): term={rec['terminated']} E={e_cc} ({rec['wall_sec']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
