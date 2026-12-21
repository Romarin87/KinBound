"""Shared 20-core ORCA 6.1.1 + OpenMPI 4.1.8 environment and atomic result helpers."""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

ORCA_DIR = "/path/to/orca-6.1.1"
ORCA_BIN = f"{ORCA_DIR}/orca"
OMPI_DIR = "/path/to/openmpi-4.1.6"
XTB_BIN = "xtb"


def get_orca_nprocs() -> int:
    return max(1, int(os.environ.get("ORCA_NPROCS", "20")))


def get_orca_maxcore() -> int:
    # 20 cores x 3500 MB = 70 GB, leaving 30 GB headroom on a 100 GB job
    return max(1000, int(os.environ.get("ORCA_MAXCORE", "3500")))


def pal_header() -> str:
    n = get_orca_nprocs()
    mc = get_orca_maxcore()
    if n > 1:
        return f"%pal nprocs {n} end\n%maxcore {mc}"
    return f"%maxcore {mc}"


def orca_env() -> dict[str, str]:
    env = dict(os.environ)
    # Strip ALL Slurm/PMI vars and disable OpenMPI Slurm RAS/PLM so mpirun forks nprocs locally on the 20-core pod
    for k in list(env.keys()):
        if k.startswith("SLURM") or k.startswith("SRUN") or k.startswith("PMI") or k.startswith("PMIX"):
            env.pop(k, None)
    env["PATH"] = f"{ORCA_DIR}:{OMPI_DIR}/bin:" + env.get("PATH", "")
    env["LD_LIBRARY_PATH"] = f"{ORCA_DIR}/lib:{OMPI_DIR}/lib:" + env.get("LD_LIBRARY_PATH", "")
    env["OMPI_ALLOW_RUN_AS_ROOT"] = "1"
    env["OMPI_ALLOW_RUN_AS_ROOT_CONFIRM"] = "1"
    env["OMPI_MCA_rmaps_base_oversubscribe"] = "1"
    env["OMPI_MCA_ras"] = "^slurm"
    env["OMPI_MCA_plm"] = "isolated"
    env["OMPI_MCA_btl_vader_single_copy_mechanism"] = "none"
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    return env


def xtb_env() -> dict[str, str]:
    env = dict(os.environ)
    n = str(min(get_orca_nprocs(), 20))
    env["OMP_NUM_THREADS"] = n
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    return env


def atomic_write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(data, f, indent=2)
        os.replace(tmp, path)
    except Exception:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
