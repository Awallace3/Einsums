#----------------------------------------------------------------------------------------------
# Copyright (c) The Einsums Developers. All rights reserved.
# Licensed under the MIT License. See LICENSE.txt in the project root for license information.
#----------------------------------------------------------------------------------------------
"""Does the cuEST integral source reproduce the dense oracle?

:class:`~dlpno.psi4_source.CuestSource` gets raw ``(Q|l r)`` by unfitting cuEST's
metric-fitted integrals with ``J^{+1/2}`` on the GPU. With the pair-list cutoff
at zero the only differences from :class:`~dlpno.integrals.DenseSource` are
round-off through the metric (conditioned near 1e7) and the eigenvalues
``DF_FITTING_CONDITION`` drops, so every block must agree to a few 1e-9 relative.
A layout or orientation mistake shows up at O(1).

Needs a CUDA device and psi4 built with cuEST from the dlpno-cuda-einsums branch.

    python check_cuest_source.py [--molecule water-dimer] [--basis cc-pvdz]
"""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import psi4  # noqa: E402

from dlpno import integrals  # noqa: E402
from dlpno import tensors as ten  # noqa: E402
from dlpno.molecules import MOLECULES  # noqa: E402
from dlpno.psi4_source import CuestSource, raw_three_index  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--molecule", default="water-dimer", choices=sorted(MOLECULES))
parser.add_argument("--basis", default="cc-pvdz")
parser.add_argument("--tol", type=float, default=1e-8, help="max relative error per block")
args = parser.parse_args()

psi4.core.be_quiet()
psi4.set_memory("4 GB")
psi4.set_options({"basis": args.basis, "scf_type": "df", "use_cuest": True,
                  "d_convergence": 1e-10, "ints_tolerance": 1e-14})
mol = psi4.geometry(MOLECULES[args.molecule] + "symmetry c1\n")
_, wfn = psi4.energy("scf", return_wfn=True, molecule=mol)
primary = wfn.basisset()
aux = psi4.core.BasisSet.build(mol, "DF_BASIS_MP2", "", "RIFIT", primary.name())

nocc = wfn.nalpha()
C = np.asarray(wfn.Ca())
C_lmo = ten.from_numpy("C_lmo", np.ascontiguousarray(C[:, :nocc]))
# Any full-rank (nbf, n) block exercises the PAO slot; the virtuals keep it cheap.
C_pao = ten.from_numpy("C_pao", np.ascontiguousarray(C[:, nocc:]))
spaces = integrals.Spaces(C_lmo=C_lmo, C_pao=C_pao)
demand = integrals.Demand(kinds=("q_ia", "q_ij", "q_ab"))

dense = integrals.DenseSource(raw_three_index(primary, aux))
gpu = CuestSource(primary, aux, pq_threshold=0.0)
for src in (dense, gpu):
    src.declare(spaces, demand)
    src.build()

worst = 0.0
for kind in ("q_ia", "q_ij", "q_ab"):
    a = np.asarray(getattr(dense, kind)())
    b = np.asarray(getattr(gpu, kind)())
    if a.shape != b.shape:
        sys.exit(f"FAIL {kind}: shape {b.shape} != dense {a.shape}")
    rel = float(np.max(np.abs(a - b)) / max(np.max(np.abs(a)), 1e-300))
    worst = max(worst, rel)
    print(f"{kind}: shape {a.shape}  max|dense|={np.max(np.abs(a)):.3e}  max rel diff={rel:.2e}")
print(f"cuEST stages: {gpu.timings()}  dropped metric eigs: {gpu._ints.n_dropped_eigs}")
if worst > args.tol:
    sys.exit(f"FAIL: worst relative difference {worst:.2e} > {args.tol:.0e}")
print(f"PASS: worst relative difference {worst:.2e} <= {args.tol:.0e}")
