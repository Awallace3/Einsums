#----------------------------------------------------------------------------------------------
# Copyright (c) The Einsums Developers. All rights reserved.
# Licensed under the MIT License. See LICENSE.txt in the project root for license information.
#----------------------------------------------------------------------------------------------
"""End-to-end GPU DLPNO-CCSD(T) timings, this port against psi4's cuEST GPU DLPNO.

The comparison the GPU work is judged by: wall clock from geometry to energy,
INCLUDING the SCF and the generation of every integral, because on a GPU those
are no longer small next to the correlation treatment. Both arms run the same
SCF (psi4 with ``use_cuest``, so cuEST builds J and K on the device) and both
take their three-index integrals from cuEST; only the DLPNO code differs.

``psi4``
    psi4's own DLPNO with every ``dlpno_cuest_*`` GPU switch on: the
    ``dlpno-gpu-phase2`` CUDA implementation.
``einsums``
    This port. :class:`~dlpno.psi4_source.CuestSource` builds ``(Q|iu)``,
    ``(Q|ij)`` and ``(Q|uv)`` with psi4's ``cuESTRawDF``; everything after that
    is the port's ComputeGraph code.
``einsums-cpu``
    The CPU baseline, for CPU nodes: psi4's DF SCF without cuEST, the dense
    ``(Q|mn)`` from ``MintsHelper::ao_eri`` (the only host source serving all
    three kinds the coupled-cluster layers read; it is unthreaded), then the
    port on the host. Not in the default ``--arms``; it belongs in a CPU job,
    never on a GPU node.
``psi4-cpu``
    psi4's own CPU DLPNO from a CPU SCF: the reference both GPU codes are held
    to (energy agreement, not speed). CPU jobs only, like ``einsums-cpu``.

Each (case, arm) runs in its own subprocess so neither inherits the other's
device memory, threads or allocator state, and so a crash costs one row. The
arms are interleaved per case, so a node that slows down mid-run moves both.

Every number is written to ``<out>/<case>/<arm>/summary.json``; ``--suite``
also writes ``<out>/suite_summary.json`` and prints the ratio table.

    python bench_gpu_ladder.py --suite ladder --out results --threads 8
    python bench_gpu_ladder.py --case peptide_def2tzvp_ccsdt --arm einsums --out results

The geometries are the psi4 GPU branch's own benchmark set (``--geoms``), so
the psi4 column can be checked against that branch's published runs.
"""

import argparse
import json
import os
import platform
import resource
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent

#: name -> (geometry key, basis, method, psi4 memory)
CASES = {
    "pentane_def2svp_ccsdt": ("pentane", "def2-svp", "ccsd(t)", "16 GB"),
    "decane_def2svp_ccsdt": ("decane", "def2-svp", "ccsd(t)", "32 GB"),
    "peptide_ccpvdz_ccsdt": ("peptide", "cc-pvdz", "ccsd(t)", "48 GB"),
    "peptide_def2tzvp_ccsdt": ("peptide", "def2-tzvp", "ccsd(t)", "64 GB"),
    "protein83_def2svp_ccsdt": ("protein83", "def2-svp", "ccsd(t)", "80 GB"),
    # Small enough for a debug GPU.
    "pentane_def2svp_ccsd": ("pentane", "def2-svp", "ccsd", "16 GB"),
}
SUITES = {
    "ladder": ["pentane_def2svp_ccsdt", "decane_def2svp_ccsdt", "peptide_ccpvdz_ccsdt",
               "peptide_def2tzvp_ccsdt", "protein83_def2svp_ccsdt"],
    "smoke": ["pentane_def2svp_ccsd"],
}
ARMS = ("psi4", "einsums", "einsums-cpu", "psi4-cpu")

#: What --suite runs unless --arms says otherwise: the two GPU arms.
DEFAULT_ARMS = ("psi4", "einsums")

#: The port's phase rows, named as psi4's timers are so the columns line up.
PORT_PHASES = (
    ("Setup Orbitals", "setup_orbitals"),
    ("Setup Orbitals", "compute_doi"),
    ("Sparsity", "prep_sparsity"),
    ("DF Ints", "compute_metric"),
    ("DF Ints", "compute_qia"),
    ("DF Ints", "compute_qij"),
    ("DF Ints", "compute_qab"),
    ("Initial Pair Prescreening", "semicanonical_pair_energies"),
    ("PNO Transform", "precompute_fits"),
    ("PNO Transform", "pno_transform"),
    ("PNO-LMP2 Iterations", "pno_lmp2_iterations"),
    ("Compute PNOs (CCSD)", "recompute_pnos"),
    ("PNO Integrals", "compute_pno_integrals"),
    ("PNO Overlaps", "compute_pno_overlaps"),
    ("LCCSD", "lccsd_iterations"),
)
PORT_TRIPLES_PHASES = (
    ("Triples Sparsity", "triples_sparsity"),
    ("TNO transform", "tno_transform"),
    ("LCCSD(T0)", "compute_lccsd_t0"),
    ("Sort Triplets", "sort_triplets"),
    ("LCCSD(T) Iterations", "lccsd_t_iterations"),
)


def _gpu_name():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=30)
        return out.stdout.strip().splitlines()[0] if out.returncode == 0 else None
    except (OSError, subprocess.SubprocessError, IndexError):
        return None


def _cpu_model():
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


def _max_rss_gib():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20


def run_scf(psi4, geom, basis, mem, threads, out_file, cuest=True):
    """The SCF every arm shares: DF, converged tightly; J/K from cuEST unless @p cuest is off."""
    psi4.core.clean()
    psi4.core.clean_options()
    psi4.core.clean_variables()
    psi4.set_memory(mem)
    psi4.set_num_threads(threads)
    psi4.core.set_output_file(str(out_file), False)
    mol = psi4.geometry(geom)
    psi4.set_options({
        "basis": basis,
        "reference": "rhf",
        "scf_type": "df",
        "freeze_core": True,
        "e_convergence": 1e-10,
        "d_convergence": 1e-10,
        "ints_tolerance": 1e-12,
        "save_jk": False,
        "use_cuest": cuest,
        "cuest_mixed_precision": False,
    })
    t0 = time.perf_counter()
    e_scf, wfn = psi4.energy("scf", molecule=mol, return_wfn=True)
    return e_scf, wfn, time.perf_counter() - t0


def arm_psi4(psi4, wfn, basis, method, gpu=True):
    """psi4's DLPNO, with exactly the options the GPU branch benchmarks with; @p gpu off turns every
    cuEST/GPU switch off, which is psi4's own CPU DLPNO (the reference the GPU branch reproduces)."""
    psi4.core.clean_options()
    psi4.core.clean_variables()
    psi4.set_options({
        "basis": basis,
        "scf_type": "df",
        "freeze_core": True,
        "pno_convergence": "NORMAL",
        "use_cuest": gpu,
        "cuest_mixed_precision": False,
        "dlpno_cuest_df_ints": gpu,
        "dlpno_cuest_pno_transform": gpu,
        "dlpno_cuest_lmp2": gpu,
        "dlpno_cuest_ccsd": gpu,
        "dlpno_cuest_triples": gpu,
        "dlpno_gpu_memory_mb": 0,
    })
    t0 = time.perf_counter()
    e_tot = psi4.energy(f"dlpno-{method}", ref_wfn=wfn)
    t = time.perf_counter() - t0
    return {"e_total": e_tot, "t_dlpno_s": t, "phases": {},
            "e_ccsd_total": psi4.variable("CCSD TOTAL ENERGY")}


def arm_einsums(psi4, wfn, method, threads, in_core_gib, integrals="cuest"):
    """The port, taking its reference from the SCF and its integrals from @p integrals
    (``"cuest"`` on the GPU, ``"dense"`` on the host)."""
    import einsums  # noqa: F401  - only this arm loads einsums
    from dataclasses import replace

    from dlpno.ccsd import DLPNOCCSD
    from dlpno.psi4_source import from_psi4
    from dlpno.thresholds import Thresholds
    from dlpno.triples import DLPNOCCSDT

    phases = {}
    stack = []

    def bill(obj, row, name):
        original = getattr(obj, name)

        def timed(*a, **kw):
            t0 = time.perf_counter()
            stack.append(0.0)
            try:
                return original(*a, **kw)
            finally:
                elapsed = time.perf_counter() - t0
                nested = stack.pop()
                phases[row] = phases.get(row, 0.0) + elapsed - nested
                if stack:
                    stack[-1] += elapsed

        setattr(obj, name, timed)

    t0 = time.perf_counter()
    # Localization, the metric, dipoles and the DOI grid are all built here; the
    # cuEST plan is built later, at declare(), inside the DF Ints row.
    reference = from_psi4(wfn, freeze_core=True, integrals=integrals, nthreads=threads)
    phases["Reference (localize, metric, grid)"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    # The port has no disk path, so its in-core budget is stated, not inferred: psi4 is granted its
    # per-case memory and spills past it, the port holds everything and stops at the budget.
    cut = Thresholds.preset("NORMAL", method="cc", in_core_memory=int(in_core_gib * 2**30))
    triples = method == "ccsd(t)"
    if triples:
        calc = DLPNOCCSDT(reference, replace(cut, t0_approximation=False), verbose=False)
    else:
        calc = DLPNOCCSD(reference, cut, verbose=False)
    for row, name in PORT_PHASES + (PORT_TRIPLES_PHASES if triples else ()):
        bill(calc, row, name)
    if triples:
        calc.compute_energy(method="ccsd(t)")
    else:
        calc.compute_energy()
    t_cc = time.perf_counter() - t0

    stats = calc.ccsd_stats if triples else dict(t_plan=calc.lccsd.t_plan, t_capture=calc.lccsd.t_capture)
    phases["LCCSD build (one-time)"] = stats["t_plan"] + stats["t_capture"]
    phases["LCCSD"] = phases.get("LCCSD", 0.0) - phases["LCCSD build (one-time)"]
    phases["other"] = (t_cc + phases["Reference (localize, metric, grid)"]) - sum(phases.values())

    e_ccsd_corr = (calc.e_lccsd + calc.de_weak + calc.de_lmp2_eliminated + calc.de_dipole + calc.de_pno_total)
    src = calc.integrals
    return {
        "e_total": wfn.energy() + calc.e_corr,
        "e_ccsd_total": wfn.energy() + e_ccsd_corr,
        "t_dlpno_s": t_cc + phases["Reference (localize, metric, grid)"],
        "phases": phases,
        "cuest_stages": src.timings() if hasattr(src, "timings") else {},
        # Every energy term the calculation holds, so a disagreement with psi4 can be pinned to a term.
        "components": {k: float(v) for k, v in vars(calc).items()
                       if (k.startswith("e_") or k.startswith("de_")) and isinstance(v, (int, float))},
        "counts": {"strong": len(calc.ij_to_i_j_strong), "weak": len(calc.ij_to_i_j_weak),
                   "triplets": getattr(calc, "n_lmo_triplets", None)},
    }


def run_case(args):
    sys.path.insert(0, str(HERE))
    import psi4

    geom_key, basis, method, mem = CASES[args.case]
    geom = json.loads(Path(args.geoms).read_text())[geom_key]
    case_dir = Path(args.out) / args.case / args.arm
    case_dir.mkdir(parents=True, exist_ok=True)

    t_wall = time.perf_counter()
    on_cpu = args.arm in ("einsums-cpu", "psi4-cpu")
    e_scf, wfn, t_scf = run_scf(psi4, geom, basis, mem, args.threads, case_dir / "psi4.out", cuest=not on_cpu)
    if args.arm in ("psi4", "psi4-cpu"):
        result = arm_psi4(psi4, wfn, basis, method, gpu=not on_cpu)
    else:
        result = arm_einsums(psi4, wfn, method, args.threads, args.in_core_gib, integrals="dense" if on_cpu else "cuest")
    summary = {
        "case": args.case, "arm": args.arm, "geom": geom_key, "basis": basis, "method": method,
        "threads": args.threads, "in_core_gib": args.in_core_gib, "host": platform.node(), "cpu_model": _cpu_model(), "gpu": _gpu_name(),
        "nbf": wfn.basisset().nbf(), "natom": wfn.molecule().natom(),
        "e_scf": e_scf, "t_scf_s": t_scf,
        "t_total_s": t_scf + result["t_dlpno_s"],
        "t_wall_s": time.perf_counter() - t_wall,
        "max_rss_gib": _max_rss_gib(),
        **result,
    }
    (case_dir / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    print(f"CASE_OK {args.arm:8s} {args.case:26s} scf={t_scf:7.2f}s dlpno={result['t_dlpno_s']:8.2f}s "
          f"total={summary['t_total_s']:8.2f}s E={summary['e_total']:.10f}", flush=True)


def run_suite(args):
    cases = SUITES[args.suite] if args.suite else [args.case]
    arms = args.arms.split(",")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for case in cases:
        for arm in arms:
            summary = out / case / arm / "summary.json"
            if args.resume and summary.exists():
                rows.append(json.loads(summary.read_text()))
                continue
            cmd = [sys.executable, str(Path(__file__).resolve()), "--case", case, "--arm", arm,
                   "--out", str(out), "--geoms", args.geoms, "--threads", str(args.threads),
                   "--in-core-gib", str(args.in_core_gib)]
            (out / case / arm).mkdir(parents=True, exist_ok=True)
            with open(out / case / arm / "stdout.log", "w") as log:
                rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT).returncode
            if rc == 0 and summary.exists():
                row = json.loads(summary.read_text())
                rows.append(row)
                print(f"{case:26s} {arm:8s} scf={row['t_scf_s']:7.2f} dlpno={row['t_dlpno_s']:8.2f} "
                      f"total={row['t_total_s']:8.2f}", flush=True)
            else:
                rows.append({"case": case, "arm": arm, "failed": rc})
                print(f"{case:26s} {arm:8s} FAILED rc={rc} (see {out / case / arm / 'stdout.log'})", flush=True)
    (out / "suite_summary.json").write_text(json.dumps({"threads": args.threads, "rows": rows}, indent=1))

    print(f"\n{'case':26s} {'psi4 total':>11s} {'port total':>11s} {'ratio':>6s} {'dE_tot':>9s}")
    by = {(r["case"], r["arm"]): r for r in rows}
    for case in cases:
        p, e = by.get((case, "psi4"), {}), by.get((case, "einsums"), {})
        if "t_total_s" in p and "t_total_s" in e:
            print(f"{case:26s} {p['t_total_s']:11.2f} {e['t_total_s']:11.2f} "
                  f"{e['t_total_s'] / p['t_total_s']:6.2f} {e['e_total'] - p['e_total']:9.1e}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--suite", choices=sorted(SUITES))
    parser.add_argument("--case", choices=sorted(CASES))
    parser.add_argument("--arm", choices=ARMS, help="run one arm in this process (what --suite spawns)")
    parser.add_argument("--arms", default=",".join(DEFAULT_ARMS), help=f"comma-separated, from {', '.join(ARMS)}")
    parser.add_argument("--out", required=True)
    parser.add_argument("--geoms", default=str(HERE / "fixtures" / "gpu_ladder_geometries.json"))
    parser.add_argument("--threads", type=int, default=int(os.environ.get("OMP_NUM_THREADS", "8")))
    parser.add_argument("--in-core-gib", type=float, default=96.0,
                        help="the Einsums port's in-core budget (Thresholds.in_core_memory), GiB")
    parser.add_argument("--resume", action="store_true", help="skip (case, arm) cells with a summary already")
    args = parser.parse_args()
    if args.arm:
        if not args.case:
            parser.error("--arm needs --case")
        run_case(args)
    elif args.suite or args.case:
        run_suite(args)
    else:
        parser.error("give --suite, or --case [--arm]")


if __name__ == "__main__":
    main()
