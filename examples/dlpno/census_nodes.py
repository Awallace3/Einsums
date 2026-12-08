#----------------------------------------------------------------------------------------------
# Copyright (c) The Einsums Developers. All rights reserved.
# Licensed under the MIT License. See LICENSE.txt in the project root for license information.
#----------------------------------------------------------------------------------------------
"""Where the port's graph time goes, by node kind and by node label.

Runs one bench case through the host arm (``einsums-cpu``: CPU SCF, dense
integrals, the port) with every ``Graph.execute`` wrapped so each replay's
``last_run()`` is tallied. It answers which node kinds a device kernel must
cover first; it is a census, not a timing benchmark.

    python census_nodes.py --case pentane_def2svp_ccsdt --out census.json --threads 24

Labels are normalized (digits -> ``#``, tensor names kept) so the thousands of
per-pair nodes of one kind fold into one row.
"""

import argparse
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--case", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--in-core-gib", type=float, default=300.0)
    parser.add_argument("--top", type=int, default=60)
    parser.add_argument("--profile", action="store_true", help="also cProfile the port; writes <out>.prof and a top-60 table")
    args = parser.parse_args()

    import psi4
    import einsums.graph as cg

    import bench_gpu_ladder as bench

    by_kind = defaultdict(lambda: [0.0, 0])
    by_label = defaultdict(lambda: [0.0, 0])
    totals = {"replays": 0, "wall_ms": 0.0, "node_ms": 0.0}
    original = cg.Graph.execute

    def tally(self, *a, **kw):
        result = original(self, *a, **kw)
        run = self.last_run()
        totals["replays"] += 1
        totals["wall_ms"] += run.wall_ms
        for n in run.nodes:
            kind = str(n.kind).replace("OpKind.", "")
            label = re.sub(r"\d+", "#", n.label)[:140]
            by_kind[kind][0] += n.ms
            by_kind[kind][1] += n.runs
            by_label[(kind, label)][0] += n.ms
            by_label[(kind, label)][1] += n.runs
            totals["node_ms"] += n.ms
        return result

    cg.Graph.execute = tally

    geom_key, basis, method, mem = bench.CASES[args.case]
    geom = json.loads((HERE / "fixtures" / "gpu_ladder_geometries.json").read_text())[geom_key]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    _, wfn, t_scf = bench.run_scf(psi4, geom, basis, mem, args.threads, out.with_suffix(".psi4.out"), cuest=False)
    if args.profile:
        import cProfile
        import io
        import pstats

        prof = cProfile.Profile()
        result = prof.runcall(bench.arm_einsums, psi4, wfn, method, args.threads, args.in_core_gib, integrals="dense")
        prof.dump_stats(str(out.with_suffix(".prof")))
        for order in ("cumulative", "tottime"):
            buf = io.StringIO()
            pstats.Stats(prof, stream=buf).sort_stats(order).print_stats(60)
            out.with_suffix(f".{order}.txt").write_text(buf.getvalue())
    else:
        result = bench.arm_einsums(psi4, wfn, method, args.threads, args.in_core_gib, integrals="dense")
    wall = time.perf_counter() - t0

    kinds = sorted(((k, v[0], v[1]) for k, v in by_kind.items()), key=lambda r: -r[1])
    labels = sorted(((k, l, v[0], v[1]) for (k, l), v in by_label.items()), key=lambda r: -r[2])
    report = {
        "case": args.case, "threads": args.threads, "t_scf_s": t_scf, "t_dlpno_s": result["t_dlpno_s"], "wall_s": wall,
        "e_total": result["e_total"], "phases": result["phases"], **totals,
        "by_kind": [{"kind": k, "ms": ms, "runs": n} for k, ms, n in kinds],
        "by_label": [{"kind": k, "label": l, "ms": ms, "runs": n} for k, l, ms, n in labels[: args.top]],
    }
    out.write_text(json.dumps(report, indent=1))
    print(f"graph replays {totals['replays']}, replay wall {totals['wall_ms'] / 1e3:.2f} s of dlpno "
          f"{result['t_dlpno_s']:.2f} s")
    for k, ms, n in kinds[:25]:
        print(f"  {k:28s} {ms / 1e3:9.3f} s  {n:9d} runs")
    for k, l, ms, n in labels[:30]:
        print(f"  {ms / 1e3:8.3f} s {n:8d}  {k:22s} {l}")


if __name__ == "__main__":
    main()
