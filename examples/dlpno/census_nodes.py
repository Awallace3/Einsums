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
    parser.add_argument("--sample", action="store_true",
                        help="sample the main thread's Python stack every 5 ms; writes <out>.samples.txt. Time inside a "
                             "C++ call is charged to the Python line that made it, which cProfile does not reliably do here")
    args = parser.parse_args()

    import psi4
    import einsums.graph as cg

    import bench_gpu_ladder as bench

    by_kind = defaultdict(lambda: [0.0, 0])
    by_label = defaultdict(lambda: [0.0, 0])
    totals = {"replays": 0, "wall_ms": 0.0, "node_ms": 0.0,
              # Python-side wall of Graph.execute, split by first vs later execute of a graph.
              # The gap to wall_ms is per-execute work last_run() does not record (planning, lowering).
              "py_first_ms": 0.0, "py_repeat_ms": 0.0, "run_first_ms": 0.0, "run_repeat_ms": 0.0,
              "first_executes": 0, "repeat_executes": 0}
    executed = set()
    original = cg.Graph.execute

    def tally(self, *a, **kw):
        t = time.perf_counter()
        result = original(self, *a, **kw)
        py_ms = (time.perf_counter() - t) * 1e3
        run = self.last_run()
        totals["replays"] += 1
        totals["wall_ms"] += run.wall_ms
        which = "repeat" if id(self) in executed else "first"
        executed.add(id(self))
        totals[f"py_{which}_ms"] += py_ms
        totals[f"run_{which}_ms"] += run.wall_ms
        totals[f"{which}_executes"] += 1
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
    sampler = None
    if args.sample:
        import threading

        main_id = threading.get_ident()
        own = defaultdict(int)    # innermost port frame -> samples
        chain = defaultdict(int)  # every port frame on the stack (inclusive) -> samples
        stop = threading.Event()

        def snapshot():
            # Copy (file, line, function) out of the main thread's frames and drop every frame
            # reference before returning: a frame held across the wait keeps its locals alive,
            # and the port's memory-pool epochs refuse to close while a tensor is still borrowed.
            frames = sys._current_frames()
            frame = frames.get(main_id)
            del frames
            stack = []
            while frame is not None:
                code = frame.f_code
                stack.append((code.co_filename, frame.f_lineno, code.co_name))
                frame = frame.f_back
            return stack  # innermost first

        def sample():
            while not stop.wait(0.005):
                seen, innermost = set(), None
                for filename, lineno, name in snapshot():
                    if "/dlpno/" not in filename or "census_nodes" in filename:
                        continue
                    key = f"{Path(filename).name}:{lineno} {name}"
                    if innermost is None:
                        innermost = key
                    fn = f"{Path(filename).name}:{name}"
                    if fn not in seen:
                        seen.add(fn)
                        chain[fn] += 1
                if innermost is not None:
                    own[innermost] += 1

        sampler = threading.Thread(target=sample, daemon=True)
        sampler.start()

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
    if sampler is not None:
        stop.set()
        sampler.join()
        lines = ["# 5 ms samples of the main thread. own = innermost port line; inclusive = port function on stack"]
        lines += ["## own (line)"] + [f"{n * 0.005:9.2f} s  {k}" for k, n in sorted(own.items(), key=lambda kv: -kv[1])[:70]]
        lines += ["## inclusive (function)"] + [f"{n * 0.005:9.2f} s  {k}" for k, n in sorted(chain.items(), key=lambda kv: -kv[1])[:70]]
        out.with_suffix(".samples.txt").write_text("\n".join(lines) + "\n")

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
    for which in ("first", "repeat"):
        print(f"  {which:6s} executes {totals[which + '_executes']:5d}: python wall {totals['py_' + which + '_ms'] / 1e3:8.2f} s, "
              f"last_run wall {totals['run_' + which + '_ms'] / 1e3:8.2f} s")
    for k, ms, n in kinds[:25]:
        print(f"  {k:28s} {ms / 1e3:9.3f} s  {n:9d} runs")
    for k, l, ms, n in labels[:30]:
        print(f"  {ms / 1e3:8.3f} s {n:8d}  {k:22s} {l}")


if __name__ == "__main__":
    main()
