"""Time the batched stepper, on one checkout or interleaved between several.

Each ``--python`` is the interpreter of an environment with a thirdlight install;
one worker per interpreter packs a design space at every batch size, compiles and
warms the stepper, then times one :func:`~thirdlight.solver.batched.run` per
request. The rounds alternate the order of the sides so that drift in the machine
falls on all of them alike.

    python tools/bench_batched.py --python before/.venv/bin/python after/.venv/bin/python

Every session starts fresh workers. The last side is compared to the first by
the ratio of each session, and differs when all sessions agree on its direction.
"""

import argparse
import os
import subprocess
import sys
import time
from dataclasses import replace

import numpy as np
from tqdm import tqdm

from thirdlight.machine import Machine
from thirdlight.solver import batched

THREADS = (
    "NUMBA_NUM_THREADS",
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
)
BUS = 0.6, 1.2
WARMUPS = 2


def designs(machine, count):
    """``count`` copies of ``machine`` across a spread of bus voltages."""
    levels = machine.driver.bus * np.linspace(*BUS, count)
    return [replace(machine, driver=replace(machine.driver, bus=v)) for v in levels]


def serve(spec, sizes, duration, requests, replies):
    """Answer each batch size read from ``requests`` with the seconds one run took."""
    machine = Machine.from_yaml(spec)
    packed = {n: batched.pack(designs(machine, n)) for n in sizes}
    for item in packed.values():
        for _ in range(WARMUPS):
            batched.run(item, duration)
    print("ready", file=replies, flush=True)
    for line in requests:
        start = time.perf_counter()
        batched.run(packed[int(line)], duration)
        print(time.perf_counter() - start, file=replies, flush=True)


def summarise(times):
    """Median, quartiles and minimum of each side, and the last side against the first.

    ``times`` is (sessions, rounds, sides). Where two processes of one build land
    in memory and on the cores offsets a whole session, by more than its rounds
    scatter, so each session gives one ratio, the median over its rounds, and the
    sides differ only when the ratios of two or more sessions all fall on one
    side of one.
    """
    times = np.asarray(times)
    flat = times.reshape(-1, times.shape[-1])
    low, mid, high = np.percentile(flat, (25, 50, 75), axis=0)
    out = {"median": mid, "iqr": high - low, "min": flat.min(axis=0)}
    if times.shape[-1] > 1:
        ratios = np.median(times[..., -1] / times[..., 0], axis=1)
        out["ratio"] = float(np.median(ratios))
        out["range"] = float(ratios.min()), float(ratios.max())
        out["differs"] = len(ratios) > 1 and not ratios.min() <= 1.0 <= ratios.max()
    return out


def measure(pythons, spec, sizes, duration, repeats, threads, session=0):
    """One session's seconds per run as {size: (repeats, sides)}, the sides interleaved.

    ``session`` rotates which side starts first, as each round alternates which runs first.
    """
    env = {**os.environ, **dict.fromkeys(THREADS, str(threads))}
    command = [__file__, "--serve", "--spec", spec, "--duration", str(duration)]
    command += ["--sizes", *map(str, sizes)]
    started = {
        side: subprocess.Popen(  # pylint: disable=consider-using-with
            [pythons[side], *command],
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        )
        for side in np.roll(range(len(pythons)), session).tolist()
    }
    workers = [started[side] for side in range(len(pythons))]
    try:
        for worker in tqdm(
            workers, desc="compile and warm up", unit="side", leave=False
        ):
            if worker.stdout.readline().strip() != "ready":
                raise RuntimeError(f"{worker.args[0]} did not start")
        times = {n: np.empty((repeats, len(workers))) for n in sizes}
        with tqdm(total=len(sizes) * repeats, unit="round", leave=False) as progress:
            for n in sizes:
                progress.set_description(f"{n} designs")
                for r in range(repeats):
                    for side in list(range(len(workers)))[:: 1 - 2 * (r % 2)]:
                        workers[side].stdin.write(f"{n}\n")
                        workers[side].stdin.flush()
                        times[n][r, side] = float(workers[side].stdout.readline())
                    progress.update()
    finally:
        for worker in workers:
            worker.stdin.close()
            worker.wait()
    return times


def report(times, labels):
    """The summary of every batch size as text lines."""
    lines = []
    for n, samples in times.items():
        summary = summarise(samples)
        for side, label in enumerate(labels):
            lines.append(
                f"{n:6d} designs  {label:>12s}  "
                f"median {1e3 * summary['median'][side]:9.3f} ms  "
                f"IQR {1e3 * summary['iqr'][side]:7.3f} ms  "
                f"min {1e3 * summary['min'][side]:9.3f} ms"
            )
        if "ratio" in summary:
            low, high = summary["range"]
            verdict = "outside" if summary["differs"] else "within"
            lines.append(
                f"{n:6d} designs  {labels[-1]}/{labels[0]} "
                f"{summary['ratio']:.4f}, sessions {low:.4f} to {high:.4f}, "
                f"{verdict} the noise"
            )
    return lines


def main(argv=None):
    """Run the worker or the comparison the command line asks for."""
    parser = argparse.ArgumentParser(description=__doc__.partition("\n")[0])
    parser.add_argument("--python", nargs="+", default=[sys.executable])
    parser.add_argument("--labels", nargs="+")
    parser.add_argument("--spec", default="examples/drsstc.yaml")
    parser.add_argument("--sizes", nargs="+", type=int, default=[1, 16, 128])
    parser.add_argument("--duration", type=float, default=150e-6)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--sessions", type=int, default=5)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--serve", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.serve:
        serve(args.spec, args.sizes, args.duration, sys.stdin, sys.stdout)
        return
    labels = args.labels or [f"side{i}" for i in range(len(args.python))]
    if len(labels) != len(args.python):
        parser.error("--labels must name every --python")
    sessions = [
        measure(
            args.python,
            args.spec,
            args.sizes,
            args.duration,
            args.repeats,
            args.threads,
            session,
        )
        for session in tqdm(range(args.sessions), desc="sessions", unit="session")
    ]
    times = {n: np.stack([session[n] for session in sessions]) for n in args.sizes}
    print("\n".join(report(times, labels)))


if __name__ == "__main__":
    main()
