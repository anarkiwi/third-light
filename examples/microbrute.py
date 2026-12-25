"""Regenerate the tables of docs/microbrute.md from examples/microbrute.yaml.

Run ``python examples/microbrute.py [study ...]``; no argument runs every study.
"""

import argparse
import copy
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from thirdlight import batch, io
from thirdlight.discharge import calibration

SPEC = Path(__file__).with_name("microbrute.yaml")
INCH = 0.0254
OPEN = 1e3  # comparator reference no current reaches, V

TURNS = "primary.turns"
WIRING = "tank.wiring"
LIMIT = "driver.limiter.threshold"
WIDTH = "driver.interrupter.on_time"
RATE = "driver.interrupter.frequency"

STUDIES = {
    "tuning": {TURNS: np.round(np.arange(2.5, 3.65, 0.1), 1), LIMIT: [2.0, OPEN]},
    "width": {
        WIDTH: np.array([20, 30, 45, 60, 90, 135, 180]) * 1e-6,
        LIMIT: [0.7, 2.0, OPEN],
    },
    "mains": {
        RATE: [50.0, 150.0],
        WIDTH: np.array([45, 90, 180]) * 1e-6,
        LIMIT: [2.0, OPEN],
    },
    "loop": {
        WIRING: [0.0, 2.5e-7, 5e-7, 7.5e-7, 1e-6],
        "tank.resistance": [0.05, 0.15, 0.3],
    },
    "toroid": {"top_load.major_radius": [0.041275, 0.0762], LIMIT: [2.0]},
}


def observe(machine):
    """Tuning, the settled cycle's power and arc, and the first burst's current and trip."""
    streamer = machine.streamer()
    power, length = calibration.operating_point(machine, streamer)
    burst = calibration.burst(machine, streamer)
    over = burst.sense >= machine.driver.limiter.threshold
    loop = machine.network.inductances[0, 0] * machine.tank.capacitance
    return {
        "secondary_khz": machine.frequency / 1e3,
        "primary_khz": 1e-3 / (2.0 * np.pi * np.sqrt(loop)),
        "peak_a": np.abs(burst.primary_current).max(),
        "trip_us": burst.t[np.argmax(over)] * 1e6 if over.any() else np.nan,
        "sense_v": burst.sense.max(),
        "power_w": power,
        "arc_in": length / INCH,
    }


def temperature(machine):
    """Settled peak junction temperature, C, alongside the operating point."""
    settled = machine.temperatures(machine.streamer())
    return {**observe(machine), "junction_c": settled.peak["igbt"]}


def _row(job):
    """One variant's row, for the process pool."""
    variant, observer = job
    return batch.evaluate(variant, observer)


def study(name, spec, workers):
    """Every variant of one study as a table indexed by its axes."""
    observer = temperature if name == "mains" else observe
    points, variants = zip(*batch.expand(copy.deepcopy(spec), STUDIES[name]))
    jobs = [(variant, observer) for variant in variants]
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        rows = list(tqdm(pool.map(_row, jobs), total=len(jobs), desc=name))
    return pd.concat([pd.DataFrame(points), pd.DataFrame(rows)], axis=1)


def main():
    """Print the requested studies."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", nargs="*", help=f"any of {', '.join(STUDIES)}")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    unknown = set(args.study) - set(STUDIES)
    if unknown:
        parser.error(f"unknown study {', '.join(sorted(unknown))}")
    spec = io.load(SPEC)
    for name in args.study or STUDIES:
        table = study(name, spec, args.workers)
        print(f"\n{name}\n{table.to_string(index=False, float_format='{:.4g}'.format)}")


if __name__ == "__main__":
    main()
