"""Regenerate the tables of docs/microbrute.md from examples/microbrute.yaml.

Run ``python examples/microbrute.py [study ...]``; no argument runs every study.
``spread`` varies every assumed input together, the others one or two at a time.
"""

import argparse
import copy
from dataclasses import replace
from pathlib import Path

import gateburner
import numba
import numpy as np
import pandas as pd
from scipy.stats import qmc, rankdata

from thirdlight import batch, io
from thirdlight.discharge import calibration
from thirdlight.machine import Machine
from thirdlight.thermal import equilibria

SPEC = Path(__file__).with_name("microbrute.yaml")
INCH = 0.0254
OPEN = 1e3  # comparator reference no current reaches, V
FORMAT = "{:.4g}".format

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
    "delay": {
        "driver.delay": np.array([0.1, 0.2, 0.27, 0.3, 0.4, 0.5]) * 1e-6,
        WIRING: [2.5e-7, 5e-7],
        LIMIT: [2.0, OPEN],
    },
    "toroid": {"top_load.major_radius": [0.041275, 0.0762], LIMIT: [2.0]},
}


SPREAD = {  # low, high and whether the range is spanned in logarithm
    WIRING: (0.1e-6, 1.0e-6, False),
    "tank.resistance": (0.05, 0.3, True),
    "driver.delay": (0.1e-6, 0.5e-6, False),
    "bus.resistance": (1.0, 10.0, True),
    "secondary.turns": (880.0, 940.0, False),
    "breakout.radius": (0.2e-3, 2.0e-3, True),
}
CHANNEL = {
    "gradient": (1.5e5, 3.0e5, False),
    "resistance": (110.0e3, 440.0e3, True),
    "growth": (0.2, 0.8, True),
}
SAMPLES = 256


def observe(machines, constants=None):
    """Tuning, the settled cycles' power and arc, and the first bursts' current and trip.

    ``constants`` holds each machine's channel constants, the calibrated ones without it.
    """
    constants = constants or [{}] * len(machines)
    streamers = [m.streamer(**c) for m, c in zip(machines, constants, strict=True)]
    power, length, first = calibration.operating_points(machines, streamers)
    loops = [m.network.inductances[0, 0] * m.tank.capacitance for m in machines]
    return pd.DataFrame(
        {
            "secondary_khz": [m.frequency / 1e3 for m in machines],
            "primary_khz": 1e-3 / (2.0 * np.pi * np.sqrt(loops)),
            "peak_a": first.peak_current,
            "trip_us": first.trip * 1e6,
            "sense_v": first.peak_sense,
            "power_w": power,
            "arc_in": length / INCH,
        }
    )


def build(variants, workers):
    """The machine of every variant."""
    return gateburner.map(
        Machine.from_dict,
        variants,
        workers=workers,
        initializer=numba.set_num_threads,
        initargs=(1,),
    )


def samples(count=SAMPLES, seed=0):
    """A scrambled Sobol sample of :data:`SPREAD` and :data:`CHANNEL`, one row a design."""
    ranges = {**SPREAD, **CHANNEL}
    unit = qmc.Sobol(len(ranges), rng=seed).random(count)
    columns = {}
    for u, (name, (low, high, log)) in zip(unit.T, ranges.items()):
        columns[name] = low * (high / low) ** u if log else low + (high - low) * u
    return pd.DataFrame(columns)


def spread(spec, workers, count=SAMPLES):
    """The sample at the longest pulse and highest rate, limited and not."""
    spec = copy.deepcopy(spec)
    spec["driver"]["interrupter"].update(on_time=180e-6, frequency=150.0)
    drawn = samples(count)
    axes = {name: drawn[name].tolist() for name in SPREAD}
    machines = build([v for _, v in batch.expand(spec, axes, product=False)], workers)
    constants = drawn[list(CHANNEL)].to_dict("records")
    tables = {}
    for name, threshold in (("limited", 2.0), ("open", OPEN)):
        drivers = [
            replace(m.driver, limiter=replace(m.driver.limiter, threshold=threshold))
            for m in machines
        ]
        held = [replace(m, driver=d) for m, d in zip(machines, drivers)]
        tables[name] = observe(held, constants)
    return drawn, pd.concat(tables, axis=1)


def influence(drawn, outputs):
    """Partial rank correlation of each output with each input, the others held."""
    x = rankdata(drawn, axis=0)
    x = (x - x.mean(axis=0)) / x.std(axis=0)
    rows = {}
    for name, column in outputs.items():
        precision = np.linalg.inv(np.corrcoef(x, rankdata(column), rowvar=False))
        scale = np.sqrt(np.diag(precision)[:-1] * precision[-1, -1])
        rows[name] = -precision[:-1, -1] / scale
    return pd.DataFrame(rows, index=drawn.columns)


def report(spec, workers):
    """Print the spread's quantiles, its influences and how often it meets each claim."""
    drawn, out = spread(spec, workers)
    outputs = {
        "peak_a": out["open", "peak_a"],
        "sense_v": out["open", "sense_v"],
        "power_w": out["open", "power_w"],
        "arc_in": out["open", "arc_in"],
        "limited_power_w": out["limited", "power_w"],
        "limited_arc_in": out["limited", "arc_in"],
    }
    quantiles = pd.DataFrame(outputs).quantile([0.0, 0.05, 0.5, 0.95, 1.0])
    print(f"\nspread, {len(drawn)} designs\n{quantiles.to_string(float_format=FORMAT)}")
    print(f"\ninfluence\n{influence(drawn, outputs).to_string(float_format=FORMAT)}")
    claims = {
        "never trips at 2.0 V": out["limited", "trip_us"].isna(),
        "limited arc in 15 to 20 in": out["limited", "arc_in"].between(15.0, 20.0),
        "limited power over 200 W": out["limited", "power_w"] > 200.0,
        "open power under 380 W": out["open", "power_w"] < 380.0,
    }
    for name, met in claims.items():
        print(f"{name}: {int(met.sum())} of {len(met)}")
    return drawn, out


def study(name, spec, workers):
    """Every variant of one study as a table indexed by its axes."""
    points, variants = zip(*batch.expand(copy.deepcopy(spec), STUDIES[name]))
    machines = build(variants, workers)
    table = pd.concat([pd.DataFrame(points), observe(machines)], axis=1)
    if name == "mains":
        cycles = equilibria(machines, [machine.streamer() for machine in machines])
        table["junction_c"] = [cycle.peak["igbt"] for cycle in cycles]
    return table


def main():
    """Print the requested studies."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", nargs="*", help=f"any of {', '.join(STUDIES)}, spread")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    unknown = set(args.study) - {*STUDIES, "spread"}
    if unknown:
        parser.error(f"unknown study {', '.join(sorted(unknown))}")
    spec = io.load(SPEC)
    for name in args.study or [*STUDIES, "spread"]:
        if name == "spread":
            report(spec, args.workers)
            continue
        table = study(name, spec, args.workers)
        print(f"\n{name}\n{table.to_string(index=False, float_format=FORMAT)}")


if __name__ == "__main__":
    main()
