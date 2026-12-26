"""Regenerate the tables of docs/microbrute.md from examples/microbrute.yaml.

Run ``python examples/microbrute.py [study ...]``; no argument runs every study.
``spread`` varies every assumed input together and ``match`` looks for the ones that
meet the noted mains current at the working limit. The others vary one or two at a time.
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
LOOP = "tank.resistance"
DELAY = "driver.delay"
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
        LOOP: [0.05, 0.15, 0.3],
    },
    "delay": {
        DELAY: np.array([0.1, 0.2, 0.27, 0.3, 0.4, 0.5]) * 1e-6,
        WIRING: [2.5e-7, 5e-7],
        LIMIT: [2.0, OPEN],
    },
    "toroid": {"top_load.major_radius": [0.041275, 0.0762], LIMIT: [2.0]},
}


SPREAD = {  # low, high and whether the range is spanned in logarithm
    WIRING: (0.1e-6, 1.0e-6, False),
    LOOP: (0.05, 0.3, True),
    DELAY: (0.1e-6, 0.5e-6, False),
    "bus.resistance": (1.0, 10.0, True),
    "secondary.turns": (880.0, 940.0, False),
    "breakout.radius": (0.2e-3, 2.0e-3, True),
}
CHANNEL = {
    "gradient": (1.5e5, 3.0e5, False),
    "resistance": (25.0e3, 100.0e3, True),
    "growth": (0.2, 0.8, True),
}
SAMPLES = 256
NOTED = (172.0, 195.0, 216.0)  # bus power of the noted current over the line's range, W
BUILDS = [  # delay, leads and loop resistance of builds that do not trip
    (4.0e-7, 2.5e-7, 0.15),
    (4.5e-7, 2.5e-7, 0.15),
    (5.0e-7, 1.5e-7, 0.15),
    (2.7e-7, 5.0e-7, 0.25),
    (2.7e-7, 3.5e-7, 0.3),
]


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


def tabulate(spec, axes, workers):
    """Every variant of ``axes`` as a table indexed by them."""
    points, variants = zip(*batch.expand(copy.deepcopy(spec), axes))
    return pd.concat([pd.DataFrame(points), observe(build(variants, workers))], axis=1)


def clears(table):
    """Shortest delay above every one that trips, by loop resistance and leads, s."""
    steps = np.unique(table[DELAY])
    last = table[table.trip_us.notna()].groupby([LOOP, WIRING])[DELAY].max()
    after = np.searchsorted(steps, last) + 1
    return pd.Series(np.r_[steps, np.nan][after], index=last.index).unstack()


def match(spec, workers):
    """Print the delay that stops the trips, and the pulse that draws the noted current."""
    spec = copy.deepcopy(spec)
    spec["driver"]["interrupter"].update(on_time=90e-6, frequency=150.0)
    axes = {
        LOOP: [0.1, 0.15, 0.25],
        WIRING: [1e-7, 1.5e-7, 2.5e-7, 3.5e-7, 5e-7],
        DELAY: np.round(np.arange(0.24e-6, 0.515e-6, 1e-8), 9),
    }
    quiet = clears(tabulate(spec, axes, workers)) * 1e9
    print(f"\nshortest delay without a trip, ns\n{quiet.round().to_string()}")
    rows = []
    for delay, wiring, loop in BUILDS:
        axes = {DELAY: [delay], WIRING: [wiring], LOOP: [loop]}
        axes[WIDTH] = np.array([50, 70, 90, 110, 130, 155, 180]) * 1e-6
        table = tabulate(spec, axes, workers)
        low, _, high = np.interp(NOTED, table.power_w, table[WIDTH] * 1e6)
        arc = np.interp(NOTED[1], table.power_w, table.arc_in)
        rows.append((delay * 1e9, wiring * 1e6, loop, low, high, arc))
    names = ["delay_ns", "leads_uh", "loop_ohm", "from_us", "to_us", "arc_in"]
    pulses = pd.DataFrame(rows, columns=names)
    print(f"\npulse for the noted current\n{pulses.to_string(float_format=FORMAT)}")
    axes = {LOOP: [0.15, 0.25, 0.3], WIRING: [2.5e-7, 3.5e-7, 5e-7]}
    table = tabulate(spec, axes, workers)
    print(f"\nloop resistance\n{table.to_string(index=False, float_format=FORMAT)}")


REPORTS = {"spread": report, "match": match}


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
    parser.add_argument(
        "study", nargs="*", help=f"any of {', '.join([*STUDIES, *REPORTS])}"
    )
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    unknown = set(args.study) - {*STUDIES, *REPORTS}
    if unknown:
        parser.error(f"unknown study {', '.join(sorted(unknown))}")
    spec = io.load(SPEC)
    for name in args.study or [*STUDIES, *REPORTS]:
        if name in REPORTS:
            REPORTS[name](spec, args.workers)
            continue
        table = study(name, spec, args.workers)
        print(f"\n{name}\n{table.to_string(index=False, float_format=FORMAT)}")


if __name__ == "__main__":
    main()
