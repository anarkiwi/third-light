"""Regenerate the tables of docs/microbrute.md from examples/microbrute.yaml.

Run ``python examples/microbrute.py [study ...]``; no argument runs every study.
"""

import argparse
import copy
from pathlib import Path

import gateburner
import numba
import numpy as np
import pandas as pd

from thirdlight import batch, io
from thirdlight.discharge import calibration
from thirdlight.machine import Machine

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


def observe(machines):
    """Tuning, the settled cycles' power and arc, and the first bursts' current and trip."""
    streamers = [machine.streamer() for machine in machines]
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


def junction(machine):
    """Settled peak junction temperature, C."""
    return machine.temperatures(machine.streamer()).peak["igbt"]


def study(name, spec, workers):
    """Every variant of one study as a table indexed by its axes."""
    points, variants = zip(*batch.expand(copy.deepcopy(spec), STUDIES[name]))
    pool = {
        "workers": workers,
        "initializer": numba.set_num_threads,
        "initargs": (1,),
    }
    machines = gateburner.map(Machine.from_dict, variants, **pool)
    table = pd.concat([pd.DataFrame(points), observe(machines)], axis=1)
    if name == "mains":
        table["junction_c"] = gateburner.map(
            gateburner.Stage(junction, precision="double"), machines, **pool
        )
    return table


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
