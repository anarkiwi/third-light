"""The simulated spark of spark_load.py on the DRSSTC 3 and the microBrute.

Run ``python examples/spark_coil.py [study ...]``; no argument runs every study.

The spark leaves the coil's breakout point and is solved again at every reversal of
the coil's own top voltage, at the amplitude and length of the half cycle just
ended. Its load is the series pair the circuit carries until the next, so it acts
half a cycle late; ``lead`` solves it for the amplitude the last two point to.
"""

import argparse
import math
from dataclasses import dataclass, field

import drsstc3
import numpy as np
import pandas as pd
from spark_load import HOT, Physics, Spark, branched, series
from tqdm import tqdm

from thirdlight import io
from thirdlight.machine import Machine

LEAST = 1.0e-14  # capacitance an unlit spark is carried at, F
UNSETTLED = 0.02  # relative change left in a solve that is counted as unfinished
OHMS = (1.0e2, 1.0e8)  # range of series resistance the circuit is built with
MICROBRUTE = drsstc3.SPEC.with_name("microbrute.yaml")


@dataclass
class State:  # pylint: disable=too-many-instance-attributes
    """What one spark has been through, and the load it was last solved at."""

    action: np.ndarray
    guess: tuple
    front: float
    peak: float = 0.0
    last: float = 0.0
    sign: float = 0.0
    elapsed: float = 0.0
    loads: list = field(default_factory=lambda: [(OHMS[1], LEAST)])
    log: list = field(default_factory=list)


class CoupledSpark:
    """A spark as the stepper's channel model.

    ``start`` is ``new``, ``cold`` or ``hot`` as in :func:`spark_load.burst`.
    """

    def __init__(self, spark, breakout, start="cold", lead=False):
        self.spark, self.breakout = spark, breakout
        self.start, self.lead = start, lead
        self.resolution = spark.length[0]

    @classmethod
    def on(cls, machine, reach, step, physics=Physics(), seed=0, **options):
        """A spark that may reach ``reach`` from the breakout point of a machine."""
        rings, tip = machine.design.top_load_rings(), machine.design.breakout
        root, up = (0.0, 0.0, tip.height + tip.radius), (0.0, 0.0, 1.0)
        tree = branched(rings, root, reach, seed=seed, step=step, direction=up)
        return cls(Spark(rings, tree, physics), machine.breakout(), **options)

    def initial(self, seed=0.0, rng=None):  # pylint: disable=unused-argument
        """A channel in the condition ``start`` names, before any voltage."""
        count, hot = self.spark.tree.segments, self.start == "hot"
        ohms = 1.0e4 if hot else self.spark.physics.streamer
        return State(
            action=np.full(count, HOT if hot else 0.0),
            guess=(np.full(count, 1e-2), np.full(count, ohms)),
            front=self.spark.reach[0 if self.start == "new" else -1],
        )

    def extent(self, state):
        """Length of the channel, conducting or not, m."""
        grown = np.searchsorted(self.spark.reach, state.front, "right")
        return float(self.spark.reach[grown - 1])

    def level(self, state):
        """Index of the load in force."""
        self.loads = state.loads  # pylint: disable=attribute-defined-outside-init
        return len(state.loads) - 1

    def capacitance_at(self, level):
        """Series capacitance of a load, F."""
        return self.loads[level][1]

    def resistance_at(self, level):
        """Series resistance of a load, ohm."""
        return self.loads[level][0]

    def advance(self, state, voltage, margin, dt, current=0.0):
        """Follow the top voltage, and solve the spark again where it reverses."""
        # pylint: disable=unused-argument,too-many-arguments,too-many-positional-arguments
        sign = np.sign(voltage)
        if state.sign and sign and sign != state.sign:
            self._reverse(state)
        state.sign = sign or state.sign
        state.peak = max(state.peak, abs(voltage))
        state.elapsed += dt
        return state

    def _reverse(self, state):
        volts, half = state.peak, state.elapsed
        if self.lead and state.last:
            volts *= np.clip(volts / state.last, 0.5, 2.0)
        state.last, state.peak, state.elapsed = state.peak, 0.0, 0.0
        spark, omega = self.spark, math.pi / half
        grown = int(np.searchsorted(spark.reach, state.front, "right"))
        q, current, potential, error = spark.solve(
            volts, omega, state.action[:grown], state.guess
        )
        state.action[:grown] += 0.5 * np.abs(current) ** 2 * half
        tip = np.argmax(spark.distance[:grown])
        excess = max(abs(potential[tip]) - volts * spark.outside[tip], 0.0)
        state.front += spark.physics.speed * math.sqrt(excess) * half
        drawn = 1j * omega * (1.0 - spark.outside[:grown]) @ q
        ohm, farad = series(volts, drawn, 0.5 / half)
        state.loads.append((np.clip(ohm, *OHMS), max(farad, LEAST)))
        state.log.append((volts, abs(drawn), ohm, farad, error))


def coupled(machine, duration, model):
    """One burst from a charged bus, and the spark's record of its half cycles."""
    x0 = np.zeros(machine.network.size)
    x0[-1] = machine.driver.bus
    result = machine.run(duration, x0=x0, streamer=model)
    if model is None or not isinstance(model, CoupledSpark):
        return result, None
    names = ["volts", "amps", "ohm", "farad", "residual"]
    return result, pd.DataFrame(result.channel_state.log, columns=names)


def summary(result, log, limit):
    """Currents, the first passing of ``limit``, and the load over the last cycles."""
    current = np.abs(result.primary_current)
    over = current > limit
    row = {
        "peak_a": current.max(),
        "limit_us": result.t[np.argmax(over)] * 1e6 if over.any() else np.nan,
        "sense_v": np.max(result.sense),
        "top_kv": np.abs(result.top_voltage).max() / 1e3,
        "length_m": np.max(result.length),
    }
    if log is not None:
        last = log.iloc[-min(6, len(log)) :].median()
        row |= {
            "lit_kv": lit(log) / 1e3,
            "end_kv": last.volts / 1e3,
            "end_kohm": last.ohm / 1e3,
            "end_pf": last.farad * 1e12,
            "half_cycles": len(log),
            "unsettled": int((log.residual > UNSETTLED).sum()),
        }
    return row


def lit(log):
    """Top voltage of the first half cycle whose load is more than a token one, V."""
    return log.volts[np.argmax(log.farad > 1.0e-12)]


def compare(machine, duration, limit, reach, step, cases):
    """The coil with the library's default spark and with the simulated one."""
    rows = [
        {"spark": "none", **summary(*coupled(machine, duration, None), limit)},
        {
            "spark": "default",
            **summary(*coupled(machine, duration, machine.streamer()), limit),
        },
    ]
    for name, options in tqdm(cases.items()):
        options = {"reach": reach, "step": step, **options}
        model = CoupledSpark.on(machine, **options)
        rows.append(
            {"spark": name, **summary(*coupled(machine, duration, model), limit)}
        )
    return pd.DataFrame(rows)


CASES = {
    "new": {"start": "new"},
    "cold": {},
    "hot": {"start": "hot"},
    "new, load anticipated": {"start": "new", "lead": True},
    "cold, load anticipated": {"lead": True},
    "cold, cloud edge 10 kV/cm": {"physics": Physics(cloud=1.0e6)},
    "cold, another tree": {"seed": 1},
}


def large():
    """The DRSSTC 3 in the run its builder logged, its limiter off."""
    bus, turns, on, rate, limit = drsstc3.RUNS["150 V rms, 135 us"]
    machine = drsstc3.vary(turns, bus=bus, on_time=on, frequency=rate)
    return compare(machine, on, limit, 1.78, 0.1, CASES)


def small():
    """The microBrute at a middling pulse width, its limiter off."""
    spec = io.load(MICROBRUTE)
    spec["driver"]["interrupter"]["on_time"] = 9.0e-5
    spec["driver"]["limiter"]["threshold"] = drsstc3.OPEN
    return compare(Machine.from_dict(spec), 9.0e-5, 250.0, 0.445, 0.025, CASES)


STUDIES = {"drsstc3": large, "microbrute": small}


def main():
    """Print the requested studies."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", nargs="*", help=f"any of {', '.join(STUDIES)}")
    args = parser.parse_args()
    if unknown := set(args.study) - set(STUDIES):
        parser.error(f"unknown study {', '.join(sorted(unknown))}")
    for name in args.study or STUDIES:
        table = STUDIES[name]().to_string(index=False, float_format="{:.3g}".format)
        print(f"\n{name}\n{table}")


if __name__ == "__main__":
    main()
