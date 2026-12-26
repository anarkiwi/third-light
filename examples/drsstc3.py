"""Regenerate the tables of docs/drsstc3.md from examples/drsstc3.yaml.

Run ``python examples/drsstc3.py [cold|ring|power|primary ...]``; no argument runs all.
"""

import argparse
import copy
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from tqdm import tqdm

from thirdlight import io
from thirdlight.discharge import calibration
from thirdlight.geometry import Design
from thirdlight.machine import Machine
from thirdlight.secondary import coupling, resonance

SPEC = Path(__file__).with_name("drsstc3.yaml")
GEOMETRY = ("secondary", "primary", "top_load", "ground_plane", "sections")
OPEN = 1.0e3  # comparator reference no current reaches, V
TANKS = {"375 nF, 1.32 uH": (375e-9, 1.32e-6), "417 nF, no leads": (417e-9, 0.0)}
TAPS = {5.0: 78.9, 5.41: 71.8, 5.5: 70.8, 5.92: 64.0}  # published, kHz
CYCLE = 1.0 / 78.9e3
LOW = 59.0  # published peak at 57 V, A

# Half-cycle peaks of the published primary current photograph, in pixels from the
# trace's own zero, the offset between the two polarities removed.
TRACE = np.array(
    "4 22 36 49 63 77 89 102 112 125 135 146 156 164 157 139 116 105 79 69 43 36 8".split(),
    dtype=float,
)

RUNS = {  # bus V, tap, pulse s, rate Hz, limit A
    "150 V rms, 135 us": (425.0, 5.41, 135e-6, 250.0, 680.0),
    "185 V rms, 70 us": (523.0, 5.41, 70e-6, 225.0, 700.0),
    "625 V bus, 70 us": (625.0, 5.58, 70e-6, 235.0, 842.0),
}


def vary(turns=None, lift=0.0, isolated=False, limit=None, tank=None, **values):
    """The coil's mapping with another tap, primary height, limit, tank or drive.

    ``isolated`` carries the secondary far above the primary, where it draws nothing.
    ``values`` are ``bus``, ``on_time``, ``frequency``, the driver's ``delay`` and
    ``resistance``, the loop's.
    """
    spec = copy.deepcopy(io.load(SPEC))
    spec["primary"]["turns"] = turns or spec["primary"]["turns"]
    spec["primary"]["base"] += lift
    if isolated:
        spec["secondary"]["base"] += 5.0
        for part in ("top_load", "breakout"):
            spec[part]["height"] += 5.0
    if tank:
        spec["tank"]["capacitance"], spec["tank"]["wiring"] = tank
    spec["tank"]["resistance"] = values.get("resistance", spec["tank"]["resistance"])
    driver = spec["driver"]
    for key in ("bus", "delay"):
        driver[key] = values.get(key, driver[key])
    for key in ("on_time", "frequency"):
        driver["interrupter"][key] = values.get(key, driver["interrupter"][key])
    driver["limiter"]["threshold"] = OPEN
    machine = Machine.from_dict(spec)
    if limit is None:
        return machine
    driver["limiter"]["threshold"] = float(machine.driver.limiter.held(limit))
    return Machine.from_dict(spec)


def burst(machine, duration, arc=False):
    """One burst from a charged bus."""
    x0 = np.zeros(machine.network.size)
    x0[-1] = machine.driver.bus
    return machine.run(duration, x0=x0, streamer=machine.streamer() if arc else None)


def half_cycles(result):
    """Times of the primary current's zeros and its peak between each pair, s and A."""
    live = np.abs(result.primary_current) > 1e-6
    t, i = result.t[live], result.primary_current[live]
    ends = np.r_[0, np.flatnonzero(i[:-1] * i[1:] < 0.0) + 1, len(i)]
    peaks = np.maximum.reduceat(np.abs(i), ends[:-1])
    return t[ends[1:-1]], peaks


def cold():
    """Published resonances against the model's."""
    spec = {k: v for k, v in io.load(SPEC).items() if k in GEOMETRY}
    bare = {k: v for k, v in spec.items() if k != "top_load"}
    whole = Design.from_dict(spec)
    modes = resonance(whole, modes=1)
    print(f"\nbare secondary {resonance(Design.from_dict(bare), modes=1).f[0]:.0f} Hz")
    print(f"with toroid {modes.f[0]:.0f} Hz")
    print(f"coupling {np.ravel(coupling(whole, modes))[0]:.3f}")
    rows = {}
    for turns, published in TAPS.items():
        row = {"published": published}
        for name, tank in TANKS.items():
            network = vary(turns, tank=tank).network
            loop = network.inductances[0, 0] * tank[0]
            row[name] = 1e-3 / (2.0 * np.pi * np.sqrt(loop))
        rows[turns] = row
    print(f"\nprimary, kHz\n{pd.DataFrame(rows).T.round(1).to_string()}")


def misfit(resistance, tank=None, delay=0.0):
    """RMS distance of the isolated primary's peaks from the trace, over its peak."""
    drive = {"bus": 50.0, "on_time": 7.0 * CYCLE, "resistance": resistance}
    machine = vary(5.0, isolated=True, tank=tank, delay=delay, **drive)
    peaks = half_cycles(burst(machine, 2.0e-4))[1]
    ours = np.zeros(len(TRACE))
    ours[: len(peaks)] = peaks[: len(TRACE)]
    scale = (ours @ TRACE) / (ours @ ours)
    return np.sqrt(np.mean((scale * ours - TRACE) ** 2)) / TRACE.max()


def ring():
    """The low-voltage tests: loop loss, the trace's shape and the 57 V peak."""
    losses = {r: misfit(r) for r in (0.03, 0.05, 0.06, 0.07, 0.08, 0.1, 0.15)}
    print(f"\ntrace misfit by loop ohms\n{pd.Series(losses).round(3).to_string()}")
    for isolated in (True, False):
        machine = vary(5.0, isolated=isolated, bus=50.0, on_time=7.0 * CYCLE)
        peaks = half_cycles(burst(machine, 2.0e-4))[1]
        name = "isolated" if isolated else "with secondary"
        print(f"{name}, peaks at 50 V, A: {' '.join(f'{p:.0f}' for p in peaks)}")
    rows = {}
    for lift in (0.0, 0.015, 0.03, 0.045):
        machine = vary(5.0, lift=lift, bus=57.0, on_time=3.5 * CYCLE)
        modes = resonance(machine.design, modes=1)
        rows[f"primary {lift * 100:g} cm up"] = {
            "coupling": np.ravel(coupling(machine.design, modes))[0],
            "peak_a": half_cycles(burst(machine, 8e-5))[1].max(),
        }
    for loss in (0.15, 0.25, 0.4):
        machine = vary(5.0, resistance=loss, bus=57.0, on_time=3.5 * CYCLE)
        peak = half_cycles(burst(machine, 8e-5))[1].max()
        rows[f"{loss} ohm loop"] = {"peak_a": peak}
    print(f"\n57 V, 3.5 cycles\n{pd.DataFrame(rows).T.round(3).to_string()}")


def power():
    """The high-power runs, with the limiter and without it."""
    machines, names = [], []
    for name, (bus, turns, on, rate, limit) in RUNS.items():
        for held in (None, limit):
            drive = {"bus": bus, "on_time": on, "frequency": rate}
            machines.append(vary(turns, limit=held, **drive))
            names.append((name, held or np.inf))
    streamers = [m.streamer() for m in machines]
    watts, length, first = calibration.operating_points(machines, streamers)
    table = pd.DataFrame(
        {
            "peak_a": first.peak_current,
            "trip_us": first.trip * 1e6,
            "power_w": watts,
            "arc_m": length,
        },
        index=pd.MultiIndex.from_tuples(names, names=["run", "limit_a"]),
    )
    print(f"\n{table.round(2).to_string()}")


def change(name, amount, turns, **drive):
    """The coil with one input of its primary circuit changed, and its current's scale.

    ``impedance`` lowers the tank's capacitance and lengthens its leads to keep the
    frequency at the tap the coil was run on. ``reading`` leaves the coil alone and has every
    published current be that share of the true one.
    """
    if name == "drive":
        drive["bus"] *= amount
    if name == "late switching":
        drive["delay"] = amount
    if name == "loop resistance":
        drive["resistance"] = amount
    if name == "impedance":
        farad, wiring = TANKS["375 nF, 1.32 uH"]
        loop = vary(tank=(farad, wiring)).network.inductances[0, 0]
        drive["tank"] = farad / amount, wiring + (amount - 1.0) * loop
    lift = amount if name == "primary height" else 0.0
    return vary(turns, lift=lift, **drive), amount if name == "reading" else 1.0


CHANGES = {  # one input, its value as the study has it, and the far end searched
    "drive": (1.0, 0.5),
    "late switching": (0.0, 2.5e-6),
    "loop resistance": (0.07, 0.8),
    "impedance": (1.0, 2.0),
    "primary height": (0.0, 0.08),
    "reading": (1.0, 0.5),
}


def low(name, amount):
    """Peak current the 57 V test would read, A."""
    machine, scale = change(name, amount, 5.0, bus=57.0, on_time=3.5 * CYCLE)
    return scale * half_cycles(burst(machine, 8e-5))[1].max()


def settled(machine, cycles=6):
    """The last of a few bursts, each starting from what the one before it left."""
    streamer, gate = machine.streamer(), machine.driver.interrupter
    length, bus = 0.0, None
    for _ in range(cycles):
        result = calibration.burst(machine, streamer, length, bus=bus)
        gap = gate.period - calibration.span(machine)
        length = streamer.advance(result.length[-1], 0.0, 0.0, gap)
        bus = calibration.recharge(machine, result, gap)
    return result


def high(name, amount):
    """What each high-power run would read once it repeats, its limiter off."""
    row = {}
    for run, (bus, turns, on, rate, limit) in RUNS.items():
        machine, scale = change(
            name, amount, turns, bus=bus, on_time=on, frequency=rate
        )
        result = settled(machine)
        reading = scale * np.abs(result.primary_current)
        over = reading > limit
        row[run, "peak_a"] = reading.max()
        row[run, "limit_us"] = result.t[np.argmax(over)] * 1e6 if over.any() else np.nan
        row[run, "joule"] = result.input_energy
        row[run, "arc_m"] = result.length.max()
    return row


def drawn(name, amount):
    """Average bus power of the run whose mains current was published, W."""
    machine, _ = change(name, amount, 5.41, bus=566.0, on_time=70e-6, frequency=225.0)
    return settled(machine).input_energy * 225.0


def traced(name, amount):
    """The two scope pictures of a primary its secondary does not load.

    One gives the shape of the current, without a scale, and the other its frequency.
    """
    base = change(name, amount, 5.0, bus=50.0)[0]
    tank, delay = (base.tank.capacitance, base.tank.wiring), base.driver.delay
    drive = {"resistance": base.tank.resistance, "tank": tank, "delay": delay}
    machine = vary(5.5, isolated=True, bus=50.0, on_time=5.6e-5, **drive)
    zeros, _ = half_cycles(burst(machine, 5.0e-5))
    return {
        ("scope", "misfit"): misfit(**drive),
        ("scope", "khz"): 0.5e-3 / np.diff(zeros[1:]).mean(),
    }


def taps(name, amount):
    """Primary frequency at each published tap, kHz."""
    row = {}
    for turns in TAPS:
        network = change(name, amount, turns, bus=57.0)[0].network
        loop = network.inductances[0, 0] * network.capacitances[0]
        row["tap, kHz", f"{turns}"] = 1e-3 / (2.0 * np.pi * np.sqrt(loop))
    return row


def column(item):
    """One change, set by the 57 V test, against everything else published."""
    name, (start, end) = item
    amount = start
    if end is not None:
        amount = brentq(lambda x: low(name, x) - LOW, start, end, rtol=1e-3)
    row = {("57 V", "peak_a"): low(name, amount)}
    row |= traced(name, amount) | taps(name, amount) | high(name, amount)
    row["200 V rms, 70 us", "power_w"] = drawn(name, amount)
    return f"{name} {amount:.3g}", row


def primary():
    """One change of the primary circuit at a time, set by the 57 V test alone."""
    items = {"as published": (1.0, None), **CHANGES}.items()
    with ProcessPoolExecutor(2) as pool:
        rows = dict(tqdm(pool.map(column, items), total=len(items)))
    print(f"\n{pd.DataFrame(rows).round(2).to_string()}")


STUDIES = {"cold": cold, "ring": ring, "power": power, "primary": primary}


def main():
    """Print the requested studies."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", nargs="*", help=f"any of {', '.join(STUDIES)}")
    args = parser.parse_args()
    unknown = set(args.study) - set(STUDIES)
    if unknown:
        parser.error(f"unknown study {', '.join(sorted(unknown))}")
    for name in args.study or STUDIES:
        STUDIES[name]()


if __name__ == "__main__":
    main()
