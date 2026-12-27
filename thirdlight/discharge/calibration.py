"""Spark length against input power: operating points, Freau's law and the fit.

A burst is simulated; the gap between bursts is not, nothing happening there but
the channel cooling, which is one undriven step of the model. Iterating burst and
gap to their fixed point gives the settled length a photograph measures.
"""

from dataclasses import replace
from typing import NamedTuple

import numpy as np
from scipy.optimize import least_squares
from tqdm import tqdm

from thirdlight.circuit import Bus

from thirdlight.solver import batched

FREAU_COEFFICIENT = 1.7 * 0.0254


def freau_length(power, coefficient=FREAU_COEFFICIENT):
    """Spark length from average input power, L = k sqrt(P); Freau's law by default."""
    return coefficient * np.sqrt(np.asarray(power, dtype=float))


def inches_per_root_watt(power, length):
    """k = L / sqrt(P) of an operating point, in the in/sqrt(W) the coilers publish."""
    return np.asarray(length, dtype=float) / np.sqrt(np.asarray(power)) / 0.0254


def burst(machine, streamer, length=0.0, tail=5.0, rng=None, bus=None):
    """One burst from a cold circuit and a channel seeded with ``length``.

    A bus reservoir starts at ``bus`` volts, fully charged by default.

    It runs ``tail`` resonant periods past the burst's end, far enough for the
    tank to ring down and return what it holds to the bus. ``rng`` is the
    randomness of a grown channel, and nothing to the scalar model.
    """
    x0 = None
    if machine.bus.reservoir:
        x0 = np.zeros(machine.network.size)
        x0[-1] = _supply(machine) if bus is None else bus
    return machine.run(
        span(machine, tail), x0=x0, streamer=streamer, length0=length, rng=rng
    )


def bursts(machines, streamers=None, lengths=0.0, tail=5.0, buses=None, **packing):
    """:func:`burst` of many designs at once, as a recorded batched run.

    ``buses`` holds a reservoir voltage for each design, None one fully charged.
    """
    x0 = np.zeros((machines[0].network.size, len(machines)))
    if machines[0].bus.reservoir:
        x0[-1] = [
            _supply(m) if bus is None else bus
            for m, bus in zip(machines, buses or [None] * len(machines))
        ]
    packed = batched.pack(machines, streamers=streamers, **packing)
    return batched.run(
        packed, [span(m, tail) for m in machines], x0, np.array(lengths), record=True
    )


def _supply(machine):
    """Supply the bus reservoir charges from between bursts, V."""
    return machine.driver.supply(machine.driver.interrupter.period)


class Start(NamedTuple):
    """What a burst starts from: the channel, its length and the bus reservoir's voltage."""

    state: object = 0.0
    length: float = 0.0
    bus: float | None = None


def charged(machine):
    """A cold channel on a fully charged bus, whose voltage is None if it is stiff."""
    return Start(bus=_supply(machine) if machine.bus.reservoir else None)


def rest(machine, streamer, held, volts, tail=5.0):
    """What the next burst starts from, the gap after this one having passed.

    ``held`` and ``volts`` are the channel state and the bus voltage a burst ended with.
    The channel cools by one undriven step of its own model and the bus recharges.
    """
    gap = machine.driver.interrupter.period - span(machine, tail)
    bus = None
    if machine.bus.reservoir:
        bus = machine.bus.recharged(volts, _supply(machine), gap)
    if streamer is None:
        return Start(bus=bus)
    state = streamer.advance(held, 0.0, 0.0, gap)
    return Start(state, streamer.extent(state), bus)


def _settled(streamer, before, after, rtol):
    """Whether a burst and its gap returned what the burst started from."""
    floor = max(after.length, streamer.resolution)
    if abs(after.length - before.length) > rtol * floor:
        return False
    return after.bus is None or abs(after.bus - before.bus) <= rtol * abs(before.bus)


def span(machine, tail=5.0):
    """Simulated part of an interrupter cycle: the burst and its ring-down."""
    return machine.driver.interrupter.on_time + tail / machine.frequency


def settle(machine, streamer, cycles=8, rtol=1e-3, rng=None):
    """The burst of a settled interrupter cycle, or the last of ``cycles``.

    What carries over is the model's own state, a length for the scalar model and
    the surviving tree for a grown one, and the charge of a bus reservoir.
    """
    start = charged(machine)
    for _ in range(cycles):
        result = burst(machine, streamer, start.state, rng=rng, bus=start.bus)
        after = rest(machine, streamer, result.channel_state, result.bus_voltage[-1])
        if _settled(streamer, start, after, rtol):
            break
        start = after
    return result


def mains_draw(machine, streamer, mains, samples=4, cycles=60, steps=2000):
    """What a settled machine draws from the wall through ``mains``, as a ``Draw``.

    A burst is far shorter than a mains cycle, so the bus sees it as an energy
    taken at once: the settled burst's, on a stiff bus at each of ``samples``
    voltages, and as the square of the voltage between them. The reservoir is
    then marched through ``cycles`` mains cycles, after as many to settle.
    """
    if not machine.bus.reservoir or machine.driver.ramp is not None:
        raise ValueError(
            "a mains draw needs a bus reservoir and a flat bus to burst on"
        )
    stiff = machine.networked(bus=Bus())
    volts = mains.open_bus * np.linspace(0.7, 1.0, samples)
    held = (
        replace(stiff, driver=replace(stiff.driver, bus=float(v)))
        for v in tqdm(volts, desc="bus voltages")
    )
    joules = np.array(
        [
            (burst(m, None) if streamer is None else settle(m, streamer)).input_energy
            for m in held
        ]
    )
    fine = np.linspace(0.0, mains.open_bus, 256)
    taken = fine**2 * np.interp(fine, volts, joules / volts**2)
    rate = machine.driver.interrupter.frequency
    return mains.draw(
        machine.bus.capacitance, cycles, cycles, (rate, fine, taken), steps=steps
    )


def operating_point(machine, streamer, cycles=8, rtol=1e-3, rng=None):
    """Average input power and settled spark length of one interrupter cycle."""
    result = settle(machine, streamer, cycles, rtol, rng)
    frequency = machine.driver.interrupter.frequency
    return result.input_energy * frequency, float(result.length.max())


def operating_points(machines, streamers, cycles=8, rtol=1e-3, **packing):
    """:func:`operating_point` of many designs at once, on the batched stepper.

    Returns the average input powers and settled spark lengths, and the first burst of
    each design from a cold channel. Every design runs until all have settled, each
    keeping the cycle it settled at. The channel model is the scalar one, and
    ``packing`` goes to :func:`~thirdlight.solver.batched.pack`.
    """
    packed = batched.pack(machines, streamers=streamers, **packing)
    spans = np.array([span(m) for m in machines])
    starts, live = [charged(m) for m in machines], list(range(len(machines)))
    energy, length = np.zeros(len(machines)), np.zeros(len(machines))
    x0, first = np.zeros((machines[0].network.size, len(machines))), None
    for _ in range(cycles):
        if machines[0].bus.reservoir:
            x0[-1] = [start.bus for start in starts]
        out = batched.run(packed, spans, x0, np.array([s.state for s in starts]))
        first = out if first is None else first
        energy[live], length[live] = out.input_energy[live], out.peak_length[live]
        for d in tuple(live):
            before, volts = starts[d], out.state[len(x0) - 1, d]
            starts[d] = rest(machines[d], streamers[d], out.length[d], volts)
            if _settled(streamers[d], before, starts[d], rtol):
                live.remove(d)
        if not live:
            break
    frequency = np.array([m.driver.interrupter.frequency for m in machines])
    return energy * frequency, length, first


def sweep(machine, streamer, buses, frequencies=None, rng=None):
    """Operating points over bus voltages and, optionally, burst repetition rates.

    Neither the bus nor the interrupter enters the state space, so every point
    reuses the one network the machine was built with.
    """
    frequencies = frequencies or [machine.driver.interrupter.frequency]
    points = []
    for frequency in frequencies:
        gating = replace(machine.driver.interrupter, frequency=frequency)
        for bus in buses:
            driver = replace(machine.driver, bus=bus, interrupter=gating)
            points.append(
                operating_point(replace(machine, driver=driver), streamer, rng=rng)
            )
    return np.array(points).T


def residuals(machine, streamer, buses, frequencies, coefficient):
    """Log-space distance of a sweep's points from L = k sqrt(P)."""
    power, length = sweep(machine, streamer, buses, frequencies)
    return np.log(np.maximum(length, 1e-6)) - np.log(freau_length(power, coefficient))


def fit(
    machine, streamer, buses, frequencies=None, coefficient=FREAU_COEFFICIENT, **kwargs
):
    """Growth gain and cooling time placing a sweep on L = k sqrt(P).

    Fitted in logarithms, which keeps both constants positive and weights every
    operating point by its relative error rather than by its length.
    """

    def objective(log_pair):
        growth, cooling = np.exp(log_pair)
        return residuals(
            machine,
            replace(streamer, growth=growth, cooling=cooling),
            buses,
            frequencies,
            coefficient,
        )

    guess = np.log([streamer.growth, streamer.cooling])
    solution = least_squares(objective, guess, **kwargs)
    growth, cooling = np.exp(solution.x)
    return replace(streamer, growth=growth, cooling=cooling), solution
