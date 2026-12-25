"""Spark length against input power: operating points, Freau's law and the fit.

A burst is simulated; the gap between bursts is not, nothing happening there but
the channel cooling, which is one undriven step of the model. Iterating burst and
gap to their fixed point gives the settled length a photograph measures.
"""

from dataclasses import replace

import numpy as np
from scipy.optimize import least_squares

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


def recharge(machine, result, gap):
    """Bus voltage the next burst starts from, or None on a stiff bus."""
    if not machine.bus.reservoir:
        return None
    return machine.bus.recharged(result.bus_voltage[-1], _supply(machine), gap)


def span(machine, tail=5.0):
    """Simulated part of an interrupter cycle: the burst and its ring-down."""
    return machine.driver.interrupter.on_time + tail / machine.frequency


def operating_point(machine, streamer, cycles=8, rtol=1e-3, rng=None):
    """Average input power and settled spark length of one interrupter cycle.

    What carries over is the model's own state, a length for the scalar model and
    the surviving tree for a grown one, cooled through the gap by one undriven
    step of the model itself, and the charge of a bus reservoir.
    """
    interrupter = machine.driver.interrupter
    gap = interrupter.period - span(machine)
    state, length, result, bus = 0.0, 0.0, None, None
    for _ in range(cycles):
        result = burst(machine, streamer, state, rng=rng, bus=bus)
        state = streamer.advance(result.channel_state, 0.0, 0.0, gap)
        seed = streamer.extent(state)
        settled = abs(seed - length) <= rtol * max(seed, streamer.resolution)
        length = seed
        charged = recharge(machine, result, gap)
        if charged is not None:
            start = result.bus_voltage[0]
            settled = settled and abs(charged - start) <= rtol * abs(start)
            bus = charged
        if settled:
            break
    return result.input_energy * interrupter.frequency, float(result.length.max())


def operating_points(
    machines, streamers, cycles=8, rtol=1e-3, **packing
):  # pylint: disable=too-many-locals
    """:func:`operating_point` of many designs at once, on the batched stepper.

    Returns the average input powers and settled spark lengths, and the first burst of
    each design from a cold channel. Every design runs until all have settled, each
    keeping the cycle it settled at. The channel model is the scalar one, and
    ``packing`` goes to :func:`~thirdlight.solver.batched.pack`.
    """
    packed = batched.pack(machines, streamers=streamers, **packing)
    frequency = np.array([m.driver.interrupter.frequency for m in machines])
    spans = np.array([span(m) for m in machines])
    gaps = 1.0 / frequency - spans
    supplies = np.array([_supply(m) for m in machines])
    floor = np.array([s.resolution for s in streamers])
    x0 = np.zeros((machines[0].network.size, len(machines)))
    reservoir = machines[0].bus.reservoir
    if reservoir:
        x0[-1] = supplies
    seed, first = np.zeros(len(machines)), None
    energy, length = np.zeros(len(machines)), np.zeros(len(machines))
    live = np.ones(len(machines), dtype=bool)
    for _ in range(cycles):
        out = batched.run(packed, spans, x0, seed)
        first = out if first is None else first
        energy[live], length[live] = out.input_energy[live], out.peak_length[live]
        cooled = np.array(
            [
                s.advance(held, 0.0, 0.0, g)
                for s, held, g in zip(streamers, out.length, gaps)
            ]
        )
        settled = np.abs(cooled - seed) <= rtol * np.maximum(cooled, floor)
        seed = np.where(live, cooled, seed)
        if reservoir:
            charged = np.array(
                [
                    m.bus.recharged(v, supply, gap)
                    for m, v, supply, gap in zip(
                        machines, out.state[len(x0) - 1], supplies, gaps
                    )
                ]
            )
            settled &= np.abs(charged - x0[-1]) <= rtol * np.abs(x0[-1])
            x0[-1] = np.where(live, charged, x0[-1])
        live &= ~settled
        if not live.any():
            break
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
