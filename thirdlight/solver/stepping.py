"""Event-driven stepping of the bridge, primary tank and secondary modes.

The network is linear between switching instants, so each interval advances by an
exact propagator. Commutation and the comparator are affine functionals of the
state, so their crossings are located inside the step rather than quantised to it.
"""

import math
from dataclasses import dataclass
from operator import itemgetter
from typing import Any

import numpy as np
from scipy.optimize import brentq

from thirdlight.circuit import Joint, Network, with_arc_end, with_streamer
from thirdlight.circuit.devices import polarity as bridge_polarity
from thirdlight.solver.propagator import Propagator
from thirdlight.thermal.ledger import branch_energies, integrate, ledger

_XTOL = 1e-14


@dataclass(frozen=True)
class Result:  # pylint: disable=too-many-instance-attributes
    """Time history of a run, sampled at every step boundary and switching instant.

    ``channel_state`` is the channel model's own state where the run had one: a
    length for the scalar model and the surviving tree for a grown one, which is
    what the next burst carries over. ``sense`` is the voltage the driver's limiter
    holds, zero without one.
    """

    t: np.ndarray
    x: np.ndarray
    gate: np.ndarray
    state: np.ndarray
    u: np.ndarray
    network: Network
    length: np.ndarray
    channel: np.ndarray
    loss: np.ndarray
    resistance: np.ndarray | None = None
    channel_state: Any = None
    sense: np.ndarray | None = None

    def __len__(self):
        return len(self.t)

    @property
    def primary_current(self):
        """Primary tank current, A."""
        return self.network.primary_current(self.x)

    @property
    def bus_voltage(self):
        """DC bus voltage, the reservoir state or the supply that stood in for it, V."""
        return self.network.bus_voltage(self.x, self.u[:, 2])

    @property
    def drive(self):
        """Bridge output across the tank, less its differential resistance, V."""
        swing = bridge_polarity(self.state) * self.network.bridge.gain
        return swing * self.bus_voltage + self.u[:, 0]

    @property
    def tank_voltage(self):
        """Primary tank capacitor voltage, V."""
        return self.network.voltages(self.x)[..., 0]

    @property
    def top_voltage(self):
        """Top-load potential, the sum of the modal voltages, V."""
        return self.network.top_voltage(self.x)

    @property
    def energy(self):
        """Stored electric and magnetic energy, J.

        The streamer's channel capacitance follows its length, so its stored
        energy is corrected off the one the network was last built with.
        """
        stored = self.network.energy(self.x)
        if self.network.streamer is None:
            return stored
        voltage = self.network.streamer_voltage(self.x)
        return stored + 0.5 * (self.channel - self.network.streamer[1]) * voltage**2

    @property
    def streamer_current(self):
        """Current drawn from the top node by the streamer, A.

        A grown channel's resistance moves with it, so the current is taken at
        the resistance each sample was stepped at.
        """
        if self.network.streamer is None or self.resistance is None:
            return self.network.streamer_current(self.x)
        top = self.network.top_voltage(self.x) - self.network.streamer_voltage(self.x)
        return top / self.resistance

    @property
    def streamer_power(self):
        """Power dissipated in the streamer channel resistance, W."""
        if self.network.streamer is None:
            return np.zeros_like(self.t)
        ohmic = self.network.streamer[0] if self.resistance is None else self.resistance
        return ohmic * self.streamer_current**2

    @property
    def channel_energies(self):
        """Energy the channel resistance dissipates over each interval, J.

        Exact for the branch's own first-order dynamics rather than a trapezoid
        of its power, which cannot resolve a branch faster than the step; see
        §3.5. A run whose branch was never built falls back to the trapezoid.
        """
        power = np.asarray(self.streamer_power, dtype=float)
        if self.network.streamer is None or self.resistance is None:
            return 0.5 * (power[:-1] + power[1:]) * np.diff(self.t)
        top = self.network.top_voltage(self.x)
        drop = top - self.network.streamer_voltage(self.x)
        return branch_energies(self.t, drop, top, self.resistance, self.channel)

    @property
    def _swing(self):
        """Bridge output voltage before the device drop, held over each interval, V."""
        return bridge_polarity(self.state) * self.network.bridge.gain * self.bus_voltage

    @property
    def input_energy(self):
        """Energy drawn from the bus over the run, J."""
        return integrate(self.t, self._swing, self.primary_current)

    def losses(self, tj=None):
        """Component-resolved energy ledger, and the switching energy beside it.

        :attr:`dissipation` is its conduction total; the switching energy at
        junction temperature ``tj`` is additive to that, since the state space
        carries no transition dynamics. See :mod:`thirdlight.thermal`.
        """
        return ledger(self, tj)

    @property
    def dissipation(self):
        """Energy lost to the loop resistances, the conducting devices and the streamer.

        Every weight -- which devices conduct, which bridge polarity stands
        across the tank -- is held over the interval that follows the sample it
        was recorded at, so the integrand is trapezoidal within an interval and
        discontinuous only between them. The channel is the exception, and is
        integrated exactly; see :attr:`channel_energies`.
        """
        i = self.network.currents(self.x)
        ohmic = self.network.resistances[self.state]
        loops = integrate(self.t, ohmic[:-1], i * i, sums=True)
        devices = integrate(self.t, -self.u[:, 0], self.primary_current)
        channel = float(self.channel_energies.sum())
        return loops + devices + channel + float(self.loss[-1] - self.loss[0])


@dataclass(frozen=True)
class PairResult:
    """A pair's run: each tower's own :class:`Result`, sampled on one time base."""

    a: Result
    b: Result
    network: Joint
    arc: np.ndarray

    @property
    def arc_current(self):
        """Current the arc carries from the first top node to the second, A."""
        return np.where(self.arc, self.a.streamer_current, 0.0)

    def __len__(self):
        return len(self.a)

    @property
    def t(self):
        """Sample times the two towers share, s."""
        return self.a.t

    @property
    def energy(self):
        """Stored energy of both towers and of the capacitance between them, J."""
        tops = np.stack((self.a.top_voltage, self.b.top_voltage), axis=-1)
        return self.a.energy + self.b.energy + self.network.between(tops)

    @property
    def length(self):
        """Spark length of each tower's channel, on a trailing axis, m."""
        return np.stack((self.a.length, self.b.length), axis=-1)

    @property
    def streamer_power(self):
        """Power each tower's channel resistance dissipates, on a trailing axis, W."""
        return np.stack((self.a.streamer_power, self.b.streamer_power), axis=-1)

    @property
    def input_energy(self):
        """Energy the two buses supplied over the run, J."""
        return self.a.input_energy + self.b.input_energy

    @property
    def dissipation(self):
        """Energy the two towers lost between them, J; see :attr:`Result.dissipation`."""
        return self.a.dissipation + self.b.dissipation


def _bracket(value, span, sign, halvings=60):
    """Largest dyadic fraction of ``span`` at which ``value`` still holds ``sign``.

    Used where a functional starts on its own zero: the crossing wanted is the one
    it returns to, not the one it is leaving, so the search has to begin inside
    the half plane rather than on its boundary. Zero if it never enters.
    """
    s = span
    for _ in range(halvings):
        if value(s) * sign > 0.0:
            return s
        s *= 0.5
    return 0.0


def _crossing(prop, ends, u, functional, span, sign):
    """First time in [0, span) at which c.x + d leaves the half plane of ``sign``.

    A functional already on the far side because a switch made it discontinuous is
    due at once. One sitting exactly on its zero is not: a commutation pins the
    primary current there and the new bridge polarity moves it in the admissible
    direction, so the crossing due is the one it comes back to. Returning that
    instant as zero would leave the step unable to advance at all. Both ends of the
    span are supplied, since the caller needs the far one anyway.
    """
    x, x_end = ends
    c, d = functional
    start = c @ x + d
    if start * sign < 0.0:
        return 0.0
    if (c @ x_end + d) * sign >= 0.0:
        return math.inf
    value = prop.evaluator(x, u, functional)
    low = 0.0 if start != 0.0 else _bracket(value, span, sign)
    if start == 0.0 and low == 0.0:
        return 0.0
    return brentq(value, low, span, xtol=span * _XTOL)


def _conduction(network, drive, rows, x, u):
    """Polarity a blocked bridge starts to conduct with, or 0 while it stays blocked.

    Each candidate sign fixes which devices conduct and hence the loop equation;
    the sign is admissible when the resulting di_p/dt agrees with it. Neither
    agreeing is the diode dead zone, where the loop voltage forward biases nothing.
    """
    gate = drive.seq.gate
    for sign in (1.0, -1.0):
        rows[drive.k] = drive.network.index(gate, sign)
        u[drive.port] = drive.network.offset(gate, sign)
        at = tuple(rows)
        if (network.a[at] @ x + network.b[at] @ u)[drive.at] * sign > 0.0:
            return sign
    return 0.0


def _synchronise(seq, t, edge, schedule):
    """Apply the gate transitions and burst edges due at ``t``, and return the edge index."""
    seq.fire(t)
    edge_t, edge_on = schedule
    while edge < edge_t.size and edge_t[edge] <= t:
        seq.burst(t, bool(edge_on[edge]))
        edge += 1
    return edge


def _burst_schedule(driver, duration):
    """Interrupter transition times, with the burst state each one leaves behind."""
    times = np.asarray(driver.edges(duration), dtype=float)
    if not times.size:
        return times, np.zeros(0, dtype=bool)
    return times, driver.interrupter.active(np.nextafter(times, math.inf))


def _horizon(seq, t, step, duration, schedule, edge):
    """Span the interval may run for: to the step, the run, a gate or a burst edge."""
    limit = min(t + step, duration, seq.next_time())
    edge_t = schedule[0]
    if edge < edge_t.size:
        limit = min(limit, edge_t[edge])
    return min(limit - t, step)


class _Propagators:
    """Propagator of each bridge state of a network, built when first stepped in.

    Indexed by one bridge state per bridge. A pair has twenty-five and a run
    visits few of them, at every channel level it passes through.
    """

    def __init__(self, network, step):
        self.network, self.step, self.built = network, step, {}

    def __getitem__(self, rows):
        if rows not in self.built:
            self.built[rows] = Propagator.build(
                self.network.a[rows], self.network.b[rows], self.step
            )
        return self.built[rows]


def _towers(network):
    """The towers of a network: a pair's two, or the lone network itself."""
    return getattr(network, "towers", (network,))


class _Channel:  # pylint: disable=too-many-instance-attributes
    """Each tower's channel model and state, and the network stage their branches call for.

    A model owns its state and quantises it into levels whose capacitance and
    resistance its tower's branch is built at, so a run visits a few hundred
    stages and revisits them as the channels decay; each is built once and kept.
    Two channels that span ``gap`` are one arc between the top nodes instead.
    """

    def __init__(self, network, step, models, seeds, rng=None, gap=math.inf):
        self.models, self.step, self.base, self.gap = models, step, network, gap
        self.stages = {}
        self.states = [
            None if model is None else model.initial(seed, rng)
            for model, seed in zip(models, seeds)
        ]
        self.loss = [0.0] * len(models)
        self.levels, self.joined = self.quantised(), False
        self.network, self.props = self.stage()
        sizes = [net.size for net in _towers(self.network)]
        self.cuts = np.concatenate(([0], np.cumsum(sizes)))

    @property
    def live(self):
        """Whether any tower carries a channel."""
        return any(model is not None for model in self.models)

    def quantised(self):
        """The level of each tower's present state, 0 where it has no channel."""
        return tuple(
            0 if model is None else model.level(state)
            for model, state in zip(self.models, self.states)
        )

    def stage(self):
        """The (network, propagators) pair of the towers' present branches.

        A tower's branch is its channel's resistance and capacitance to ground,
        or its share of the arc's resistance and none where the channels join.
        """
        branches = tuple(
            model
            and (
                model.resistance_at(level),
                0.0 if self.joined else model.capacitance_at(level),
            )
            for model, level in zip(self.models, self.levels)
        )
        if branches not in self.stages:
            towers = [
                net if branch is None else self._tower(net, *branch)
                for net, branch in zip(_towers(self.base), branches)
            ]
            grown = towers[0]
            if isinstance(self.base, Joint):
                arc = self.base.conductance
                if self.joined:
                    arc += 1.0 / sum(branch[0] for branch in branches)
                grown = self.base.over(towers, arc)
            self.stages[branches] = (grown, _Propagators(grown, self.step))
        return self.stages[branches]

    def _tower(self, network, resistance, capacitance):
        """A tower with its channel's branch to ground, or with its end of the arc."""
        if self.joined:
            return with_arc_end(network, resistance)
        return with_streamer(network, resistance, capacitance)

    def _branch(self, item):
        """One element of each tower's branch, zero where it has no channel."""
        return [
            0.0 if model is None else net.streamer[item]
            for model, net in zip(self.models, _towers(self.network))
        ]

    @property
    def length(self):
        """Scalar spark length of each present state, what a photograph measures, m."""
        return [
            0.0 if model is None else model.extent(state)
            for model, state in zip(self.models, self.states)
        ]

    @property
    def capacitance(self):
        """Channel capacitance each tower is presently built at, F."""
        return self._branch(1)

    @property
    def resistance(self):
        """Channel resistance each tower is presently built at, ohm."""
        return self._branch(0)

    def bridged(self, x):
        """Whether the two channels are one arc for the interval ahead.

        They join where their reaches span the gap and the voltage across it
        sustains each over its share of them, and part once cooled short of it.
        """
        reach = self.length
        if sum(reach) < self.gap or None in self.models:
            return False
        tops = self.network.top_voltage(x)
        across = (tops[0] - tops[1]) / sum(reach)
        return self.joined or all(
            model.sustains(state, across * own)
            for model, state, own in zip(self.models, self.states, reach)
        )

    def pinned(self, x):
        """``x`` with each idle branch state at the arc's potential where the shares meet.

        The current a tower's branch reports is then the arc's, out of its top.
        """
        if not self.joined:
            return x
        tops, ohms = self.network.top_voltage(x), self.resistance
        x = x.copy()
        x[self.cuts[1:] - 1] = (tops[0] * ohms[1] + tops[1] * ohms[0]) / sum(ohms)
        return x

    def retune(self, x):
        """Rebuild at the present states' branches, and return the state that leaves.

        A channel that has grown carries its charge into the longer channel, so
        q is continuous across the change and the voltage falls; one that has
        cooled takes the charge of the part that recombined with it, so the
        voltage is what carries over. Neither direction creates energy.
        """
        levels, joined = self.quantised(), self.bridged(x)
        if (levels, joined) == (self.levels, self.joined):
            return self.pinned(x)
        before = self.capacitance
        self.levels, self.joined = levels, joined
        self.network, self.props = self.stage()
        x = x.copy()
        for k, after in enumerate(self.capacitance):
            at = self.cuts[k + 1] - 1
            stored = 0.5 * before[k] * x[at] ** 2
            if after > before[k]:
                x[at] *= before[k] / after
            self.loss[k] += stored - 0.5 * after * x[at] ** 2
        return self.pinned(x)

    def grow(self, x, voltage, dt):
        """Advance each state over ``dt`` with its top voltage held at ``voltage``.

        An arc's heat over the interval is the trapezoid of its power at the two
        ends, shared between the towers as its resistance is.
        """
        if not self.live:
            return
        tops, x = np.atleast_1d(voltage), self.pinned(x)
        if self.joined:
            ends, ohms = self.network.top_voltage(x), self.resistance
            square = (tops[0] - tops[1]) ** 2 + (ends[0] - ends[1]) ** 2
            for k, share in enumerate(ohms):
                self.loss[k] += 0.5 * share * square / sum(ohms) ** 2 * dt
        for k, (model, net) in enumerate(zip(self.models, _towers(self.network))):
            if model is None:
                continue
            part = x[self.cuts[k] : self.cuts[k + 1]]
            margin = model.breakout.margin(net.voltages(part)[1:])
            current = float(net.streamer_current(part))
            self.states[k] = model.advance(self.states[k], tops[k], margin, dt, current)


class _Drive:  # pylint: disable=too-many-instance-attributes
    """One bridge under its driver: the sequencer, comparator and limiter of a run.

    ``k`` is the bridge's axis in the state matrices and its place in the input,
    ``at`` where its primary current sits in a state of ``size``.
    """

    def __init__(self, network, driver, duration, size, k=0, at=0, polarity=1):
        self.network, self.driver = network, driver
        self.k, self.at, self.port = k, at, k * network.b.shape[-1]
        self.unit = np.eye(size)[at]
        self.seq = driver.sequencer(polarity=polarity)
        self.schedule = _burst_schedule(driver, duration)
        if driver.interrupter is not None:
            self.seq.burst(0.0, bool(driver.interrupter.active(0.0)))
        self.sign_i = self.sign_fb = self.sense = 0.0
        self.edge = 0

    def settle(self, network, rows, x, u):
        """Fix the bridge's conduction for the interval ahead, in ``rows`` and ``u``."""
        if self.sign_i == 0.0:
            self.sign_i = _conduction(network, self, rows, x, u)
        rows[self.k] = self.network.index(self.seq.gate, self.sign_i)
        u[self.port] = self.network.offset(self.seq.gate, self.sign_i)

    def seek(self, a, b, prop, ends, u, span):
        """When the comparator and the primary current cross in the interval ahead.

        Returned with the comparator's functional, which :meth:`land` starts it by.
        """
        lead = self.driver.lead.functional(a, b, u, self.at)
        hit_fb = hit_i = math.inf
        if self.sign_i != 0.0:
            hit_i = _crossing(prop, ends, u, (self.unit, 0.0), span, self.sign_i)
        if self.sign_fb != 0.0:
            hit_fb = _crossing(prop, ends, u, lead, span, self.sign_fb)
        return hit_fb, hit_i, lead, self

    def land(self, t, before, x, dt, pinned, lead):
        """Close an interval of ``dt`` ending at ``t``, and return the state it leaves.

        The limiter advances on the current at both ends; a commutation pins
        the current to zero and blocks the bridge, and a comparator not yet
        started takes its sign.
        """
        limiter = self.driver.limiter
        if limiter is not None:
            self.sense = limiter.advance(self.sense, before[self.at], x[self.at], dt)
            if self.sense >= limiter.threshold:
                self.seq.overcurrent(t)
        if pinned:
            self.sign_i = 0.0
            x = x.copy()
            x[self.at] = 0.0
        elif self.sign_fb == 0.0:
            self.sign_fb = np.sign(lead[0] @ x + lead[1])
        return x


def _march(channel, drives, duration, step, x, load):
    """Step ``drives`` over the channel's network, and return the history's columns.

    Every bridge's commutation and comparator crossing is located in the one
    joint interval; crossings are taken earliest first, so a gate command that
    shortens the interval never precedes a crossing already handed on.
    """
    t, history = 0.0, []
    network = channel.network
    rows = [0] * len(drives)
    loaded = load is not None or channel.live
    while True:
        for drive in drives:
            drive.edge = _synchronise(drive.seq, t, drive.edge, drive.schedule)
        top = network.top_voltage(x) if loaded else 0.0
        u = np.zeros(network.b.shape[-1])
        if load is not None:
            u[1::3] = load(t, top)
        u[2::3] = [drive.seq.bus_voltage(t) for drive in drives]
        x = channel.retune(x)
        network, props = channel.network, channel.props
        for drive in drives:
            drive.settle(network, rows, x, u)
        at = tuple(rows)
        prop = props[at]
        history.append(
            (
                t,
                x,
                [drive.seq.gate for drive in drives],
                at,
                u.copy(),
                channel.length,
                channel.capacitance,
                list(channel.loss),
                channel.resistance,
                [drive.sense for drive in drives],
                channel.joined,
            )
        )
        if t >= duration:
            break
        span = min(
            _horizon(drive.seq, t, step, duration, drive.schedule, drive.edge)
            for drive in drives
        )
        if span <= 0.0:
            t = np.nextafter(t, math.inf)
            continue
        ends = x, prop.advance(x, u, span)
        a, b = network.a[at], network.b[at]
        marks = [drive.seek(a, b, prop, ends, u, span) for drive in drives]
        hit_i = min(mark[1] for mark in marks)
        for hit_fb, _, _, drive in sorted(marks, key=itemgetter(0)):
            if hit_fb < min(span, hit_i):
                drive.sign_fb = -drive.sign_fb
                drive.seq.crossing(t + hit_fb, drive.sign_fb)
                shortened = min(span, drive.seq.next_time() - t)
                if shortened < span:
                    span, ends = shortened, (x, prop.advance(x, u, shortened))
        first = min(span, hit_i)
        before = x
        x = ends[1] if first == span else prop.advance(x, u, first)
        channel.grow(x, top, first)
        t += first
        for _, hit, lead, drive in marks:
            x = drive.land(t, before, x, first, hit == first, lead)
    columns = [np.array(column) for column in zip(*history)]
    for column in (2, 3):
        columns[column] = columns[column].astype(np.int8)
    return columns


def _result(columns, k, network, x, channel_state=None):
    """The result bridge ``k`` leaves on ``network``, its part of the state being ``x``."""
    times, _, gates, rows, inputs, lengths, channels, losses, ohmic, held, _ = columns
    port = network.b.shape[-1]
    return Result(
        t=times,
        x=x,
        gate=gates[:, k],
        state=rows[:, k],
        u=inputs[:, k * port : (k + 1) * port],
        network=network,
        length=lengths[:, k],
        channel=channels[:, k],
        loss=losses[:, k],
        resistance=ohmic[:, k],
        sense=held[:, k],
        channel_state=channel_state,
    )


def simulate(
    network,
    driver,
    duration,
    step,
    load=None,
    x0=None,
    streamer=None,
    length0=0.0,
    rng=None,
):
    """Run ``network`` under ``driver`` for ``duration`` seconds at nominal ``step``.

    ``load`` is an optional ``(t, v_top) -> current`` injection at the top node,
    held over the interval. A ``streamer`` instead adds a state: the channel
    branch enters the state space and its length follows the top voltage, so the
    loading it applies is exact at any length rather than held across a step.
    ``x0`` may be shorter than the state, which zero-fills the rest, so a run can
    be seeded from one made without a streamer, and ``length0`` seeds the channel
    with what the last burst left behind. A grown channel takes ``rng``, which is
    the whole of its randomness, so a run at a fixed seed repeats exactly.
    """
    channel = _Channel(network, step, (streamer,), (length0,), rng)
    x = np.zeros(channel.network.size)
    if x0 is not None:
        x[: len(x0)] = x0
    drives = [_Drive(network, driver, duration, len(x))]
    columns = _march(channel, drives, duration, step, x, load)
    return _result(columns, 0, channel.network, columns[1], channel.states[0])


def simulate_pair(
    network,
    drivers,
    duration,
    step,
    load=None,
    x0=None,
    polarity=(1, -1),
    streamers=(None, None),
    lengths=(0.0, 0.0),
    rng=None,
    gap=math.inf,
):
    """Run the two towers of a :class:`~thirdlight.circuit.Joint` under their own drivers.

    ``polarity`` signs each driver's seed pulse, (1, -1) antiphase and (1, 1) in
    phase. ``load`` maps ``(t, tops)`` to the two top-node currents, and ``x0``
    holds each tower's initial state. ``streamers`` puts a channel model on
    either tower's top node, seeded with ``lengths``, as :func:`simulate` does.
    Two channels whose lengths span ``gap`` join into an arc between the tops.
    """
    channel = _Channel(network, step, tuple(streamers), lengths, rng, gap)
    drives = [
        _Drive(net, driver, duration, channel.cuts[-1], k, channel.cuts[k], polarity[k])
        for k, (net, driver) in enumerate(zip(network.towers, drivers))
    ]
    x = np.zeros(channel.cuts[-1])
    for at, part in zip(channel.cuts, x0 or ()):
        x[at : at + len(part)] = part
    columns = _march(channel, drives, duration, step, x, load)
    final = channel.network
    towers = [
        _result(columns, k, net, part, state)
        for k, (net, part, state) in enumerate(
            zip(final.towers, final.split(columns[1]), channel.states)
        )
    ]
    return PairResult(*towers, network=final, arc=columns[-1])
