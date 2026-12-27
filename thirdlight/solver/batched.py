"""Batched eigen-coordinate stepping: one kernel over a whole design space.

:func:`pack` flattens a sequence of machines into design-major constants -- the
eigendecomposition of every switch state, the two state-matrix rows the
comparator and the commutation test read, and a table of driver scalars -- and
:func:`run` steps them with no Python in the interval loop. The model is that of
:func:`~thirdlight.solver.stepping.simulate` less a grown channel and the top-node load,
and takes burst edges from a table laid out per design. See §3.3 of
docs/design.md.

Every rule of :mod:`thirdlight.solver.kernels` holds: nothing is allocated inside
a kernel, complex data is carried as separate real and imaginary arrays, and the
design indexes the last axis.
"""

import math
from dataclasses import dataclass, replace

import numpy as np
from gateburner.kernels import Kernel, fmax, fmin, nextafter, source

from thirdlight import backend
from thirdlight.circuit import with_streamer
from thirdlight.circuit.devices import STATES, polarity
from thirdlight.discharge.streamer import Streamer, extended
from thirdlight.solver import stepping
from thirdlight.solver.kernels import (
    SERIES,
    advance,
    bisect,
    inject,
    modal,
    restore,
    row,
    wright_omega,
)
from thirdlight.solver.propagator import diagonalise

STEP, GAIN, TAU, DELAY, DEAD, BUS = 0, 1, 2, 3, 4, 5
INITIAL, FINAL, RISE, RAMPED = 6, 7, 8, 9
THRESHOLD, BURDEN, HOLD, BLEED, RATIO = 10, 11, 12, 13, 14
BLANKING, SATURATION, KNEE, LOOP, LIMITED = 15, 16, 17, 18, 19
DRIVE = 20
GROWTH, GRADIENT, COOLING, OHMIC, MINIMUM, TOLERANCE = 0, 1, 2, 3, 4, 5
CHANNEL = 6
TIME, GATE, SWITCH, OFFSET, SUPPLY, LENGTH, LEVEL, SHED, SENSE = range(9)
TAPE = 9

POLARITY = polarity(np.arange(STATES))

_XTOL = 1e-14
REACH = 3.0
_GATES = (-1, 0, 1)
_SIGNS = (-1.0, 0.0, 1.0)
_WORK = 11


@dataclass(frozen=True)
class Packed:  # pylint: disable=too-many-instance-attributes
    """Constants of a batch of designs, every array with the design on its last axis.

    ``drive`` is one table of the per-design driver scalars, rows :data:`STEP`
    through :data:`LIMITED`, rather than one array each: the parfor gufunc's
    compile time grows superlinearly in how many arrays it is handed.
    """

    lam_re: np.ndarray
    lam_im: np.ndarray
    basis_re: np.ndarray
    basis_im: np.ndarray
    inverse_re: np.ndarray
    inverse_im: np.ndarray
    inject_re: np.ndarray
    inject_im: np.ndarray
    a0: np.ndarray
    b0: np.ndarray
    resist: np.ndarray
    rows: np.ndarray
    offsets: np.ndarray
    drive: np.ndarray
    series: np.ndarray
    size: int
    loops: int
    inputs: int
    designs: int
    reservoir: bool
    drivers: tuple
    networks: tuple
    levels: np.ndarray
    channel: np.ndarray
    stress: np.ndarray
    arcs: bool

    @property
    def dtype(self):
        """Floating type the batch is packed in."""
        return self.a0.dtype


@dataclass(frozen=True)
class Batched:  # pylint: disable=too-many-instance-attributes
    """Observables of a batch run, one value per design.

    ``peak_sense`` is the most a limiter's hold capacitor reached and ``trip`` the first
    instant it held the threshold, NaN if it never did. ``length`` is the spark length
    each design finished at and ``peak_length`` its longest.

    ``state`` is the state each design finished at, design-major like everything
    the kernel was handed.
    """

    peak_current: np.ndarray
    peak_voltage: np.ndarray
    input_energy: np.ndarray
    dissipation: np.ndarray
    peak_sense: np.ndarray
    trip: np.ndarray
    peak_length: np.ndarray
    steps: np.ndarray
    state: np.ndarray
    length: np.ndarray
    results: list | None = None


def _stack(values, dtype):
    """Design-major real array from one array per design."""
    return np.ascontiguousarray(np.stack(values, axis=-1), dtype=dtype)


def _split(values, dtype):
    """Design-major real and imaginary parts of one complex array per design."""
    stacked = np.stack(values, axis=-1)
    return (
        np.ascontiguousarray(stacked.real, dtype=dtype),
        np.ascontiguousarray(stacked.imag, dtype=dtype),
    )


def _reject(machines):
    """Raise on any design the batched model does not carry."""
    for d, machine in enumerate(machines):
        if machine.network.streamer is not None:
            raise ValueError(
                f"design {d} already carries a streamer branch; pass its model in "
                "streamers"
            )
    shapes = {
        (m.network.size, m.network.b.shape[-1], m.network.modes) for m in machines
    }
    if len(shapes) > 1:
        raise ValueError(
            "batched designs must agree on state size, input count and mode count; "
            f"got {sorted(shapes)}"
        )


def _eigen(machines, levels):
    """Eigenbases of every design's switch states at every channel level it may reach.

    The level moves only the channel's own row of the state matrix, which scales with
    the inverse of the capacitance. A set the level indexes follows the switch states of
    the one before it.
    """
    lams, bases, inverses, injects, fallen = [], [], [], [], []
    for d, machine in enumerate(machines):
        net = machine.network
        a = np.repeat(net.a[None], len(levels), axis=0)
        if net.streamer is not None:
            a[:, :, -1] *= (levels[0, d] / levels[:, d])[:, None, None]
        eigen, sound = diagonalise(
            a.reshape(-1, net.size, net.size), np.tile(net.b, (len(levels), 1, 1))
        )
        if not sound.all():
            fallen.append(d)
        for held, part in zip(
            (lams, bases, inverses, injects),
            (eigen.lam, eigen.basis, eigen.inverse, eigen.inverse_b),
        ):
            held.append(part)
    if fallen:
        raise ValueError(
            f"designs {fallen} fell back to Pade propagators, which carry no "
            "eigenbasis to pack"
        )
    return lams, bases, inverses, injects


def _levels(streamers, reach, designs):
    """Channel capacitance of every level up to a length of ``reach``, design-major."""
    if streamers is None:
        return np.ones((1, designs))
    count = 1 + max(s.level(reach) for s in streamers)
    return np.array([[s.capacitance_at(k) for s in streamers] for k in range(count)])


def _channel(streamers, designs):
    """Channel scalars of each design, and its electrode's field over Peek's threshold."""
    if streamers is None:
        return np.zeros((CHANNEL, designs)), np.zeros((1, 1, designs))
    table = [
        (s.growth, s.gradient, s.cooling, s.resistance, s.minimum, s.tolerance)
        for s in streamers
    ]
    fields = [s.breakout.field / s.breakout.critical[:, None] for s in streamers]
    stress = np.zeros((max(map(len, fields)), fields[0].shape[1], designs))
    for d, field in enumerate(fields):
        stress[: len(field), :, d] = field
    return np.array(table).T, stress


def _drive(machine, dtype):
    """One design's column of the driver-scalar table."""
    driver = machine.driver
    ramp, limiter = driver.ramp, driver.limiter
    column = np.zeros(DRIVE, dtype=dtype)
    column[STEP] = machine.step
    column[GAIN] = machine.network.bridge.gain
    column[TAU] = driver.lead.tau
    column[DELAY] = driver.delay
    column[DEAD] = driver.dead_time
    column[BUS] = driver.bus
    column[RAMPED] = ramp is not None
    if ramp is not None:
        column[INITIAL], column[FINAL], column[RISE] = (
            ramp.initial,
            ramp.final,
            ramp.rise,
        )
    column[LIMITED] = limiter is not None
    if limiter is not None:
        column[THRESHOLD] = limiter.threshold
        column[BURDEN] = limiter.burden
        column[HOLD] = limiter.capacitance
        column[BLEED] = limiter.bleed
        column[RATIO] = limiter.ratio
        column[BLANKING] = limiter.blanking
        column[SATURATION] = limiter.saturation
        column[KNEE] = 2.0 * limiter.thermal
        column[LOOP] = limiter.burden + 2.0 * limiter.ohmic
    return column


def _schedule(drivers, durations):
    """Burst edges of each design and whether each opens a burst, padded with infinity.

    Row zero is the state at the start, where an ungated design is always on.
    """
    edges = [driver.edges(end) for driver, end in zip(drivers, durations)]
    rows = 1 + max(times.size for times in edges)
    when = np.full((rows, len(drivers)), math.inf)
    opens = np.ones((rows, len(drivers)), dtype=np.int8)
    for d, (driver, times) in enumerate(zip(drivers, edges)):
        when[0, d] = 0.0
        when[1 : 1 + times.size, d] = times
        if driver.interrupter is not None:
            after = np.concatenate(([0.0], np.nextafter(times, math.inf)))
            opens[: after.size, d] = driver.interrupter.active(after)
    return when, opens


def _reach(machines, streamers):
    """Longest channel any design's burst can grow: its equilibrium at the voltage ceiling.

    ``REACH`` where a design has no burst to bound.
    """
    lengths = [
        s.equilibrium(m.voltage_ceiling) for m, s in zip(machines, streamers or ())
    ]
    longest = max(lengths, default=REACH)
    return longest if math.isfinite(longest) else REACH


def pack(machines, dtype=np.float64, load=None, streamers=None, reach=None):
    """Batch constants of ``machines``, each stepped at its own :attr:`Machine.step`.

    ``load`` exists only to be refused: a top-node injection is an arbitrary
    Python callable and has no place in the kernel. Designs
    of disagreeing shape and inexact propagators are refused too.

    ``streamers`` gives each design a scalar channel model. Its propagators are built
    here at every level up to a length of ``reach`` metres, which a run may not pass;
    left out it is the most the designs' own bursts can grow, :func:`_reach`.
    """
    if load is not None:
        raise ValueError(
            "the batched stepper carries no top-node load callback; use "
            "thirdlight.solver.simulate for one"
        )
    machines = list(machines)
    if not machines:
        raise ValueError("pack needs at least one machine")
    _reject(machines)
    if not all(isinstance(s, Streamer) for s in streamers or ()):
        raise ValueError("the batched stepper carries the scalar channel model only")
    reach = _reach(machines, streamers) if reach is None else reach
    levels = _levels(streamers, reach, len(machines))
    if streamers is not None:
        streamers = list(streamers)
        machines = [
            replace(m, network=with_streamer(m.network, s.resistance, c))
            for m, s, c in zip(machines, streamers, levels[0], strict=True)
        ]
    lam, basis, inverse, inverse_b = _eigen(machines, levels)
    channel, stress = _channel(streamers, len(machines))
    nets = [m.network for m in machines]
    lam_re, lam_im = _split(lam, dtype)
    basis_re, basis_im = _split(basis, dtype)
    inv_re, inv_im = _split(inverse, dtype)
    inj_re, inj_im = _split(inverse_b, dtype)
    return Packed(
        lam_re=lam_re,
        lam_im=lam_im,
        basis_re=basis_re,
        basis_im=basis_im,
        inverse_re=inv_re,
        inverse_im=inv_im,
        inject_re=inj_re,
        inject_im=inj_im,
        a0=_stack([net.a[:, 0, :] for net in nets], dtype),
        b0=_stack([net.b[:, 0, :] for net in nets], dtype),
        resist=_stack([net.resistances for net in nets], dtype),
        rows=_stack(
            [[[net.index(g, s) for s in _SIGNS] for g in _GATES] for net in nets],
            np.int8,
        ),
        offsets=_stack(
            [[[net.offset(g, s) for s in _SIGNS] for g in _GATES] for net in nets],
            dtype,
        ),
        drive=_stack([_drive(m, dtype) for m in machines], dtype),
        series=np.asarray(SERIES, dtype),
        size=nets[0].size,
        loops=nets[0].loops,
        inputs=nets[0].b.shape[-1],
        designs=len(machines),
        reservoir=bool(nets[0].bus.reservoir),
        drivers=tuple(m.driver for m in machines),
        networks=tuple(nets),
        levels=levels,
        channel=channel,
        stress=np.ascontiguousarray(stress, dtype=dtype),
        arcs=streamers is not None,
    )


@source
def _supply(t, burst_start, bus, initial, final, rise, ramped):
    """Supply voltage at ``t``, from the ramp measured since the burst start."""
    if not ramped:
        return bus
    if rise <= 0.0:
        return final
    return initial + (final - initial) * fmin(fmax((t - burst_start) / rise, 0.0), 1.0)


@source
def _fire(t, gate, count, t0, g0, t1, g1):
    """Apply every queued gate transition due at or before ``t``."""
    while count > 0 and t0 <= t:
        gate = g0
        count -= 1
        t0, g0 = t1, g1
    return gate, count, t0, g0, t1, g1


@source
def _queue(t, sign, gate, count, t0, g0, t1, g1, delay, dead):
    """Queue a comparator crossing to ``sign``, superseding any stale command.

    A crossing to the command already given or already queued is ignored;
    otherwise the queue is cleared, and a dead time inserts a zero ahead of it.
    """
    target = 1 if sign > 0.0 else -1
    last = gate
    if count == 2:
        last = g1
    elif count == 1:
        last = g0
    if target == last:
        return count, t0, g0, t1, g1
    if target == gate:
        return 0, t0, g0, t1, g1
    due = t + delay
    if gate != 0 and dead > 0.0:
        return 2, due, 0, due + dead, target
    return 1, due, target, math.inf, 0


@source
def _level(length, minimum, tolerance):
    """Quantised channel level, as :meth:`Streamer.level`."""
    if length <= minimum:
        return 0
    return int(math.floor(math.log(length / minimum) / math.log1p(tolerance) + 0.5))


@source
def _breaks(stress, x, loops, d):
    """Whether the electrode's surface field reaches Peek's threshold anywhere."""
    for ring in range(stress.shape[0]):
        field = 0.0
        for m in range(stress.shape[1]):
            field += stress[ring, m, d] * x[loops + 1 + m, d]
        if abs(field) >= 1.0:
            return True
    return False


@source
def _branch(drop, rise, span, ohmic, capacitance):
    """Energy the channel resistance takes over one interval, J.

    ``drop`` is the voltage across it at the start and ``rise`` the change of top
    voltage, as :func:`~thirdlight.thermal.ledger.branch_energies`.
    """
    if span <= 0.0:
        return 0.0
    tau = ohmic * capacitance
    steady = rise / span * tau
    transient = drop - steady
    return (
        steady * steady * span
        - 2.0 * steady * transient * tau * math.expm1(-span / tau)
        - 0.5 * transient * transient * tau * math.expm1(-2.0 * span / tau)
    ) / ohmic


@source
def _sense_rate(held, current, burden, hold, bleed, ratio, saturation, knee, loop):
    """Rate the limiter's hold capacitor charges at, as ``Limiter.charge`` less its bleed."""
    reach = burden * abs(current) / ratio - held + saturation * loop
    omega = wright_omega(reach / knee + math.log(saturation * loop / knee))
    return (fmax(knee / loop * omega - saturation, 0.0) - held / bleed) / hold


@source
def _conduction(a0, b0, rows, offsets, x, u, gate, size, inputs, d):
    """Polarity a blocked bridge starts to conduct with, or 0 while it stays blocked.

    Each candidate sign fixes the conducting devices and hence the loop equation,
    and is admissible when the resulting di_p/dt agrees with it.
    """
    for si in (2, 0):
        sign = 1.0 if si == 2 else -1.0
        r = rows[gate + 1, si, d]
        u[0, d] = offsets[gate + 1, si, d]
        rate = 0.0
        for j in range(size):
            rate += a0[r, j, d] * x[j, d]
        for j in range(inputs):
            rate += b0[r, j, d] * u[j, d]
        if rate * sign > 0.0:
            return sign
    return 0.0


@source
def _step_design(  # pylint: disable=too-many-branches,too-many-statements
    lam_re,
    lam_im,
    basis_re,
    basis_im,
    inverse_re,
    inverse_im,
    inject_re,
    inject_im,
    a0,
    b0,
    resist,
    rows,
    offsets,
    drive,
    sigma,
    series,
    edges,
    opens,
    levels,
    channel,
    stress,
    ends,
    size,
    loops,
    inputs,
    states,
    reservoir,
    arcs,
    work,
    u,
    totals,
    steps,
    state,
    lengths,
    tape,
    d,
):
    """Step design ``d`` until its own end time, accumulating its observables.

    Mirrors :func:`~thirdlight.solver.stepping.simulate` without the grown channel or
    the load injection: every temporary is a column of the
    caller's ``work``, and the observables are integrated in flight with each
    interval closed under the weights of the sample that opened it. ``state``
    and ``lengths`` hold the design's state on entry and on return. A channel past the
    last level packed ends the run with a negative step count. ``tape`` takes the
    samples a :class:`~thirdlight.solver.stepping.Result` is made of, as far as it has
    room for them.

    The driver scalars are read out in double whatever the batch is packed in:
    they set the clock, and a float32 time base would not resolve a step.
    """
    x, prev = work[0], work[1]
    y_re, y_im, ub_re, ub_im = work[2], work[3], work[4], work[5]
    w_re, w_im, out_re, out_im, lead = work[6], work[7], work[8], work[9], work[10]
    step, gain, tau = float(drive[STEP, d]), float(drive[GAIN, d]), float(drive[TAU, d])
    delay, dead = float(drive[DELAY, d]), float(drive[DEAD, d])
    bus, rise = float(drive[BUS, d]), float(drive[RISE, d])
    initial, final = float(drive[INITIAL, d]), float(drive[FINAL, d])
    ramped, limited = drive[RAMPED, d] != 0.0, drive[LIMITED, d] != 0.0
    threshold, blanking = float(drive[THRESHOLD, d]), float(drive[BLANKING, d])
    burden, hold = float(drive[BURDEN, d]), float(drive[HOLD, d])
    bleed, ratio = float(drive[BLEED, d]), float(drive[RATIO, d])
    leak, knee = float(drive[SATURATION, d]), float(drive[KNEE, d])
    loop = float(drive[LOOP, d])
    for i in range(size):
        x[i, d] = state[i, d]
    enabled, tripped, burst_start, edge = opens[0, d] != 0, False, 0.0, 1
    gate, count, t0, g0, t1, g1 = int(enabled), 0, math.inf, 0, math.inf, 0
    sense, peak_sense, trip = 0.0, 0.0, math.nan
    duration, length, level, peak_length = ends[d], lengths[d], 0, 0.0
    growth, gradient, cooling = (
        channel[GROWTH, d],
        channel[GRADIENT, d],
        channel[COOLING, d],
    )
    ohmic, minimum, tolerance = (
        channel[OHMIC, d],
        channel[MINIMUM, d],
        channel[TOLERANCE, d],
    )
    tip, top_l, drop_s = size - 1, 0.0, 0.0
    if arcs:
        level = _level(length, minimum, tolerance)
    sign_i, sign_fb, t = 0.0, 0.0, 0.0
    peak_i, peak_v, drawn, lost, shed, taken = 0.0, 0.0, 0.0, 0.0, 0.0, 0
    sampled = False
    left, drop_l, swing_l, switch_l = 0.0, 0.0, 0.0, 0
    while True:
        gate, count, t0, g0, t1, g1 = _fire(t, gate, count, t0, g0, t1, g1)
        while edge < edges.shape[0] and edges[edge, d] <= t:
            count, tripped = 0, False
            enabled = opens[edge, d] != 0
            gate = int(enabled)
            if enabled:
                burst_start = t
            edge += 1
        due = edges[edge, d] if edge < edges.shape[0] else math.inf
        held = level
        if arcs:
            level = _level(length, minimum, tolerance)
            if level >= levels.shape[0]:
                taken = -1
                break
        if level != held:
            before, after = levels[held, d], levels[level, d]
            stored = 0.5 * before * x[tip, d] ** 2
            if after > before:
                x[tip, d] *= before / after
            shed += stored - 0.5 * after * x[tip, d] ** 2
        supply = _supply(t, burst_start, bus, initial, final, rise, ramped)
        u[0, d], u[1, d], u[2, d] = 0.0, 0.0, supply
        if sign_i == 0.0:
            sign_i = _conduction(a0, b0, rows, offsets, x, u, gate, size, inputs, d)
        si = int(sign_i) + 1
        switch = int(rows[gate + 1, si, d])
        eigen = level * states + switch
        u[0, d] = offsets[gate + 1, si, d]
        current = x[0, d]
        top = 0.0
        for i in range(loops + 1, 2 * loops):
            top += x[i, d]
        peak_i = fmax(peak_i, abs(current))
        peak_v = fmax(peak_v, abs(top))
        if sampled:
            width = t - left
            mean = 0.5 * (prev[0, d] + current)
            drawn += swing_l * mean * width
            lost -= drop_l * mean * width
            for k in range(loops):
                lost += (
                    resist[switch_l, k, d]
                    * 0.5
                    * (prev[k, d] * prev[k, d] + x[k, d] * x[k, d])
                    * width
                )
            if arcs:
                lost += _branch(drop_s, top - top_l, width, ohmic, levels[held, d])
            taken += 1
        if taken < tape.shape[1]:
            tape[TIME, taken, d], tape[GATE, taken, d] = t, gate
            tape[SWITCH, taken, d], tape[LEVEL, taken, d] = switch, level
            tape[OFFSET, taken, d], tape[SUPPLY, taken, d] = u[0, d], supply
            tape[LENGTH, taken, d], tape[SHED, taken, d] = length, shed
            tape[SENSE, taken, d] = sense
            for i in range(size):
                tape[TAPE + i, taken, d] = x[i, d]
        peak_length = fmax(peak_length, length)
        top_l, drop_s = top, top - x[tip, d]
        for i in range(size):
            prev[i, d] = x[i, d]
        sampled, left, drop_l, switch_l = True, t, u[0, d], switch
        swing_l = sigma[switch] * gain * (x[2 * loops, d] if reservoir else supply)
        if t >= duration:
            break
        limit = fmin(fmin(t + step, duration), due)
        if count > 0:
            limit = fmin(limit, t0)
        span = fmin(limit - t, step)
        if span <= 0.0:
            t = nextafter(t, math.inf)
            continue
        modal(inverse_re[eigen], inverse_im[eigen], x, y_re, y_im, size, d)
        inject(inject_re[eigen], inject_im[eigen], u, ub_re, ub_im, size, inputs, d)
        offset = 0.0
        for j in range(inputs):
            offset += b0[switch, j, d] * u[j, d]
        offset *= tau
        start = offset
        for i in range(size):
            lead[i, d] = tau * a0[switch, i, d] + (1.0 if i == 0 else 0.0)
            start += lead[i, d] * x[i, d]
        row(basis_re[eigen], basis_im[eigen], lead, w_re, w_im, size, d)
        tol = span * _XTOL
        hit_i = math.inf
        if sign_i != 0.0:
            hit_i = bisect(
                lam_re[eigen],
                lam_im[eigen],
                basis_re[eigen, 0],
                basis_im[eigen, 0],
                y_re,
                y_im,
                ub_re,
                ub_im,
                0.0,
                span,
                sign_i,
                current,
                tol,
                series,
                size,
                d,
            )
        if sign_fb != 0.0:
            hit_fb = bisect(
                lam_re[eigen],
                lam_im[eigen],
                w_re,
                w_im,
                y_re,
                y_im,
                ub_re,
                ub_im,
                offset,
                span,
                sign_fb,
                start,
                tol,
                series,
                size,
                d,
            )
            if hit_fb < fmin(span, hit_i):
                sign_fb = -sign_fb
                if enabled and tripped and sign_fb < 0.0:
                    enabled = False
                    count, t0, g0 = 1, t + hit_fb + delay, 0
                elif enabled:
                    count, t0, g0, t1, g1 = _queue(
                        t + hit_fb, sign_fb, gate, count, t0, g0, t1, g1, delay, dead
                    )
                if count > 0:
                    span = fmin(span, t0 - t)
        first = fmin(span, hit_i)
        if first > 0.0:
            advance(
                lam_re[eigen],
                lam_im[eigen],
                y_re,
                y_im,
                ub_re,
                ub_im,
                first,
                series,
                out_re,
                out_im,
                size,
                d,
            )
            restore(basis_re[eigen], basis_im[eigen], out_re, out_im, x, size, d)
        t += first
        if arcs and (length > 0.0 or _breaks(stress, x, loops, d)):
            length = extended(length, abs(top), growth, gradient, cooling, first)
        if limited:
            args = burden, hold, bleed, ratio, leak, knee, loop
            middle = sense + 0.5 * first * _sense_rate(sense, current, *args)
            mean = 0.5 * (current + x[0, d])
            sense += first * _sense_rate(middle, mean, *args)
            peak_sense = fmax(peak_sense, sense)
            if sense >= threshold and math.isnan(trip):
                trip = t
            if sense >= threshold and enabled:
                tripped = True
                if t - burst_start < blanking:
                    count, enabled, gate = 0, False, 0
        if first == hit_i:
            sign_i = 0.0
            x[0, d] = 0.0
        elif sign_fb == 0.0:
            value = offset
            for i in range(size):
                value += lead[i, d] * x[i, d]
            sign_fb = 0.0 if value == 0.0 else math.copysign(1.0, value)
    totals[0, d], totals[1, d] = peak_i, peak_v
    totals[2, d], totals[3, d] = drawn, lost + shed
    totals[4, d], totals[5, d], totals[6, d] = peak_sense, trip, peak_length
    lengths[d] = length
    steps[d] = taken
    for i in range(size):
        state[i, d] = x[i, d]


_STEP = Kernel(
    _step_design,
    wide=("edges", "levels", "channel", "ends", "totals", "state", "lengths", "tape"),
)


def _results(packed, tape, steps):
    """The recorded histories, each as :func:`simulate` returns its own."""
    out = []
    for d, (network, taken) in enumerate(zip(packed.networks, steps)):
        rows = tape[:, : taken + 1, d]
        level = rows[LEVEL].astype(int)
        out.append(
            stepping.Result(
                t=rows[TIME].copy(),
                x=rows[TAPE:].T.copy(),
                gate=rows[GATE].astype(np.int8),
                state=rows[SWITCH].astype(np.int8),
                u=np.stack([rows[OFFSET], np.zeros(taken + 1), rows[SUPPLY]], axis=1),
                network=network,
                length=rows[LENGTH].copy(),
                channel=packed.levels[level, d] * packed.arcs,
                loss=rows[SHED].copy(),
                resistance=np.full(taken + 1, packed.channel[OHMIC, d]),
                channel_state=float(rows[LENGTH, -1]) if packed.arcs else None,
                sense=rows[SENSE].copy(),
            )
        )
    return out


def run(
    packed, duration, x0=None, length0=0.0, record=False
):  # pylint: disable=too-many-locals
    """Step every design of ``packed`` for ``duration`` seconds, on the active backend.

    ``duration`` is one time or one per design. ``x0`` and ``length0`` are the state and
    spark length each design starts from, as :attr:`Batched.state` and
    :attr:`Batched.length` hold them, so a run can follow on from another. ``x0`` may
    leave off the channel's own row. ``record`` keeps the history of every design as
    :attr:`Batched.results`, for which the batch is stepped twice, the first time to
    count the samples. The scratch is allocated once for the batch and
    indexed by design, so the kernel itself allocates nothing.
    """
    designs = packed.designs
    ends = np.array(np.broadcast_to(duration, designs), dtype=float)
    constants = (
        packed.lam_re,
        packed.lam_im,
        packed.basis_re,
        packed.basis_im,
        packed.inverse_re,
        packed.inverse_im,
        packed.inject_re,
        packed.inject_im,
        packed.a0,
        packed.b0,
        packed.resist,
        packed.rows,
        packed.offsets,
        packed.drive,
        POLARITY.astype(packed.dtype),
        packed.series,
        *_schedule(packed.drivers, ends),
        packed.levels,
        packed.channel,
        packed.stress,
        ends,
        packed.size,
        packed.loops,
        packed.inputs,
        len(POLARITY),
        packed.reservoir,
        packed.arcs,
    )
    ctx = backend.context(packed.dtype)
    xp = ctx.xp
    work = xp.zeros((_WORK, packed.size, designs), packed.dtype)
    inputs = xp.zeros((packed.inputs, designs), packed.dtype)
    totals = xp.zeros((7, designs))
    start = np.zeros((packed.size, designs))
    if x0 is not None:
        start[: len(x0)] = x0
    steps = xp.zeros(designs, np.int64)
    resident = [
        ctx.asarray(a, a.dtype) if isinstance(a, np.ndarray) else a for a in constants
    ]
    samples = 0
    for _ in range(1 + record):
        state = ctx.asarray(start.copy(), np.float64)
        lengths = ctx.asarray(np.array(np.broadcast_to(length0, designs)), np.float64)
        tape = xp.zeros((TAPE + packed.size, samples, designs))
        outputs = work, inputs, totals, steps, state, lengths, tape
        ctx.launch(_STEP, designs, *resident, *outputs)
        taken = ctx.host(steps)
        passed = np.flatnonzero(taken < 0)
        if passed.size:
            raise ValueError(
                f"the sparks of designs {passed.tolist()} outgrew the reach they were "
                "packed for"
            )
        samples = int(taken.max()) + 1
    totals, state, tape = ctx.host(totals), ctx.host(state), ctx.host(tape)
    return Batched(
        peak_current=totals[0],
        peak_voltage=totals[1],
        input_energy=totals[2],
        dissipation=totals[3],
        peak_sense=totals[4],
        trip=totals[5],
        peak_length=totals[6],
        steps=taken,
        state=state,
        length=ctx.host(lengths),
        results=_results(packed, tape, taken) if record else None,
    )
