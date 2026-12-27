"""Piecewise-linear state space of the primary tank driving M secondary modes.

State x = [i_p, i_1 .. i_M, v_Cp, v_1 .. v_M], and v_bus last when the bus is a
reservoir rather than stiff; input u = [drop, i_load, v_supply]. The equations and
the sign conventions are §3.2 of docs/design.md.
"""

import math
from dataclasses import dataclass, replace

import numpy as np

from thirdlight import secondary
from thirdlight.circuit.devices import DIODE, IGBT, OPEN, STATES, Bridge, index
from thirdlight.em import inductance, losses


@dataclass(frozen=True)
class Tank:
    """Primary tank: series capacitance, loop resistance, and inductance override.

    ``resistance`` is the whole primary loop, the capacitor's ESR included. A
    ``dissipation_factor`` does not add to it: it says how much of it the
    capacitor is, so the loss ledger can report the two apart. ``wiring`` is the
    inductance of the leads, in series with the primary but not coupled to the
    secondary.
    """

    capacitance: float
    resistance: float = 0.0
    inductance: float | None = None
    dissipation_factor: float = 0.0
    wiring: float = 0.0

    def esr(self, frequency):
        """Capacitor ESR at ``frequency``, DF/(omega C), part of :attr:`resistance`.

        Capped at the loop resistance it is a share of, so a factor inconsistent
        with the loop given cannot make the rest of the loop negative.
        """
        if self.dissipation_factor <= 0.0:
            return 0.0
        return min(
            losses.capacitor_esr(self.capacitance, frequency, self.dissipation_factor),
            self.resistance,
        )


@dataclass(frozen=True)
class Bus:
    """DC bus feeding the bridge: stiff by default, or a reservoir that sags.

    A ``capacitance`` makes v_bus a state charged from the supply through
    ``resistance``, the rectifier and mains impedance, which must then be
    positive; the supply voltage itself, ripple and all, stays an input.
    """

    capacitance: float | None = None
    resistance: float = 0.0

    def recharged(self, voltage, supply, gap):
        """Reservoir voltage after ``gap`` seconds of charging undisturbed from ``supply``."""
        decay = math.exp(-gap / (self.resistance * self.capacitance))
        return supply + (voltage - supply) * decay

    def __post_init__(self):
        if self.capacitance is not None and self.resistance <= 0.0:
            raise ValueError("a bus reservoir needs a positive supply resistance")

    @property
    def reservoir(self):
        """Whether the bus carries a state of its own."""
        return self.capacitance is not None


@dataclass(frozen=True)
class Network:  # pylint: disable=too-many-instance-attributes
    """Piecewise-linear state space of the primary tank, M secondary modes and the bus."""

    a: np.ndarray
    b: np.ndarray
    modes: int
    inductances: np.ndarray
    capacitances: np.ndarray
    frequencies: np.ndarray
    bridge: Bridge
    bus: Bus
    streamer: tuple | None = None
    esr: float = 0.0
    loss_tangent: float = 0.0

    @property
    def size(self):
        """State dimension, 2 (M + 1) and one more for a bus reservoir."""
        return self.a.shape[-1]

    @property
    def loops(self):
        """Number of current loops, the primary and each mode."""
        return self.modes + 1

    @property
    def resistances(self):
        """Loop resistance of each bridge state, shape (5, M + 1).

        Recovered as diag(-L A_ii) from the current block, so it always reports
        the resistance the state matrices actually carry.
        """
        return -np.diagonal(
            self.inductances @ self.a[:, : self.loops, : self.loops], axis1=-2, axis2=-1
        )

    @property
    def dielectric(self):
        """Per-mode series resistance the former's loss tangent adds, ohm.

        It is already inside :attr:`resistances`; the ledger separates it out.
        """
        return _dielectric_resistance(
            self.capacitances[1:], self.frequencies, self.loss_tangent
        )

    def currents(self, x):
        """Current part of the state, [i_p, i_1 .. i_M]."""
        return np.asarray(x)[..., : self.loops]

    def voltages(self, x):
        """Capacitor-voltage part of the state, [v_Cp, v_1 .. v_M]."""
        return np.asarray(x)[..., self.loops : 2 * self.loops]

    def primary_current(self, x):
        """Primary tank current i_p."""
        return np.asarray(x)[..., 0]

    def top_voltage(self, x):
        """Top-node potential, the sum of the modal voltages."""
        return np.asarray(x)[..., self.loops + 1 : 2 * self.loops].sum(axis=-1)

    def bus_voltage(self, x, supply):
        """Bus voltage: the reservoir state if there is one, else the supply itself."""
        return np.asarray(x)[..., 2 * self.loops] if self.bus.reservoir else supply

    def streamer_voltage(self, x):
        """Voltage on the streamer channel capacitance, zero without a streamer."""
        if self.streamer is None:
            return np.zeros(np.shape(x)[:-1])
        return np.asarray(x)[..., -1]

    def streamer_current(self, x):
        """Current drawn from the top node by the streamer branch, A."""
        if self.streamer is None:
            return np.zeros(np.shape(x)[:-1])
        return (self.top_voltage(x) - self.streamer_voltage(x)) / self.streamer[0]

    def energy(self, x):
        """Stored energy (1/2) i L i + (1/2) sum_j C_j v_j^2, the bus excluded.

        The streamer's channel capacitance is included where there is one, so the
        ledger closes against the branch's own dissipation.
        """
        i, v = self.currents(x), self.voltages(x)
        magnetic = np.einsum("...i,ij,...j->...", i, self.inductances, i)
        stored = (self.capacitances * v * v).sum(axis=-1)
        if self.streamer is not None:
            stored = stored + self.streamer[1] * self.streamer_voltage(x) ** 2
        return 0.5 * (magnetic + stored)

    def state(self, gate, current):
        """Conduction state ``(kind, polarity sigma, current sign)``."""
        return self.bridge.state(gate, current)

    def index(self, gate, current):
        """Row of :attr:`a` and :attr:`b` for the present bridge state."""
        kind, sigma, _ = self.bridge.state(gate, current)
        return index(kind, sigma)

    def offset(self, gate, current):
        """Input u[0]: the constant part of the conduction drop, in volts."""
        return self.bridge.offset(gate, current)

    def drive(self, gate, current, v_bus):
        """Bridge output across the tank, less its differential resistance."""
        return self.bridge.drive(gate, current, v_bus)


def _dielectric_resistance(capacitances, frequencies, loss_tangent):
    """Series resistance equivalent to a parallel dielectric conductance, per mode.

    G = omega C tan d in parallel with C dissipates the same as G/(omega C)^2 in
    series with it at that frequency, which each mode is evaluated at.
    """
    reactance = 2.0 * math.pi * np.asarray(frequencies) * np.asarray(capacitances)
    return (
        losses.dielectric_conductance(capacitances, frequencies, loss_tangent)
        / reactance**2
    )


def _state_matrix(inverse, cinv, resistances):
    """Assemble [[-L^-1 R, -L^-1], [C^-1, 0]] for one loop-resistance vector."""
    return np.block(
        [
            [-inverse * resistances, -inverse],
            [np.diag(cinv), np.zeros_like(inverse)],
        ]
    )


def _border(core, drive, coupling, sigma, bus):
    """Extend one (A, B) pair with the bus, as a state or as a third input."""
    size = core.shape[0]
    b = np.zeros((size + bus.reservoir, 3))
    b[:size] = drive
    if not bus.reservoir:
        b[: size // 2, 2] = sigma * coupling
        return core, b
    rate = 1.0 / (bus.resistance * bus.capacitance)
    a = np.zeros((size + 1, size + 1))
    a[:size, :size] = core
    a[: size // 2, size] = sigma * coupling
    a[size, 0] = -sigma / bus.capacitance
    a[size, size] = -rate
    b[size, 2] = rate
    return a, b


def from_modes(
    modes,
    coupling,
    quality,
    primary_inductance,
    tank,
    bridge,
    bus=Bus(),
    loss_tangent=0.0,
):
    """State space from top-referred modal equivalents, a primary tank and a bus.

    ``modes`` supplies f_m, l_m and c_m, ``coupling`` the k_m to the primary and
    ``quality`` the unloaded modal Q, from which r_m = 2 pi f_m l_m / Q_m.
    ``tank.inductance`` overrides ``primary_inductance`` when it is not None, and
    ``tank.wiring`` adds to it without coupling to any mode.
    A ``loss_tangent`` is the former dielectric's, one for each mode or for
    all, effective at the modal capacitance, and damps each mode by the series
    resistance of :func:`_dielectric_resistance`.
    """
    count = len(modes)
    l_p = primary_inductance if tank.inductance is None else tank.inductance
    inductances = np.diag(np.concatenate(([l_p + tank.wiring], modes.l_m)))
    mutual = np.asarray(coupling) * np.sqrt(l_p * modes.l_m)
    inductances[0, 1:] = inductances[1:, 0] = mutual
    capacitances = np.concatenate(([tank.capacitance], modes.c_m))
    dielectric = _dielectric_resistance(modes.c_m, modes.f, loss_tangent)
    modal_r = 2.0 * math.pi * modes.f * modes.l_m / np.asarray(quality) + dielectric
    esr = tank.esr(float(modes.f[0]))
    inverse = np.linalg.inv(inductances)
    cinv = 1.0 / capacitances
    blocked = np.zeros_like(inverse)
    blocked[1:, 1:] = np.diag(1.0 / modes.l_m)
    drive = np.zeros((2 * (count + 1), 3))
    drive[: count + 1, 0] = inverse[:, 0]
    drive[count + 2 :, 1] = -cinv[1:]
    core = {
        kind: _state_matrix(
            inverse,
            cinv,
            np.concatenate(
                (
                    [tank.resistance + bridge.devices * bridge.conducting(kind).r],
                    modal_r,
                )
            ),
        )
        for kind in (IGBT, DIODE)
    }
    core[OPEN] = _state_matrix(
        blocked,
        np.concatenate(([0.0], cinv[1:])),
        np.concatenate(([0.0], modal_r)),
    )
    rows = [(OPEN, 0.0)] * STATES
    for kind in (IGBT, DIODE):
        for sigma in (1.0, -1.0):
            rows[index(kind, sigma)] = (kind, sigma)
    built = [
        _border(core[kind], drive, inverse[:, 0], sigma * bridge.gain, bus)
        for kind, sigma in rows
    ]
    return Network(
        a=np.stack([pair[0] for pair in built]),
        b=np.stack([pair[1] for pair in built]),
        modes=count,
        inductances=inductances,
        capacitances=capacitances,
        frequencies=np.asarray(modes.f),
        bridge=bridge,
        bus=bus,
        esr=esr,
        loss_tangent=loss_tangent,
    )


def from_design(design, tank, bridge, bus=Bus(), modes=2, **loss_kwargs):
    """State space of a design's primary tank and its lowest ``modes`` secondary modes."""
    rungs = secondary.ladder(design)
    eigen = secondary.eigenmodes(rungs, modes)
    return from_modes(
        eigen,
        secondary.coupling(design, eigen),
        losses.quality_factor(design, eigen, **loss_kwargs),
        float(inductance.inductance_matrix(design.primary_rings()).sum()),
        tank,
        bridge,
        bus,
        losses.former_loss(design, rungs, eigen),
    )


def _bordered(network):
    """State matrices of ``network`` with one more state, coupled to nothing yet."""
    size = network.a.shape[-1]
    a = np.zeros((len(network.a), size + 1, size + 1))
    a[:, :size, :size] = network.a
    b = np.zeros((len(network.b), size + 1, network.b.shape[-1]))
    b[:, :size] = network.b
    return a, b


def with_arc_end(network, resistance):
    """Network holding one end of an arc that joins its top node to a neighbour's.

    The channel's branch to ground is gone and its state stays, inert, so a run
    keeps one state vector. ``resistance`` is this tower's share of the arc,
    recorded with no capacitance; the arc itself is the joint's conductance.
    """
    a, b = _bordered(network)
    return replace(network, a=a, b=b, streamer=(resistance, 0.0))


def with_streamer(network, resistance, capacitance):
    """Network with a lumped streamer branch, R in series with C, on the top node.

    The branch is a state rather than a held current injection. Its time constant
    R C falls below the step as the channel shortens, so an injection would be
    both inaccurate and unstable there, and the damping it applies to the modes
    would depend on the step -- which is exactly the quantity a spark-length fit
    reads. As one more row of the piecewise-linear state space it is exact at any
    length, and C moves slowly enough that the propagators are rebuilt only when
    it has drifted a set fraction.

    A current out of the top node forces every mode identically, so the branch
    enters each modal row as -i_s / c_m with i_s = (sum_j v_j - v_s) / R.
    """
    size = network.a.shape[-1]
    rows = np.arange(network.loops + 1, 2 * network.loops)
    a, b = _bordered(network)
    gain = 1.0 / (resistance * network.capacitances[1:])
    a[:, rows[:, None], rows] -= gain[:, None]
    a[:, rows, size] += gain
    rate = 1.0 / (resistance * capacitance)
    a[:, size, rows] = rate
    a[:, size, size] = -rate
    return replace(network, a=a, b=b, streamer=(resistance, capacitance))


@dataclass(frozen=True)
class Joint:
    """Two networks joined at their top nodes by the pair's mutual capacitance.

    State and input are the towers' own laid end to end, and ``a`` and ``b``
    carry one leading axis per bridge. ``external`` is what the pairing adds to
    the two top nodes' capacitance, §3.8 of docs/design.md.
    """

    a: np.ndarray
    b: np.ndarray
    towers: tuple
    external: np.ndarray
    conductance: float = 0.0

    @property
    def size(self):
        """State dimension, the sum of the two towers'."""
        return self.a.shape[-1]

    def split(self, x):
        """Each tower's own part of the state."""
        cut = self.towers[0].size
        return np.asarray(x)[..., :cut], np.asarray(x)[..., cut:]

    def top_voltage(self, x):
        """Top-node potential of each tower, on a trailing axis, V."""
        tops = [net.top_voltage(part) for net, part in zip(self.towers, self.split(x))]
        return np.stack(tops, axis=-1)

    def between(self, tops):
        """Energy :attr:`external` stores at the two top potentials ``tops``, J."""
        return 0.5 * np.einsum("...i,ij,...j->...", tops, self.external, tops)

    def over(self, towers, conductance):
        """The same pairing over ``towers``, as where each has gained a channel branch.

        ``conductance`` is that between the two top nodes, an arc's, in S.
        """
        return _couple(tuple(towers), self.external, conductance)


def _couple(towers, external, conductance=0.0):
    """Joint of two networks whose top nodes share the capacitance ``external``.

    It draws i = E dV/dt from the two top nodes. A top-node current forces every
    mode alike, so each modal row gains -i / c_m, with dV/dt solved for. A
    tower's channel branch is on its own top node and enters dV/dt with its modes,
    as does the current ``conductance`` carries from one top node to the other.
    """
    first, second = towers
    cut, size, inputs = first.size, first.size + second.size, first.b.shape[-1]
    a = np.zeros((STATES, STATES, size, size))
    b = np.zeros((STATES, STATES, size, 2 * inputs))
    a[..., :cut, :cut] = first.a[:, None]
    a[..., cut:, cut:] = second.a[None]
    b[..., :cut, :inputs] = first.b[:, None]
    b[..., cut:, inputs:] = second.b[None]
    top, sink = np.zeros((2, size)), np.zeros((size, 2))
    for k, (net, start) in enumerate(zip(towers, (0, cut))):
        modal = slice(start + net.loops + 1, start + 2 * net.loops)
        top[k, modal] = 1.0
        sink[modal, k] = -1.0 / net.capacitances[1:]
    a += sink @ (conductance * np.array([[1.0, -1.0], [-1.0, 1.0]])) @ top
    stiffness = -top @ sink
    if np.linalg.eigvalsh(np.linalg.inv(stiffness) + external).min() <= 0.0:
        raise ValueError("the joined top nodes' stored energy is indefinite")
    current = external @ np.linalg.inv(np.eye(2) + stiffness @ external) @ top
    mix = np.eye(size) + sink @ current
    return Joint(
        a=mix @ a,
        b=mix @ b,
        towers=towers,
        external=external,
        conductance=conductance,
    )


def join(first, second, capacitance, conductance=0.0):
    """Joint state space of two networks whose top nodes share a Maxwell matrix.

    ``capacitance`` less the towers' own mode-1 c_m is the external branch
    :func:`_couple` puts on the two top nodes, §3.8 of docs/design.md, and
    ``conductance`` an arc from one top node to the other.
    """
    own = np.diag([net.capacitances[1] for net in (first, second)])
    external = np.asarray(capacitance, dtype=float) - own
    return _couple((first, second), external, conductance)


def tune(primary_inductance, frequency, ratio=1.0):
    """Series tank capacitance placing the primary resonance at ``ratio`` times ``frequency``."""
    return 1.0 / (primary_inductance * (2.0 * math.pi * ratio * frequency) ** 2)
