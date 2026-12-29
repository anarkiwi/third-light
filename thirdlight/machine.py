"""A complete machine: coil geometry, primary tank, bridge and driver.

The YAML schema of :mod:`thirdlight.geometry` extended with ``tank``, ``bridge``
and ``driver`` sections. Loading resolves the two quantities that are naturally
given against the resonance -- the tuned tank capacitance and the phase lead in
degrees -- so a :class:`Machine` carries a built state space, ready to run.
"""

import math
from dataclasses import dataclass, replace

import numpy as np
import yaml

from thirdlight import secondary
from thirdlight.circuit import (
    Bridge,
    Bus,
    Mains,
    Network,
    Switch,
    Tank,
    from_modes,
    tune,
)
from thirdlight.control import Driver, Interrupter, Limiter, Melody, PhaseLead, Ramp
from thirdlight.discharge import (
    ArcChannel,
    Streamer,
    TreeChannel,
    breakout,
    calibration,
)
from thirdlight.em import inductance, losses
from thirdlight.geometry import Design
from thirdlight.solver.stepping import simulate
from thirdlight.thermal import Stack, equilibrium

STEPS_PER_CYCLE = 256


def _bridge(spec):
    """Bridge from a mapping of two device mappings, and each device's Zth beside it."""
    spec = dict(spec)
    devices = {kind: dict(spec.pop(kind)) for kind in ("igbt", "diode")}
    zth = {kind: device.pop("zth", None) for kind, device in devices.items()}
    bridge = Bridge(
        igbt=Switch.from_dict(devices["igbt"]),
        diode=Switch.from_dict(devices["diode"]),
        **spec,
    )
    return bridge, zth


def _driver(spec, frequency):
    """Driver from a mapping, with the phase lead given in degrees at ``frequency``."""
    spec = dict(spec)
    lead = PhaseLead.from_angle(spec.pop("lead_angle", 0.0), frequency)
    gating = spec.pop("interrupter", None)
    if gating is not None:
        gating = dict(gating)
        notes = gating.pop("notes", None)
        gating = (
            Interrupter(**gating)
            if notes is None
            else Melody(notes=tuple(map(tuple, notes)), **gating)
        )
    ramp = spec.pop("ramp", None)
    limiter = spec.pop("limiter", None)
    return Driver(
        lead=lead,
        interrupter=gating,
        ramp=None if ramp is None else Ramp(**ramp),
        limiter=None if limiter is None else Limiter(**limiter),
        **spec,
    )


def _tank(spec, winding, primary, frequency):
    """Tank of a ``tank`` mapping, its leads and its defaults resolved.

    ``leads`` add their inductance to ``wiring``. A loop given no
    ``resistance`` takes the winding's and the leads' own at ``frequency`` and
    the capacitor's ESR, which is what the geometry accounts for and no more.
    """
    spec = dict(spec)
    leads = spec.pop("leads", None)
    leads = None if leads is None else losses.Leads(**leads)
    if leads is not None:
        spec["wiring"] = spec.get("wiring", 0.0) + leads.inductance
    ratio = spec.pop("tune", None)
    if ratio is not None:
        loop = primary + spec.get("wiring", 0.0)
        spec["capacitance"] = tune(loop, frequency, ratio)
    if "resistance" not in spec:
        esr = losses.capacitor_esr(
            spec["capacitance"], frequency, spec.get("dissipation_factor", 0.0)
        )
        run = 0.0 if leads is None else leads.resistance(frequency)
        spec["resistance"] = losses.primary_resistance(winding, frequency) + run + esr
    return Tank(**spec)


@dataclass(frozen=True)
class Machine:  # pylint: disable=too-many-instance-attributes
    """A coil and its drive electronics, with the state space they form."""

    design: Design
    tank: Tank
    bridge: Bridge
    bus: Bus
    driver: Driver
    network: Network
    ladder: secondary.Ladder
    eigen: secondary.Modes
    thermal: Stack = Stack()
    mains: Mains | None = None

    def networked(self, bus=None, **loss):
        """This machine on another bus, or with its winding loss re-evaluated.

        ``loss`` goes to :func:`~thirdlight.em.losses.quality_factor`, a winding
        ``temperature`` for one. The eigen-solve, the coupling and the primary
        inductance are the geometry's and are read back off the network carried,
        so a rebuild costs one resistance sweep and the assembly.
        """
        net = self.network
        primary = float(net.inductances[0, 0]) - self.tank.wiring
        bus = self.bus if bus is None else bus
        network = from_modes(
            self.eigen,
            net.inductances[0, 1:] / np.sqrt(primary * self.eigen.l_m),
            losses.quality_factor(self.design, self.eigen, **loss),
            primary,
            self.tank,
            self.bridge,
            bus,
            net.loss_tangent,
        )
        return replace(self, bus=bus, network=network)

    def draw(self, streamer=None, mains=None, **kwargs):
        """What the settled machine draws from the wall; see :func:`calibration.mains_draw`."""
        return calibration.mains_draw(self, streamer, mains or self.mains, **kwargs)

    def breakout(self, **air):
        """Breakout functional of the top-node electrode; see :mod:`thirdlight.discharge`."""
        return breakout.from_modes(self.design, self.ladder, self.eigen, **air)

    @property
    def frequency(self):
        """Driven resonance, the first secondary mode, Hz."""
        return float(self.network.frequencies[0])

    @property
    def voltage_ceiling(self):
        """Top voltage no burst from rest can pass, V; infinite with none to end it.

        The bridge puts in at most g V |i_p| and the primary current holds at
        least L_s i_p^2 / 2, L_s its leakage inductance, so the stored energy is
        under (g V T)^2 / 2 L_s after an on time T. All of it on the modes'
        capacitances in phase is sqrt(2 E sum 1 / c_m) at the top.
        """
        gate = self.driver.interrupter
        if gate is None:
            return math.inf
        ramp = self.driver.ramp
        bus = self.driver.bus if ramp is None else max(ramp.initial, ramp.final)
        leakage = 1.0 / np.linalg.inv(self.network.inductances)[0, 0]
        energy = (self.network.bridge.gain * bus * gate.on_time) ** 2 / (2.0 * leakage)
        return math.sqrt(2.0 * energy * np.sum(1.0 / self.network.capacitances[1:]))

    @property
    def step(self):
        """Nominal integration step, a fixed fraction of the driven period."""
        return 1.0 / (STEPS_PER_CYCLE * self.frequency)

    def temperatures(self, streamer=None, **kwargs):
        """Settled junction, coil and tank temperatures; see :mod:`thirdlight.thermal`."""
        return equilibrium(self, streamer, **kwargs)

    def _air_breakout(self, kwargs):
        """Breakout under the air conditions ``kwargs`` names, which it gives up."""
        air = {k: kwargs.pop(k) for k in ("density", "surface") if k in kwargs}
        return self.breakout(**air)

    def streamer(self, **kwargs):
        """Lumped streamer load for this machine, breaking out at the driven frequency.

        Keyword arguments override the calibrated constants of
        :class:`~thirdlight.discharge.Streamer`; those naming air conditions go
        to :meth:`breakout`.
        """
        onset = self._air_breakout(kwargs)
        return Streamer(breakout=onset, frequency=self.frequency, **kwargs)

    def arc(self, **kwargs):
        """Channel load whose conductance follows the arc law, for this machine.

        Keyword arguments override the constants of
        :class:`~thirdlight.discharge.ArcChannel`, and air conditions go as
        :meth:`streamer`'s do.
        """
        onset = self._air_breakout(kwargs)
        return ArcChannel(breakout=onset, frequency=self.frequency, **kwargs)

    def channel(self, growth, **kwargs):
        """Tree-backed channel model for this machine; see :mod:`thirdlight.discharge.channel`.

        Keyword arguments go to :class:`~thirdlight.discharge.TreeChannel`; those
        naming air conditions go to :meth:`breakout`.
        """
        onset = self._air_breakout(kwargs)
        return TreeChannel.from_design(
            self.design, onset, self.frequency, growth, **kwargs
        )

    def run(
        self,
        duration,
        step=None,
        load=None,
        x0=None,
        streamer=None,
        length0=0.0,
        rng=None,
    ):
        """Simulate ``duration`` seconds, defaulting to :attr:`step`."""
        return simulate(
            self.network,
            self.driver,
            duration,
            step or self.step,
            load,
            x0,
            streamer,
            length0,
            rng,
        )

    @classmethod
    def from_dict(cls, spec):
        """Build from a plain mapping; keys outside the drive sections are geometry."""
        spec = dict(spec)
        modes = spec.pop("modes", 2)
        tank = dict(spec.pop("tank"))
        bus = Bus(**spec.pop("bus", {}))
        mains = spec.pop("mains", None)
        bridge, zth = _bridge(spec.pop("bridge"))
        thermal = Stack.from_dict(spec.pop("thermal", {}), **zth)
        driver = spec.pop("driver", {})
        design = Design.from_dict(spec)
        rungs = secondary.ladder(design)
        eigen = secondary.eigenmodes(rungs, modes)
        primary = float(inductance.inductance_matrix(design.primary_rings()).sum())
        tank = _tank(tank, design.primary, primary, eigen.f[0])
        return cls(
            design=design,
            ladder=rungs,
            eigen=eigen,
            tank=tank,
            bridge=bridge,
            bus=bus,
            mains=None if mains is None else Mains(**mains),
            thermal=thermal,
            driver=_driver(driver, eigen.f[0]),
            network=from_modes(
                eigen,
                secondary.coupling(design, eigen),
                losses.quality_factor(design, eigen),
                primary,
                tank,
                bridge,
                bus,
                losses.former_loss(design, rungs, eigen),
            ),
        )

    @classmethod
    def from_yaml(cls, path):
        """Load a machine from the YAML schema in ``docs/schema.md``."""
        with open(path, "r", encoding="utf-8") as handle:
            return cls.from_dict(yaml.safe_load(handle))
