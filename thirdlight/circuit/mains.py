"""Mains and rectifier feeding the bus reservoir, and what the coil draws from the wall.

The bus capacitor is charged through ideal diodes and one series resistance
from v = sqrt(2) V sin(wt), by a bridge or as the two halves of a voltage
doubler, and discharged by a conductance and by the bursts, each an energy
taken at once. See docs/design.md 3.2b.
"""

import math
from dataclasses import dataclass

import numpy as np

from gateburner.kernels import host


@host
def _rectify(
    supply, reservoir, load, volts, joules, bus
):  # pylint: disable=too-many-locals
    """March the reservoir over the mains samples, and return each step's flows.

    ``supply`` is (source V, the half it charges, s) per step, ``reservoir``
    (F per half, source ohm, diode V) and ``load`` (S, bursts per second); a
    burst takes ``joules`` interpolated at ``volts``, the bus taken midway
    through it. A step conducts if the source held over it would put charge in.
    Rows of the result: charge drawn, heat in the source, bus voltage after
    the step and burst energy taken.
    """
    each, ohms, drop = reservoir
    conductance, rate = load
    halves = bus.shape[0]
    total = each / halves
    out = np.zeros((4, supply.shape[1]))
    due = 0.0
    for k in range(supply.shape[1]):
        source, half, dt = supply[0, k] - drop, int(supply[1, k]), supply[2, k]
        whole, held = bus.sum(), bus[half]
        bus -= whole * (1.0 - math.exp(-conductance * dt / total)) / halves
        pull = 1.0 / ohms + conductance
        settled = (source / ohms - conductance * (whole - held)) / pull
        decay = math.exp(-pull * dt / each)
        steady, fading = source - settled, settled - held
        lag = each * (1.0 - decay) / pull
        charge = (steady * dt + fading * lag) / ohms
        if charge > 0.0:
            bus[half] = settled + (held - settled) * decay
            out[0, k] = charge
            out[1, k] = (
                steady * steady * dt
                + 2.0 * steady * fading * lag
                + 0.5 * fading * fading * lag * (1.0 + decay)
            ) / ohms
        due += rate * dt
        if due >= 1.0:
            due -= 1.0
            whole = after = bus.sum()
            for _ in range(8):
                taken = np.interp(0.5 * (whole + after), volts, joules)
                after = math.sqrt(max(whole * whole - 2.0 * taken / total, 0.0))
            bus -= (whole - after) / halves
            out[3, k] = 0.5 * total * (whole * whole - after * after)
        out[2, k] = bus.sum()
    return out


@dataclass(frozen=True)
class Draw:
    """A stretch of mains cycles: the wall's voltage and current, and the bus.

    ``current`` is each step's mean, ``heat`` the source resistance's energy in
    it and ``taken`` the energy bursts took, all against ``t`` at the step ends.
    """

    t: np.ndarray
    voltage: np.ndarray
    current: np.ndarray
    bus: np.ndarray
    heat: np.ndarray
    taken: np.ndarray
    resistance: float

    @property
    def duration(self):
        """Length of the stretch, s."""
        return float(self.t[-1] - self.t[0] + self.t[1] - self.t[0])

    @property
    def power(self):
        """Real power from the wall, W."""
        step = self.t[1] - self.t[0]
        return float(np.sum(self.voltage * self.current) * step / self.duration)

    @property
    def rms_current(self):
        """Rms mains current, A, from the heat it leaves in the source resistance."""
        return math.sqrt(float(self.heat.sum()) / (self.resistance * self.duration))

    @property
    def rms_voltage(self):
        """Rms mains voltage, V."""
        return math.sqrt(float(np.mean(self.voltage**2)))

    @property
    def apparent_power(self):
        """Volt-amperes, the product of the rms voltage and current."""
        return self.rms_voltage * self.rms_current

    @property
    def power_factor(self):
        """Real over apparent power."""
        return self.power / self.apparent_power

    @property
    def burst_power(self):
        """Mean power the bursts took from the bus, W."""
        return float(self.taken.sum()) / self.duration

    @property
    def ripple(self):
        """Least and greatest bus voltage, V."""
        return float(self.bus.min()), float(self.bus.max())


@dataclass(frozen=True)
class Mains:
    """Mains behind a rectifier: rms ``voltage``, ``frequency`` and series ``resistance``.

    A ``doubler`` charges the two halves of the bus capacitor on alternate half
    cycles, to twice the peak between them; otherwise a full bridge charges it
    whole on both. ``drop`` is the diode drop in the charging path, V.
    """

    voltage: float
    resistance: float
    frequency: float = 50.0
    doubler: bool = False
    drop: float = 0.0

    def __post_init__(self):
        if self.resistance <= 0.0:
            raise ValueError("a rectifier needs a positive source resistance")

    @property
    def halves(self):
        """Capacitors the bus is charged as: two in series for a doubler."""
        return 2 if self.doubler else 1

    @property
    def open_bus(self):
        """Bus voltage with nothing drawn, V."""
        return self.halves * (math.sqrt(2.0) * self.voltage - self.drop)

    def draw(  # pylint: disable=too-many-arguments,too-many-positional-arguments
        self,
        capacitance,
        cycles,
        settle=0,
        bursts=(0.0, (0.0, 1.0), (0.0, 0.0)),
        conductance=0.0,
        steps=2000,
    ):
        """``cycles`` mains cycles into a bus of ``capacitance``, after ``settle`` more.

        ``bursts`` is their rate in Hz, then the bus voltages and the energies a
        burst takes at them; ``conductance`` loads the bus steadily, in S. The
        bus starts at its open voltage.
        """
        count = (settle + cycles) * steps
        dt = 1.0 / (self.frequency * steps)
        t = dt * (np.arange(count) + 0.5)
        volts = (
            math.sqrt(2.0) * self.voltage * np.sin(2.0 * math.pi * self.frequency * t)
        )
        half = (volts < 0.0) * (self.halves - 1.0)
        supply = np.stack([np.abs(volts), half, np.full(count, dt)])
        bus = np.full(self.halves, self.open_bus / self.halves)
        rate, at, joules = bursts
        if rate * dt >= 1.0:
            raise ValueError("bursts come faster than the mains is stepped")
        charge, heat, level, taken = _rectify(
            supply,
            (capacitance * self.halves, self.resistance, self.drop),
            (conductance, rate),
            np.asarray(at, dtype=float),
            np.asarray(joules, dtype=float),
            bus,
        )[:, settle * steps :]
        kept = slice(settle * steps, None)
        return Draw(
            t=t[kept] + 0.5 * dt,
            voltage=volts[kept],
            current=np.sign(volts[kept]) * charge / dt,
            bus=level,
            heat=heat,
            taken=taken,
            resistance=self.resistance,
        )
