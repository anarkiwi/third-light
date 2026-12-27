"""A channel whose conductance is a state, on the first-order arc law.

dg/dt = (G - g) / tau, with G = i / (u l) the conductance a steady arc of
length l settles at, u = gradient I^-exponent its stationary gradient at peak
current I and tau = time I^power / l. See docs/design.md 3.4f.
"""

import math
from dataclasses import dataclass, replace

from thirdlight.discharge.breakout import Breakout
from thirdlight.discharge.streamer import (
    COOLING_TIME,
    GROWTH_GAIN,
    WARD_CAPACITANCE,
    lengthened,
    stepped,
)

JOHNS_GRADIENT = 75.0e2
JOHNS_EXPONENT = 0.4
JOHNS_TIME = 2.51e-5
JOHNS_POWER = 1.4


@dataclass(frozen=True)
class State:
    """A channel's length and conductance, and the current it was last seen at.

    ``flow`` is the current's magnitude and ``amplitude`` that of its cycle.
    """

    length: float = 0.0
    conductance: float = 0.0
    flow: float = 0.0
    amplitude: float = 0.0


@dataclass(frozen=True)
class ArcChannel:  # pylint: disable=too-many-instance-attributes
    """Series R-C channel load whose resistance is the arc law's, and its length.

    The defaults are the secondary arc of Johns, Aggarwal and Song in SI: 75 V/cm
    at 1 A falling as I^-0.4, and 2.51e-3 I^1.4 / l seconds with l in cm.
    ``minimum`` is the length the capacitance is held at below it, and ``floor``
    the least conductance, as a fraction of the branch's own susceptance.
    """

    breakout: Breakout
    frequency: float
    growth: float = GROWTH_GAIN
    cooling: float = COOLING_TIME
    capacitance: float = WARD_CAPACITANCE
    gradient: float = JOHNS_GRADIENT
    exponent: float = JOHNS_EXPONENT
    time: float = JOHNS_TIME
    power: float = JOHNS_POWER
    tolerance: float = 0.02
    minimum: float = 1.0e-3
    floor: float = 1.0e-3

    @property
    def resolution(self):
        """Seed length a burst cannot tell from none, which is the held length."""
        return self.minimum

    def stationary(self, current):
        """Gradient along a steady arc of peak ``current``, V/m."""
        return self.gradient * current**-self.exponent

    def time_constant(self, current, length):
        """Time constant of the conductance at peak ``current`` and ``length``, s."""
        return self.time * current**self.power / length

    def least(self, length):
        """Conductance below which the branch is immaterial, where it is held, S."""
        reactive = 2.0 * math.pi * self.frequency * self.capacitance
        return self.floor * reactive * max(length, self.minimum)

    def initial(self, seed=0.0, rng=None):  # pylint: disable=unused-argument
        """Channel state a run starts from: a state carries over, a length is cold."""
        if isinstance(seed, State):
            return seed
        return State(length=float(seed), conductance=self.least(float(seed)))

    def extent(self, state):
        """Scalar spark length of a state, m."""
        return state.length

    def level(self, state):
        """Quantised capacitance and conductance levels, geometric in ``tolerance``."""
        step = math.log1p(self.tolerance)
        span = max(state.length / self.minimum, 1.0)
        return round(math.log(span) / step), round(math.log(state.conductance) / step)

    def capacitance_at(self, level):
        """Channel capacitance of a quantised level, F."""
        return stepped(self, level[0])

    def resistance_at(self, level):
        """Channel resistance of a quantised level, ohm."""
        return (1.0 + self.tolerance) ** -level[1]

    def drop(self, state):
        """Gradient the channel's own conductance puts along it at its current, V/m."""
        if state.length <= 0.0:
            return 0.0
        return state.flow / (state.conductance * state.length)

    def sustains(self, state, voltage):
        """Whether ``voltage`` exceeds the drop along the channel at its current."""
        return abs(voltage) > self.drop(state) * state.length

    def heated(self, state, dt):
        """Conductance after ``dt`` at the state's current, by the exact linear update."""
        amplitude, length = state.amplitude, max(state.length, self.minimum)
        if amplitude <= 0.0:
            return self.least(state.length)
        settled = state.flow / (self.stationary(amplitude) * length)
        tau = self.time_constant(amplitude, length)
        decay = math.exp(-dt / tau) if tau > 0.0 else 0.0
        return max(
            settled + (state.conductance - settled) * decay, self.least(state.length)
        )

    def carrying(self, state, voltage, current):
        """``state`` seen at ``current`` under the top ``voltage``.

        The branch's capacitor integrates its current, so its voltage is the
        current's quadrature and the two give the cycle's amplitude at once.
        """
        level = self.level(state)
        swing = voltage - current * self.resistance_at(level)
        swing *= 2.0 * math.pi * self.frequency * self.capacitance_at(level)
        return replace(state, flow=abs(current), amplitude=math.hypot(current, swing))

    def advance(self, state, voltage, margin, dt, current=0.0):
        """State after ``dt`` with the top voltage held and ``current`` reached.

        The conductance relaxes to the stationary law's, and the length grows on
        the top voltage less the drop that conductance gives, as the scalar
        model's does on the voltage less its sustaining gradient.
        """
        state = self.carrying(state, voltage, current)
        state = replace(state, conductance=self.heated(state, dt))
        law = (self.growth, self.drop(state), self.cooling)
        length = lengthened(state.length, voltage, margin, dt, law)
        return replace(
            state,
            length=length,
            conductance=max(state.conductance, self.least(length)),
        )
