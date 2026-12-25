"""Primary overcurrent limiter: a rectified, peak-held current sense and its trip.

A burdened current transformer feeds a diode bridge into a hold capacitor, and a
comparator trips when the held voltage passes its reference. The sense draws
nothing the primary loop would notice, so it is an observer of the current the
integrator already carries rather than a state of the network.
"""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq
from scipy.special import wrightomega

_PHASES = 512


@dataclass(frozen=True)
class Limiter:  # pylint: disable=too-many-instance-attributes
    """Overcurrent sense, reference and the way the trip reaches the gates.

    ``threshold`` is the comparator reference in volts on the hold capacitor. A
    trip ends the burst at the next negative-going feedback crossing, or at once
    within ``blanking`` seconds of the burst start, and holds until the next
    burst. The diode defaults are a 1N4148's: saturation current, emission
    coefficient times thermal voltage, and series resistance.
    """

    threshold: float
    burden: float
    capacitance: float
    bleed: float
    ratio: float = 100.0
    blanking: float = 0.0
    saturation: float = 2.52e-9
    thermal: float = 0.0453
    ohmic: float = 0.568

    def __post_init__(self):
        if min(self.threshold, self.burden, self.capacitance, self.bleed) <= 0.0:
            raise ValueError("a limiter's threshold and sense network must be positive")

    def charge(self, current, held):
        """Bridge output current into the hold capacitor, A, never negative.

        Two diodes in series with the burden: the Shockley law of that loop is
        solved in closed form by the Wright omega function.
        """
        knee = 2.0 * self.thermal
        loop = self.burden + 2.0 * self.ohmic
        source = self.burden * np.abs(current) / self.ratio - held
        leak = self.saturation * loop / knee
        omega = wrightomega((source + self.saturation * loop) / knee + np.log(leak))
        return np.maximum(knee / loop * omega - self.saturation, 0.0)

    def advance(self, held, start, end, dt):
        """Held voltage after ``dt`` with the primary current moving ``start`` to ``end``."""

        def rate(voltage, current):
            net = self.charge(current, voltage) - voltage / self.bleed
            return float(net) / self.capacitance

        middle = held + 0.5 * dt * rate(held, start)
        return held + dt * rate(middle, 0.5 * (start + end))

    def held(self, amplitude):
        """Voltage a steady sine of peak ``amplitude`` settles the hold capacitor to, V."""
        wave = amplitude * np.sin(np.pi * (np.arange(_PHASES) + 0.5) / _PHASES)

        def balance(voltage):
            return self.charge(wave, voltage).mean() - voltage / self.bleed

        return brentq(balance, 0.0, self.burden * abs(amplitude) / self.ratio + 1e-9)
