"""Overcurrent limiter: its sense network, its latch and what it does to a burst."""

import math
from dataclasses import replace

import numpy as np
import pytest
import yaml

from thirdlight.control import Driver, GateSequencer, Interrupter, Limiter, PhaseLead
from thirdlight.machine import Machine
from thirdlight.solver import batched

# Current limit setpoints printed on Eastern Voltage Research schematic SC2073,
# sheet 2: primary amperes against volts on the comparator reference.
SETPOINTS = (
    (250.0, 1.94),
    (300.0, 2.59),
    (400.0, 3.91),
    (500.0, 5.24),
    (700.0, 7.94),
    (1000.0, 12.00),
)
KIT = Limiter(threshold=2.0, burden=1.6, capacitance=1e-6, bleed=100.0)
DELAY = 2e-7

with open("examples/drsstc.yaml", encoding="utf-8") as _handle:
    SPEC = yaml.safe_load(_handle)


@pytest.fixture(name="base", scope="module")
def coarse():
    """The example machine coarsened, its limiter loaded from the schema."""
    sense = {"threshold": 1e6, "burden": 1.6, "capacitance": 1e-6, "bleed": 100.0}
    spec = {
        **SPEC,
        "sections": 30,
        "top_load_sections": 8,
        "driver": {**SPEC["driver"], "limiter": sense},
    }
    return Machine.from_dict(spec)


def limited(base, limiter):
    """The machine under another limiter, or none, on the network already built."""
    return replace(base, driver=replace(base.driver, limiter=limiter))


def sequencer(blanking=0.0):
    """A sequencer mid-burst on its positive half cycle."""
    seq = GateSequencer(
        Driver(
            lead=PhaseLead(0.0),
            delay=DELAY,
            interrupter=Interrupter(on_time=1e-4, frequency=100.0),
            limiter=replace(KIT, blanking=blanking),
        )
    )
    seq.burst(0.0, True)
    return seq


@pytest.mark.parametrize("amperes, volts", SETPOINTS)
def test_the_sense_reproduces_the_published_setpoints(amperes, volts):
    """Stock diode constants land on the designer's own table, nothing fitted."""
    assert KIT.held(amperes) == pytest.approx(volts, rel=0.1)


def test_the_diode_current_satisfies_its_loop_equation():
    """Burden, two junctions and two bulk resistances take up the whole source."""
    held = 1.3
    source = KIT.burden * 400.0 / KIT.ratio
    i = float(KIT.charge(400.0, held))
    junctions = 2.0 * KIT.thermal * math.log(i / KIT.saturation + 1.0)
    drop = (KIT.burden + 2.0 * KIT.ohmic) * i + junctions + held
    assert drop == pytest.approx(source, rel=1e-9)
    assert KIT.charge(-400.0, held) == i
    assert KIT.charge(0.0, held) == 0.0


def test_the_sense_settles_where_the_charge_balances():
    """Stepped through a sine, the hold capacitor averages to the steady balance."""
    omega, step = 2.0 * math.pi * 4e5, 1e-8
    wave = 300.0 * np.sin(omega * step * np.arange(8001))
    held, trace = 0.0, []
    for start, end in zip(wave, wave[1:]):
        held = KIT.advance(held, start, end, step)
        trace.append(held)
    assert np.mean(trace[-1000:]) == pytest.approx(KIT.held(300.0), rel=0.01)


def test_the_sense_bleeds_down_without_current():
    """An idle bridge leaves the capacitor to its bleed resistor alone."""
    held = 2.0
    for _ in range(100):
        held = KIT.advance(held, 0.0, 0.0, 1e-6)
    assert held == pytest.approx(2.0 * math.exp(-1.0), rel=1e-4)


def test_a_trip_waits_for_the_negative_going_crossing():
    seq = sequencer()
    seq.overcurrent(2.0e-5)
    assert seq.gate == 1 and seq.enabled
    seq.crossing(2.1e-5, -1)
    assert seq.fire(2.1e-5) == 1
    assert seq.fire(2.1e-5 + DELAY) == 0
    seq.crossing(2.3e-5, 1)
    assert seq.next_time() == math.inf


def test_a_trip_on_the_negative_half_cycle_finishes_the_cycle():
    seq = sequencer()
    seq.crossing(1.0e-5, -1)
    seq.fire(1.1e-5)
    seq.overcurrent(1.1e-5)
    seq.crossing(1.2e-5, 1)
    assert seq.fire(1.3e-5) == 1
    seq.crossing(1.4e-5, -1)
    assert seq.fire(1.5e-5) == 0


def test_a_trip_inside_the_blanking_stops_the_bridge_at_once():
    seq = sequencer(blanking=1.6e-5)
    seq.overcurrent(1.0e-5)
    assert seq.gate == 0 and not seq.enabled


def test_the_next_burst_clears_the_latch():
    seq = sequencer(blanking=1.6e-5)
    seq.overcurrent(1.0e-5)
    seq.burst(1.0e-4, False)
    seq.burst(1.0e-2, True)
    seq.crossing(1.002e-2, -1)
    assert seq.fire(1.003e-2) == -1


def test_a_limiter_ends_the_burst_it_trips_in(base):
    """The current runs as unlimited until the trip, then the drive is gone."""
    free = limited(base, None).run(6e-5)
    assert np.all(free.sense == 0.0)
    level = KIT.held(0.5 * np.abs(free.primary_current).max())
    held = limited(base, replace(KIT, threshold=level)).run(6e-5)
    trip = held.t[np.argmax(held.sense >= level)]
    assert 0.0 < trip < 6e-5
    before = held.t < trip
    assert held.primary_current[before] == pytest.approx(
        free.primary_current[: before.sum()], rel=1e-9
    )
    after = held.t > trip + 1.2 / base.frequency
    assert not held.gate[after].any()
    assert held.input_energy < free.input_energy


def test_an_unreached_limiter_changes_nothing(base):
    free, held = limited(base, None).run(2e-5), base.run(2e-5)
    np.testing.assert_array_equal(held.primary_current, free.primary_current)
    assert held.sense.max() > 0.0


def test_the_batched_stepper_refuses_a_limiter(base):
    with pytest.raises(ValueError, match="design 0 carries a current limiter"):
        batched.pack([base])


def test_a_limiter_needs_a_positive_sense_network():
    with pytest.raises(ValueError, match="must be positive"):
        replace(KIT, burden=0.0)
