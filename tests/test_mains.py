"""Mains and rectifier into the bus reservoir: power factor, conduction and the ledger."""

import math
from dataclasses import replace

import numpy as np
import pytest
import yaml
from scipy.integrate import solve_ivp

from thirdlight.circuit import Bus, Mains
from thirdlight.discharge import calibration
from thirdlight.machine import Machine

with open("examples/drsstc.yaml", encoding="utf-8") as _handle:
    SPEC = yaml.safe_load(_handle)


def conduction(draw, frequency):
    """Mains angles in a half cycle, rad, at which the rectifier starts and stops."""
    angle = (2.0 * math.pi * frequency * draw.t) % math.pi
    live = angle[draw.current != 0.0]
    return live.min(), live.max()


def test_a_resistive_load_draws_at_unity_power_factor():
    """No reservoir to speak of: the current is the voltage over the two resistances."""
    draw = Mains(voltage=230.0, resistance=1.0).draw(1e-9, 2, conductance=1.0 / 99.0)
    assert draw.power == pytest.approx(230.0**2 / 100.0, rel=1e-6)
    assert draw.rms_current == pytest.approx(2.3, rel=2e-4)
    assert draw.rms_voltage == pytest.approx(230.0, rel=1e-9)
    assert draw.power_factor == pytest.approx(1.0, abs=2e-4)


def test_a_stiff_source_stops_conducting_where_the_textbook_says():
    """Capacitor-input filter: the diodes cut off at pi - atan(w R C) as the source stiffens."""
    load, farads = 100.0, 1000e-6
    ideal = math.pi - math.atan(2.0 * math.pi * 50.0 * load * farads)
    errors, factors = [], []
    for ohms in (1.0, 0.1, 0.01):
        draw = Mains(voltage=230.0, resistance=ohms).draw(
            farads, 2, settle=40, conductance=1.0 / load, steps=20000
        )
        errors.append(conduction(draw, 50.0)[1] - ideal)
        factors.append(draw.power_factor)
    assert errors[0] > errors[1] > errors[2] > 0.0
    assert errors[2] < 5e-3
    assert factors[0] > factors[1] > factors[2] > 0.4


def reference(mains, farads, load, cycles):
    """The same rectifier and load integrated by an adaptive solver, as a dense solution."""

    def rate(t, v):
        source = abs(math.sqrt(2.0) * mains.voltage * math.sin(2 * math.pi * 50.0 * t))
        return [(max(source - v[0], 0.0) / mains.resistance - v[0] / load) / farads]

    return solve_ivp(
        rate,
        (0.0, cycles / 50.0),
        [mains.open_bus],
        max_step=2e-6,
        rtol=1e-9,
        atol=1e-9,
        dense_output=True,
    )


def test_the_capacitor_input_filter_matches_an_adaptive_integration():
    """Bus ripple, conduction angle and power factor against scipy, as the step refines."""
    mains, farads, load = Mains(voltage=230.0, resistance=2.0), 470e-6, 150.0
    solution = reference(mains, farads, load, 12)
    t = np.linspace(11.0 / 50.0, 12.0 / 50.0, 20001)
    bus = solution.sol(t)[0]
    volts = math.sqrt(2.0) * 230.0 * np.sin(2.0 * math.pi * 50.0 * t)
    amps = np.sign(volts) * np.maximum(np.abs(volts) - bus, 0.0) / 2.0
    factor = np.mean(volts * amps) / (230.0 * math.sqrt(np.mean(amps**2)))
    for steps in (500, 4000):
        draw = mains.draw(farads, 1, settle=11, conductance=1.0 / load, steps=steps)
        assert draw.power_factor == pytest.approx(factor, abs=1e-4)
        assert draw.ripple == pytest.approx((bus.min(), bus.max()), rel=40.0 / steps)
    assert 0.5 < factor < 0.8


@pytest.mark.parametrize("doubler", [False, True])
def test_the_wall_s_energy_is_what_the_bursts_took_and_the_source_lost(doubler):
    """Over whole cycles once settled, with the reservoir's own change counted."""
    mains = Mains(voltage=120.0, resistance=0.8, frequency=60.0, doubler=doubler)
    farads, volts = 1000e-6, np.array([0.0, mains.open_bus])
    joules = 4.0 * (volts / mains.open_bus) ** 2
    draw = mains.draw(farads, 120, settle=60, bursts=(200.0, volts, joules))
    stored = 0.5 * farads * (draw.bus[-1] ** 2 - draw.bus[0] ** 2)
    wall = draw.power * draw.duration
    assert wall == pytest.approx(draw.taken.sum() + draw.heat.sum() + stored, rel=1e-3)
    assert draw.heat.sum() == pytest.approx(
        0.8 * draw.rms_current**2 * draw.duration, rel=1e-12
    )
    assert draw.burst_power == pytest.approx(200.0 * 4.0, rel=0.2)
    assert draw.apparent_power > draw.power > draw.burst_power
    low, high = draw.ripple
    assert low < high < mains.open_bus
    assert mains.open_bus == pytest.approx(mains.halves * math.sqrt(2.0) * 120.0)


def test_a_doubler_charges_each_half_on_its_own_half_cycle():
    """One current pulse a half cycle, of alternating sign, into twice the peak."""
    mains = Mains(voltage=120.0, resistance=0.5, frequency=60.0, doubler=True)
    draw = mains.draw(500e-6, 1, settle=30, conductance=1.0 / 400.0)
    assert draw.current[draw.voltage > 0.0].min() >= 0.0
    assert draw.current[draw.voltage < 0.0].max() <= 0.0
    assert draw.current.max() == pytest.approx(-draw.current.min(), rel=1e-2)
    assert draw.ripple[0] > 1.5 * math.sqrt(2.0) * 120.0
    start, stop = conduction(draw, 60.0)
    assert 0.0 < start < stop < 0.5 * math.pi + 0.3
    with pytest.raises(ValueError):
        Mains(voltage=120.0, resistance=0.0)


def machine(**changes):
    """The example machine shrunk, bursting off a reservoir behind a rectifier."""
    spec = {
        **SPEC,
        "secondary": {**SPEC["secondary"], "turns": 60},
        "sections": 20,
        "top_load_sections": 8,
        "bus": {"capacitance": 2.0e-6, "resistance": 1.0},
        "mains": {"voltage": 240.0, "resistance": 2.0},
        **changes,
    }
    step = Machine.from_dict(spec).step
    gate = {"on_time": 60 * step, "frequency": 200.0}
    spec["driver"] = {**spec["driver"], "interrupter": gate, "limiter": None}
    return Machine.from_dict(spec)


def test_a_machine_s_draw_feeds_its_settled_bursts_from_a_sagging_bus():
    """The bursts take their stiff-bus energy at the voltage the rectifier holds."""
    item = machine()
    assert item.mains == Mains(voltage=240.0, resistance=2.0)
    draw = item.draw(cycles=4)
    low, high = draw.ripple
    assert low < high <= item.mains.open_bus
    stiff = item.networked(bus=Bus())
    least, most = (
        calibration.burst(
            replace(stiff, driver=replace(stiff.driver, bus=volts)), None
        ).input_energy
        for volts in (low, high)
    )
    each = draw.taken[draw.taken > 0.0]
    assert each.size == round(draw.duration * item.driver.interrupter.frequency)
    assert np.all((each > least * (1.0 - 1e-3)) & (each < most * (1.0 + 1e-3)))
    assert draw.power == pytest.approx(
        draw.burst_power + draw.heat.sum() / draw.duration, rel=1e-2
    )
    assert 0.0 < draw.power_factor < 1.0
    with pytest.raises(ValueError, match="reservoir"):
        machine(bus={}).draw()
    with pytest.raises(ValueError, match="step"):
        item.mains.draw(1e-6, 1, bursts=(1e6, (0.0, 1.0), (0.0, 0.0)))
