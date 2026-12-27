"""The channel whose conductance is a state: its limits, and its load on a machine."""

import math
from dataclasses import replace

import numpy as np
import pytest

from thirdlight.control import Interrupter
from thirdlight.discharge import ArcChannel, Breakout, Streamer
from thirdlight.discharge.arc import State
from thirdlight.machine import Machine
from thirdlight.solver import batched

BARE = Breakout(field=np.ones((1, 1)), critical=np.array([1.0]))


def channel(**changes):
    """Arc law on an electrode that has broken out at any voltage."""
    return ArcChannel(**{"breakout": BARE, "frequency": 1.0e5, **changes})


def held(model, state, dt, steps):
    """``state`` after ``steps`` of ``dt`` at the current and amplitude it carries."""
    for _ in range(steps):
        state = replace(state, conductance=model.heated(state, dt))
    return state


@pytest.fixture(scope="module", name="machine")
def fixture_machine():
    return Machine.from_yaml("examples/drsstc.yaml")


@pytest.mark.parametrize("current", [1.0, 5.0, 55.0])
def test_a_held_current_settles_on_the_stationary_gradient(current):
    """Left at one current the channel's own drop is u(I) = 75 I^-0.4 V/cm exactly."""
    model = channel()
    state = State(length=2.0, conductance=1.0e-9, flow=current, amplitude=current)
    tau = model.time_constant(current, 2.0)
    settled = held(model, state, 60.0 * tau, 1)
    assert model.drop(settled) == pytest.approx(75.0e2 * current**-0.4, rel=1e-12)
    assert model.drop(settled) == pytest.approx(model.stationary(current), rel=1e-12)


def test_the_time_constant_is_the_published_one_in_its_own_units():
    """2.51e-3 I^1.4 / l seconds with l in centimetres, at 20 A over 4 m."""
    assert channel().time_constant(20.0, 4.0) == pytest.approx(
        2.51e-3 * 20.0**1.4 / 400.0, rel=1e-12
    )


@pytest.mark.parametrize("steps", [1, 7, 500])
def test_a_current_step_is_answered_at_the_time_constant(steps):
    """One time constant on, 1/e of the gap to the new conductance is left."""
    model = channel()
    before = State(length=1.5, conductance=0.0, flow=4.0, amplitude=4.0)
    before = held(model, before, 1.0, 1)
    after = replace(before, flow=8.0, amplitude=8.0)
    tau = model.time_constant(8.0, 1.5)
    target = 8.0 / (model.stationary(8.0) * 1.5)
    reached = held(model, after, tau / steps, steps).conductance
    left = (target - reached) / (target - before.conductance)
    assert left == pytest.approx(math.exp(-1.0), rel=1e-9)


def test_no_memory_and_a_fixed_gradient_is_the_scalar_channel():
    """With tau -> 0 and u constant the drop is that gradient, and the length the scalar's."""
    gradient, rng = 2.0e5, np.random.default_rng(5)
    arc = channel(time=0.0, exponent=0.0, gradient=gradient)
    scalar = Streamer(breakout=BARE, frequency=1.0e5, gradient=gradient)
    state, length = arc.initial(0.01), 0.01
    for volts in rng.uniform(-4.0e5, 4.0e5, 400):
        before = state.length
        state = arc.advance(state, volts, 2.0, 2.0e-6, rng.uniform(0.1, 3.0))
        length = scalar.advance(length, volts, 2.0, 2.0e-6)
        assert arc.drop(replace(state, length=before)) == pytest.approx(gradient)
        assert state.length == pytest.approx(length, rel=1e-12)
        assert length > arc.minimum
    assert length > 0.1


def test_the_amplitude_is_read_off_a_sinusoid_at_any_phase():
    """Current and capacitor voltage of a series R-C are in quadrature at the drive."""
    model = channel()
    state = replace(model.initial(0.7), conductance=1.0 / 30.0e3)
    level = model.level(state)
    ohms, farads = model.resistance_at(level), model.capacitance_at(level)
    omega = 2.0 * math.pi * model.frequency
    for phase in np.linspace(0.0, 2.0 * math.pi, 13):
        current = 1.7 * math.cos(phase)
        top = current * ohms + 1.7 * math.sin(phase) / (omega * farads)
        seen = model.carrying(state, top, current)
        assert seen.amplitude == pytest.approx(1.7, rel=1e-12)
        assert seen.flow == pytest.approx(abs(current))


def burst(machine, model, step=None, duration=200e-6):
    """A burst's result with the channel's heat and the run's ledger residual."""
    result = machine.run(duration, streamer=model, step=step)
    stored = result.energy[-1] - result.energy[0]
    heat = np.trapezoid(result.streamer_power, result.t)
    residual = result.input_energy - result.dissipation - stored
    return result, heat, residual / result.input_energy


def test_the_energy_ledger_closes_around_a_changing_resistance(machine):
    """Every joule in is stored or dissipated while the branch is rebuilt as it heats."""
    model = machine.arc()
    result, heat, residual = burst(machine, model)
    assert result.resistance.max() > 50.0 * result.resistance.min()
    assert heat > 0.5 * result.input_energy
    assert abs(residual) < 1e-4
    assert abs(burst(machine, model, machine.step / 4.0)[2]) < 1e-5


def test_the_burst_does_not_depend_on_how_it_is_resolved(machine):
    """Step, the level ladder, and the floors below which the branch is held all drop out."""
    model = machine.arc()
    result, heat, _ = burst(machine, model)
    for other, step in (
        (model, machine.step / 4.0),
        (replace(model, tolerance=0.005), None),
        (replace(model, floor=1.0e-4), None),
        (replace(model, minimum=1.0e-2), None),
    ):
        again, warmth, _ = burst(machine, other, step)
        assert again.length.max() == pytest.approx(result.length.max(), rel=5e-3)
        assert warmth == pytest.approx(heat, rel=5e-3)


def loaded(result, machine):
    """Median channel resistance over the last tenth of the gated burst, ohm."""
    end = machine.driver.interrupter.on_time
    late = (result.t > 0.9 * end) & (result.t < end)
    return float(np.median(result.resistance[late]))


def test_a_longer_burst_is_a_lighter_resistance_on_the_same_constants(machine):
    """The stationary gradient falls with current, so a hotter channel loads less.

    Published coil fits run the same way, 50 kOhm for a short burst to 20 kOhm
    for a long one.
    """
    model = machine.arc()
    long = replace(
        machine,
        driver=replace(machine.driver, interrupter=Interrupter(600e-6, 200.0)),
    )
    short = loaded(burst(machine, model)[0], machine)
    longer = loaded(burst(long, model, duration=650e-6)[0], long)
    assert longer < 0.8 * short


def test_the_batched_stepper_refuses_a_channel_it_does_not_carry(machine):
    with pytest.raises(ValueError, match="scalar"):
        batched.pack([machine], streamers=[machine.arc()])
