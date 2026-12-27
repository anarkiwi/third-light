"""The DRSSTC 3 example against its builder's measurements; see docs/drsstc3.md."""

import runpy
from dataclasses import replace

import numpy as np
import pytest

from thirdlight import io
from thirdlight.geometry import Design
from thirdlight.machine import Machine
from thirdlight.secondary import resonance


@pytest.fixture(name="study", scope="module")
def example():
    """The names the study script defines."""
    return runpy.run_path("examples/drsstc3.py")


@pytest.fixture(name="kit", scope="module")
def coil():
    """The coil as its file states it."""
    return Machine.from_yaml("examples/drsstc3.yaml")


@pytest.mark.parametrize(
    "parts, measured, rel",
    [(0, 143.3e3, 0.002), (1, 79.9e3, 0.015), (2, 79.9e3, 0.025)],
)
def test_the_secondary_resonates_where_it_was_measured(study, parts, measured, rel):
    """Bare, and under its toroids; the second one carries the model away from the coil."""
    spec = {k: v for k, v in io.load(study["SPEC"]).items() if k in study["GEOMETRY"]}
    spec["top_load"] = spec["top_load"][:parts]
    found = resonance(Design.from_dict(spec), modes=1).f[0]
    assert found == pytest.approx(measured, rel=rel)
    assert found < 1.001 * measured


def test_the_second_toroid_lowers_the_resonance_by_under_a_percent(kit):
    both = resonance(kit.design, modes=1).f[0]
    main = replace(kit.design, top_load=kit.design.top_load[:1])
    assert 0.005 < 1.0 - both / resonance(main, modes=1).f[0] < 0.01


def test_the_driven_primary_runs_at_the_frequency_on_the_scope(study):
    """Turn 5.5, three cycles between cursors reading 23.6 kHz; the leads are set at 5.41."""
    machine = study["vary"](5.5, isolated=True, bus=50.0, on_time=5.6e-5)
    zeros, _ = study["half_cycles"](study["burst"](machine, 5.0e-5))
    assert 0.5 / np.diff(zeros[1:]).mean() == pytest.approx(3 * 23.6e3, rel=0.01)


def test_the_published_trace_is_of_a_primary_its_secondary_does_not_load(study):
    """The trace climbs for all seven cycles; a coupled one gives its energy up by the fifth."""
    trace, vary, burst = study["TRACE"], study["vary"], study["burst"]
    drive = {"bus": 50.0, "on_time": 7.0 * study["CYCLE"]}
    peaks = {
        isolated: study["half_cycles"](
            burst(vary(5.0, isolated=isolated, **drive), 9e-5)
        )
        for isolated in (True, False)
    }
    assert np.all(np.diff(trace[:14]) > 0.0)
    assert np.all(np.diff(peaks[True][1][:13]) > 0.0)
    assert 5 <= np.argmax(peaks[False][1][:10]) <= 8
    assert study["misfit"](0.07) < 0.03 < study["misfit"](0.15)


def test_the_limiter_stops_the_climb_within_a_cycle_of_its_current(study, kit):
    """A trip waits for the next crossing, so at most one more cycle builds up."""
    assert kit.driver.limiter.held(680.0) == pytest.approx(
        kit.driver.limiter.threshold, rel=1e-3
    )
    machine = study["vary"](isolated=True, limit=680.0, bus=425.0)
    _, peaks = study["half_cycles"](study["burst"](machine, 1.35e-4))
    reached = np.argmax(peaks > 0.95 * 680.0)
    assert reached > 0
    assert reached <= np.argmax(peaks) <= reached + 2


def test_a_change_of_tank_impedance_keeps_the_running_tap_in_tune(study):
    """Only the tap the leads were set at stays put; the others give the change away."""
    before, after = study["taps"]("impedance", 1.0), study["taps"]("impedance", 1.5)
    held, moved = ("tap, kHz", "5.41"), ("tap, kHz", "5.0")
    assert after[held] == pytest.approx(before[held], rel=1e-6)
    assert after[moved] < 0.99 * before[moved]


def test_late_switching_drags_the_scope_frequency_down(study):
    """The published one leaves no room for the lateness the 57 V current would need."""
    key = ("scope", "khz")
    assert study["traced"]("late switching", 0.0)[key] == pytest.approx(70.8, rel=0.01)
    assert study["traced"]("late switching", 2.0e-6)[key] < 0.95 * 70.8


def test_a_low_reading_scales_the_current_and_not_the_coil(study):
    assert study["low"]("reading", 0.5) == pytest.approx(
        0.5 * study["low"]("drive", 1.0)
    )
