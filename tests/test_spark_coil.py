"""The simulated spark as a load on the studied coils; see docs/spark_load.md."""

import sys
from pathlib import Path

import numpy as np
import pytest

from thirdlight import io
from thirdlight.machine import Machine


@pytest.fixture(name="study", scope="module")
def script():
    """The study module, imported from beside the scripts it shares."""
    folder = str(Path("examples").resolve())
    sys.path.insert(0, folder)
    try:
        import spark_coil  # pylint: disable=import-outside-toplevel,import-error
    finally:
        sys.path.remove(folder)
    return spark_coil


@pytest.fixture(name="kit", scope="module")
def microbrute(study):
    """The microBrute with its limiter out of the way."""
    spec = io.load(study.MICROBRUTE)
    spec["driver"]["limiter"]["threshold"] = study.drsstc3.OPEN
    return Machine.from_dict(spec)


@pytest.fixture(name="model", scope="module")
def short(study, kit):
    """A short spark on the kit's breakout point."""
    return study.CoupledSpark.on(kit, 0.2, 0.025)


def test_a_held_sine_loads_the_circuit_with_the_spark_s_own_solve(study, kit, model):
    """Half a period of a known sine is all the model may read off the circuit."""
    volts, frequency = 1.0e5, kit.frequency
    dt = 1.0 / (400.0 * frequency)
    state = model.initial()
    for step in range(320):
        voltage = volts * np.sin(2.0 * np.pi * frequency * (step + 0.5) * dt)
        state = model.advance(state, voltage, 0.0, dt)
    assert model.level(state) == 1
    fresh = model.initial()
    spark = model.spark
    q, _, _, _ = spark.solve(volts, 2.0 * np.pi * frequency, fresh.action, fresh.guess)
    drawn = 2j * np.pi * frequency * (1.0 - spark.outside) @ q
    ohm, farad = study.series(volts, drawn, frequency)
    built = model.resistance_at(1), model.capacitance_at(1)
    expected = np.clip(ohm, *study.OHMS), max(farad, study.LEAST)
    assert built == pytest.approx(expected, rel=2e-2)


def test_an_unlit_spark_leaves_the_coil_alone(study, kit, model):
    """Until it conducts the run is the one without a spark."""
    bare, _ = study.coupled(kit, 1.2e-5, None)
    run, log = study.coupled(kit, 1.2e-5, model)
    lit = run.channel > 1.0e-13
    assert lit.any() and len(log) >= 2
    end = run.t[np.argmax(lit)]
    assert end > 1.0 / kit.frequency
    times = np.linspace(0.0, end, 200)
    apart = np.interp(times, run.t, run.primary_current) - np.interp(
        times, bare.t, bare.primary_current
    )
    assert np.abs(apart).max() < 0.02 * np.abs(bare.primary_current).max()


def test_a_lit_spark_holds_the_top_voltage_down(study, kit, model):
    bare, _ = study.coupled(kit, 6.0e-5, None)
    run, log = study.coupled(kit, 6.0e-5, model)
    assert np.abs(run.top_voltage).max() < 0.8 * np.abs(bare.top_voltage).max()
    assert log.farad.max() > 1.0e-12
    stored = run.energy[-1] - run.energy[0]
    missing = run.input_energy - run.dissipation - stored
    assert abs(missing) < 0.02 * run.input_energy
