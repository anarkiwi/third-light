"""The microBrute example against what its maker publishes; see docs/microbrute.md."""

import math
import runpy

import numpy as np
import pandas as pd
import pytest

from thirdlight.machine import Machine

RATED = 250.0  # manual p. 37, the current its 2.0 V reference stands for, A


@pytest.fixture(name="kit", scope="module")
def microbrute():
    """The kit as published."""
    return Machine.from_yaml("examples/microbrute.yaml")


def test_the_published_primary_is_in_tune_with_the_secondary(kit):
    """Three turns and two series capacitors, the manual's own starting point."""
    loop = kit.network.inductances[0, 0] * kit.tank.capacitance
    primary = 1.0 / (2.0 * math.pi * math.sqrt(loop))
    assert primary == pytest.approx(kit.frequency, rel=0.05)


def test_the_reference_stands_for_the_rated_current(kit):
    assert kit.driver.limiter.held(RATED) == pytest.approx(
        kit.driver.limiter.threshold, rel=0.1
    )


def test_the_primary_overshoots_its_rating_before_the_limiter_acts(kit):
    """The sense lags the current, so the trip comes late and once."""
    x0 = np.zeros(kit.network.size)
    x0[-1] = kit.driver.bus
    result = kit.run(4e-5, x0=x0, streamer=kit.streamer())
    current = np.abs(result.primary_current)
    trip = np.argmax(result.sense >= kit.driver.limiter.threshold)
    assert trip > 0
    assert result.t[np.argmax(current > RATED)] < result.t[trip]
    assert current.max() > RATED
    assert not result.gate[result.t > result.t[trip] + 1.2 / kit.frequency].any()


@pytest.fixture(name="study", scope="module")
def example():
    """The names the study script defines."""
    return runpy.run_path("examples/microbrute.py")


def test_the_spread_covers_its_ranges(study):
    """Every column stays in its range and reaches each quarter of it, logs included."""
    drawn = study["samples"](32)
    for name, (low, high, log) in {**study["SPREAD"], **study["CHANNEL"]}.items():
        values, ends = drawn[name].to_numpy(), np.array([low, high])
        if log:
            values, ends = np.log(values), np.log(ends)
        counts, _ = np.histogram(values, bins=np.linspace(*ends, 5))
        assert counts.sum() == 32 and counts.min() >= 4


def test_influence_separates_an_input_from_one_it_is_correlated_with(study):
    """A plain rank correlation would credit the second input with the first's effect."""
    rng = np.random.default_rng(1)
    first = rng.random(500)
    drawn = pd.DataFrame({"first": first, "second": first + 0.5 * rng.random(500)})
    noise = 0.05 * rng.random(500)
    outputs = {"up": np.exp(first) + noise, "down": noise - first}
    table = study["influence"](drawn, outputs)
    assert drawn["second"].corr(pd.Series(outputs["up"]), method="spearman") > 0.8
    assert table.loc["first", "up"] > 0.9 and table.loc["first", "down"] < -0.9
    assert np.all(np.abs(table.loc["second"]) < 0.15)


def test_every_varied_input_is_one_the_kit_file_states(study, kit):
    """The nominal kit lies inside the spread, so the spread is about that kit."""
    channel = kit.streamer()
    for name, (low, high, _) in study["CHANNEL"].items():
        assert low < getattr(channel, name) < high
    for name, value in (
        ("driver.delay", kit.driver.delay),
        ("tank.wiring", kit.tank.wiring),
        ("tank.resistance", kit.tank.resistance),
        ("bus.resistance", kit.bus.resistance),
    ):
        low, high, _ = study["SPREAD"][name]
        assert low < value < high


def test_the_delay_that_clears_lies_above_every_trip(study):
    """A trip above a quiet delay counts, and so does never clearing."""
    trips = {1.0: [1, 0, 1, 0], 2.0: [1, 1, 1, 1]}
    table = pd.DataFrame(
        [
            {"tank.resistance": 0.1, "tank.wiring": wiring, "driver.delay": delay}
            | {"trip_us": 5.0 if tripped else np.nan}
            for wiring, row in trips.items()
            for delay, tripped in zip((10.0, 20.0, 30.0, 40.0), row)
        ]
    )
    quiet = study["clears"](table)
    assert quiet.loc[0.1, 1.0] == 40.0
    assert np.isnan(quiet.loc[0.1, 2.0])
