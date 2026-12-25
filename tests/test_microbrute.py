"""The microBrute example against what its maker publishes; see docs/microbrute.md."""

import math

import numpy as np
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
