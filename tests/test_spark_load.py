"""The spark load study's model against the identities it rests on; see docs/spark_load.md."""

import runpy
from types import SimpleNamespace

import numpy as np
import pytest

from thirdlight.discharge.filament import channel_load, mixed_potential_matrix

OMEGA = 2.0 * np.pi * 1.4e5
VOLTS = 1.2e5


@pytest.fixture(name="study", scope="module")
def script():
    """The names the study script defines."""
    return SimpleNamespace(**runpy.run_path("examples/spark_load.py"))


@pytest.fixture(name="spark", scope="module")
def forked(study):
    """A short branched spark on the study's small toroid."""
    rings, root = study.top_load(*study.SMALL)
    return study.Spark(rings, study.branched(rings, root, 0.4))


def settle(study, spark, action):
    """The solve at one accumulated action in every core, and its resistances."""
    count = spark.tree.segments
    guess = np.full(count, 1e-2), np.full(count, study.Physics().streamer)
    held = np.full(count, action)
    q, current, potential, error = spark.solve(VOLTS, OMEGA, held, guess, tol=1e-6)
    assert error < 1e-6
    return q, current, potential, guess[1]


def test_a_bare_tree_adds_the_library_s_own_capacitance(study, spark):
    rings, _ = study.top_load(*study.SMALL)
    expected, _ = channel_load(rings, spark.tree, 1.0)
    assert spark.wire() == pytest.approx(expected, rel=5e-3)


def test_the_top_load_gives_up_the_charge_reciprocity_says(study, spark):
    """The charge the rings lose to a charged spark, solved for directly."""
    rings, _ = study.top_load(*study.SMALL)
    count = len(rings)
    full = mixed_potential_matrix(rings, spark.tree)
    q = np.linspace(1.0, 2.0, spark.tree.segments)
    lost = np.linalg.solve(full[:count, :count], full[:count, count:] @ q).sum()
    assert spark.outside @ q == pytest.approx(lost, rel=1e-9)


def test_the_cloud_s_loop_has_the_fundamental_it_is_given(study):
    """The core's potential over half a cycle, integrated from the field in the cloud.

    The field is at its limit out to the edge. Reversal spreads from the core and
    leaves the charge beyond its front where it lies.
    """
    radius = (np.arange(4000) + 0.5) / 4000
    angle = (np.arange(400) + 0.5) * np.pi / 400
    front = 0.5 * (1.0 - np.cos(angle))[:, None]
    field = np.where(radius < front, -1.0, 1.0 - 2.0 * front / radius)
    volts = field.mean(axis=1)
    assert 2.0 * np.mean(volts * np.cos(angle)) == pytest.approx(
        study.IN_PHASE, rel=1e-2
    )
    assert -2.0 * np.mean(volts * np.sin(angle)) == pytest.approx(study.LOSS, rel=1e-3)


@pytest.mark.parametrize("action", [0.0, 1e-5, 1e-3])
def test_the_coil_supplies_what_the_spark_dissipates(study, spark, action):
    q, current, _, ohms = settle(study, spark, action)
    load = 1j * OMEGA * (1.0 - spark.outside) @ q
    cores = 0.5 * np.sum(ohms * spark.length * np.abs(current) ** 2)
    clouds = 0.5 * OMEGA * study.LOSS * np.sum(np.abs(q) ** 2 / spark.length)
    supplied = 0.5 * VOLTS * load.real
    assert supplied == pytest.approx(cores + clouds / study.LINE, rel=1e-4)


def test_a_core_stays_between_a_streamer_and_a_steady_discharge(study, spark):
    current = np.array([0.01, 0.1, 0.5, 2.0]) * np.sqrt(2.0)
    field = [spark.core(current, a) * current for a in (0.0, 1e-6, 1e-4, 1e3)]
    assert field[0] == pytest.approx(study.Physics().streamer)
    assert np.all(np.diff(field, axis=0) <= 0.0)
    rms = field[-1] / np.sqrt(2.0)
    assert np.all(np.diff(rms) < 0.0)
    assert rms[2] == pytest.approx(3.0e4)


def test_a_burst_does_not_depend_on_the_mesh(study):
    rings, root = study.top_load(*study.SMALL)
    ends = []
    for step in (0.05, 0.025):
        tree = study.straight(root, (1.0, 0.0, 0.0), 0.4, step)
        ends.append(study.burst(study.Spark(rings, tree), VOLTS, 1.4e5, 1e-4).iloc[-1])
    assert abs(ends[0].load) == pytest.approx(abs(ends[1].load), rel=0.02)


def test_a_hot_spark_holds_where_a_cold_one_cannot_start(study, spark):
    """A discharge's falling characteristic leaves two states at one voltage."""
    cold, hot = (
        abs(study.burst(spark, 6.0e4, 1.4e5, 5e-5, start).load.iloc[-1])
        for start in ("cold", "hot")
    )
    assert hot > 100.0 * cold


def test_a_spark_grows_no_faster_than_its_voltage_allows(study, spark):
    rows = study.burst(spark, VOLTS, 1.4e5, 6e-5, start="new")
    limit = study.Physics().speed * np.sqrt(VOLTS) * rows.t + study.STEP
    assert np.all(np.diff(rows.length) >= 0.0) and rows.length.iloc[-1] > study.STEP
    assert np.all(rows.length <= limit + study.STEP)
