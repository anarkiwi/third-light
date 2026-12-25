"""The microBrute in ngspice, from its component values, against the reference stepper."""

import copy
import runpy
import shutil
from types import SimpleNamespace

import numpy as np
import pytest
import spice

from thirdlight import io
from thirdlight.circuit import with_streamer
from thirdlight.machine import Machine
from thirdlight.solver import simulate

pytestmark = pytest.mark.skipif(
    shutil.which("ngspice") is None, reason="needs the ngspice executable"
)
SPEC = io.load("examples/microbrute.yaml")
OPEN = 1.0e3  # comparator reference no current reaches, V
SENSE = 1.5e-2  # relative accuracy the peak of the limiter sense is held to


def kit(delay=2.7e-7, wiring=5.0e-7, threshold=2.0):
    """The kit with another gate delay, lead inductance or limiter setting."""
    spec = copy.deepcopy(SPEC)
    spec["driver"]["delay"] = delay
    spec["driver"]["limiter"]["threshold"] = threshold
    spec["tank"]["wiring"] = wiring
    return Machine.from_dict(spec)


def deviation(ours, theirs):
    """RMS difference over the RMS of ours."""
    return np.sqrt(np.mean((ours - theirs) ** 2) / np.mean(ours**2))


def trip(t, sense, threshold):
    """When the sense first reaches the reference, NaN if it never does."""
    over = sense >= threshold
    return t[np.argmax(over)] if over.any() else np.nan


def compare(folder, machine, duration, channel=None, replay=False, **circuit):
    """Both runs of one burst, reduced to the figures the study reads off it."""
    held = isinstance(channel, tuple)
    x0 = np.zeros(machine.network.size)
    x0[-1] = machine.driver.bus
    ours = simulate(
        with_streamer(machine.network, *channel) if held else machine.network,
        machine.driver,
        duration,
        machine.step,
        x0=x0,
        streamer=None if held else channel,
    )
    gates = (ours.t, ours.gate) if replay else None
    theirs = spice.run(
        folder, machine, duration, channel=channel, gates=gates, **circuit
    )
    limit = machine.driver.limiter.threshold
    return SimpleNamespace(
        current=deviation(
            ours.primary_current, np.interp(ours.t, theirs.t, theirs.current)
        ),
        top=deviation(ours.top_voltage, np.interp(ours.t, theirs.t, theirs.top)),
        peak=(np.abs(ours.primary_current).max(), np.abs(theirs.current).max()),
        sense=(ours.sense.max(), theirs.sense.max()),
        sag=tuple(
            machine.driver.bus - r for r in (ours.bus_voltage[-1], theirs.bus[-1])
        ),
        length=(ours.length.max(), theirs.length.max()),
        trip=(trip(ours.t, ours.sense, limit), trip(theirs.t, theirs.sense, limit)),
        window=[
            trip(ours.t, ours.sense, limit * (1.0 + s * SENSE)) for s in (-1.0, 1.0)
        ],
    )


def agree(pair, rel):
    """Assert a figure of ours against theirs."""
    assert pair[0] == pytest.approx(pair[1], rel=rel, nan_ok=True)


@pytest.mark.parametrize("length", [0.0, 0.3], ids=["bare", "arc"])
def test_the_circuit_matches_at_the_same_gate_instants(tmp_path, length):
    """Tank, modes, bridge drops, split bus and an arc of one length, without feedback."""
    machine = kit(threshold=OPEN)
    channel = None
    if length:
        model = machine.streamer()
        channel = (model.resistance, model.capacitance * length)
    out = compare(tmp_path, machine, 3.0e-5, channel, replay=True)
    assert out.current < 3e-3 and out.top < 3e-3
    agree(out.peak, 2e-3)
    agree(out.sense, 2e-3)
    agree(out.sag, 1e-2)


def test_the_trip_stops_the_bridge_at_the_same_crossing(tmp_path):
    """The sense trips on a negative half cycle and the drive runs on through the next."""
    out = compare(tmp_path, kit(), 4.0e-5)
    assert out.current < 3e-2 and out.top < 3e-2
    agree(out.trip, 2e-3)
    agree(out.peak, 5e-3)
    agree(out.sense, 5e-3)


@pytest.mark.parametrize(
    "delay, wiring",
    [
        (2.0e-7, 2.5e-7),
        (2.0e-7, 5.0e-7),
        (2.7e-7, 5.0e-7),
        (4.0e-7, 2.5e-7),
        (4.0e-7, 5.0e-7),
    ],
)
def test_a_burst_with_its_arc_matches(tmp_path, delay, wiring):
    """The trip, the peak current and the arc length the delay study rests on.

    The sense holds its peak between half cycles, so one that grazes the reference
    resolves the trip only to the span over which it stays within its own accuracy.
    """
    machine = kit(delay, wiring)
    out = compare(tmp_path, machine, 9.5e-5, machine.streamer())
    assert np.isnan(out.trip[0]) == (delay == 4.0e-7 and wiring == 2.5e-7)
    assert np.isnan(out.trip[0]) == np.isnan(out.trip[1])
    if not np.isnan(out.trip[0]):
        early, late = np.nan_to_num(out.window, nan=np.inf)
        assert early - machine.step <= out.trip[1] <= late + machine.step
    agree(out.peak, 5e-3)
    agree(out.sense, SENSE)
    agree(out.length, 1e-2)


def test_a_feedback_pulse_shorter_than_the_gate_delay_is_swallowed(tmp_path):
    """Where the envelope nears zero the sequencer drops a pulse a delay line would pass."""
    machine = kit(delay=2.0e-7, wiring=2.5e-7, threshold=OPEN)
    assert compare(tmp_path, machine, 3.0e-5).current < 5e-2
    assert compare(tmp_path, machine, 3.0e-5, swallow=False).current > 0.1


def test_the_netlist_is_only_of_the_topology_it_draws():
    with pytest.raises(ValueError, match="half bridge on a bus reservoir"):
        spice.netlist(Machine.from_yaml("examples/drsstc.yaml"), 1.0e-5)


@pytest.fixture(name="gate", scope="module")
def gate_path():
    """The names the gate path script defines."""
    return runpy.run_path("examples/microbrute_gate.py")


def test_the_gate_path_slows_with_a_loose_or_a_step_up_winding(gate):
    """Each stage follows the one before it, and the transformer moves only the last two."""
    path, delays = gate["GatePath"], gate["delays"]
    typical = delays(path())
    assert np.all(np.diff(list(typical.values())) > 0.0)
    assert 2.0e-7 < typical["output"] < 3.2e-7
    for other in (path(leakage=4.0e-6), path(ratio=2)):
        slower = delays(other)
        assert slower["driver"] == pytest.approx(typical["driver"], abs=3e-9)
        assert slower["output"] > typical["output"] + 5.0e-8


def test_the_doubler_draws_its_power_in_peaks(gate):
    """The line carries the load and the source's own loss, at a poor power factor."""
    power, resistance = 200.0, 0.5
    current, bus = gate["mains"](power, resistance)
    assert 0.4 < (power + current**2 * resistance) / (115.0 * current) < 0.65
    assert 0.9 * 325.0 < bus < 325.0
