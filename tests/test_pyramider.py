"""Pyramider's precharged tank and internal copper strap, see docs/pyramider.md."""

import numpy as np
import pytest
from scipy.integrate import simpson, solve_ivp

import pyramider
from thirdlight import secondary
from thirdlight.em import losses
from thirdlight.geometry import Design, Sphere

pytestmark = pytest.mark.slow


@pytest.fixture(name="coil", scope="module")
def example():
    """The geometry and its isolated windings."""
    design = Design.from_yaml(pyramider.SPEC)
    return (
        design,
        secondary.resonance(design),
        losses.strap_impedance(design.primary, pyramider.FREQUENCY),
    )


def test_snorkel_fits_inside_the_winding_and_leaves_room_for_the_feed(coil):
    design, modes, (impedance, cells) = coil
    assert isinstance(design.top_load, Sphere)
    assert cells.a.max() < design.secondary.radius
    assert cells.n.sum() == pytest.approx(1.0)
    assert modes.f[0] == pytest.approx(113e3, rel=0.01)
    assert design.secondary.wire_diameter < design.secondary.pitch
    assert impedance.imag / pyramider.OMEGA < pyramider.LOOP < 0.1e-6
    with pytest.raises(ValueError, match="strap alone"):
        pyramider.network(design, modes, (2 * impedance, cells))


def test_energy_comes_only_from_the_tank_and_leaves_as_heat(coil):
    net = pyramider.network(*coil, resistance=1e-3)
    shot = pyramider.discharge(net)
    assert np.all(shot.gate == 1) and shot.input_energy == 0
    times, states = shot.t, shot.x
    stored = net.energy(states)
    assert np.count_nonzero(states[0]) == 1
    assert net.voltages(states[0])[0] == -1000.0
    assert stored[0] == pytest.approx(11.0)
    assert np.all(np.diff(stored) <= 0)
    assert np.min(net.primary_current(states)) < 0 < np.max(net.primary_current(states))
    action = simpson(net.currents(states) ** 2, x=times, axis=0)
    heat = action @ net.resistances[net.index(1, 1.0)]
    assert stored[0] - stored[-1] == pytest.approx(heat, rel=1e-6)
    assert 0 < 1e-3 * action[0] < heat


def test_tables_show_the_split_and_first_transfer(coil, capsys):
    design, _, _ = coil
    pyramider.cold(design)
    cold = capsys.readouterr().out
    bare, loaded = (
        float(cold.split(name)[1].split()[0]) for name in ("bare:", "sphere:")
    )
    assert bare > loaded
    pyramider.pulse(design)
    rows = np.genfromtxt(capsys.readouterr().out.splitlines()[1:], names=True)
    nominal, smaller, lower, higher, lossy = rows
    low, high = nominal["lo_kHz"] * 1e3, nominal["hi_kHz"] * 1e3
    assert low < loaded * 1e3 < high
    assert nominal["tV_us"] * 1e-6 == pytest.approx(
        0.5 / (high - low), abs=0.25 / 113e3
    )
    assert (
        smaller["lo_kHz"] > nominal["lo_kHz"] and smaller["hi_kHz"] > nominal["hi_kHz"]
    )
    assert lower["k1"] < nominal["k1"] < higher["k1"]
    assert lossy["kV"] < nominal["kV"] and lossy["switch_J"] > 0


def test_gate_window_ends_at_first_energy_maximum_among_diode_returns(coil, capsys):
    """With equal switch and diode resistances the whole shot has one state matrix."""
    net = pyramider.network(*coil, capacitance=46 * 0.47e-6)
    shot = pyramider.discharge(net, 1200.0)
    matrix = net.a[net.index(1, 1.0)]
    reference = solve_ivp(
        lambda t, x: matrix @ x,
        (0.0, shot.t[-1]),
        shot.x[0],
        events=lambda t, x: x[0],
        method="DOP853",
        rtol=1e-10,
        atol=1e-12,
    )
    zeros = reference.t_events[0]
    returns = reference.y_events[0][::2]
    energy = 0.5 * (
        net.currents(returns)[:, 1:] ** 2 @ net.inductances.diagonal()[1:]
        + net.voltages(returns)[:, 1:] ** 2 @ net.capacitances[1:]
    )
    peak = energy.argmax()
    assert peak == 3
    start, end = pyramider.gate_window(shot)
    window = zeros[2 * peak - 1 : 2 * peak + 1]
    assert shot.t[[start, end]] == pytest.approx(window, abs=1e-12)
    assert np.all(shot.primary_current[start + 1 : end] < 0)
    with pytest.raises(ValueError):
        pyramider.gate_window(pyramider.discharge(net, duration=zeros[2 * peak + 1]))
    pyramider.gate(coil[0])
    rows = np.genfromtxt(capsys.readouterr().out.splitlines(), names=True)
    assert rows["uF"][0] == pytest.approx(46 * 0.47)
    assert rows["secondary_J"][0] == pytest.approx(energy[peak], abs=0.005)
    assert rows["gate_us"][0] == pytest.approx(window.mean() * 1e6, abs=0.005)
    assert np.all(rows["peak_us"] < rows["diode_us"])
    assert np.all(rows["diode_us"] < rows["gate_us"])
    assert np.all(rows["gate_us"] < rows["zero_us"])


def test_a_seeded_channel_draws_its_power_from_the_shot(coil, capsys):
    design, _, _ = coil
    pyramider.arc(design)
    rows = np.genfromtxt(capsys.readouterr().out.splitlines(), names=True)
    cold, seeded = rows[rows["seed_mm"] == 0], rows[rows["seed_mm"] > 0]
    assert np.all(cold["max_m"] == 0)
    assert np.all(seeded["max_m"] > seeded["seed_mm"] / 1e3)
    assert np.all(seeded["kV"] < cold["kV"])
    assert np.all(seeded["kW_arc"] < seeded["kW800"])
    assert np.all(seeded["kW_arc"] > 0)
    assert np.all(seeded["peak_MW"] * 1e3 > seeded["kW_arc"])
    assert seeded["kW800"][-1] == pytest.approx(12.672, abs=0.005)
