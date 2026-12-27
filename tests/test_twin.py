"""Two driven towers in the time domain: the joined network, its run and its limits."""

import copy
import math
from dataclasses import replace

import numpy as np
import pytest
from numpy.polynomial import Polynomial
from test_machine import SPEC
from test_stepping import BLOCKED, IDEAL, driver

from thirdlight import pair
from thirdlight.circuit import Tank, from_modes, join, tune, with_streamer
from thirdlight.control import Interrupter, Limiter, Melody
from thirdlight.machine import Machine
from thirdlight.secondary import Modes
from thirdlight.solver import simulate_pair
from thirdlight.thermal.ledger import integrate

C_TOP, L_TOP, L_P = 20.0e-12, 30.0e-3, 1.0e-5
F_TOP = 1.0 / (2.0 * math.pi * math.sqrt(L_TOP * C_TOP))
STEP = 1.0 / (256.0 * F_TOP)
P12 = 0.05 / C_TOP
SILENT = Melody(notes=((1.0, 1.0, 69.0),), on_time=1e-4)


def tower(l_m=(L_TOP,), c_m=(C_TOP,), k=0.0):
    """A lossless tower on an ideal bridge, its modes given as top-referred l and c."""
    l_m, c_m = np.asarray(l_m, dtype=float), np.asarray(c_m, dtype=float)
    f = 1.0 / (2.0 * math.pi * np.sqrt(l_m * c_m))
    zero = np.zeros((len(f), 1))
    modes = Modes(f=f, v=zero, i=zero, l_m=l_m, c_m=c_m, z=zero)
    lossless = np.full(len(f), np.inf)
    tank = Tank(tune(L_P, f[0]))
    return from_modes(modes, np.full(len(f), k), lossless, L_P, tank, IDEAL)


def joined(first, second, p12=P12):
    """Two towers joined by the Maxwell matrix of their mode-1 capacitances."""
    c_a, c_b = first.capacitances[1], second.capacitances[1]
    return join(first, second, pair.maxwell_capacitance(c_a, c_b, p12))


def ring(joint, tops, duration, step=STEP, load=None):
    """Undriven ring-down of a joined pair from mode-1 voltages ``tops``."""
    x0 = [np.zeros(net.size) for net in joint.towers]
    for state, net, top in zip(x0, joint.towers, tops):
        state[net.loops + 1] = top
    idle = (driver(bus=0.0), driver(bus=0.0))
    return simulate_pair(joint, idle, duration, step, load, x0)


def fit(t, signal, frequencies, decay=0.0):
    """Amplitudes of damped cosines at ``frequencies`` under ``signal``, and the misfit.

    The misfit is the largest sample left over, as a fraction of the signal's peak.
    """
    phase = 2.0 * math.pi * t[:, None] * np.atleast_1d(frequencies)
    basis = np.exp(-decay * t)[:, None] * np.hstack([np.cos(phase), np.sin(phase)])
    amplitude = np.linalg.lstsq(basis, signal, rcond=None)[0]
    return amplitude, np.abs(basis @ amplitude - signal).max() / np.abs(signal).max()


def switchings(result):
    """Samples at which a run's gate command changes."""
    return np.flatnonzero(np.diff(result.gate)) + 1


def assert_follows(result, reference, sign=1.0, until=math.inf, rel=1e-9):
    """A tower is ``sign`` times a lone run wherever that run's bridge changes state.

    The two runs share no sample grid, a step being measured from the last
    event of either tower, but each lands on its own bridge's events; the gate
    commands are held to as well, and the end of a run compared throughout.
    """
    events = np.flatnonzero(np.diff(reference.state)) + 1
    events = np.append(
        events[reference.t[events] <= until], -1 if until == math.inf else 0
    )
    instants = reference.t[events]
    index = np.searchsorted(result.t, instants * (1.0 - rel))
    assert np.abs(result.t[index] - instants).max() < rel * reference.t[-1]
    for name in ("primary_current", "top_voltage", "tank_voltage"):
        got, want = getattr(result, name), getattr(reference, name)
        assert np.abs(got[index] - sign * want[events]).max() < rel * np.abs(want).max()
    ours, theirs = switchings(result), switchings(reference)
    assert np.array_equal(result.gate[ours], sign * reference.gate[theirs])
    assert result.t[ours] == pytest.approx(reference.t[theirs], rel=rel)


def machine(turns=1200, **changes):
    """The example machine on a coarse ladder, with ``turns`` on the secondary."""
    spec = copy.deepcopy(SPEC)
    spec.update(sections=20, top_load_sections=8, **changes)
    spec["secondary"]["turns"] = turns
    return Machine.from_dict(spec)


@pytest.fixture(name="single", scope="module")
def one_mode():
    """A machine carrying the driven mode alone, which a branch capacitance reduces."""
    return machine(modes=1)


@pytest.fixture(name="towers", scope="module")
def detuned():
    """Two machines of two modes each, 4 % apart in frequency."""
    return machine(), machine(turns=1150)


def branch(base, sign, coefficient):
    """``base`` with its mode on the pair's branch capacitance c / (1 + sign c p12).

    The network is rebuilt through ``from_modes`` at the branch frequency, with
    the modal Q restated so the loop resistance is the one ``base`` carries.
    """
    net, eigen = base.network, base.eigen
    c_m = eigen.c_m / (1.0 + sign * eigen.c_m * coefficient)
    f = eigen.f * np.sqrt(eigen.c_m / c_m)
    ladder = np.diagonal(net.inductances)
    reduced = from_modes(
        replace(eigen, c_m=c_m, f=f),
        net.inductances[0, 1:] / np.sqrt(ladder[0] * ladder[1:]),
        2.0 * math.pi * f * eigen.l_m / net.resistances[BLOCKED, 1:],
        ladder[0],
        base.tank,
        base.bridge,
        base.bus,
    )
    return replace(base, network=reduced)


@pytest.mark.parametrize("detune", [0.0, 0.03])
def test_a_cold_pair_rings_at_the_two_split_frequencies(detune):
    """Charge on one top node rings both towers at the split, antiphase below."""
    l_b = L_TOP / (1.0 + detune) ** 2
    split = pair.coupled_modes(L_TOP, l_b, pair.maxwell_capacitance(C_TOP, C_TOP, P12))
    joint = joined(tower(), tower(l_m=(l_b,)))
    result = ring(joint, (1000.0, 0.0), 40.0 / split.f[0])
    assert np.all(result.a.state == BLOCKED) and np.all(result.b.state == BLOCKED)
    own, misfit_a = fit(result.t, result.a.top_voltage, split.f)
    other, misfit_b = fit(result.t, result.b.top_voltage, split.f)
    assert max(misfit_a, misfit_b) < 1e-9
    assert own[0] * other[0] < 0.0 < own[1] * other[1]


@pytest.mark.parametrize("sign", [-1.0, 1.0], ids=["antiphase", "in phase"])
def test_every_mode_of_a_tower_is_forced_by_the_branch_at_its_top_node(sign):
    """An identical pair moving as one is a tower with a capacitor on its top node.

    The capacitor is the branch's excess c / (1 + sign c p12) - c over mode 1, and
    the resonances are the zeros of the top node's admittance with it in place:
    1 = x dC sum_m l_m / (1 - x l_m c_m) in x = omega^2, a quadratic for two modes.
    """
    l_m, c_m = np.array([L_TOP, L_TOP / 72.0]), np.array([C_TOP, 8.0 * C_TOP])
    excess = C_TOP / (1.0 + sign * C_TOP * P12) - C_TOP
    x = Polynomial([0.0, 1.0])
    poles = [1.0 - l * c * x for l, c in zip(l_m, c_m)]
    admittance = poles[0] * poles[1] - excess * x * (
        l_m[0] * poles[1] + l_m[1] * poles[0]
    )
    expected = np.sqrt(np.sort(admittance.roots().real)) / (2.0 * math.pi)
    joint = joined(tower(l_m, c_m), tower(l_m, c_m))
    result = ring(joint, (1000.0, sign * 1000.0), 40.0 / expected[0])
    assert fit(result.t, result.a.top_voltage, expected)[1] < 1e-9
    assert fit(result.t, result.a.top_voltage, expected[:1])[1] > 1e-4
    mirrored = np.abs(result.b.top_voltage - sign * result.a.top_voltage).max()
    assert mirrored < 1e-9 * 1000.0


def test_a_lossless_pair_conserves_energy_through_its_bridges():
    """Two detuned two-mode towers trade a fixed energy, the branch's share included."""
    l_m, c_m = np.array([L_TOP, L_TOP / 72.0]), np.array([C_TOP, 8.0 * C_TOP])
    joint = joined(tower(l_m, c_m, k=0.2), tower(l_m / 1.05, c_m, k=0.15))
    result = ring(joint, (1000.0, 0.0), 60.0 / F_TOP)
    assert np.any(result.a.state != BLOCKED) and np.any(result.b.state != BLOCKED)
    assert np.abs(result.energy / result.energy[0] - 1.0).max() < 1e-10
    assert result.b.energy.max() > 0.1 * result.energy[0]
    assert np.abs(result.a.energy + result.b.energy - result.energy).max() > 0.0


@pytest.mark.parametrize("ratio", [0.25, 0.5, 2.0, 4.0])
def test_a_cold_pair_shares_its_energy_only_when_it_locks(ratio):
    """The two-level transfer coupling^2 / (coupling^2 + detune^2) is 1/2 at the threshold.

    One tower is charged and the other's peak share is read over a beat. The
    share is defined to the branch's own energy, which is first order in the
    coupling, and that is the tolerance.
    """
    matrix = pair.maxwell_capacitance(C_TOP, C_TOP, 0.02 / C_TOP)
    coupling = pair.coupling(matrix)
    l_b = L_TOP / (1.0 + ratio * coupling) ** 2
    split = pair.coupled_modes(L_TOP, l_b, matrix)
    detune = 2.0 * (split.f[1] - split.f[0]) / split.f.sum()
    detune = math.sqrt(detune**2 - coupling**2)
    joint = join(tower(), tower(l_m=(l_b,)), matrix)
    result = ring(joint, (1000.0, 0.0), 1.0 / (split.f[1] - split.f[0]), 4.0 * STEP)
    share = result.b.energy.max() / result.energy[0]
    assert share == pytest.approx(coupling**2 / (coupling**2 + detune**2), abs=coupling)
    assert (share > 0.5) == pair.locks(coupling, detune)


def test_a_load_on_one_top_node_drains_the_pair_through_it():
    """A resistor on one tower's top takes what the two towers lose between them.

    The current is held over an interval, so the energy it takes is that held
    current against the trapezoid of the top voltage, second order in the step.
    """
    joint = joined(tower(), tower())
    held = ring(
        joint, (1000.0, 0.0), 30.0 / F_TOP, load=lambda t, tops: (0.0, tops[1] / 2e6)
    )
    assert np.all(held.a.u[:, 1] == 0.0)
    drained = integrate(held.t, held.b.u[:, 1], held.b.top_voltage)
    lost = held.energy[0] - held.energy[-1]
    assert lost == pytest.approx(drained, rel=(2.0 * math.pi / 256.0) ** 2)
    assert 0.05 < lost / held.energy[0] < 0.95


def test_a_join_refuses_what_it_cannot_carry():
    """A streamer branch is one tower's alone, and the top nodes must store energy."""
    plain = tower()
    with pytest.raises(ValueError, match="streamer"):
        joined(with_streamer(plain, 1e5, 1e-12), plain)
    stiff = tower((L_TOP, L_TOP), (C_TOP, 0.01 * C_TOP))
    with pytest.raises(ValueError, match="indefinite"):
        joined(stiff, stiff, 0.5 / C_TOP)


@pytest.mark.parametrize("polarity", [(1, -1), (1, 1)], ids=["antiphase", "in phase"])
def test_an_identical_pair_is_one_machine_on_its_branch_capacitance(single, polarity):
    """Started together, each tower runs as a lone machine on c / (1 +- c p12).

    Both bridges, the dead time, the gate delay and a limiter that ends the
    burst are in the run; the second tower is the first under the start polarity.
    """
    sense = Limiter(threshold=1.0, burden=1.6, capacitance=1e-6, bleed=100.0)
    level = sense.held(0.6 * np.abs(single.run(100e-6).primary_current).max())
    sense = replace(sense, threshold=level)
    limited = replace(single, driver=replace(single.driver, limiter=sense))
    twin = pair.Twin(limited, limited, 0.8, polarity)
    sign = polarity[0] * polarity[1]
    reduced = branch(limited, sign, twin.pair.coefficient)
    assert reduced.frequency == pytest.approx(twin.pair.split.f[(sign + 1) // 2])
    result = twin.run(200e-6)
    reference = reduced.run(200e-6, step=twin.step)
    assert np.abs(reference.top_voltage).max() > 1e5
    assert_follows(result.a, reference)
    assert_follows(result.b, reference, sign)
    tripped = reference.t[np.argmax(reference.sense >= level)]
    assert 0.0 < tripped < limited.driver.interrupter.on_time
    assert result.a.sense[-1] == pytest.approx(reference.sense[-1], rel=1e-9)
    assert result.b.sense == pytest.approx(result.a.sense, rel=1e-9)


def test_towers_far_apart_run_as_their_own_machines(towers):
    """Unlike towers under unlike interrupters, each as it runs alone.

    A bridge left blocked after its burst starts to conduct again on the step
    grid, which the other tower's events move, so the tower whose burst ends is
    held to through the burst and the one still driven to the end of the run.
    """
    gating = Interrupter(on_time=60e-6, frequency=400.0)
    second = replace(towers[1], driver=replace(towers[1].driver, interrupter=gating))
    twin = pair.Twin(towers[0], second, 1e4)
    assert twin.pair.coupling < 1e-12
    result = twin.run(120e-6)
    assert_follows(result.a, towers[0].run(120e-6, step=twin.step))
    lone = second.run(120e-6, step=twin.step)
    assert_follows(result.b, lone, -1.0, until=gating.on_time)
    assert result.a.gate[result.t > 100e-6].any()
    assert not result.b.gate[result.t > 70e-6].any()


@pytest.mark.parametrize("divisor,tol", [(1, 1e-4), (4, 1e-5)])
def test_the_energy_ledger_closes_around_a_driven_pair(towers, divisor, tol):
    """What the two buses supply is what the towers dissipate and what the pair stores."""
    twin = pair.Twin(*towers, 0.8)
    result = twin.run(80e-6, step=twin.step / divisor)
    stored = result.energy[-1] - result.energy[0]
    residual = result.input_energy - result.dissipation - stored
    assert result.a.input_energy > 0.0 and result.b.input_energy > 0.0
    assert abs(residual) < tol * result.input_energy
    assert len(result) == len(result.t) == len(result.b)


@pytest.mark.parametrize("separation", [0.8, 1.5])
def test_detuned_machines_share_a_ring_down_only_when_the_pair_locks(
    towers, separation
):
    """Charge on one cold tower reaches the other in full only inside the threshold."""
    quiet = [
        replace(item, driver=replace(item.driver, interrupter=SILENT))
        for item in towers
    ]
    twin = pair.Twin(*quiet, separation)
    x0 = np.zeros(twin.a.network.size)
    x0[twin.a.network.loops + 1] = 1.0
    beat = 1.0 / np.diff(twin.pair.split.f)[0]
    result = twin.run(beat, x0=(x0,))
    assert not result.a.gate.any() and not result.b.gate.any()
    peaks = np.abs(result.b.top_voltage).max(), np.abs(result.a.top_voltage).max()
    assert (peaks[0] > math.sqrt(0.5) * peaks[1]) == twin.pair.locks


def test_a_cold_identical_twin_rings_at_the_pair_split(single):
    """The towers' sum and difference each ring at one split frequency, damped.

    Each branch is a series r, l and branch capacitance, so its ring is at
    sqrt(omega^2 - alpha^2) under the envelope alpha = r / 2 l.
    """
    quiet = replace(single, driver=replace(single.driver, interrupter=SILENT))
    twin = pair.Twin(quiet, quiet, 0.8)
    net = quiet.network
    x0 = np.zeros(net.size)
    x0[net.loops + 1] = 1.0
    result = twin.run(30.0 / quiet.frequency, x0=(x0,))
    decay = net.resistances[BLOCKED, 1] / (2.0 * net.inductances[1, 1])
    split = twin.pair.split.f
    damped = np.sqrt(split**2 - (decay / (2.0 * math.pi)) ** 2)
    tops = result.a.top_voltage, result.b.top_voltage
    for signal, frequency in zip((tops[0] - tops[1], tops[0] + tops[1]), damped):
        assert fit(result.t, signal, frequency, decay)[1] < 1e-9
    assert split[0] < quiet.frequency < split[1]
