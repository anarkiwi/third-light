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
from thirdlight.circuit import Tank, from_modes, join, tune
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


SERIES = ("primary_current", "top_voltage", "tank_voltage")
SPARK = (*SERIES, "streamer_current")


def assert_follows(result, reference, sign=1.0, until=math.inf, rel=1e-9, names=SERIES):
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
    for name in names:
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
    """``base`` with mode 1 on the pair's branch capacitance c / (1 + sign c p12).

    The network is rebuilt through ``from_modes`` at the branch frequency, with
    the modal Q restated so the loop resistance is the one ``base`` carries.
    """
    net, eigen = base.network, base.eigen
    c_m = eigen.c_m.copy()
    c_m[0] /= 1.0 + sign * c_m[0] * coefficient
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


def test_a_join_refuses_top_nodes_that_store_no_energy():
    """The branch between the tops may not make the pair's stored energy indefinite."""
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


@pytest.mark.parametrize("polarity", [(1, -1), (1, 1)], ids=["antiphase", "in phase"])
def test_an_identical_pair_s_sparks_are_the_lone_machine_s_on_its_branch(
    single, polarity
):
    """Each tower breaks out and grows the channel a lone machine on c / (1 +- c p12) does.

    One mode makes the reduction exact: the channel is on its own top node, whose
    potential the branch capacitance alone decides.
    """
    streamer = single.streamer()
    twin = pair.Twin(single, single, 0.8, polarity)
    sign = polarity[0] * polarity[1]
    result = twin.run(200e-6, streamers=(streamer, streamer), gap=math.inf)
    reference = branch(single, sign, twin.pair.coefficient).run(
        200e-6, step=twin.step, streamer=streamer
    )
    assert reference.length[0] == 0.0 and reference.length.max() > 1.0
    assert_follows(result.a, reference, names=SPARK)
    assert_follows(result.b, reference, sign, names=SPARK)
    for own in (result.a, result.b):
        assert own.length.max() == pytest.approx(reference.length.max(), rel=1e-9)
        assert own.channel_state == pytest.approx(reference.channel_state, rel=1e-9)
        assert own.dissipation == pytest.approx(reference.dissipation, rel=1e-9)
    assert result.length.shape == result.streamer_power.shape == (len(result), 2)
    assert np.array_equal(result.length[:, 1], result.b.length)
    assert np.array_equal(result.streamer_power[:, 0], result.a.streamer_power)


@pytest.mark.parametrize("polarity", [(1, -1), (1, 1)], ids=["antiphase", "in phase"])
def test_higher_modes_meet_the_branch_at_the_top_node_and_not_in_mode_1(polarity):
    """With two modes the mode-1 branch reduction holds to 1 %, the towers mirrored exactly.

    The branch is a capacitor on the top node, which every mode is forced by; a
    lone machine with it folded into mode 1 misses what it does to the second.
    """
    base = machine()
    streamer = base.streamer()
    twin = pair.Twin(base, base, 0.8, polarity)
    sign = polarity[0] * polarity[1]
    result = twin.run(200e-6, streamers=(streamer, streamer), gap=math.inf)
    reference = branch(base, sign, twin.pair.coefficient).run(
        200e-6, step=twin.step, streamer=streamer
    )
    for name in ("length", "top_voltage", "primary_current"):
        got, want = (np.abs(getattr(run, name)).max() for run in (result.a, reference))
        assert got == pytest.approx(want, rel=1e-2)
        assert got != pytest.approx(want, rel=1e-5)
    peak = np.abs(result.a.top_voltage).max()
    assert (
        np.abs(result.b.top_voltage - sign * result.a.top_voltage).max() < 1e-9 * peak
    )
    assert result.b.length == pytest.approx(result.a.length, rel=1e-9)


def test_sparking_towers_far_apart_run_as_their_own_machines(towers):
    """Unlike towers with unlike channels, and a tower without one, each as it runs alone.

    A channel grows on the top voltage held over an interval, first order in it,
    and a pair's intervals are cut by either tower's events: the lengths agree
    to that and not to rounding, closer at a finer step.
    """
    twin = pair.Twin(*towers, 1e4)
    models = towers[0].streamer(), towers[1].streamer(resistance=1.0e5)
    misses = []
    for divisor in (1, 4):
        step = twin.step / divisor
        result = twin.run(120e-6, step=step, streamers=models)
        for own, base, model in zip((result.a, result.b), towers, models):
            lone = base.run(120e-6, step=step, streamer=model)
            length = np.interp(lone.t, own.t, own.length)
            misses.append(np.abs(length - lone.length).max() / lone.length.max())
            assert own.input_energy == pytest.approx(lone.input_energy, rel=1e-4)
            assert own.network.streamer[0] == model.resistance
    assert max(misses) < 1e-4
    assert max(misses[2:]) < 0.5 * max(misses[:2])
    assert result.a.length.max() > 1.1 * result.b.length.max() > 0.5
    bare = twin.run(120e-6, step=step, streamers=(models[0], None))
    assert bare.b.network.streamer is None and not bare.b.length.any()
    assert bare.b.channel_state is None
    assert bare.a.length.max() == pytest.approx(result.a.length.max(), rel=1e-4)


@pytest.mark.parametrize("divisor,tol", [(1, 1e-4), (4, 1e-5)])
def test_the_energy_ledger_closes_around_a_pair_and_both_its_channels(
    towers, divisor, tol
):
    """Bus energy in is what the towers and their channels dissipate and the pair stores."""
    twin = pair.Twin(*towers, 0.8)
    models = towers[0].streamer(), towers[1].streamer(resistance=1.0e5)
    result = twin.run(
        80e-6,
        step=twin.step / divisor,
        streamers=models,
        lengths=(0.05, 0.1),
        gap=math.inf,
    )
    stored = result.energy[-1] - result.energy[0]
    residual = result.input_energy - result.dissipation - stored
    assert abs(residual) < tol * result.input_energy
    for own in (result.a, result.b):
        channel = own.channel_energies.sum() + own.loss[-1]
        assert channel > 0.05 * own.dissipation
        assert own.loss[-1] > 0.0 and np.ptp(own.channel) > 0.0


@pytest.mark.parametrize("sign", [-1.0, 1.0], ids=["antiphase", "in phase"])
def test_an_arc_between_the_tops_damps_only_what_moves_across_it(sign):
    """In antiphase each tower is its branch capacitance beside half the arc to ground.

    That is a parallel r, l and c, ringing at sqrt(omega^2 - alpha^2) under
    alpha = 1 / (2 r c). In phase no voltage stands across the arc at all.
    """
    ohms = 4.0e6
    matrix = pair.maxwell_capacitance(C_TOP, C_TOP, P12)
    joint = join(tower(), tower(), matrix, 1.0 / ohms)
    branch_c = C_TOP / (1.0 + sign * C_TOP * P12)
    decay = 0.0 if sign > 0.0 else 1.0 / (ohms * branch_c)
    omega = math.sqrt(1.0 / (L_TOP * branch_c) - decay**2)
    result = ring(joint, (1000.0, sign * 1000.0), 40.0 / F_TOP)
    amplitude, misfit = fit(
        result.t, result.a.top_voltage, omega / (2.0 * math.pi), decay
    )
    assert misfit < 1e-9
    assert amplitude[0] == pytest.approx(1000.0, rel=1e-9)
    assert (result.energy[-1] < 0.5 * result.energy[0]) == (sign < 0.0)
    assert np.abs(result.b.top_voltage - sign * result.a.top_voltage).max() < 1e-6


def sparking(towers, polarity=(1, -1), **changes):
    """A close pair of unlike towers with unlike, fast-cooling channels, and its run."""
    twin = pair.Twin(*towers, 0.8, polarity)
    models = (
        towers[0].streamer(cooling=2.0e-5),
        towers[1].streamer(cooling=2.0e-5, resistance=1.0e5),
    )
    return twin, models, twin.run(260e-6, streamers=models, **changes)


def test_two_channels_that_span_the_gap_join_into_an_arc(towers):
    """The run is the unjoined one until the reaches span the gap, then one conductance.

    The arc carries (V_a - V_b) / R out of one top node and into the other, R
    the two channels' resistances in series, and neither branch to ground is left.
    """
    twin, models, result = sparking(towers)
    apart = sparking(towers, gap=math.inf)[2]
    first = int(np.argmax(result.arc))
    assert 0 < first and not apart.arc.any()
    reach = result.length.sum(axis=1)
    across = np.abs(result.a.top_voltage - result.b.top_voltage)
    struck = (reach >= twin.pair.gap) & (across > models[0].gradient * reach)
    struck &= result.length.all(axis=1)
    assert struck[first] and not struck[:first].any()
    assert reach[:first].max() > twin.pair.gap
    for own, lone in ((result.a, apart.a), (result.b, apart.b)):
        assert np.array_equal(own.x[:first], lone.x[:first])
        assert np.array_equal(own.length[:first], lone.length[:first])
    held = result.arc
    ohms = models[0].resistance + models[1].resistance
    across = (result.a.top_voltage - result.b.top_voltage)[held]
    assert result.arc_current[held] == pytest.approx(across / ohms, rel=1e-12)
    assert result.a.streamer_current[held] == pytest.approx(across / ohms, rel=1e-12)
    assert result.b.streamer_current[held] == pytest.approx(-across / ohms, rel=1e-12)
    assert not result.arc_current[~held].any()
    assert not result.a.channel[held].any() and not result.b.channel[held].any()
    assert np.abs(across).max() > 1e4


@pytest.mark.parametrize("divisor,tol", [(1, 1e-4), (4, 1e-5)])
def test_the_energy_ledger_closes_through_an_arc_striking_and_going_out(
    towers, divisor, tol
):
    """Bus energy in is dissipation and storage, across the join and the arc's end.

    The arc outlasts the burst until the channels cool short of the gap; the
    branches to ground then return uncharged, and no change makes energy.
    """
    twin, _, result = sparking(towers, step=pair.Twin(*towers, 0.8).step / divisor)
    stored = result.energy[-1] - result.energy[0]
    residual = result.input_energy - result.dissipation - stored
    assert abs(residual) < tol * result.input_energy
    held = result.arc
    last = len(held) - 1 - int(np.argmax(held[::-1]))
    assert held.any() and not held[-1]
    assert result.t[last] > twin.a.driver.interrupter.on_time
    for own in (result.a, result.b):
        assert np.all(np.diff(own.loss) >= 0.0)
        assert own.network.streamer_voltage(own.x)[last + 1] == 0.0
        assert own.channel[last + 1] > 0.0
    heat = sum(np.diff(own.loss)[held[:-1]].sum() for own in (result.a, result.b))
    assert heat > 0.2 * result.dissipation


def test_towers_in_phase_never_join(single):
    """Reaches that span the gap do not bridge it without a voltage across it."""
    twin, _, result = sparking((single, single), polarity=(1, 1))
    assert result.length.sum(axis=1).max() > 2.0 * twin.pair.gap
    assert not result.arc.any()


def test_an_arc_between_arc_law_channels_takes_their_conductances(towers):
    """Joined, the resistance is the two channels' own 1 / g in series, as it moves."""
    twin = pair.Twin(*towers, 0.8)
    models = tuple(tower.arc(cooling=2.0e-5) for tower in towers)
    result = twin.run(260e-6, streamers=models)
    held = result.arc
    assert held.any() and not held[0]
    ohms = (result.a.resistance + result.b.resistance)[held]
    assert ohms.max() > 2.0 * ohms.min()
    across = (result.a.top_voltage - result.b.top_voltage)[held]
    assert result.arc_current[held] == pytest.approx(across / ohms, rel=1e-12)
    stored = result.energy[-1] - result.energy[0]
    residual = result.input_energy - result.dissipation - stored
    assert abs(residual) < 1e-4 * result.input_energy
