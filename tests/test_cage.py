"""Top loads of several parts, cages of wire, and the field on a thin ring."""

import math
from dataclasses import replace

import numpy as np
import pytest
from scipy.constants import epsilon_0

from thirdlight import io, pair, secondary
from thirdlight.discharge import breakout, critical_field
from thirdlight.discharge.channel import TreeChannel
from thirdlight.discharge.dbm import Growth
from thirdlight.em import capacitance
from thirdlight.em.wire import wire_field
from thirdlight.geometry import Cage, Design, Primary, Solenoid, Sphere, Toroid

SECONDARY = Solenoid(radius=0.05, length=0.30, turns=60, wire_diameter=3e-4, base=0.02)
PRIMARY = Primary(inner_radius=0.08, turns=5.0, pitch=0.01, base=0.025)
TOP_LOAD = Toroid(major_radius=0.09, minor_radius=0.03, height=0.36)
LOWER = Toroid(major_radius=0.06, minor_radius=0.01, height=0.325)
ENVELOPE = Toroid(major_radius=0.3, minor_radius=0.08, height=5.0)


def coil(**changes):
    """Small coil under a toroid."""
    spec = {
        "secondary": SECONDARY,
        "primary": PRIMARY,
        "top_load": TOP_LOAD,
        "sections": 20,
        "top_load_sections": 12,
    }
    return Design(**{**spec, **changes})


def functional(design):
    """Breakout functional of a design, its ladder and its modes."""
    rungs = secondary.ladder(design)
    modes = secondary.eigenmodes(rungs, 3)
    return breakout.from_modes(design, rungs, modes), rungs, modes


def free(part, sections=512):
    """Rings and unit-potential charges of a part far from any ground."""
    rings = part.discretise(sections)
    return rings, capacitance.unit_potential_charges(rings, ground_plane=False)


def cage(count, fraction):
    """``count`` wires on the envelope, of radius ``fraction`` of their spacing."""
    spacing = 2.0 * math.pi * ENVELOPE.minor_radius / count
    wires = Cage.on_toroid(
        ENVELOPE.major_radius,
        ENVELOPE.minor_radius,
        ENVELOPE.height,
        count,
        fraction * spacing,
    )
    return wires, spacing


def test_a_list_of_one_part_is_that_part_bit_for_bit():
    single, listed = coil(), coil(top_load=[TOP_LOAD])
    assert listed.top_load == (TOP_LOAD,)
    one, rungs, _ = functional(single)
    other, again, _ = functional(listed)
    assert np.array_equal(rungs.C, again.C)
    assert np.array_equal(rungs.charge, again.charge)
    assert np.array_equal(one.field, other.field)
    assert np.array_equal(one.critical, other.critical)


def test_a_cage_of_wires_a_spacing_over_two_pi_thick_is_its_envelope():
    """A grid of radius s / 2 pi charges as the surface through its wires does."""
    solid = free(ENVELOPE)[1].sum()
    errors = [
        abs(free(cage(count, 0.5 / math.pi)[0])[1].sum() / solid - 1.0)
        for count in (4, 8, 64)
    ]
    assert errors[0] > errors[1] > errors[2]
    assert errors[2] < 5e-4


@pytest.mark.parametrize("fraction", [0.05, 0.02])
def test_a_thinner_cage_is_the_envelope_set_back_by_the_grid_s_depth(fraction):
    """Wires of radius r at spacing s act as a surface (s / 2 pi) ln(s / 2 pi r) inside."""
    wires, spacing = cage(64, fraction)
    depth = spacing / (2.0 * math.pi) * math.log(1.0 / (2.0 * math.pi * fraction))
    inner = replace(ENVELOPE, minor_radius=ENVELOPE.minor_radius - depth)
    assert free(wires)[1].sum() < 0.995 * free(ENVELOPE)[1].sum()
    assert free(wires)[1].sum() == pytest.approx(free(inner)[1].sum(), rel=5e-4)


@pytest.mark.parametrize("slender", [0.02, 0.01, 0.005])
def test_a_lone_thin_ring_carries_the_field_of_the_resolved_torus(slender):
    """One ring against the same torus cut into bands, at its outer equator.

    The mean is V / (r ln(8a / r)), the thin torus's, and the outside stands
    (r / a)(ln(8a / r) - 3/2) above it, to second order in r / a.
    """
    major, minor = 0.3, 0.3 * slender
    rings, charges = free(Cage(minor, ((major, 50.0),)))
    mean = 1.0 / (minor * math.log(8.0 / slender))
    assert capacitance.surface_field(rings, charges)[0] == pytest.approx(mean)
    bands, resolved = free(Toroid(major, minor, 50.0), 1024)
    peak = capacitance.surface_field(bands, resolved).max()
    assert peak > 1.02 * mean
    assert wire_field(rings, charges, False)[0] == pytest.approx(
        peak, rel=4.0 * slender**2
    )


def test_a_grid_s_wires_carry_one_plus_s_over_two_pi_r_of_the_field_they_screen():
    """The outermost wire against the solid envelope's field there, as the grid refines."""
    bands, charges = free(ENVELOPE)
    screened = capacitance.surface_field(bands, charges)
    theta = 2.0 * np.pi * (np.arange(len(bands)) + 0.5) / len(bands)
    errors = []
    for count in (32, 64, 128):
        wires, spacing = cage(count, 0.05)
        rings, held = free(wires)
        local = np.interp(math.pi / count, theta, screened)
        ratio = wire_field(rings, held, False)[0] / local
        errors.append(abs(ratio / (1.0 + 1.0 / (2.0 * math.pi * 0.05)) - 1.0))
        assert spacing / wires.wire_radius == pytest.approx(20.0)
    assert errors[0] > 1.8 * errors[1] > 3.2 * errors[2]
    assert errors[2] < 1e-2


def test_a_second_toroid_shares_the_top_node_and_its_charge():
    """Both parts sit at the top potential, so the pair holds more than either."""
    both = coil(top_load=(TOP_LOAD, LOWER))
    assert both.electrodes == (TOP_LOAD, LOWER)
    assert len(both.top_load_rings()) == 24
    assert list(both.top_load_curvature()) == [0.03] * 12 + [0.01] * 12
    alone = secondary.ladder(coil()).C[-1, -1]
    joined = secondary.ladder(both).C[-1, -1]
    apart = joined - secondary.ladder(coil(top_load=LOWER)).C[-1, -1]
    assert alone < joined < alone + apart + alone
    assert secondary.resonance(both).f[0] < secondary.resonance(coil()).f[0]


def test_a_pair_s_electrode_is_all_of_its_parts():
    both = coil(top_load=(TOP_LOAD, LOWER))
    assert pair.electrode_radius(both) == TOP_LOAD.outer_radius
    height = pair.electrode_height(both)
    assert pair.electrode_height(coil(top_load=LOWER)) < height
    assert height < pair.electrode_height(coil())
    rings = both.top_load_rings()
    charges = capacitance.unit_potential_charges(rings, both.ground_plane)
    assert height == pytest.approx(charges @ rings.z / charges.sum())


def test_a_rim_breaks_out_before_the_toroid_it_stands_off():
    """A thin ring outside the equator: its wire field in the first mode, and Peek's on it."""
    rim = Cage(0.0005, ((0.135, 0.36),))
    plain, _, _ = functional(coil())
    ringed, rungs, modes = functional(coil(breakout=rim))
    assert ringed.critical[-1] == pytest.approx(critical_field(0.0005))
    charge = rungs.charge @ breakout.shapes(modes)[:, 0]
    direct = wire_field(rungs.rings, charge, True)[-1]
    assert ringed.field[-1, 0] == pytest.approx(direct, rel=1e-12)
    assert direct > 1.05 * abs(charge[-1]) / (epsilon_0 * rungs.rings.area[-1])
    assert ringed.voltage < 0.5 * plain.voltage
    state = np.array([1.0, 0.3, -0.2])
    assert int(np.argmax(ringed.profile(state) / ringed.critical)) == 12


def test_a_cage_top_load_breaks_out_on_its_wires():
    """Thirty-two wires in place of the tube: more field, on a far smaller radius."""
    wires = Cage.on_toroid(0.09, 0.03, 0.36, 32, 0.0005)
    solid, _, _ = functional(coil(top_load_sections=32))
    caged, rungs, _ = functional(coil(top_load=wires))
    assert rungs.top == 32
    assert np.all(caged.critical == critical_field(0.0005))
    grid = 1.0 + 2.0 * math.pi * 0.03 / 32 / (2.0 * math.pi * 0.0005)
    ratio = np.abs(caged.field[:, 0]).max() / np.abs(solid.field[:, 0]).max()
    assert ratio == pytest.approx(grid, rel=0.1)


def test_parts_load_from_mappings_and_round_trip():
    spec = {
        "secondary": io.to_dict(SECONDARY),
        "primary": io.to_dict(PRIMARY),
        "top_load": [
            {"kind": "toroid", **io.to_dict(TOP_LOAD)},
            {
                "kind": "cage",
                "major_radius": 0.06,
                "minor_radius": 0.01,
                "height": 0.325,
                "rings": 6,
                "wire_radius": 0.001,
            },
            {"kind": "cage", "wire_radius": 0.001, "points": [[0.02, 0.33]]},
        ],
        "breakout": {
            "kind": "ring",
            "radius": 0.135,
            "height": 0.36,
            "wire_radius": 0.0005,
        },
    }
    design = Design.from_dict(spec)
    assert design.loads[0] == TOP_LOAD
    assert design.loads[1] == Cage.on_toroid(0.06, 0.01, 0.325, 6, 0.001)
    assert design.loads[2] == Cage(0.001, ((0.02, 0.33),))
    assert design.breakout == Cage(0.0005, ((0.135, 0.36),))
    assert design.top_load_wires().sum() == 8
    emitted = io.to_dict(design)
    assert [part["kind"] for part in emitted["top_load"]] == ["toroid", "cage", "cage"]
    assert Design.from_dict(emitted) == design
    point = coil(breakout=Sphere(0.004, 0.40))
    assert "kind" not in io.to_dict(point)["breakout"]


def test_a_breakout_ring_must_clear_every_part():
    with pytest.raises(ValueError, match="intersects"):
        coil(top_load=(TOP_LOAD, LOWER), breakout=Cage(0.001, ((0.065, 0.33),)))
    assert coil(top_load=(TOP_LOAD, LOWER), breakout=Cage(0.001, ((0.14, 0.36),)))


def test_a_grown_channel_roots_on_the_rim_or_the_outermost_part():
    growth = Growth(step=0.02, radius=0.01)
    kwargs = {"frequency": 1.0e5, "growth": growth}
    both = coil(top_load=(LOWER, TOP_LOAD))
    onset, _, _ = functional(both)
    model = TreeChannel.from_design(both, onset, **kwargs)
    assert model.seed == (TOP_LOAD.outer_radius, 0.0, TOP_LOAD.height)
    rimmed = coil(breakout=Cage(0.0005, ((0.135, 0.36),)))
    onset, _, _ = functional(rimmed)
    model = TreeChannel.from_design(rimmed, onset, **kwargs)
    assert model.seed == (0.1355, 0.0, 0.36)
    assert model.direction == (1.0, 0.0, 0.0)
