"""Conductors held at ground in the charge solve, and a lumped top capacitance."""

import math
from dataclasses import replace

import numpy as np
import pytest
from scipy.constants import epsilon_0

from thirdlight import io, secondary
from thirdlight.discharge import breakout
from thirdlight.em import capacitance
from thirdlight.geometry import Cage, Design, Primary, Rings, Solenoid, Sphere, Toroid

SECONDARY = Solenoid(radius=0.05, length=0.30, turns=60, wire_diameter=3e-4, base=0.02)
PRIMARY = Primary(inner_radius=0.08, turns=5.0, pitch=0.01, base=0.025)
TOP_LOAD = Toroid(major_radius=0.09, minor_radius=0.03, height=0.36)
RAIL = Cage(0.005, ((0.25, 0.30),))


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


@pytest.mark.parametrize("inner, outer", [(0.1, 0.3), (0.2, 0.25)])
def test_a_sphere_in_a_grounded_shell_is_the_spherical_capacitor(inner, outer):
    """4 pi eps0 a b / (b - a), at the first order the banded sphere converges at.

    The error halves as the bands do, so two solves extrapolate onto the value.
    """
    exact = 4.0 * math.pi * epsilon_0 * inner * outer / (outer - inner)
    held = [
        capacitance.lumped_capacitance(
            Sphere(inner, 0.0).discretise(sections),
            False,
            grounded=Sphere(outer, 0.0).discretise(2 * sections),
        )
        / exact
        for sections in (48, 96)
    ]
    assert held[0] - 1.0 == pytest.approx(2.0 * (held[1] - 1.0), rel=0.05)
    assert 2.0 * held[1] - held[0] == pytest.approx(1.0, abs=1e-3)


def test_a_grounded_shell_takes_the_opposite_of_the_charge_it_encloses():
    ball, shell = Sphere(0.1, 0.0).discretise(48), Sphere(0.3, 0.0).discretise(96)
    every = Rings.concat(ball, shell)
    held = np.arange(len(every)) < len(ball)
    charges = np.linalg.solve(capacitance.potential_matrix(every, False), 1.0 * held)
    assert charges[~held].sum() == pytest.approx(-charges[held].sum(), rel=1e-3)
    assert charges[held] == pytest.approx(
        capacitance.unit_potential_charges(ball, False, grounded=shell), rel=1e-10
    )


def test_a_grounded_ring_far_away_changes_nothing():
    """Its effect falls with distance, and at a kilometre is below rounding's reach."""
    bare = secondary.ladder(coil())
    shifts = []
    for radius in (1.0, 10.0, 1000.0):
        far = secondary.ladder(coil(grounded=(Cage(0.005, ((radius, 0.3),)),)))
        shifts.append(np.abs(far.C - bare.C).max() / np.abs(bare.C).max())
    assert shifts[0] > shifts[1] > shifts[2]
    assert shifts[2] < 1e-9


def test_grounded_structure_leaves_the_maxwell_matrix_positive_and_larger():
    """Earthed metal nearby can only add capacitance: C stays SPD and C - C_bare is PSD."""
    bare = secondary.ladder(coil()).C
    for near in (coil(grounded=(RAIL,)), coil(ground_primary=True)):
        held = secondary.ladder(near)
        assert held.C == pytest.approx(held.C.T, rel=1e-12)
        assert np.linalg.eigvalsh(held.C).min() > 0.0
        gain = np.linalg.eigvalsh(held.C - bare)
        assert gain.min() > -1e-12 * gain.max()
        assert gain.max() > 0.0


def test_the_options_left_off_are_the_design_as_it_was():
    plain, explicit = coil(), coil(grounded=[], ground_primary=False)
    one, other = secondary.ladder(plain), secondary.ladder(explicit)
    assert np.array_equal(one.C, other.C)
    assert np.array_equal(one.charge, other.charge)
    assert one.electrode == other.electrode
    assert capacitance.resonator_capacitance(plain) == pytest.approx(
        capacitance.lumped_capacitance(
            Rings.concat(plain.secondary_rings(), plain.top_load_rings())
        )
    )


def test_a_grounded_primary_loads_the_bottom_of_the_winding_and_lowers_it():
    """The turns beside the primary gain the capacitance, the top node a far smaller share."""
    bare, held = secondary.ladder(coil()), secondary.ladder(coil(ground_primary=True))
    assert held.grounded == len(coil().primary_rings())
    gain = np.diag(held.C - bare.C)
    assert int(np.argmax(gain)) < 3
    assert gain[-1] / bare.C[-1, -1] < 0.1 * gain[0] / bare.C[0, 0]
    assert secondary.eigenmodes(held).f[0] < secondary.eigenmodes(bare).f[0]
    assert capacitance.resonator_capacitance(
        coil(ground_primary=True)
    ) > capacitance.resonator_capacitance(coil())


def test_the_electrode_s_field_is_read_from_its_own_rows():
    """Grounded rings follow the electrode's in the solve and are not taken for it."""
    design = coil(grounded=(RAIL,))
    rungs = secondary.ladder(design)
    assert rungs.electrode == slice(len(rungs.rings) - 13, len(rungs.rings) - 1)
    modes = secondary.eigenmodes(rungs, 2)
    onset = breakout.from_modes(design, rungs, modes)
    assert onset.field.shape == (12, 2)
    plain = coil()
    rest = secondary.ladder(plain)
    alone = breakout.from_modes(plain, rest, secondary.eigenmodes(rest, 2))
    toward = int(np.argmax(np.abs(onset.field[:, 0]) / np.abs(alone.field[:, 0])))
    theta = 2.0 * np.pi * (toward + 0.5) / 12
    assert math.cos(theta) > 0.0
    assert onset.voltage < alone.voltage


@pytest.mark.parametrize("extra", [1e-14, 1e-13])
def test_a_small_top_capacitance_lowers_a_mode_by_its_share_of_the_energy(extra):
    """df / f = -dC v_top^2 / 2 for a mode of unit energy, to first order in dC."""
    plain = secondary.ladder(coil())
    modes = secondary.eigenmodes(plain, 2)
    loaded = secondary.ladder(coil(top_capacitance=extra))
    assert loaded.C[-1, -1] - plain.C[-1, -1] == pytest.approx(extra, rel=1e-9)
    assert np.array_equal(loaded.charge, plain.charge)
    shift = secondary.eigenmodes(loaded, 2).f / modes.f - 1.0
    share = 0.5 * extra * modes.v[:, -1] ** 2
    assert shift == pytest.approx(-share, rel=3.0 * share.max())


def test_a_large_top_capacitance_is_the_lumped_quarter_wave_limit():
    """With the top node pinned the winding is a line shorted at both ends."""
    heavy = secondary.eigenmodes(secondary.ladder(coil(top_capacitance=1e-6)), 2)
    assert abs(heavy.v[1, -1]) < 1e-3 * np.abs(heavy.v[1]).max()
    assert heavy.f[0] < 0.01 * heavy.f[1]


def test_grounded_parts_load_from_a_mapping_and_round_trip():
    spec = {
        "secondary": io.to_dict(SECONDARY),
        "primary": io.to_dict(PRIMARY),
        "grounded": [
            {"kind": "ring", "radius": 0.25, "height": 0.30, "wire_radius": 0.005},
            {"kind": "sphere", "radius": 0.02, "height": 1.0},
        ],
        "ground_primary": True,
        "top_capacitance": 2.0e-12,
    }
    design = Design.from_dict(spec)
    assert design.grounded == (RAIL, Sphere(0.02, 1.0))
    assert len(design.grounded_rings()) == 1 + 32 + 5
    assert Design.from_dict(io.to_dict(design)) == design
    assert replace(design, grounded=()).grounded_rings().a.size == 5
