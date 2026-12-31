"""The primary loop's resistance and its leads' inductance, from their geometry."""

import math

import numpy as np
import pytest
import yaml
from scipy.constants import mu_0

from thirdlight.em import inductance, losses
from thirdlight.geometry import Primary
from thirdlight.machine import Machine

RHO = losses.RHO_COPPER_20C

with open("examples/drsstc3.yaml", encoding="utf-8") as _handle:
    SPEC = yaml.safe_load(_handle)


def strap(width, thickness, turns=1.0, radius=0.15, **changes):
    """A strap primary standing on edge."""
    return Primary(
        inner_radius=radius,
        turns=turns,
        band_width=width,
        band_thickness=thickness,
        **changes,
    )


@pytest.mark.parametrize("r, dz", [(0.13, 0.05), (0.31, -0.02), (0.2, 0.004)])
def test_the_loop_field_is_the_curl_of_the_mutual_inductance_s_potential(r, dz):
    """A_phi = M / (2 pi r) per ampere, so H_z = dM/dr / (2 pi r mu0) and H_r = -dM/dz / ..."""
    a, step = 0.2, 1e-6
    h_r, h_z = losses.loop_field(r, dz, a, 0.0)
    scale = 1.0 / (2.0 * math.pi * r * mu_0 * 2.0 * step)
    flux = inductance.mutual_ring
    assert h_z == pytest.approx(
        scale * (flux(a, r + step, dz) - flux(a, r - step, dz)), rel=1e-7
    )
    assert h_r == pytest.approx(
        -scale * (flux(a, r, dz + step) - flux(a, r, dz - step)), rel=1e-7
    )


def test_the_loop_field_near_the_axis_is_the_textbook_one():
    """a^2 / 2 s^3 along it and 3 a^2 z r / 4 s^5 across, s the slant distance."""
    h_r, h_z = losses.loop_field(1e-4, 0.3, 0.2, 0.0)
    slant = math.hypot(0.2, 0.3)
    assert h_z == pytest.approx(0.5 * 0.2**2 / slant**3, rel=1e-6)
    assert h_r == pytest.approx(0.75 * 0.2**2 * 0.3 * 1e-4 / slant**5, rel=1e-6)


def test_a_round_primary_at_low_frequency_is_rho_l_over_a():
    coil = Primary(inner_radius=0.108, turns=5.41, pitch=0.012, wire_diameter=0.00635)
    rings = coil.discretise()
    length = 2.0 * math.pi * (rings.a * rings.n).sum()
    exact = RHO * length / (0.25 * math.pi * coil.wire_diameter**2)
    assert losses.primary_resistance(coil, 1e-3) == pytest.approx(exact, rel=1e-9)
    assert rings.n.sum() == pytest.approx(5.41)


@pytest.mark.parametrize("frequency", [1e5, 1e6, 1e7])
def test_one_round_turn_at_skin_depth_is_its_perimeter_a_depth_thick(frequency):
    """rho l / (pi d delta), less the next order: R / R_dc -> d / (4 delta) + 1/4."""
    coil = Primary(inner_radius=0.2, turns=1.0, wire_diameter=0.006)
    depth = losses.skin_depth(frequency, RHO)
    sheet = RHO * 2.0 * math.pi * 0.2 / (math.pi * 0.006 * depth)
    found = losses.primary_resistance(coil, frequency)
    assert found == pytest.approx(sheet, rel=1.5 * depth / 0.006)
    assert found > sheet


def test_a_turn_s_neighbour_far_round_the_loop_is_a_straight_wire_beside_it():
    """Ampere: 1 / (2 pi p) from a parallel wire a pitch away, as the loop grows."""
    errors = []
    for radius in (1.0, 10.0, 100.0):
        coil = Primary(inner_radius=radius, turns=2.0, rise=0.01, wire_diameter=0.004)
        rings = coil.discretise()
        field = losses._neighbour_field(  # pylint: disable=protected-access
            rings.a, rings.z, rings.n
        )
        assert field[0] == pytest.approx(field[1])
        errors.append(abs(field[0] * 2.0 * math.pi * 0.01 - 1.0))
    assert errors[0] > errors[1] > errors[2]
    assert errors[2] < 1e-3


def test_turns_wound_closer_lose_more_and_far_apart_lose_as_if_alone():
    alone = losses.primary_resistance(
        Primary(inner_radius=0.15, turns=1.0, wire_diameter=0.006), 1e5
    )
    pair = [
        losses.primary_resistance(
            Primary(inner_radius=0.15, turns=2.0, rise=rise, wire_diameter=0.006), 1e5
        )
        for rise in (0.008, 0.016, 0.3)
    ]
    assert pair[0] > pair[1] > pair[2] > 2.0 * alone
    assert pair[2] == pytest.approx(2.0 * alone, rel=1e-2)
    assert pair[0] > 2.2 * alone


@pytest.mark.parametrize("width, thickness", [(0.025, 0.001), (0.005, 0.005)])
def test_a_strap_at_low_frequency_is_its_section_s_resistance(width, thickness):
    """Cells in parallel round the loop: rho 2 pi / (w ln(r_o / r_i)), at the midpoint rule."""
    inner, outer = 0.15 - 0.5 * thickness, 0.15 + 0.5 * thickness
    exact = RHO * 2.0 * math.pi / (width * math.log(outer / inner))
    found = losses.primary_resistance(strap(width, thickness), 1e-3)
    assert found == pytest.approx(exact, rel=(thickness / 0.15) ** 2)
    flat = RHO * 2.0 * math.pi * 0.15 / (width * thickness)
    assert found == pytest.approx(flat, rel=thickness / 0.15)


@pytest.mark.parametrize("width, thickness", [(0.025, 0.001), (0.005, 0.005)])
def test_a_strap_at_skin_depth_scales_as_a_surface_and_crowds_at_its_edges(
    width, thickness
):
    """R goes as sqrt(f), and stands above rho l / (delta perimeter), more so when thin."""
    coil = strap(width, thickness)
    low, high = (losses.primary_resistance(coil, f) for f in (1e5, 4e5))
    assert high / low == pytest.approx(2.0, rel=0.08)
    depth = losses.skin_depth(4e5, RHO)
    sheet = RHO * 2.0 * math.pi * 0.15 / (depth * 2.0 * (width + thickness))
    excess = high / sheet
    assert 1.1 < excess < (2.0 if width > thickness else 1.4)


def test_a_thin_square_turn_at_low_frequency_has_the_square_s_geometric_mean_distance():
    """Uniform current in a square of side b gives GMD = b exp((ln 2 + pi)/3 - 25/12)."""
    radius, side, frequency = 0.15, 0.001, 10.0
    gmd = side * math.exp((math.log(2.0) + math.pi) / 3.0 - 25.0 / 12.0)
    expected = mu_0 * radius * (math.log(8.0 * radius / gmd) - 2.0)
    impedance, _ = losses.strap_impedance(
        strap(side, side, radius=radius), frequency, resolution=8.0
    )
    assert impedance.imag / (2.0 * math.pi * frequency) == pytest.approx(
        expected, rel=0.01
    )


def test_strap_currents_crowd_both_edges_and_sum_to_the_turn_fraction():
    coil = strap(0.025, 0.001, turns=0.75)
    _, cells = losses.strap_impedance(coil, 1e5)
    assert cells.n.sum() == pytest.approx(coil.turns)
    outer = np.abs(cells.z) > 0.25 * coil.band_width
    assert cells.n[outer].sum() > cells.n[~outer].sum()
    assert cells.n @ cells.z == pytest.approx(0.0, abs=1e-12)


def test_the_strap_s_mesh_has_converged_to_a_percent():
    for coil in (strap(0.025, 0.001), strap(0.005, 0.005)):
        coarse = losses.primary_resistance(coil, 1e5)
        fine = losses.primary_resistance(coil, 1e5, resolution=2.0)
        assert coarse == pytest.approx(fine, rel=1e-2)


def test_strap_turns_share_the_current_and_crowd_each_other():
    """Two turns a width apart lose more than twice one; fractions of a turn count as such."""
    one = losses.primary_resistance(strap(0.02, 0.001), 1e5)
    two = losses.primary_resistance(strap(0.02, 0.001, turns=2.0, rise=0.03), 1e5)
    assert 2.0 * one < two < 3.0 * one
    part = losses.primary_resistance(strap(0.02, 0.001, turns=0.5), 1e5)
    assert part == pytest.approx(0.5 * one, rel=1e-9)
    with pytest.raises(ValueError, match="band_thickness"):
        losses.primary_resistance(strap(0.02, 0.0), 1e5)


def test_leads_are_the_two_wire_line():
    """mu0 l acosh(D / d) / pi, which is mu0 l ln(2D / d) / pi once well apart."""
    close = losses.Leads(length=1.0, spacing=0.02, diameter=0.002)
    assert close.inductance == pytest.approx(4e-7 * math.acosh(10.0), rel=1e-6)
    wide = losses.Leads(length=0.3, spacing=0.5, diameter=0.002)
    assert wide.inductance == pytest.approx(
        mu_0 * 0.3 / math.pi * math.log(500.0), rel=1e-5
    )
    dc = 2.0 * RHO * 1.0 / (0.25 * math.pi * 0.002**2)
    assert close.resistance(1e-3) == pytest.approx(dc, rel=1e-9)
    assert close.resistance(1e5) > wide.resistance(1e5) * 1.0 / 0.3
    with pytest.raises(ValueError):
        losses.Leads(length=1.0, spacing=0.002, diameter=0.002)


def machine(**tank):
    """The DRSSTC 3 example with its tank mapping changed, small enough to load fast."""
    spec = {**SPEC, "sections": 30, "top_load_sections": 8, "modes": 1}
    return Machine.from_dict({**spec, "tank": tank})


def test_a_tank_given_no_resistance_takes_its_winding_s():
    """An explicit value wins; left out, the loop is the winding, the leads and the ESR."""
    base = {"capacitance": 375.0e-9, "wiring": 1.32e-6}
    given = machine(**base, resistance=0.07)
    assert given.tank.resistance == 0.07
    bare = machine(**base)
    winding = losses.primary_resistance(bare.design.primary, bare.frequency)
    assert bare.tank.resistance == pytest.approx(winding, rel=1e-12)
    assert 0.1 * 0.07 < winding < 0.07
    lossy = machine(**base, dissipation_factor=1e-3)
    esr = losses.capacitor_esr(375.0e-9, lossy.frequency, 1e-3)
    assert lossy.tank.resistance == pytest.approx(winding + esr, rel=1e-12)
    assert lossy.tank.esr(lossy.frequency) == pytest.approx(esr)


def test_leads_add_their_inductance_and_their_resistance_to_the_loop():
    run = {"length": 0.5, "spacing": 0.03, "diameter": 0.006}
    leads = losses.Leads(**run)
    plain = machine(capacitance=375.0e-9, wiring=0.2e-6)
    led = machine(capacitance=375.0e-9, wiring=0.2e-6, leads=run)
    assert led.tank.wiring == pytest.approx(0.2e-6 + leads.inductance, rel=1e-12)
    assert led.tank.resistance - plain.tank.resistance == pytest.approx(
        leads.resistance(led.frequency), rel=1e-9
    )
    tuned = machine(tune=1.0, leads=run)
    loop = (
        float(np.sum(inductance.inductance_matrix(tuned.design.primary_rings())))
        + leads.inductance
    )
    resonance = 1.0 / (2.0 * math.pi * math.sqrt(loop * tuned.tank.capacitance))
    assert resonance == pytest.approx(tuned.frequency, rel=1e-9)
