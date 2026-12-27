"""Geometry discretisation invariants."""

import math

import numpy as np
import pytest

from thirdlight import io
from thirdlight.em.inductance import strip_radius
from thirdlight.geometry import (
    Design,
    Primary,
    Rings,
    Solenoid,
    Sphere,
    Toroid,
    clearance,
)

EXAMPLE = "examples/sstc.yaml"


def test_solenoid_discretisation_conserves_turns_and_extent():
    coil = Solenoid(radius=0.076, length=0.5, turns=1200, wire_diameter=4e-4, base=0.05)
    rings = coil.discretise(160)
    assert len(rings) == 160
    assert rings.n.sum() == pytest.approx(coil.turns)
    assert rings.w.sum() == pytest.approx(coil.length)
    assert rings.z.min() - 0.5 * rings.w[0] == pytest.approx(coil.base)
    assert rings.z.max() + 0.5 * rings.w[0] == pytest.approx(coil.base + coil.length)
    assert coil.pitch == pytest.approx(coil.length / coil.turns)
    assert coil.wire_length > 2 * np.pi * coil.radius * coil.turns


def test_toroid_rings_lie_on_the_tube():
    top = Toroid(major_radius=0.15, minor_radius=0.05, height=0.6)
    rings = top.discretise(64)
    r = np.hypot(rings.a - top.major_radius, rings.z - top.height)
    assert np.allclose(r, top.minor_radius)
    assert top.outer_radius == pytest.approx(0.2)


def test_sphere_rings_lie_on_the_surface():
    top = Sphere(radius=0.1, height=0.5)
    rings = top.discretise(32)
    assert np.allclose(np.hypot(rings.a, rings.z - top.height), top.radius)
    assert top.outer_radius == pytest.approx(0.1)


def test_primary_spiral_and_helix():
    spiral = Primary(inner_radius=0.115, turns=5.5, pitch=0.012).discretise()
    assert len(spiral) == 6
    assert spiral.n.sum() == pytest.approx(5.5)
    assert np.allclose(spiral.z, spiral.z[0])
    helix = Primary(inner_radius=0.115, turns=4, rise=0.02).discretise()
    assert np.allclose(helix.a, 0.115)
    assert helix.z[-1] > helix.z[0]


def test_rings_concat_and_mirror():
    top = Toroid(0.15, 0.05, 0.6).discretise(8)
    both = Rings.concat(Solenoid(0.076, 0.5, 900, 4e-4).discretise(10), top)
    assert len(both) == 18
    assert np.allclose(both.mirrored().z, -both.z)


def test_rings_reject_ragged_fields():
    with pytest.raises(ValueError):
        Rings(np.zeros(3), np.zeros(2), np.zeros(3), np.zeros(3), np.zeros(3))


def test_design_from_yaml_matches_example():
    design = Design.from_yaml(EXAMPLE)
    assert len(design.secondary_rings()) == design.sections
    assert len(design.top_load_rings()) == design.top_load_sections
    assert len(design.primary_rings()) == 6
    assert design.ground_plane


def test_design_without_top_load_has_no_rings():
    design = Design(Solenoid(0.076, 0.5, 900, 4e-4), Primary(0.1, 5, 0.01))
    assert len(design.top_load_rings()) == 0


def test_design_rejects_unknown_top_load():
    with pytest.raises(ValueError, match="unknown top load"):
        Design.from_dict(
            {
                "secondary": {
                    "radius": 0.1,
                    "length": 0.5,
                    "turns": 900,
                    "wire_diameter": 4e-4,
                },
                "primary": {"inner_radius": 0.1, "turns": 5},
                "top_load": {"kind": "cube", "radius": 0.1, "height": 0.5},
            }
        )


def test_rings_slice():
    top = Toroid(major_radius=0.15, minor_radius=0.05, height=0.6).discretise(32)
    assert len(top[-4:]) == 4
    assert top[-4:].a == pytest.approx(top.a[-4:])


def test_top_loads_report_their_clearance_to_an_on_axis_point():
    """A point inside the toroid's hole clears its tube; one inside a sphere does not."""
    toroid = Toroid(major_radius=0.15, minor_radius=0.05, height=0.6)
    ball = Sphere(radius=0.10, height=0.60)
    assert clearance(toroid, Sphere(0.01, 0.60)) == pytest.approx(0.15 - 0.05 - 0.01)
    assert clearance(toroid, Sphere(0.01, 0.75)) == pytest.approx(
        np.hypot(0.15, 0.15) - 0.06
    )
    assert clearance(ball, Sphere(0.01, 0.75)) == pytest.approx(0.15 - 0.10 - 0.01)
    assert clearance(ball, Sphere(0.01, 0.66)) < 0.0


def test_breakout_point_joins_the_top_node_rings():
    design = Design(
        Solenoid(0.076, 0.5, 900, 4e-4),
        Primary(0.1, 5, 0.01),
        top_load=Toroid(0.15, 0.05, 0.6),
        breakout=Sphere(0.008, 0.70),
        top_load_sections=32,
        breakout_sections=8,
    )
    assert len(design.top_load_rings()) == 40
    assert design.top_load_curvature() == pytest.approx([0.05] * 32 + [0.008] * 8)
    assert design.electrodes == (design.top_load, design.breakout)


def test_a_breakout_point_inside_the_top_load_is_rejected():
    with pytest.raises(ValueError, match="intersects the top load"):
        Design(
            Solenoid(0.076, 0.5, 900, 4e-4),
            Primary(0.1, 5, 0.01),
            top_load=Sphere(0.10, 0.60),
            breakout=Sphere(0.008, 0.66),
        )


def test_breakout_point_loads_from_the_schema():
    design = Design.from_dict(
        {
            "secondary": {
                "radius": 0.1,
                "length": 0.5,
                "turns": 900,
                "wire_diameter": 4e-4,
            },
            "primary": {"inner_radius": 0.1, "turns": 5},
            "top_load": {"kind": "sphere", "radius": 0.1, "height": 0.7},
            "breakout": {"radius": 0.005, "height": 0.85},
        }
    )
    assert design.breakout == Sphere(radius=0.005, height=0.85)
    assert design.top_load.curvature_radius == 0.1


def test_primary_band_sets_the_axial_extent_and_the_section_gmd():
    """A strap on edge occupies band_width axially and conducts as its cross-section GMD."""
    band = Primary(
        inner_radius=0.115, turns=5.5, pitch=0.03, band_width=0.05, band_thickness=0.002
    )
    rings = band.discretise()
    assert len(rings) == 6
    assert rings.n.sum() == pytest.approx(band.turns)
    assert np.allclose(rings.w, band.band_width)
    assert np.allclose(rings.rw, strip_radius(0.05, 0.002))
    assert np.allclose(rings.rw, math.exp(-1.5) * 0.052)
    assert rings.a[0] == pytest.approx(0.115 + 0.03 * 0.5 * 5.5 / 6)
    # A zero band_width leaves the round-wire behaviour untouched.
    wire = Primary(inner_radius=0.115, turns=5.5, pitch=0.03, wire_diameter=0.0064)
    assert np.allclose(wire.discretise().w, 0.0064)
    assert np.allclose(wire.discretise().rw, 0.0032)


def test_a_band_thickness_without_a_width_is_rejected():
    with pytest.raises(ValueError, match="band_thickness needs a band_width"):
        Primary(inner_radius=0.115, turns=1.0, band_thickness=0.002)


def test_a_band_primary_round_trips_through_a_mapping():
    design = Design(
        Solenoid(0.076, 0.5, 900, 4e-4),
        Primary(inner_radius=0.2, turns=1.0, band_width=0.075, band_thickness=0.0015),
    )
    spec = io.to_dict(design)
    assert spec["primary"]["band_width"] == 0.075
    assert "wire_diameter" not in spec["primary"]
    assert Design.from_dict(spec) == design
