"""The share of a mode's electric energy the former holds, and the loss it weights."""

import math

import numpy as np
import pytest
import yaml

from thirdlight import secondary
from thirdlight.em import capacitance, dielectric, losses
from thirdlight.geometry import (
    Design,
    Dielectric,
    Former,
    Primary,
    Rings,
    Solenoid,
    Sphere,
    Toroid,
)
from thirdlight.machine import Machine

SECONDARY = Solenoid(radius=0.05, length=0.30, turns=300, wire_diameter=3e-4, base=0.02)
PRIMARY = Primary(inner_radius=0.08, turns=5.0, pitch=0.01, base=0.025)
TOP_LOAD = Toroid(major_radius=0.09, minor_radius=0.03, height=0.36)

with open("examples/drsstc.yaml", encoding="utf-8") as _handle:
    SPEC = yaml.safe_load(_handle)


def coil(bands=96, **former):
    """A coil on a tube standing a few turn pitches inside its winding."""
    tube = {"outer_radius": 0.045, "inner_radius": 0.035, "length": 0.30, "base": 0.02}
    return Design(
        secondary=SECONDARY,
        primary=PRIMARY,
        top_load=TOP_LOAD,
        former=Former(**{**tube, **former}),
        sections=40,
        top_load_sections=16,
        former_sections=bands,
    )


def shares(design):
    """The former's share of each of two modes, and those modes."""
    rungs = secondary.ladder(design)
    modes = secondary.eigenmodes(rungs, 2)
    return losses.former_share(design, rungs, modes), modes


def shell(inner, outer, permittivity, sections):
    """Share a dielectric shell holds of a 0.1 m sphere's field, solved and exact.

    D is q / 4 pi r^2 everywhere, so each region holds its span of 1 / r over
    its permittivity.
    """
    ball = Sphere(0.1, 0.0).discretise(sections)
    faces = [Sphere(r, 0.0).discretise(sections) for r in (outer, inner)]
    normal = [
        sign * np.stack([f.a, f.z]) / r
        for f, r, sign in zip(faces, (outer, inner), (1, -1))
    ]
    nr, nz = np.concatenate(normal, axis=1)
    boundary = Dielectric(Rings.concat(*faces), nr, nz, permittivity)
    charges = capacitance.unit_potential_charges(ball, False, boundary)
    held = dielectric.energy_share(charges[:, None], ball, boundary, False)[0]
    within = (1.0 / inner - 1.0 / outer) / permittivity
    exact = within / (1.0 / 0.1 - 1.0 / inner + within + 1.0 / outer)
    return held / charges.sum(), exact


@pytest.mark.parametrize("permittivity", [1.0001, 2.56, 10.0])
def test_a_shell_round_a_sphere_holds_its_span_of_one_over_r(permittivity):
    """At the first order the banded sphere converges at, down to a permittivity of one.

    There the share is the field energy of that volume of empty space, not zero.
    """
    coarse, exact = shell(0.15, 0.3, permittivity, 48)
    fine, _ = shell(0.15, 0.3, permittivity, 96)
    assert fine - exact == pytest.approx(0.5 * (coarse - exact), rel=0.15)
    assert fine == pytest.approx(exact, rel=5e-3)
    assert 0.04 < exact < 0.34


def test_a_dielectric_filling_nearly_all_space_holds_nearly_all_the_energy():
    """From just off the sphere out to five hundred radii: the embedded limit."""
    held, exact = shell(0.101, 50.0, 3.0, 96)
    assert exact > 0.96
    assert held == pytest.approx(exact, rel=1e-2)


@pytest.mark.parametrize("permittivity", [1.5, 2.56, 6.0])
def test_the_share_is_the_capacitance_s_logarithmic_slope_in_permittivity(permittivity):
    """At fixed potentials dW = +(1/2) integral of d(eps) E^2: eps_r v dC/d(eps_r) v."""
    held, modes = shares(coil(permittivity=permittivity))
    step = 1e-4 * permittivity
    above, below = (
        secondary.ladder(coil(permittivity=permittivity + sign * step)).C
        for sign in (1.0, -1.0)
    )
    slope = np.einsum("mi,ij,mj->m", modes.v, (above - below) / (2.0 * step), modes.v)
    assert held == pytest.approx(permittivity * slope, rel=1e-6)


def test_the_share_does_not_depend_on_the_former_s_bands():
    """A former standing off its winding by more than a turn pitch is resolved."""
    coarse, fine = shares(coil(96))[0], shares(coil(384))[0]
    assert coarse == pytest.approx(fine, rel=5e-3)


def test_a_rod_holds_more_than_a_tube_and_a_higher_mode_more_than_the_first():
    tube, rod = shares(coil())[0], shares(coil(inner_radius=0.0))[0]
    assert np.all((0.0 < tube) & (tube < rod) & (rod < 1.0))
    assert tube[1] > 3.0 * tube[0]
    bare = coil()
    rungs = secondary.ladder(bare)
    modes = secondary.eigenmodes(rungs, 2)
    hollow = Design(
        secondary=SECONDARY, primary=PRIMARY, top_load=TOP_LOAD, sections=40
    )
    assert not losses.former_share(hollow, rungs, modes).any()
    assert losses.former_loss(hollow, rungs, modes) == 0.0
    assert losses.former_loss(bare, rungs, modes) == 0.0


def machine(**former):
    """The example machine shrunk, on a tube former."""
    spec = {
        **SPEC,
        "secondary": {**SPEC["secondary"], "turns": 60},
        "sections": 20,
        "top_load_sections": 8,
    }
    coil_ = spec["secondary"]
    tube = {
        "outer_radius": 0.9 * coil_["radius"],
        "inner_radius": 0.8 * coil_["radius"],
        "length": coil_["length"],
        "base": coil_["base"],
    }
    return Machine.from_dict({**spec, "former": {**tube, **former}})


def test_a_material_loss_tangent_damps_each_mode_by_the_share_it_holds():
    """Series tan d p_m / (omega c_m) on mode m, p_m the former's share of it."""
    plain, lossy = machine(), machine(loss_tangent=0.02)
    held = losses.former_share(lossy.design, lossy.ladder, lossy.eigen)
    reactance = 1.0 / (2.0 * math.pi * lossy.eigen.f * lossy.eigen.c_m)
    assert lossy.network.dielectric == pytest.approx(0.02 * held * reactance, rel=1e-12)
    assert np.all(lossy.network.dielectric < 0.2 * 0.02 * reactance)
    gain = lossy.network.resistances[0, 1:] - plain.network.resistances[0, 1:]
    assert gain == pytest.approx(lossy.network.dielectric, rel=1e-9)
    assert not np.any(plain.network.dielectric)
