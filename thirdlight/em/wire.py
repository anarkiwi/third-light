"""Surface field of a thin round wire among the rings of the charge solve.

A cage's wire is one ring of :mod:`thirdlight.em.capacitance`, which gives its
charge; the field on its surface is that charge's own and twice what stands
across the wire, from the rest of the system and from its own curvature.
"""

import math

import numba
import numpy as np
from scipy.constants import epsilon_0

from gateburner.kernels import host

from thirdlight.em.capacitance import surface_field
from thirdlight.em.dielectric import field_ring

_EIGHT_PI2_EPS0 = 8.0 * math.pi * math.pi * epsilon_0


@host(parallel=True)
def _across(f, ground):
    """(E_r, E_z) across each ring's wire per unit charge on every ring."""
    a, z, rw = f[0], f[1], f[2]
    count = a.shape[0]
    out = np.zeros((2, count, count))
    for i in numba.prange(count):  # pylint: disable=not-an-iterable
        for j in range(count):
            e_r, e_z = 0.0, 0.0
            if i != j:
                e_r, e_z = field_ring(a[i], z[i], a[j], z[j])
            else:
                e_r = (math.log(8.0 * a[i] / rw[i]) - 1.5) / (
                    _EIGHT_PI2_EPS0 * a[i] * a[i]
                )
            if ground:
                g_r, g_z = field_ring(a[i], z[i], a[j], -z[j])
                e_r, e_z = e_r - g_r, e_z - g_z
            out[0, i, j] = e_r
            out[1, i, j] = e_z
    return out


def across(rings, ground_plane=True):
    """Field standing across each ring's wire per unit ring charge, (2, n, n) in V/m/C.

    The radial and axial components at the wire's centre of every other ring
    and every image. A ring's own charge enters by its hoop term: bent to a
    radius a, a wire of radius r carries (r / a)(ln(8a / r) - 3/2) more field
    on its outside than its mean, as half that fraction of the mean across it.
    """
    fields = np.ascontiguousarray(
        np.stack([rings.a, rings.z, rings.rw]), dtype=np.float64
    )
    return _across(fields, ground_plane)


def wire_field(rings, charges, ground_plane=True):
    """Peak field on each ring taken as a thin round wire, in V/m.

    A wire's own charge gives q / (eps0 A) all round it, and a field E across a
    thin wire adds 2 E cos(theta), so the peak is their sum. For a grid of
    spacing s screening one side that is 1 + s / (2 pi r) of the field it
    screens.
    """
    charges = np.asarray(charges)
    crossing = np.hypot(*(across(rings, ground_plane) @ charges))
    return np.abs(surface_field(rings, charges)) + 2.0 * crossing
