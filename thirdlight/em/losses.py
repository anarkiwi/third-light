"""Winding AC resistance, and the lumped tank and former loss terms.

Skin and proximity loss are exact cylinder diffusion solutions sharing one kernel,
I0(z)/I1(z) at z = q exp(j pi/4), q = d/(delta sqrt2). Together they are
Butterworth's R(1 + F + u G (d/c)^2) for a long solenoid, at his u = pi^2.
"""

import math
from dataclasses import dataclass, replace

import numpy as np
from scipy.constants import mu_0

from gateburner.kernels import host, source

from thirdlight.backend import array_namespace
from thirdlight.em import dielectric, inductance, medhurst
from thirdlight.em.elliptic import ellipke
from thirdlight.geometry import Rings

RHO_COPPER_20C = 1.7241e-8
ALPHA_COPPER = 3.93e-3

_ROOT_J = complex(math.sqrt(0.5), math.sqrt(0.5))
_CROSSOVER = 26.0
_SERIES_TERMS = 128
_SERIES_TOL = 1e-18
# I0/I1 ~ sum c_k z^-k, the Hankel expansion of I0 divided by that of I1.
_ASYMPTOTIC = (
    1.0,
    1.0 / 2,
    3.0 / 8,
    3.0 / 8,
    63.0 / 128,
    27.0 / 32,
    1899.0 / 1024,
    81.0 / 16,
    543483.0 / 32768,
    32427.0 / 512,
    72251109.0 / 262144,
)


@dataclass(frozen=True)
class Resistance:
    """Per-section AC resistance, the frequency it holds at, and that mode's Q."""

    r: np.ndarray
    f: float
    q: float

    def __len__(self):
        return len(self.r)


@source
def skin_depth(frequency, rho):
    """delta = sqrt(2 rho / (omega mu0)), in metres."""
    return math.sqrt(rho / (math.pi * frequency * mu_0))


@source
def kelvin_argument(diameter, frequency, rho):
    """q = d / (delta sqrt 2) = sqrt(2) a / delta, the argument of ber and bei."""
    return diameter / (math.sqrt(2.0) * skin_depth(frequency, rho))


@source
def bessel_ratio(q):
    """(z/2) I0(z)/I1(z) at z = q exp(j pi/4), where I0(z) = ber(q) + j bei(q).

    As N/D with x = j q^2/4, N = sum x^k/(k!)^2, D = sum x^k/(k!(k+1)!) this is
    the ber/bei form with z/2 cancelled. Its terms cancel
    more digits as q grows, so the asymptotic series takes over at large q.
    """
    z = q * _ROOT_J
    if q < _CROSSOVER:
        x = 0.25j * q * q
        num = den = 0.0j
        term_n = term_d = 1.0 + 0.0j
        for k in range(_SERIES_TERMS):
            num += term_n
            den += term_d
            if abs(term_n) < _SERIES_TOL * abs(num):
                break
            term_n = term_n * x / ((k + 1) * (k + 1))
            term_d = term_d * x / ((k + 1) * (k + 2))
        return num / den
    total = 0.0j
    power = 1.0 + 0.0j
    for c in _ASYMPTOTIC:
        total += c * power
        power /= z
    return 0.5 * z * total


@source
def skin_ratio(q):
    """R_ac/R_dc of an isolated round wire, Re[(z/2) I0(z)/I1(z)].

    Internal impedance Z = rho gamma I0(gamma a)/(2 pi a I1(gamma a)) with
    gamma = (1+j)/delta and gamma a = z. Limits: 1 + q^4/192 and
    q/(2 sqrt2) + 1/4 + 3 sqrt2/(32 q).
    """
    return bessel_ratio(q).real


@source
def proximity_ratio(q):
    """G(q) in R_prox/R_dc = G(q) (a H_e/I)^2, for uniform transverse field H_e.

    Exact cylinder eddy loss: inside A_z = D I1(gamma r) sin(theta) with
    D = -2 mu0 H_e/(gamma I0(z)); the Lommel integral of sigma |E|^2/2 leaves
    2 pi^2 q^2 Im(t)/|t|^2, t being :func:`bessel_ratio`. G is 16 pi^2 times
    Butterworth's tabulated G and 2 pi times Ferreira's G_R.
    """
    t = bessel_ratio(q)
    return (
        2.0 * math.pi * math.pi * q * q * t.imag / (t.real * t.real + t.imag * t.imag)
    )


@host
def _segment_sum(groups, values, sections):
    """Sum ``values`` into ``sections`` bins labelled by ``groups``."""
    out = np.zeros(sections)
    for i in range(groups.shape[0]):
        out[groups[i]] += values[i]
    return out


def resistivity(temperature=20.0, reference=RHO_COPPER_20C, alpha=ALPHA_COPPER):
    """Conductor resistivity at ``temperature`` in C, linear in temperature.

    Defaults are annealed copper at 100 % IACS, 1.7241e-8 ohm m at 20 C, with
    alpha = 3.93e-3 /K.
    """
    return reference * (1.0 + alpha * (temperature - 20.0))


def field_reach(coil):
    """a H_e / I at one turn of a long solenoid, d/(4 p).

    The winding is a sheet of density K = I/p, H stepping from K inside to zero
    outside, so the conductor sits in the mean field K/2. That is Butterworth's
    field factor u = 4 pi^2 (H_e p/I)^2 = pi^2, his l/D = infinity entry.
    """
    return 0.25 * coil.wire_diameter / coil.pitch


def eddy_reaction(coil):
    """Medhurst's correction to the uniform-transverse-field proximity term.

    The uniform field ignores the neighbouring turns' eddy-current reaction and
    holds the field factor at its infinite-solenoid value, so it over-predicts on
    both counts; :func:`thirdlight.em.medhurst.eddy_reaction` scales it to measurement.
    """
    return medhurst.eddy_reaction(
        coil.wire_diameter / coil.pitch, 0.5 * coil.length / coil.radius
    )


def ac_ratio(coil, frequency, rho=None, reaction=True, **kwargs):
    """R_ac/R_dc of a single-layer solenoid: skin plus proximity.

    The proximity term is scaled by :func:`eddy_reaction` unless ``reaction`` is false;
    the scaling is exact in the asymptotic regime Medhurst's table covers, and is
    applied at every frequency because below it the proximity term is O(q^4) and
    immaterial.
    """
    rho = resistivity(**kwargs) if rho is None else rho
    q = kelvin_argument(coil.wire_diameter, frequency, rho)
    scale = eddy_reaction(coil) if reaction else 1.0
    return skin_ratio(q) + scale * proximity_ratio(q) * field_reach(coil) ** 2


def dc_resistance(coil, rho=None, **kwargs):
    """Total DC resistance of the winding, rho l_wire / A."""
    rho = resistivity(**kwargs) if rho is None else rho
    return rho * coil.wire_length / (0.25 * math.pi * coil.wire_diameter**2)


def section_resistance(coil, frequency, sections, rho=None, **kwargs):
    """Per-section AC resistance, grouped as :func:`inductance.turn_groups` groups turns.

    The grouping is the one :func:`thirdlight.secondary.ladder` uses, so the
    vector indexes the same rungs as the ladder's L and C.
    """
    rho = resistivity(**kwargs) if rho is None else rho
    turns = coil.discretise()
    length = turns.n * np.hypot(2.0 * np.pi * turns.a, coil.pitch)
    per_turn = rho * length / (0.25 * math.pi * coil.wire_diameter**2)
    return _segment_sum(
        inductance.turn_groups(len(turns), sections),
        per_turn * ac_ratio(coil, frequency, rho),
        sections,
    )


@source
def loop_field(r, z_field, a, z_source):
    """(H_r, H_z) at (r, z_field) per unit current in a coaxial loop (a, z_source).

    Smythe's closed form in K and E of m = 4 a r / S, S = (a + r)^2 + dz^2: with
    D = (a - r)^2 + dz^2, H_z = (K + (a^2 - r^2 - dz^2) E / D) / (2 pi sqrt(S))
    and H_r = dz (-K + (a^2 + r^2 + dz^2) E / D) / (2 pi r sqrt(S)).
    """
    dz = z_field - z_source
    s = (a + r) * (a + r) + dz * dz
    d = (a - r) * (a - r) + dz * dz
    ek, ee = ellipke(4.0 * a * r / s)
    scale = 1.0 / (2.0 * math.pi * math.sqrt(s))
    h_r = scale * dz / r * ((a * a + r * r + dz * dz) * ee / d - ek)
    h_z = scale * ((a * a - r * r - dz * dz) * ee / d + ek)
    return h_r, h_z


@host
def _neighbour_field(a, z, n):
    """|H| at each ring's centre per unit current in every other ring, 1/m."""
    out = np.zeros(a.shape[0])
    for i in range(a.shape[0]):
        h_r, h_z = 0.0, 0.0
        for j in range(a.shape[0]):
            if i != j:
                e_r, e_z = loop_field(a[i], z[i], a[j], z[j])
                h_r, h_z = h_r + n[j] * e_r, h_z + n[j] * e_z
        out[i] = math.hypot(h_r, h_z)
    return out


def _round_turns(primary, frequency, rho):
    """Resistance of each turn of a round-wire primary: skin, and its neighbours' field.

    Each turn is the isolated wire's skin ratio plus the exact cylinder's eddy
    loss in the field the other turns put across it, uniform over a thin wire;
    a turn's own curvature field is left out.
    """
    rings = primary.discretise()
    radius = 0.5 * primary.wire_diameter
    q = kelvin_argument(primary.wire_diameter, frequency, rho)
    reach = radius * _neighbour_field(rings.a, rings.z, rings.n)
    ratio = skin_ratio(q) + proximity_ratio(q) * reach**2
    return rho * 2.0 * math.pi * rings.a * rings.n / (math.pi * radius**2) * ratio


def _graded(extent, depth, resolution):
    """Cell edges across ``extent`` crowded to both ends, the end cells ``depth`` / 8."""
    count = max(2, math.ceil(resolution * math.pi * math.sqrt(2.0 * extent / depth)))
    return 0.5 * extent * (1.0 - np.cos(math.pi * np.arange(count + 1) / count))


def strap_impedance(primary, frequency, rho=None, resolution=1.0):
    """Series impedance in ohms and in-phase filament currents of a strap primary.

    The returned rings carry the in-phase current per ampere in their turn
    weights, scaled by each turn's fraction for mutual inductance calculations.
    The impedance includes both current components.

    The section is cut into cells graded to the skin depth at every face, each
    a ring with its own resistance and its inductance to all the others; the
    cells of a turn share its voltage and the turns share the current. Skin
    effect, the crowding at a strap's edges and the turns' proximity are then
    one linear solve, the volume filament method of Weeks et al.
    """
    if primary.band_thickness <= 0.0:
        raise ValueError("a strap's impedance needs its band_thickness")
    turns = primary.discretise()
    rho = resistivity() if rho is None else rho
    depth = skin_depth(frequency, rho)
    across = _graded(primary.band_thickness, depth, resolution)
    along = _graded(primary.band_width, depth, resolution)
    dr, dz = (g.ravel() for g in np.meshgrid(np.diff(across), np.diff(along)))
    r, z = (
        g.ravel()
        for g in np.meshgrid(
            0.5 * (across[1:] + across[:-1]) - 0.5 * primary.band_thickness,
            0.5 * (along[1:] + along[:-1]) - 0.5 * primary.band_width,
        )
    )
    cells = Rings(
        a=(turns.a[:, None] + r).ravel(),
        z=(turns.z[:, None] + z).ravel(),
        n=np.ones(len(turns) * r.size),
        w=np.tile(dz, len(turns)),
        rw=np.tile(np.exp(-1.5) * (dz + dr), len(turns)),
    )
    impedance = 2.0j * math.pi * frequency * inductance.inductance_matrix(cells)
    impedance[np.diag_indices(len(cells))] += (
        rho * 2.0 * math.pi * cells.a / np.tile(dr * dz, len(turns))
    )
    member = np.repeat(np.eye(len(turns)), r.size, axis=0)
    response = np.linalg.solve(impedance, member)
    voltage = np.linalg.solve(member.T @ response, np.ones(len(turns), complex))
    weights = (response @ voltage).real * np.repeat(turns.n, r.size)
    return complex(turns.n @ voltage), replace(cells, n=weights)


def primary_resistance(primary, frequency, rho=None, resolution=1.0, **kwargs):
    """AC resistance of a primary winding at ``frequency``, from its geometry, in ohm.

    Round wire is the skin and proximity loss of :func:`skin_ratio` and
    :func:`proximity_ratio`; a strap is solved over its cross-section, where
    ``resolution`` scales the cell count. Leads and joints are not in it.
    """
    rho = resistivity(**kwargs) if rho is None else rho
    if primary.band_width > 0.0:
        return strap_impedance(primary, frequency, rho, resolution)[0].real
    return float(_round_turns(primary, frequency, rho).sum())


@dataclass(frozen=True)
class Leads:
    """The pair of round leads from the bridge and tank capacitor to the primary.

    ``length`` is the run of the pair, ``spacing`` between the two centres and
    ``diameter`` each conductor's, all in metres.
    """

    length: float
    spacing: float
    diameter: float

    def __post_init__(self):
        if self.spacing <= self.diameter:
            raise ValueError("leads closer than their own diameter overlap")

    @property
    def inductance(self):
        """Loop inductance of the two-wire line at skin depth, mu0 l acosh(D / d) / pi."""
        return mu_0 * self.length / math.pi * math.acosh(self.spacing / self.diameter)

    def resistance(self, frequency, rho=None, **kwargs):
        """AC resistance of both conductors, in ohm.

        Each is the isolated wire's skin ratio and the exact cylinder's eddy
        loss in its partner's field 1 / (2 pi D), as a primary's turns are.
        """
        rho = resistivity(**kwargs) if rho is None else rho
        q = kelvin_argument(self.diameter, frequency, rho)
        reach = 0.5 * self.diameter / (2.0 * math.pi * self.spacing)
        ratio = skin_ratio(q) + proximity_ratio(q) * reach**2
        return 8.0 * rho * self.length / (math.pi * self.diameter**2) * ratio


def mode_quality(inductances, current, frequency, r):
    """Q = omega (i L i) / (i R i) for one mode current profile.

    Stored energy is (1/2) i L i, the magnetic energy at the current peak, and
    dissipation is (1/2) sum_k R_k i_k^2 in the same normalisation, so Q = omega
    W/P is their quotient; at the Modes normalisation i L i = 1 it is omega/(i R i).
    """
    xp = array_namespace()
    i = xp.asarray(current)
    stored = i @ xp.asarray(inductances) @ i
    return float(2.0 * math.pi * frequency * stored / (xp.asarray(r) @ (i * i)))


def quality_factor(design, modes, **kwargs):
    """Unloaded Q of each mode, each evaluated at its own frequency."""
    sections = modes.v.shape[1]
    inductances = inductance.section_inductance_matrix(design.secondary, sections)
    return np.array(
        [
            mode_quality(
                inductances,
                modes.i[m],
                f,
                section_resistance(design.secondary, f, sections, **kwargs),
            )
            for m, f in enumerate(modes.f)
        ]
    )


def resonant_resistance(design, modes, mode=0, iterations=1, **kwargs):
    """Per-section R at the damped resonance of ``mode``, and that resonance.

    R depends on frequency and the damped resonance f = f0 sqrt(1 - 1/(4 Q^2))
    depends on R, so the two are a fixed point started from the lossless f0. One
    pass suffices: the shift is 1/(8 Q^2) and R varies as sqrt(f) at most.
    """
    sections = modes.v.shape[1]
    inductances = inductance.section_inductance_matrix(design.secondary, sections)
    f = f_0 = modes.f[mode]
    r = quality = None
    for _ in range(iterations):
        r = section_resistance(design.secondary, f, sections, **kwargs)
        quality = mode_quality(inductances, modes.i[mode], f, r)
        f = f_0 * math.sqrt(1.0 - 0.25 / (quality * quality))
    return Resistance(r=r, f=f, q=quality)


def capacitor_esr(capacitance, frequency, dissipation_factor):
    """Series resistance of a capacitor of dissipation factor DF: ESR = DF/(omega C)."""
    return dissipation_factor / (2.0 * math.pi * frequency * capacitance)


def former_share(design, rungs, modes):
    """Fraction of each mode's electric energy that the former's dielectric holds.

    A mode of unit energy has v C v = 1, which :func:`~thirdlight.em.dielectric.energy_share`
    of its ring charges is then a fraction of.
    """
    boundary = design.dielectric()
    if boundary is None:
        return np.zeros(len(modes))
    charges = rungs.charge @ modes.v.T
    return dielectric.energy_share(charges, rungs.rings, boundary, design.ground_plane)


def former_loss(design, rungs, modes):
    """Loss tangent each mode's capacitance carries for the former's material one.

    The material's, weighted by :func:`former_share`: only the field inside the
    dielectric is lost in it.
    """
    if design.former is None or design.former.loss_tangent == 0.0:
        return 0.0
    return design.former.loss_tangent * former_share(design, rungs, modes)


def dielectric_conductance(capacitance, frequency, loss_tangent):
    """Parallel conductance of a lossy dielectric: G = omega C tan(delta)."""
    return 2.0 * math.pi * frequency * capacitance * loss_tangent
