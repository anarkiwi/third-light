"""Coil, primary, top-load and ground descriptions, and their ring discretisation.

Every electromagnetic element reduces to a set of coaxial rings sharing the z
axis. A ring carries ``n`` turns at radius ``a`` and axial centre ``z``, occupies
an axial extent ``w``, and has an equivalent conductor radius ``rw`` used for the
self terms of the inductance and potential-coefficient matrices.

Coordinates are SI, with z measured from the ground plane.
"""

from dataclasses import dataclass

import numpy as np
import yaml

from thirdlight.em.inductance import strip_radius


def _apportion(total, weights):
    """Largest-remainder split of ``total`` bands proportional to ``weights``, at least one each."""
    share = total * np.asarray(weights, dtype=float) / np.sum(weights)
    counts = np.maximum(np.floor(share), 1.0).astype(int)
    order = np.argsort(counts - share)[: max(total - counts.sum(), 0)]
    counts[order] += 1
    return counts


@dataclass(frozen=True)
class Rings:
    """Coaxial ring discretisation of one or more components."""

    a: np.ndarray
    z: np.ndarray
    n: np.ndarray
    w: np.ndarray
    rw: np.ndarray

    def __post_init__(self):
        sizes = {len(getattr(self, f)) for f in ("a", "z", "n", "w", "rw")}
        if len(sizes) != 1:
            raise ValueError(f"ring field lengths disagree: {sizes}")

    def __len__(self):
        return len(self.a)

    def __getitem__(self, item):
        """Sub-set of rings, indexed by slice or integer array."""
        return Rings(*(getattr(self, f)[item] for f in ("a", "z", "n", "w", "rw")))

    @property
    def area(self):
        """Band area 2 pi a w of each ring."""
        return 2.0 * np.pi * self.a * self.w

    @classmethod
    def concat(cls, *parts):
        """Concatenate ring sets in order."""
        return cls(
            *(
                np.concatenate([getattr(p, f) for p in parts])
                for f in ("a", "z", "n", "w", "rw")
            )
        )

    @classmethod
    def none(cls):
        """An empty ring set."""
        return cls(*(np.zeros(0) for _ in range(5)))

    def mirrored(self):
        """Image rings in a ground plane at z = 0, with the sign carried by charge."""
        return Rings(self.a, -self.z, self.n, self.w, self.rw)


@dataclass(frozen=True)
class Solenoid:
    """Single-layer helical winding of round wire."""

    radius: float
    length: float
    turns: float
    wire_diameter: float
    base: float = 0.0

    @property
    def pitch(self):
        """Axial distance between adjacent turns."""
        return self.length / self.turns

    @property
    def wire_length(self):
        """Developed conductor length."""
        return self.turns * np.hypot(2.0 * np.pi * self.radius, self.pitch)

    def discretise(self, sections=None):
        """Equal-length, equal-turn ring sections; one ring per turn if ``sections`` is None."""
        count = int(np.ceil(self.turns)) if sections is None else sections
        w = self.length / count
        z = self.base + w * (np.arange(count) + 0.5)
        return Rings(
            a=np.full(count, self.radius),
            z=z,
            n=np.full(count, self.turns / count),
            w=np.full(count, w),
            rw=np.full(count, 0.5 * self.wire_diameter),
        )


def clearance(part, other):
    """Least gap between two electrode parts' surfaces, negative where they meet.

    Each is a set of circles in the meridian plane, :attr:`circles`, so the gap
    is between centres less the two radii.
    """
    here, there = (np.array(p.circles, dtype=float) for p in (part, other))
    apart = np.hypot(*(here[:, None, :2] - there[None, :, :2]).transpose(2, 0, 1))
    return float(np.min(apart - here[:, None, 2] - there[None, :, 2]))


def _surface_rings(a, z, arc):
    """Single-turn rings of a conducting surface cut into bands ``arc`` wide."""
    sections = len(a)
    return Rings(
        a=a,
        z=z,
        n=np.ones(sections),
        w=np.full(sections, arc),
        rw=np.full(sections, 0.25 * arc),
    )


@dataclass(frozen=True)
class Toroid:
    """Toroidal top load, discretised as rings around the minor circle."""

    major_radius: float
    minor_radius: float
    height: float

    @property
    def outer_radius(self):
        """Radius of the outer equator."""
        return self.major_radius + self.minor_radius

    @property
    def curvature_radius(self):
        """Radius of curvature of the surface, the tube radius."""
        return self.minor_radius

    @property
    def circles(self):
        """Meridian section as (radius about the axis, height, radius) circles."""
        return ((self.major_radius, self.height, self.minor_radius),)

    @property
    def rim(self):
        """Radius and height of the point furthest from the axis."""
        return self.outer_radius, self.height

    def discretise(self, sections):
        """Rings spaced uniformly in poloidal angle over the tube surface."""
        theta = 2.0 * np.pi * (np.arange(sections) + 0.5) / sections
        return _surface_rings(
            self.major_radius + self.minor_radius * np.cos(theta),
            self.height + self.minor_radius * np.sin(theta),
            2.0 * np.pi * self.minor_radius / sections,
        )


@dataclass(frozen=True)
class Sphere:
    """Spherical top load, discretised as rings of constant polar angle."""

    radius: float
    height: float

    @property
    def outer_radius(self):
        """Equatorial radius."""
        return self.radius

    @property
    def curvature_radius(self):
        """Radius of curvature of the surface."""
        return self.radius

    @property
    def circles(self):
        """Meridian section as (radius about the axis, height, radius) circles."""
        return ((0.0, self.height, self.radius),)

    @property
    def rim(self):
        """Radius and height of the point furthest from the axis."""
        return self.radius, self.height

    def discretise(self, sections):
        """Rings spaced uniformly in polar angle."""
        theta = np.pi * (np.arange(sections) + 0.5) / sections
        return _surface_rings(
            self.radius * np.sin(theta),
            self.height + self.radius * np.cos(theta),
            np.pi * self.radius / sections,
        )


@dataclass(frozen=True)
class Cage:
    """Coaxial rings of round wire: a cage on an envelope, or one ring alone.

    ``points`` are the (radius about the axis, height) of each wire's centre.
    A wire is thin beside its spacing and its ring, so each is one ring of the
    charge solve, and its surface field is :func:`~thirdlight.em.capacitance.wire_field`'s.
    """

    wire_radius: float
    points: tuple

    def __post_init__(self):
        points = tuple((float(r), float(z)) for r, z in self.points)
        object.__setattr__(self, "points", points)

    @classmethod
    def on_toroid(cls, major_radius, minor_radius, height, rings, wire_radius):
        """``rings`` wires spaced evenly around a toroid's minor circle."""
        theta = 2.0 * np.pi * (np.arange(rings) + 0.5) / rings
        radius = major_radius + minor_radius * np.cos(theta)
        return cls(
            wire_radius, tuple(zip(radius, height + minor_radius * np.sin(theta)))
        )

    @property
    def circles(self):
        """Meridian section as (radius about the axis, height, radius) circles."""
        return tuple((r, z, self.wire_radius) for r, z in self.points)

    @property
    def rim(self):
        """Radius and height of the point furthest from the axis."""
        radius, height = max(self.points)
        return radius + self.wire_radius, height

    @property
    def outer_radius(self):
        """Radius of the outermost wire's outer edge."""
        return self.rim[0]

    @property
    def curvature_radius(self):
        """Radius of curvature of the surface, the wire's."""
        return self.wire_radius

    def discretise(self, sections=None):  # pylint: disable=unused-argument
        """One ring per wire, whose band is the wire's own surface."""
        a, z = np.array(self.points).T
        return Rings(
            a=a,
            z=z,
            n=np.ones(a.size),
            w=np.full(a.size, 2.0 * np.pi * self.wire_radius),
            rw=np.full(a.size, self.wire_radius),
        )


_PARTS = {"toroid": Toroid, "sphere": Sphere, "cage": Cage}


def _part(spec, kind=None):
    """An electrode part from its mapping, ``kind`` standing in where it names none.

    A cage is given by its ``points``, by a toroidal envelope and a count of
    ``rings``, or as kind ``ring`` by one ring's ``radius`` and ``height``.
    """
    spec = dict(spec)
    kind = spec.pop("kind", kind)
    if kind == "ring":
        point = (spec.pop("radius"), spec.pop("height"))
        return Cage(points=(point,), **spec)
    if kind == "cage" and "points" not in spec:
        return Cage.on_toroid(**spec)
    if kind not in _PARTS:
        raise ValueError(f"unknown top load kind {kind!r}")
    return _PARTS[kind](**spec)


@dataclass(frozen=True)
class Primary:  # pylint: disable=too-many-instance-attributes
    """Flat spiral, helical or conical primary of round or rectangular conductor.

    One ring per turn. ``rise`` is the axial gain per turn and ``pitch`` the radial
    gain per turn, so a flat spiral has rise = 0 and a helix has pitch = 0.

    A non-zero ``band_width`` selects flat strap over round wire and retires
    ``wire_diameter``. ``band_width`` is the strap's extent along the winding axis
    and ``band_thickness`` its radial one, which is a strap standing on edge, the
    usual single-turn primary; a flat-laid spiral of the same strap passes the two
    the other way round. Either way the conductor enters the self terms as the self
    geometric mean distance of its cross-section, a property of the section alone,
    so only the pairing of the two numbers with the axes differs.
    """

    inner_radius: float
    turns: float
    pitch: float = 0.0
    rise: float = 0.0
    base: float = 0.0
    wire_diameter: float = 0.006
    band_width: float = 0.0
    band_thickness: float = 0.0

    def __post_init__(self):
        if self.band_thickness > 0.0 and self.band_width == 0.0:
            raise ValueError("band_thickness needs a band_width to be the thickness of")

    def discretise(self, sections=None):
        """One ring per turn, or ``sections`` equal turn-count rings."""
        count = int(np.ceil(self.turns)) if sections is None else sections
        t = self.turns * (np.arange(count) + 0.5) / count
        if self.band_width > 0.0:
            w = self.band_width
            rw = strip_radius(self.band_width, self.band_thickness)
        else:
            w = self.wire_diameter
            rw = 0.5 * self.wire_diameter
        return Rings(
            a=self.inner_radius + self.pitch * t,
            z=self.base + self.rise * t,
            n=np.full(count, self.turns / count),
            w=np.full(count, w),
            rw=np.full(count, rw),
        )


@dataclass(frozen=True)
class Dielectric:
    """Closed boundary of a dielectric region: rings with outward unit normals."""

    rings: Rings
    nr: np.ndarray
    nz: np.ndarray
    permittivity: float

    def __post_init__(self):
        if len(self.nr) != len(self.rings) or len(self.nz) != len(self.rings):
            raise ValueError("normal components must match the ring count")

    def __len__(self):
        return len(self.rings)

    @property
    def area(self):
        """Band area of each boundary ring."""
        return self.rings.area

    @property
    def susceptibility(self):
        """Bound-charge coefficient lam = (eps_r - 1) / (eps_r + 1)."""
        return (self.permittivity - 1.0) / (self.permittivity + 1.0)


@dataclass(frozen=True)
class Former:
    """Dielectric winding former: a coaxial tube, or a solid rod when inner_radius = 0."""

    outer_radius: float
    length: float
    base: float = 0.0
    inner_radius: float = 0.0
    permittivity: float = 2.56
    loss_tangent: float = 0.0

    def discretise(self, sections):
        """Bands around the closed meridian contour, allocated by meridian length.

        The contour runs outer wall, top annulus, inner wall where the former is
        hollow, then bottom annulus, every normal pointing out of the dielectric.
        Band ``rw`` is w / 4, the flat-strip equivalent radius used for the
        toroid and sphere discretisations.
        """
        top = self.base + self.length
        edges = [
            ((self.outer_radius, self.base), (self.outer_radius, top), (1.0, 0.0)),
            ((self.outer_radius, top), (self.inner_radius, top), (0.0, 1.0)),
            ((self.inner_radius, top), (self.inner_radius, self.base), (-1.0, 0.0)),
            (
                (self.inner_radius, self.base),
                (self.outer_radius, self.base),
                (0.0, -1.0),
            ),
        ]
        if self.inner_radius == 0.0:
            del edges[2]
        start, end, normal = (np.array(f) for f in zip(*edges))
        span = np.linalg.norm(end - start, axis=1)
        counts = _apportion(sections, span)
        w = np.repeat(span / counts, counts)
        t = np.concatenate([(np.arange(k) + 0.5) / k for k in counts])[:, None]
        point = np.repeat(start, counts, axis=0) + t * np.repeat(
            end - start, counts, axis=0
        )
        normal = np.repeat(normal, counts, axis=0)
        return Dielectric(
            rings=Rings(
                a=point[:, 0],
                z=point[:, 1],
                n=np.ones(w.size),
                w=w,
                rw=0.25 * w,
            ),
            nr=normal[:, 0],
            nz=normal[:, 1],
            permittivity=self.permittivity,
        )


@dataclass(frozen=True)
class Design:  # pylint: disable=too-many-instance-attributes
    """A complete coil: secondary, top load, former, primary, and ground plane.

    ``top_load`` is one part or a sequence of them, all on the top node.
    ``grounded`` parts are conductors held at ground in the charge solve, the
    primary's turns among them where ``ground_primary`` is set, and
    ``top_capacitance`` is a lumped capacitance from the top node to ground.
    """

    secondary: Solenoid
    primary: Primary
    top_load: Toroid | Sphere | Cage | tuple | None = None
    breakout: Sphere | Cage | None = None
    former: Former | None = None
    ground_plane: bool = True
    sections: int = 120
    top_load_sections: int = 32
    breakout_sections: int = 8
    former_sections: int = 96
    grounded: tuple = ()
    ground_primary: bool = False
    top_capacitance: float = 0.0

    def __post_init__(self):
        if isinstance(self.top_load, list):
            object.__setattr__(self, "top_load", tuple(self.top_load))
        object.__setattr__(self, "grounded", tuple(self.grounded))
        if self.breakout is None:
            return
        gap = min((clearance(part, self.breakout) for part in self.loads), default=1.0)
        if gap <= 0.0:
            raise ValueError(f"the breakout point intersects the top load by {-gap} m")

    @property
    def loads(self):
        """The top load's parts, none, one or several."""
        if self.top_load is None:
            return ()
        return self.top_load if isinstance(self.top_load, tuple) else (self.top_load,)

    @property
    def electrodes(self):
        """Top-node conductors in ring order: the top load's parts, then the breakout."""
        point = () if self.breakout is None else (self.breakout,)
        return self.loads + point

    def secondary_rings(self):
        """Ring discretisation of the secondary winding."""
        return self.secondary.discretise(self.sections)

    def electrode_rings(self):
        """Ring discretisation of each of :attr:`electrodes`, in order.

        The breakout point is a sphere at the end of a stalk; the stalk itself is
        left out, its surface field being far below the tip's.
        """
        counts = [self.top_load_sections] * len(self.loads) + [self.breakout_sections]
        return [part.discretise(n) for part, n in zip(self.electrodes, counts)]

    def top_load_rings(self):
        """Rings of the top load and breakout point, empty if there is neither."""
        parts = self.electrode_rings()
        return Rings.concat(*parts) if parts else Rings.none()

    def grounded_rings(self):
        """Rings of the conductors held at ground: the declared parts, then the primary."""
        parts = [part.discretise(self.top_load_sections) for part in self.grounded]
        if self.ground_primary:
            parts.append(self.primary_rings())
        return Rings.concat(*parts) if parts else Rings.none()

    def _per_ring(self, value):
        """``value`` of each electrode part repeated over that part's rings."""
        parts = zip(self.electrodes, self.electrode_rings())
        return np.concatenate(
            [np.full(len(rings), value(part)) for part, rings in parts] or [np.zeros(0)]
        )

    def top_load_curvature(self):
        """Surface curvature radius of each ring of :meth:`top_load_rings`."""
        return self._per_ring(lambda part: part.curvature_radius)

    def top_load_wires(self):
        """Mask of the rings of :meth:`top_load_rings` that are a cage's wires."""
        return self._per_ring(lambda part: isinstance(part, Cage)).astype(bool)

    def dielectric(self):
        """Discretised boundary of the winding former, or None if there is none."""
        if self.former is None:
            return None
        return self.former.discretise(self.former_sections)

    def primary_rings(self):
        """Ring discretisation of the primary winding."""
        return self.primary.discretise()

    @classmethod
    def from_yaml(cls, path):
        """Load a design from the YAML schema in ``docs/schema.md``."""
        with open(path, "r", encoding="utf-8") as handle:
            return cls.from_dict(yaml.safe_load(handle))

    @classmethod
    def from_dict(cls, spec):
        """Build a design from a plain mapping."""
        spec = dict(spec)
        former = spec.pop("former", None)
        top = spec.pop("top_load", None)
        point = spec.pop("breakout", None)
        if isinstance(top, (list, tuple)):
            top = tuple(_part(part) for part in top)
        elif top is not None:
            top = _part(top)
        spec["grounded"] = tuple(_part(part) for part in spec.get("grounded", ()))
        return cls(
            secondary=Solenoid(**spec.pop("secondary")),
            primary=Primary(**spec.pop("primary")),
            top_load=top,
            breakout=None if point is None else _part(point, "sphere"),
            former=None if former is None else Former(**former),
            **spec,
        )
