"""Electrical load of a branched spark that heats during a burst, for docs/spark_load.md.

Run ``python examples/spark_load.py [study ...]``; no argument runs every study.

Each segment of a discharge tree is a hot core inside a cloud of its own charge.
The cloud reaches out to where its field falls to the streamer stability field,
and its charge moves only while the field exceeds that, so charge lags potential
by a fixed loop. The core starts as a streamer channel, conducts better with the
action it has passed, and is never better than a steady discharge of its current.
Every radio cycle is a phasor problem on the top load's own rings; between cycles
the cores heat and the tip advances.
"""

import argparse
import math
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
from tqdm import tqdm

from thirdlight.discharge import Growth
from thirdlight.discharge.dbm import grow
from thirdlight.discharge.filament import (
    Tree,
    mixed_potential_matrix,
    segment_potential_matrix,
)
from thirdlight.geometry import Toroid

INCH = 0.0254
LINE = 2.0 * math.pi * 8.8541878128e-12
IN_PHASE = 0.5 * math.sqrt(math.pi)  # fundamental of the cloud's loop, first order
LOSS = 2.0 / math.pi
# Field of a steady channel in V/m by current in A: glow columns, then an arc's law.
STEADY = np.log([[2.0e-3, 0.5, 1.0, 10.0], [3.0e5, 3.0e4, 1.24e4, 1.79e3]])
SETTLE = 300  # iterations before the share of a new iterate taken starts to fall
STEP = 0.05  # segment length, m
CORE = 1.0e-3  # core radius, m
HOT = 1.0  # action past which heating no longer limits a core, A2 s


@dataclass(frozen=True)
class Physics:
    """Published constants of the air discharge, SI."""

    cloud: float = 4.5e5  # streamer stability field at the cloud's edge
    streamer: float = 4.5e5  # field along a channel that has not heated
    action: float = 1.0e-4  # Rompe-Weizel constant, m2/(V2 s)
    speed: float = 15.0  # tip speed over the root of its excess potential


def softened(start, end, radius):
    """Potential of each segment per unit charge of each other, spread to ``radius``.

    Matched at midpoints and made symmetric, so that what one charge does to another
    is returned and no energy appears between them.
    """
    axis = end - start
    length = np.linalg.norm(axis, axis=1)
    axis = axis / length[:, None]
    offset = 0.5 * (start + end)[:, None] - 0.5 * (start + end)[None]
    along = np.einsum("ijk,jk->ij", offset, axis)
    reach = np.sqrt(np.maximum((offset**2).sum(-1) - along**2, 0.0) + radius**2)
    half = 0.5 * length
    span = np.arcsinh((along + half) / reach) - np.arcsinh((along - half) / reach)
    span = span / (2.0 * LINE * length)
    return 0.5 * (span + span.T)


class Spark:  # pylint: disable=too-many-instance-attributes
    """A tree on a top load, and the phasor solve of any part of it that has grown.

    ``outside`` is the potential of each segment from the top load alone, as a
    fraction of the top load's. By reciprocity it is also the share of a segment's
    charge that the top load gives up to it, which the coil does not supply.
    """

    def __init__(self, rings, tree, physics=Physics()):
        self.tree, self.physics = tree, physics
        self.start, self.end = tree.endpoints
        self.length = tree.lengths
        count = len(rings)
        full = mixed_potential_matrix(rings, tree)
        solved = np.linalg.solve(
            full[:count, :count], np.c_[np.ones(count), full[:count, count:]]
        )
        self.outside = full[count:, :count] @ solved[:, 0]
        direct = segment_potential_matrix(self.start, self.end, tree.radius, False)
        induced = full[count:, :count] @ solved[:, 1:]
        self.mirror = full[count:, count:] - direct - induced
        below = np.eye(tree.segments)
        for k in range(tree.segments - 1, 0, -1):
            if tree.parent[k + 1] > 0:
                below[tree.parent[k + 1] - 1] += below[k]
        self.carried = below - 0.5 * np.eye(tree.segments)
        self.distance = np.linalg.norm(tree.nodes[1:] - tree.nodes[0], axis=1)
        self.reach = np.maximum.accumulate(self.distance)

    def wire(self):
        """Capacitance the bare tree adds to the top load as a perfect conductor, F."""
        radius = np.full(self.tree.segments, self.tree.radius)
        p = softened(self.start, self.end, radius) + self.mirror
        return (1.0 - self.outside) @ np.linalg.solve(p, 1.0 - self.outside)

    def core(self, current, action):
        """Core resistance per metre at a current amplitude and accumulated action."""
        peak = np.maximum(np.abs(current), 1e-6)
        rms = peak / math.sqrt(2.0)
        heated = 1.0 / np.sqrt(2.0 * self.physics.action * np.maximum(action, 1e-30))
        steady = np.exp(np.interp(np.log(rms), *STEADY)) / rms
        return np.minimum(self.physics.streamer / peak, np.maximum(heated, steady))

    def solve(self, volts, omega, action, guess, tol=1e-3, limit=1000):
        """Charges, currents and potentials of as many segments as ``action`` holds.

        ``guess`` is the cloud radii and core resistances, iterated in place to
        consistency about a linear solve that carries the resistive drop.
        """
        n = slice(0, len(action))
        length, carried = self.length[n], self.carried[n, n]
        radius, ohms = guess[0][n], guess[1][n]
        for count in range(limit):
            p = softened(self.start[n], self.end[n], radius) + self.mirror[n, n]
            p = p + np.diag((IN_PHASE + 1j * LOSS) / (LINE * length))
            p += 1j * omega * (carried.T * ohms * length) @ carried
            q = np.linalg.solve(p, volts * (1.0 - self.outside[n]))
            current = 1j * omega * (carried @ q)
            cloud = np.abs(q) / (length * LINE * self.physics.cloud)
            cloud = np.maximum(cloud, self.tree.radius)
            core = self.core(current, action)
            error = np.abs(np.log([cloud / radius, core / ohms])).max()
            drop = carried.T @ (ohms * length * current)
            taken = 0.5 / (1.0 + max(count - SETTLE, 0) / 40.0)
            radius[:] *= (cloud / radius) ** taken
            ohms[:] *= (core / ohms) ** taken
            if error < tol:
                break
        return q, current, volts - drop, error


def burst(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
    spark, volts, frequency, duration, start="cold", ramp=5.0e-5
):
    """Every radio cycle of a burst whose top voltage rises over ``ramp`` and holds.

    ``root`` is the current entering the spark and ``load`` the current the coil
    supplies for it. A ``cold`` channel is all there from the start but unheated, a
    ``hot`` one conducts as well as a steady discharge from its first cycle, at full
    voltage, and a ``new`` one grows from the top load at its tip's speed.
    """
    omega, dt = 2.0 * math.pi * frequency, 1.0 / frequency
    hot, count = start == "hot", spark.tree.segments
    action = np.full(count, HOT if hot else 0.0)
    guess = np.full(count, 1e-2), np.full(count, 1e4 if hot else spark.physics.streamer)
    front, rows = spark.reach[0 if start == "new" else -1], []
    for step in range(1, int(round(duration * frequency)) + 1):
        v = volts * (1.0 if hot else min(step * dt / ramp, 1.0))
        grown = int(np.searchsorted(spark.reach, front, "right"))
        q, current, potential, error = spark.solve(v, omega, action[:grown], guess)
        root = 1j * omega * q.sum()
        load = 1j * omega * (1.0 - spark.outside[:grown]) @ q
        rows.append((step * dt, spark.reach[grown - 1], v, root, load, error))
        action[:grown] += 0.5 * np.abs(current) ** 2 * dt
        tip = np.argmax(spark.distance[:grown])
        excess = max(abs(potential[tip]) - v * spark.outside[tip], 0.0)
        front += spark.physics.speed * math.sqrt(excess) * dt
    return pd.DataFrame(
        rows, columns=["t", "length", "volts", "root", "load", "residual"]
    )


def series(volts, current, frequency):
    """Resistance in ohm and capacitance in F of the series pair drawing ``current``."""
    z = volts / current
    return z.real, -1.0 / (2.0 * math.pi * frequency * z.imag)


def straight(root, direction, length, step=STEP, radius=CORE):
    """An unbranched channel."""
    count = max(int(round(length / step)), 1)
    along = np.linspace(0.0, length, count + 1)[:, None]
    nodes = np.asarray(root) + along * np.asarray(direction)
    return Tree(nodes, np.arange(-1, count), radius)


def branched(  # pylint: disable=too-many-arguments,too-many-positional-arguments
    rings, root, target, eta=6.0, seed=0, step=STEP, direction=(1.0, 0.0, 0.0)
):
    """A tree of the breakdown model, growing outwards until it reaches ``target``."""
    growth = Growth(step=step, radius=CORE, eta=eta)
    rng = np.random.default_rng(seed)
    tree = grow(rings, root, direction, growth, 400, rng)
    reach = np.linalg.norm(tree.nodes - tree.nodes[0], axis=1)
    if reach.max() < target:
        raise ValueError(f"the tree reached {reach.max():.2f} m of {target} m")
    stop = int(np.argmax(reach >= target)) + 1
    return replace(tree, nodes=tree.nodes[:stop], parent=tree.parent[:stop])


def top_load(major, minor, height):
    """Rings of a toroid over ground, and the point of its equator a spark leaves from."""
    load = Toroid(major_radius=major, minor_radius=minor, height=height)
    return load.discretise(32), (major + minor, 0.0, height)


WIRES = (  # coil, toroid major and minor radius and height, wire, measured pF/m
    ("DRSSTC 1", 3.0 * INCH, 1.0 * INCH, 0.45, 0.457, 5.29),
    ("DRSSTC 1", 3.0 * INCH, 1.0 * INCH, 0.45, 0.762, 6.73),
    ("DRSSTC 2", 6.5 * INCH, 2.0 * INCH, 0.75, 1.219, 4.61),
    ("DRSSTC 3", 11.25 * INCH, 3.0 * INCH, 1.27, 1.5, 5.13),
)


def wires():
    """Capacitance a wire adds, over the thickness and direction the pages leave out."""
    rows = []
    for coil, major, minor, height, length, measured in WIRES:
        rings, root = top_load(major, minor, height)
        row = {"coil": coil, "length_m": length, "measured": measured}
        for name, direction, radius in (
            ("out, 1 mm", (1.0, 0.0, 0.0), 1.0e-3),
            ("out, 0.25 mm", (1.0, 0.0, 0.0), 2.5e-4),
            ("hanging, 0.25 mm", (0.0, 0.0, -1.0), 2.5e-4),
        ):
            reach = min(length, height - 0.1) if direction[2] else length
            tree = straight(root, direction, reach, radius=radius)
            row[name] = Spark(rings, tree).wire() / reach * 1e12
        rows.append(row)
    return pd.DataFrame(rows)


SMALL = (0.12, 0.04, 0.9)  # toroid of the measured coil's capacitance, m
TIMES = (1.0e-4, 2.0e-4, 4.0e-4)


def case(name, length, volts, frequency, times=TIMES, **options):
    """One burst read at each of ``times``, seen from the breakout and from the coil."""
    options = {
        "eta": 6.0,
        "seed": 0,
        "start": "cold",
        "physics": Physics(),
        **options,
    }
    rings, root = top_load(*SMALL)
    tree = branched(rings, root, length, options["eta"], options["seed"])
    spark = Spark(rings, tree, options["physics"])
    rows = burst(spark, volts, frequency, max(times), options["start"])
    rows = rows.iloc[[int(t * frequency) - 1 for t in times]]
    out = pd.DataFrame({"case": name, "us": np.array(times) * 1e6})
    out["length_m"] = rows["length"].to_numpy()
    for end in ("root", "load"):
        current = rows[end].to_numpy()
        ohm, farad = series(rows["volts"].to_numpy(), current, frequency)
        out[f"{end}_a"] = np.abs(current)
        out[f"{end}_deg"] = np.degrees(np.angle(current))
        out[f"{end}_kohm"], out[f"{end}_pf"] = ohm / 1e3, farad * 1e12
    out["residual"] = rows["residual"].to_numpy()
    return out


def table(cases):
    """Every case's rows, one after another."""
    return pd.concat([case(*args, **kw) for args, kw in tqdm(cases)], ignore_index=True)


def breakout():
    """The spark whose current was measured at the breakout, one input moved at a time."""
    base, at = Physics(), (0.8, 1.2e5, 1.4e5)
    return table(
        [
            (("central", *at), {}),
            (("grows from nothing", *at), {"start": "new"}),
            (("cloud edge 10 kV/cm", *at), {"physics": replace(base, cloud=1.0e6)}),
            (("half the action constant", *at), {"physics": Physics(action=5.0e-5)}),
            (("twice the action constant", *at), {"physics": Physics(action=2.0e-4)}),
            (("more branches", *at), {"eta": 4.0}),
            (("fewer branches", *at), {"eta": 12.0}),
            (("another tree", *at), {"seed": 1}),
            (("90 kV", 0.8, 9.0e4, 1.4e5), {}),
            (("150 kV", 0.8, 1.5e5, 1.4e5), {}),
        ]
    )


def matched():
    """The spark matched as a load on a coil, over the voltage and frequency not given."""
    return table(
        [
            (
                (
                    f"{start}, {f / 1e3:.0f} kHz, {v / 1e3:.0f} kV",
                    1.016,
                    v,
                    f,
                    TIMES[:1],
                ),
                {"start": start},
            )
            for start in ("cold", "hot")
            for f in (1.5e5, 3.0e5)
            for v in (3.0e4, 4.0e4, 5.0e4, 6.0e4, 8.0e4, 1.0e5, 1.2e5)
        ]
    )


STUDIES = {"wires": wires, "breakout": breakout, "coil": matched}


def main():
    """Print the requested studies."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", nargs="*", help=f"any of {', '.join(STUDIES)}")
    args = parser.parse_args()
    if unknown := set(args.study) - set(STUDIES):
        parser.error(f"unknown study {', '.join(sorted(unknown))}")
    for name in args.study or STUDIES:
        frame = STUDIES[name]()
        print(f"\n{name}\n{frame.to_string(index=False, float_format='{:.3g}'.format)}")


if __name__ == "__main__":
    main()
