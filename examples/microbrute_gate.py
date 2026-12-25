"""The microBrute's gate path and mains input in ngspice, for docs/microbrute.md.

Run ``python examples/microbrute_gate.py``; it needs the ngspice executable. The path
runs from a primary current zero, through the feedback transformer, its clamps and
logic, the gate drivers and the hand-wound gate transformer, to the bridge output
crossing over. Values are the schematic's or the parts' datasheets'.
"""

import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

FREQUENCY = 384e3
TURN_INDUCTANCE = 2.885e-6  # schematic, T41 core, H per turn squared
STAGES = ("clamp", "logic", "driver", "gate", "output")


@dataclass(frozen=True)
class GatePath:  # pylint: disable=too-many-instance-attributes
    """One build of the gate path; the defaults are typical parts, wound as the manual says.

    ``leakage`` is that of each secondary, referred to the ten-turn primary. ``rising``
    and ``falling`` are the first inverter's thresholds and ``logic`` and ``driver`` the
    propagation delays, two inverters' and one driver's.
    """

    current: float = 250.0
    leakage: float = 0.2e-6
    ratio: int = 1
    rising: float = 2.77
    falling: float = 1.73
    logic: float = 24e-9
    driver: float = 30e-9
    clamp: float = 280e-12
    source: float = 2.8
    frequency: float = FREQUENCY


SLOW = {"rising": 3.5, "falling": 1.0, "logic": 50e-9, "driver": 70e-9}


def run(circuit, vectors, folder):
    """Transient samples of ``vectors``, time first, of a netlist without its control."""
    control = (
        ".control\nrun\nset wr_singlescale\nset numdgt=10\n"
        f"wrdata out.txt {' '.join(vectors)}\nquit\n.endc\n.end\n"
    )
    (Path(folder) / "path.cir").write_text(circuit + control, encoding="utf-8")
    done = subprocess.run(
        ["ngspice", "-b", "path.cir"],
        cwd=folder,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    if "aborted" in done.stdout + done.stderr:
        raise RuntimeError(done.stderr[-1500:])
    return np.loadtxt(Path(folder) / "out.txt").T


def _device(name, collector, gate, emitter):
    """IGBT and its diode: gain and gate charge read off the datasheet's figures 7 and 11."""
    inner, across = f"{name}c", f"v({collector},{gate})"
    blocking = f"1e-10*{across} + 4e-9*(pow(1+2*{across},0.25)-1)"
    return f"""\
d{name}b {collector} {inner} ideal
m{name} {inner} {gate} {emitter} {emitter} igbt
d{name}f {emitter} {collector} ideal
c{name}ge {gate} {emitter} 3.8n
c{name}gc {collector} {gate} q='{across} > 0 ? {blocking} : 3.7e-9*{across}'
"""


def netlist(path, cycles=6):
    """The path, driven by a steady primary current and switching that same current."""
    primary, secondary = (TURN_INDUCTANCE * n**2 for n in (10, 10 * path.ratio))
    leakage = path.leakage * path.ratio**2
    middle, half = (
        0.5 * (path.rising + path.falling),
        0.5 * (path.rising - path.falling),
    )
    wave = f"sin(0 {{amp}} {path.frequency})"
    secondaries = "".join(f"""\
lt{k} {a} {b} {secondary}
ll{k} {a} w{k} {leakage}
r4{k} w{k} g{k} 5.1
d4{k} g{k} w{k} schottky
dz{k}a z{k} g{k} zener33
dz{k}b z{k} {e} zener33
""" for k, a, b, e in ((1, "a1", "out", "out"), (2, "neg", "b2", "neg"))).replace(
        "ll2 neg w2", "ll2 b2 w2"
    )
    return f"""* microBrute gate path
isense 0 ct {wave.format(amp=path.current / 100.0)}
lct ct 0 14m
rct ct 0 100k
d1 ct k1 schottky
dv1 0 k1 zener5
dv2 ct k2 zener5
d2 0 k2 schottky
c1 ct c1r 0.1u
r1 c1r in 560
v5 v5 0 5
d3 in v5 schottky
d4 0 in schottky
cin in 0 8p
s1 v5 q1 in 0 schmitt
rq1 q1 0 100
tdel q1 0 q2 0 z0=100 td={path.logic + path.driver}
rq2 q2 0 100
bdrive drive 0 v = time < 2n ? 0 : 15*tanh(4*(v(q2)-2.5))
rdrive drive p1 {path.source}
cblock p1 p2 2u
lp p2 0 {primary}
k12 lp lt1 0.99999
k13 lp lt2 0.99999
k23 lt1 lt2 0.99999
{secondaries}vpos pos 0 170
vneg 0 neg 170
{_device("h", "pos", "g1", "out")}{_device("l", "out", "g2", "neg")}\
iload out 0 {wave.format(amp=path.current)}
cout out 0 0.5n
.model schottky d(is=1u n=1.05 rs=0.05 cjo={path.clamp} vj=0.5 m=0.5)
.model zener5 d(is=1e-14 rs=0.3 bv=4.7 ibv=0.26 cjo=5n)
.model zener33 d(is=1e-14 rs=1 bv=33 cjo=0.3n)
.model ideal d(is=1e-9 n=0.5 rs=2m)
.model igbt nmos(level=1 vto=4.6 kp=25)
.model schmitt sw(vt={middle} vh={half} ron=1 roff=1e8)
.options method=gear reltol=1e-4 abstol=1e-6 vntol=1e-5 chgtol=1e-13 itl4=100 rshunt=1e9
.tran 1n {cycles / path.frequency} 0 1n
"""


def mains(power, resistance=0.5, cycles=30):
    """RMS line current and mean bus voltage of the doubler feeding ``power`` watts.

    ``resistance`` is that of the line, fuse, diodes and capacitors together.
    """
    circuit = f"""* microBrute mains doubler
vline a n sin(0 {115.0 * np.sqrt(2.0)} 60)
rline a b {resistance}
d1 b pos rectifier
d2 neg b rectifier
c1 pos n 1000u ic=150
c2 n neg 1000u ic=150
bload pos neg i = {power}/max(v(pos,neg),100)
rref n 0 1
.model rectifier d(is=1e-9 n=1.8 rs=0.01)
.tran 20u {cycles / 60.0} {(cycles - 6) / 60.0} 20u uic
"""
    with tempfile.TemporaryDirectory() as folder:
        t, current, bus = run(circuit, ["i(vline)", "v(pos,neg)"], folder)
    span = t[-1] - t[0]
    return np.sqrt(np.trapezoid(current**2, t) / span), np.trapezoid(bus, t) / span


def crossing(t, y, level, start):
    """First time after ``start`` at which ``y`` passes ``level``, either way."""
    sign = np.sign(y - level)
    at = np.flatnonzero((np.diff(sign) != 0) & (t[1:] > start))[0]
    return np.interp(level, *zip(*sorted(((y[at], t[at]), (y[at + 1], t[at + 1])))))


def delays(path, cycles=6):
    """Time from a current zero to each stage switching, s, the mean of both edges."""
    with tempfile.TemporaryDirectory() as folder:
        t, clamp, logic, gate1, gate2, out = run(
            netlist(path, cycles),
            ["v(ct)", "v(q1)", "v(g1,out)", "v(g2,neg)", "v(out)"],
            folder,
        )
    rows = []
    for half, gate in ((2 * cycles - 4, gate1), (2 * cycles - 3, gate2)):
        zero = 0.5 * half / path.frequency
        rows.append(
            [
                crossing(t, clamp, 0.0, zero),
                crossing(t, logic, 2.5, zero),
                crossing(t, logic, 2.5, zero) + path.logic + path.driver,
                crossing(t, gate, 5.0, zero),
                crossing(t, out, 0.0, zero),
            ]
        )
        rows[-1] = [value - zero for value in rows[-1]]
    return dict(zip(STAGES, np.mean(rows, axis=0)))


def main():
    """Print the delay of each build and the line current against power."""
    builds = {
        "1:1, typical": GatePath(),
        "1:2, typical": GatePath(ratio=2),
        "1:1, slow parts": GatePath(**SLOW),
        "1:2, slow parts": GatePath(ratio=2, **SLOW),
        **{f"1:1, {i:.0f} A": GatePath(current=i) for i in (50.0, 100.0, 400.0)},
        **{
            f"1:{ratio}, {leakage * 1e6:g} uH": GatePath(leakage=leakage, ratio=ratio)
            for ratio in (1, 2)
            for leakage in (0.1e-6, 0.3e-6, 1e-6, 2e-6, 4e-6)
        },
    }
    rows = {name: delays(path) for name, path in builds.items()}
    print(f"delay, ns\n{(pd.DataFrame(rows).T * 1e9).round(0).to_string()}")
    watts = np.array([50.0, 100.0, 150.0, 200.0, 250.0, 300.0, 400.0])
    lines = {r: [mains(p, r)[0] for p in watts] for r in (0.2, 0.5, 1.0)}
    table = pd.DataFrame(lines, index=pd.Index(watts, name="W"))
    print(f"\nline current, A, by source ohms\n{table.round(2).to_string()}")


if __name__ == "__main__":
    main()
