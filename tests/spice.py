"""A machine as an ngspice circuit, for checking the solver against another simulator.

The netlist is drawn from component values and never reads a state matrix. The bridge
is a half bridge of IGBT and diode pairs returning to the middle of a split bus
capacitor, the current sense a transformer into four 1N4148s, and the trip a pair of
latches, so the reductions the solver makes of each are part of what is compared.
"""

import math
import subprocess
from dataclasses import dataclass

import numpy as np

from thirdlight.em import losses

RESOLUTION = 2.0e-9
HYSTERESIS = 0.2  # comparator input that is clear of a zero crossing, A
VECTORS = ("i(vtank)", "v(top)", "v(hold)", "v(gate)", "v(pos,neg)", "v(len)")
MODELS = """\
.model ideal d(is=1e-12 n=0.05)
.model signal d(is=2.52n n=1.752 rs=0.568)
.model latch sw(vt=0.5 vh=0 ron=1 roff=1e9)
.options method=gear reltol=1e-5 abstol=1e-6 vntol=1e-5 chgtol=1e-13 itl4=100
"""


@dataclass(frozen=True)
class Waveforms:
    """A run's samples: tank current, top and sense voltages, gate, bus and arc length."""

    t: np.ndarray
    current: np.ndarray
    top: np.ndarray
    sense: np.ndarray
    gate: np.ndarray
    bus: np.ndarray
    length: np.ndarray


def _latch(name, condition):
    """A node that goes to one volt when ``condition`` first holds, and stays there."""
    return [
        f"b{name} set_{name} 0 v = ({condition}) || (v({name}) > 0.5) ? 1 : 0",
        f"s{name} vdd {name} set_{name} 0 latch",
        f"r{name} {name} 0 1k",
        f"c{name} {name} 0 0.1p ic=0",
    ]


def _bridge(machine, supply):
    """Half bridge across a split bus capacitor whose middle is the circuit's ground."""
    if machine.bridge.full or not machine.bus.reservoir:
        raise ValueError("the netlist is of a half bridge on a bus reservoir")
    igbt, diode = machine.bridge.igbt, machine.bridge.diode
    half = 2.0 * machine.bus.capacitance
    lines = [
        f"vline line neg {supply}",
        f"rline line pos {machine.bus.resistance}",
        f"cpos pos 0 {half} ic={0.5 * supply}",
        f"cneg 0 neg {half} ic={0.5 * supply}",
        f".model power sw(vt=0.5 vh=0 ron={igbt.r} roff=1e7)",
        "coss out damp 1n",  # device output capacitance, damped by its own losses
        "ross damp 0 10",
    ]
    for leg, (high, low, command) in {
        "h": ("pos", "out", "gate 0"),
        "l": ("out", "neg", "0 gate"),
    }.items():
        lines += [
            f"dq{leg} {high} q{leg}1 ideal",
            f"vq{leg} q{leg}1 q{leg}2 {igbt.v0}",
            f"sq{leg} q{leg}2 {low} {command} power",
            f"df{leg} {low} f{leg}1 ideal",
            f"vf{leg} f{leg}1 f{leg}2 {diode.v0}",
            f"rf{leg} f{leg}2 {high} {diode.r}",
        ]
    return lines


def _coil(machine):
    """Primary tank, and the modes as resonators whose capacitors stack to the top node."""
    net, modes = machine.network, machine.eigen
    primary = float(net.inductances[0, 0]) - machine.tank.wiring
    quality = np.broadcast_to(
        losses.quality_factor(machine.design, modes), modes.f.shape
    )
    lines = [
        "vtank out t1 0",
        f"ctank t1 t2 {machine.tank.capacitance} ic=0",
        f"lwire t2 t3 {machine.tank.wiring} ic=0",
        f"lprimary t3 t4 {primary} ic=0",
        f"rtank t4 0 {machine.tank.resistance}",
    ]
    below = "0"
    for m, (f, l, c, q) in enumerate(zip(modes.f, modes.l_m, modes.c_m, quality)):
        node = "top" if m == len(modes.f) - 1 else f"s{m}"
        k = net.inductances[0, m + 1] / math.sqrt(primary * l)
        lines += [
            f"lmode{m} {below} m{m} {l} ic=0",
            f"rmode{m} m{m} {node} {2.0 * math.pi * f * l / q}",
            f"cmode{m} {node} {below} {c} ic=0",
            f"k{m} lprimary lmode{m} {k}",
        ]
        below = node
    return lines


def _arc(channel):
    """The series R-C of an arc: ``(R, C)`` held, or a streamer model left to grow."""
    if channel is None:
        return ["vlen len 0 0"]
    if isinstance(channel, tuple):
        resistance, capacitance = channel
        return [
            "vlen len 0 0",
            f"rarc top tip {resistance}",
            f"carc tip 0 {capacitance} ic=0",
        ]
    scale = 1.0e-6
    drive = f"abs(v(top)) - {channel.gradient}*v(len)"
    return [
        f"rarc top tip {channel.resistance}",
        f"carc tip 0 q='{channel.capacitance}*max(v(len),{channel.minimum})*v(tip)'",
        *_latch("lit", f"abs(v(top)) > {channel.breakout.voltage}"),
        f"clen len 0 {scale} ic=0",
        f"blen 0 len i = v(lit) > 0.5 ? {scale}*({channel.growth}*max({drive},0)"
        f" - v(len)/{channel.cooling}) : 0",
    ]


def _sense(limiter):
    """Current transformer, burden, diode bridge and hold capacitor."""
    return [
        f"fct ct2 ct1 vtank {1.0 / limiter.ratio}",
        f"rburden ct1 ct2 {limiter.burden}",
        "rfloat ct2 0 1e6",
        "cfloat ct2 0 10p",
        "d1 ct1 hold signal",
        "d2 ct2 hold signal",
        "d3 0 ct1 signal",
        "d4 0 ct2 signal",
        f"chold hold 0 {limiter.capacitance} ic=0",
        f"rhold hold 0 {limiter.bleed}",
    ]


def _feedback(driver, swallow):
    """Comparator on the tank current, its delay, and the trip through two latches.

    The trip arms on a positive half cycle and stops the bridge at the next negative
    crossing. Within the blanking it kills the gate at once. A driver that swallows
    a pulse shorter than its delay takes the delayed command only once the comparator
    still agrees with it, and holds the last one otherwise.
    """
    limiter, end = driver.limiter, driver.interrupter.on_time
    started = 1.5 * driver.delay
    held = (
        "abs(v(comp) - v(late)) < 0.5 ? v(late) : v(command)" if swallow else "v(late)"
    )
    return [
        "vdd vdd 0 1",
        f"bsign sign 0 v = tanh(i(vtank)/{HYSTERESIS})",
        *_latch("trip", f"v(hold) > {limiter.threshold}"),
        *_latch("arm", "(v(trip) > 0.5) && (v(sign) > 0.7)"),
        *_latch("stop", "(v(arm) > 0.5) && (v(sign) < -0.7)"),
        *_latch("kill", f"(v(trip) > 0.5) && (time < {limiter.blanking})"),
        "bline comp 0 v = v(stop) > 0.5 ? 0 : v(sign)",
        f"tdelay comp 0 late 0 z0=50 td={driver.delay}",
        "rlate late 0 50",
        f"bgate wanted 0 v = (time > {end}) || (v(kill) > 0.5) ? 0 : "
        f"(time < {started} ? 1 : ({held}))",
        "rhold1 wanted command 10",
        "chold1 command 0 10p",
        "rgate command gate 10",
        "cgate gate 0 10p",
    ]


def _scheduled(t, gate, edge=2.0e-9):
    """A gate that replays the commands of another run at their own instants."""
    points = [f"0 {gate[0]}"]
    for k in np.flatnonzero(np.diff(gate)) + 1:
        points += [
            f"{t[k] - 0.5 * edge:.12e} {gate[k - 1]}",
            f"{t[k] + 0.5 * edge:.12e} {gate[k]}",
        ]
    return ["vdd vdd 0 1", f"vgate gate 0 pwl({' '.join(points)})"]


def netlist(machine, duration, channel=None, gates=None, swallow=True):
    """The circuit and its transient analysis, self-oscillating unless given ``gates``."""
    driver = machine.driver
    bridge = _bridge(machine, driver.bus)
    drive = _feedback(driver, swallow) if gates is None else _scheduled(*gates)
    lines = [
        "* thirdlight machine",
        *bridge,
        *_coil(machine),
        *_arc(channel),
        *_sense(driver.limiter),
        *drive,
    ]
    return "\n".join(lines) + (
        f"\n{MODELS}.tran {RESOLUTION} {duration} 0 {RESOLUTION} uic\n"
    )


def run(folder, machine, duration, **circuit):
    """Simulate the machine's circuit in ngspice, with its files under ``folder``."""
    control = (
        ".control\nrun\nset wr_singlescale\nset numdgt=12\n"
        f"wrdata out.txt {' '.join(VECTORS)}\nquit\n.endc\n.end\n"
    )
    (folder / "coil.cir").write_text(
        netlist(machine, duration, **circuit) + control, encoding="utf-8"
    )
    done = subprocess.run(
        ["ngspice", "-b", "coil.cir"],
        cwd=folder,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    if not (folder / "out.txt").exists():
        raise RuntimeError(done.stdout[-2000:] + done.stderr[-2000:])
    columns = np.loadtxt(folder / "out.txt").T
    if columns[0, -1] < duration * (1.0 - 1e-6):
        raise RuntimeError("ngspice stopped early:\n" + done.stderr[-2000:])
    return Waveforms(*columns)
