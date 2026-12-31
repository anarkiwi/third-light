"""Pyramider, a single discharge of an off-line Tesla coil. See docs/pyramider.md.

Run python examples/pyramider.py [cold|pulse ...] to regenerate the tables.
"""

from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.signal import lsim
from studies import chosen
from tqdm import tqdm

from thirdlight import secondary
from thirdlight.circuit import Bridge, Switch, Tank, from_modes
from thirdlight.discharge import breakout
from thirdlight.em import losses
from thirdlight.geometry import Design
from thirdlight.machine import STEPS_PER_CYCLE

SPEC = Path(__file__).with_suffix(".yaml")
FREQUENCY = 113e3
CAPACITANCE = 22e-6
CHARGE = 1000.0
OMEGA = 2 * np.pi * FREQUENCY
LOOP = 1 / (OMEGA**2 * CAPACITANCE)
CYCLES = 5


def cold(design):
    """Winding scale, inferred turns and the primary inductance budget."""
    reference = replace(design, secondary=replace(design.secondary, turns=1000))
    coils = {
        "1000 turns": reference,
        "bare": replace(design, top_load=None),
        "sphere": design,
    }
    for name, coil in tqdm(coils.items(), desc="Secondary"):
        mode = secondary.resonance(coil, modes=1)
        print(f"{name}: {mode.f[0] / 1e3:.3f} kHz, {mode.c_m[0] * 1e12:.2f} pF")
        if coil is reference:
            print(
                f"estimated turns: {coil.secondary.turns * mode.f[0] / FREQUENCY:.1f}"
            )
    print("diameter_mm  strap_nH  copper_mOhm  remaining_nH")
    diameters = 2000 * design.primary.inner_radius + np.array([-10, 0, 10])
    for diameter in tqdm(diameters, desc="Strap"):
        primary = replace(design.primary, inner_radius=diameter / 2000)
        impedance, _ = losses.strap_impedance(primary, FREQUENCY)
        strap = impedance.imag / OMEGA
        print(
            f"{diameter:11.0f} {strap*1e9:9.2f} {impedance.real*1e3:12.3f} {(LOOP-strap)*1e9:13.2f}"
        )


def network(design, modes, strap, capacitance=CAPACITANCE, resistance=0.0, lift=0.0):
    """Closed switch and diode with equal slope resistance, charger disconnected."""
    impedance, cells = strap
    winding = impedance.imag / OMEGA
    if winding > LOOP:
        raise ValueError("strap alone exceeds the tuned loop inductance")
    rings = replace(cells, z=cells.z + lift)
    coupling = secondary.ring_coupling(design.secondary, modes, rings, winding)
    tank = Tank(capacitance, resistance=impedance.real, wiring=LOOP - winding)
    switch = Switch(0.0, resistance)
    return from_modes(
        modes,
        coupling,
        losses.quality_factor(design, modes),
        winding,
        tank,
        Bridge(switch, switch, full=False),
    )


def discharge(net, voltage=CHARGE):
    """Free response from a charged primary capacitor, with no gate sequencer."""
    start = np.zeros(net.size)
    start[net.loops] = -voltage
    row = net.index(1, 1.0)
    times = np.linspace(0.0, CYCLES / FREQUENCY, CYCLES * STEPS_PER_CYCLE + 1)
    system = (net.a[row], net.b[row], np.eye(net.size), np.zeros_like(net.b[row]))
    _, states, _ = lsim(system, U=0, T=times, X0=start)
    return times, states


def report(net, surface):
    """Coupled poles, peak magnitudes and switch loss for a single shot."""
    times, states = discharge(net)
    current = net.primary_current(states)
    volts = np.abs(net.top_voltage(states))
    peak = volts.argmax()
    margin = surface.margin(net.voltages(states)[:, 1:]).max()
    heat = net.bridge.igbt.r * np.trapezoid(current**2, times)
    poles = np.linalg.eigvals(net.a[net.index(1, 1.0)])
    low, high = np.sort(poles.imag[poles.imag > 0])[:2] / (2 * np.pi)
    k = net.inductances[0, 1] / np.sqrt(net.inductances[0, 0] * net.inductances[1, 1])
    print(
        f"{net.energy(states[0]):5.1f} {k:5.3f} {low/1e3:6.1f} {high/1e3:6.1f} "
        f"{np.max(np.abs(current))/1e3:5.2f} {volts[peak]/1e3:5.1f} "
        f"{times[peak]*1e6:6.2f} {margin:6.3f} {heat:8.3f}"
    )


def pulse(design):
    """Peak electrical stress and conduction heat over the first few RF cycles."""
    ladder = secondary.ladder(design)
    modes = secondary.eigenmodes(ladder, modes=4)
    surface = breakout.from_modes(design, ladder, modes)
    strap = losses.strap_impedance(design.primary, FREQUENCY)
    print(
        f"loop {LOOP*1e9:.2f} nH, smooth sphere onset (mode 1) {surface.voltage/1e3:.1f} kV"
    )
    print(
        "uF lift_mm mOhm     J    k1 lo_kHz hi_kHz    kA    kV  tV_us  E_Ecr switch_J"
    )
    half = design.primary.band_width / 2
    for cap, lift, ohms in tqdm(
        [
            (CAPACITANCE, 0.0, 0.0),
            (20e-6, 0.0, 0.0),
            (CAPACITANCE, -half, 0.0),
            (CAPACITANCE, half, 0.0),
            (CAPACITANCE, 0.0, 1e-3),
        ],
        desc="Discharge",
    ):
        net = network(design, modes, strap, cap, ohms, lift)
        print(f"{cap*1e6:2.0f} {lift*1e3:7.0f} {ohms*1e3:4.0f} ", end="")
        report(net, surface)


if __name__ == "__main__":
    studies = {"cold": cold, "pulse": pulse}
    for study in chosen(__doc__, studies).study:
        studies[study](Design.from_yaml(SPEC))
