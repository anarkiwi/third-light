"""Pyramider, a single discharge of an off-line Tesla coil. See docs/pyramider.md.

Run python examples/pyramider.py [cold|pulse|arc ...] to regenerate the tables.
"""

from dataclasses import replace
from pathlib import Path

import numpy as np
from studies import chosen
from tqdm import tqdm

from thirdlight import secondary
from thirdlight.circuit import Bridge, Switch, Tank, from_modes
from thirdlight.control import Driver, PhaseLead
from thirdlight.discharge import Streamer, breakout
from thirdlight.em import losses
from thirdlight.geometry import Design
from thirdlight.machine import STEPS_PER_CYCLE
from thirdlight.solver import simulate

SPEC = Path(__file__).with_suffix(".yaml")
FREQUENCY = 113e3
CAPACITANCE = 22e-6
CHARGE = 1000.0
OMEGA = 2 * np.pi * FREQUENCY
LOOP = 1 / (OMEGA**2 * CAPACITANCE)
PULSE = 5 / FREQUENCY
RATE = 800.0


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


def discharge(net, voltage=CHARGE, streamer=None, seed=0.0, duration=PULSE):
    """One shot with the gate held closed and zero supply.

    An infinite command delay holds the initial gate for the entire discharge.
    """
    start = np.zeros(net.size)
    start[net.loops] = -voltage
    return simulate(
        net,
        Driver(PhaseLead(0.0), delay=np.inf),
        duration,
        1 / (FREQUENCY * STEPS_PER_CYCLE),
        x0=start,
        streamer=streamer,
        length0=seed,
    )


def report(net, surface):
    """Coupled poles, peak magnitudes and switch loss for a single shot."""
    shot = discharge(net)
    current = shot.primary_current
    volts = np.abs(shot.top_voltage)
    peak = volts.argmax()
    margin = surface.margin(net.voltages(shot.x)[:, 1:]).max()
    heat = shot.losses().conduction
    poles = np.linalg.eigvals(net.a[net.index(1, 1.0)])
    low, high = np.sort(poles.imag[poles.imag > 0])[:2] / (2 * np.pi)
    k = net.inductances[0, 1] / np.sqrt(net.inductances[0, 0] * net.inductances[1, 1])
    print(
        f"{shot.energy[0]:5.1f} {k:5.3f} {low/1e3:6.1f} {high/1e3:6.1f} "
        f"{np.max(np.abs(current))/1e3:5.2f} {volts[peak]/1e3:5.1f} "
        f"{shot.t[peak]*1e6:6.2f} {margin:6.3f} {heat:8.3f}"
    )


def windings(design):
    """Modes, field on the sphere and primary filament currents."""
    ladder = secondary.ladder(design)
    modes = secondary.eigenmodes(ladder, modes=4)
    surface = breakout.from_modes(design, ladder, modes)
    return modes, surface, losses.strap_impedance(design.primary, FREQUENCY)


def pulse(design):
    """Peak electrical stress and conduction heat over the first few RF cycles."""
    modes, surface, strap = windings(design)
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


def arc(design):
    """Cold and seeded channels at 1,200 V for alternative bank populations."""
    modes, surface, strap = windings(design)
    channel = Streamer(surface, modes.f[0])
    print("   uF seed_mm     J  kW700  kW800    kV  max_m  peak_MW  channel_J  kW_arc")
    banks = np.r_[np.array([38, 40, 46, 47]) * 0.47e-6, 20e-6, CAPACITANCE]
    for cap in tqdm(banks, desc="Bank"):
        net = network(design, modes, strap, cap)
        for seed in (0.0, channel.minimum):
            shot = discharge(net, 1200.0, channel, seed, duration=1 / RATE)
            active = shot.length > 0
            joules = shot.channel_energies[active[:-1]].sum()
            peak = shot.streamer_power.max(where=active, initial=0.0)
            energy = shot.energy[0]
            print(
                f"{cap*1e6:5.2f} {seed*1e3:7.2f} {energy:5.2f} {energy*0.7:6.2f} "
                f"{energy*RATE/1e3:6.2f} {np.max(np.abs(shot.top_voltage))/1e3:5.1f} "
                f"{shot.length.max():6.3f} {peak/1e6:8.3f} "
                f"{joules:10.3f} {joules*RATE/1e3:7.2f}"
            )


if __name__ == "__main__":
    studies = {"cold": cold, "pulse": pulse, "arc": arc}
    for study in chosen(__doc__, studies).study:
        studies[study](Design.from_yaml(SPEC))
