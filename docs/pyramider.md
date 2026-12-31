# Pyramider, a water-cooled off-line Tesla coil

A 22 µF bank needs **90.17 nH for the entire primary loop** to resonate at
113 kHz. The single copper turn inside Pyramider's secondary can account for
about 80 nH of that. A change of just 10 mm in its estimated diameter can use
up almost all the remaining inductance.

Run `python examples/pyramider.py` for both tables of cold calculations and the
single-shot simulation. Pass `cold` or `pulse` to run either part.
[The YAML](../examples/pyramider.yaml) loads with `Design.from_yaml`.
[The script](../examples/pyramider.py) supplies the initial charge and switch.

## What is known

Josh Bailey and Patrick Herd built Pyramider in Wellington. [Herd's build
log](http://www.pnuke.co.nz/2013/08/pyramider-evolution-from-spark-gap-to.html)
describes the conversion from a spark gap to an off-line Tesla coil (OLTC).
The rectified supply charges a parallel bank of capacitors. The IGBT closes
the discharge path through a single cylindrical turn of copper, 190 mm wide
and 1.6 mm thick. The feed folds back on itself. A water block cools the
transistor.

[Herd's Hackaday comment](https://hackaday.com/2013/08/11/building-the-electronics-for-a-tesla-coil-and-watercooling-them/#comment-1039115)
puts the **secondary with its sphere** at about 113 kHz. The 22 kW he mentions
is the supply rating. The build log gives design estimates of about 20 µF,
1 kV and 10 to 12 J per shot, with a repetition ceiling around 700 to 800
shots per second. This study uses the supplied estimate of 22 µF and also
runs 20 µF with the same loop inductance.

## Scale from the photographs

| Dimension | Model | Basis |
|---|---:|---|
| Winding diameter | 250 mm | In Herd's bucket and radiator photo (IMG_1165), the copper spans about 380 pixels and a 10 mm side mounting rod about 15. |
| Wound length | 1.00 m | About four winding diameters in [Paul Hillier's front view](https://www.adime.de/teslacoil/hillier3.jpg) at the [2012 demonstration](https://www.adime.de/teslacoil/). |
| Sphere diameter | 600 mm | About 2.4 winding diameters in the front view and in Herd's outdoor discharge photo (IMG_3113). |
| Sphere centre above last turn | 410 mm | About 1.65 winding diameters in the outdoor photo. |
| Bottom turn above floor | 500 mm | Roughly half the wound length in the front view, including the trolley. |
| Primary diameter | 150 mm | In the insulated snorkel photo the rim projects to an ellipse about 460 by 285 pixels. Allowing for tilt gives roughly 0.8 of the 190 mm strap width. |
| Primary centre | Level with first secondary turn | Hidden by the former. The pulse study moves it half a strap width each way. |
| Bare wire diameter | 0.90 mm | Assumed. The photos do not resolve individual turns reliably. |

Perspective, especially the distance from the camera to the rods, limits
the absolute scale. The ratios are better constrained. The model omits the
former dielectric, nearby objects and any projecting discharge point.

### Inferring the winding

At fixed dimensions the inductance scales roughly with turns squared and the
capacitance changes little. Starting with 1,000 turns gives 106.147 kHz.
Scaling the count by 106.147 / 113 gives 939.4 turns. Solving the ladder
again at 939 turns gives the following first modes.

| Winding | Frequency, kHz | Top-referred modal capacitance, pF |
|---|---:|---:|
| 1,000 turns with sphere | 106.15 | 40.71 |
| 939 turns bare | 177.91 | 17.76 |
| 939 turns with sphere | 113.06 | 40.70 |

The loaded frequency constrains the turn count. Its agreement with 113 kHz
cannot independently validate the dimensions. A bare winding measurement
would test the estimated sphere loading.

### The internal primary

Matching the two isolated resonances gives
`Lloop = 1 / ((2πf)² C)`. This includes the switch, feed and capacitor bank.
Herd aimed for at most 100 nH. At 20 µF the same calculation gives 99.19 nH.

The strap is wider than its diameter. The study uses the [filament
solve](design.md#35a-the-primary-loop-from-its-geometry) across the copper section at 113 kHz.
The imaginary part of its impedance divided by angular frequency gives the
turn inductance. The in-phase filament currents weight the mutual inductance
to each secondary turn.

| Primary diameter, mm | Turn, nH | Copper, mΩ | Remaining inductance, nH |
|---:|---:|---:|---:|
| 140 | 70.91 | 0.154 | 19.26 |
| 150 | 79.95 | 0.166 | 10.22 |
| 160 | 89.39 | 0.179 | 0.78 |

The pulse model assigns the 10.22 nH residual to uncoupled series inductance.
That residual depends on the assumed tuning. The feed and the slit in the
cylinder break axial symmetry, so a measurement of the complete primary
would be more informative than a more precise reading of the photograph.

## One discharge

All energy starts in the primary capacitor. At the assumed 1 kV,
`½ C V² = 11 J` and an isolated lossless primary would peak at
`V √(C/L) = 15.62 kA`. At 700 to 800 shots per second the initial stored
energy times rate is 7.7 to 8.8 kW. Wall power also depends on residual
charge, recovery and supply losses.

The script solves the free response of the primary and four secondary modes.
The conducting state of the circuit model supplies one series device with
the same resistance in either direction. The input is zero throughout.
There is no feedback, alternating drive, recharging or commanded turn-off.
The window is five nominal periods (44.25 µs). Each row changes one input
from the first. All include winding and strap loss. Other loop losses are
unknown and omitted.

| Bank, µF | Lift, mm | Switch, mΩ | k₁ | Lowest pair, kHz | Peak primary, kA | Peak top, kV | Time of top peak, µs | Peak field / onset |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 22 | 0 | 0 | 0.161 | 104.8 / 123.2 | 15.37 | 723 | 28.45 | 0.807 |
| 20 | 0 | 0 | 0.161 | 107.0 / 126.6 | 14.65 | 660 | 27.86 | 0.736 |
| 22 | −95 | 0 | 0.074 | 109.1 / 117.4 | 15.55 | 629 | 41.97 | 0.699 |
| 22 | +95 | 0 | 0.250 | 100.9 / 129.9 | 15.15 | 710 | 19.50 | 0.791 |
| 22 | 0 | 1 | 0.161 | 104.8 / 123.2 | 15.19 | 669 | 24.13 | 0.747 |

Coupling splits the resonance. The first row's 18.4 kHz separation gives
a half beat of 27.2 µs, close to the voltage peak. Moving the turn down
slows the transfer enough that the window ends before the first half beat.

**Water cooling.** In the illustrative 1 mΩ case, integrating
`R i²` over the window gives 1.94 J in the conducting device path. At
700 identical shots per second that alone would average 1.36 kW. The
actual switch and diode drops, conduction time, switching losses and
water flow are unknown. The coolant temperature reported by Herd cannot
establish the junction temperature.

**Breakout.** The smooth sphere needs about 899 kV in mode 1 under the
model's standard air conditions. Evaluating all four modes on its surface
gives at most 81% of onset in these runs. [The photographs](https://www.adime.de/teslacoil/)
show discharges. The precharge during those shots and the local geometry
where the arc starts would help resolve the difference. The voltages above
are unloaded estimates. These inputs do not establish a spark length.
