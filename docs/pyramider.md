# Pyramider, a water-cooled off-line Tesla coil

A 22 µF bank needs **90.17 nH for the entire primary loop** to resonate at
113 kHz. The single copper turn inside Pyramider's secondary can account for
about 80 nH of that. A change of just 10 mm in its estimated diameter can use
up almost all the remaining inductance.

At 1,200 V the estimated 46-capacitor bank gives **18.3 kA peak IGBT
current** and a **23.3 µs gate pulse** in the unloaded model. The
[gate timing](#gate-timing-at-1200-v) depends strongly on where the primary
sits inside the secondary.

Run `python examples/pyramider.py` for all tables or select `cold` for geometry,
`pulse` for the 1 kV discharge, `gate` for timing or `arc` for channel growth.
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
| 22 | 0 | 0 | 0.161 | 104.8 / 123.2 | 15.37 | 723 | 28.48 | 0.807 |
| 20 | 0 | 0 | 0.161 | 107.0 / 126.6 | 14.65 | 660 | 27.87 | 0.736 |
| 22 | −95 | 0 | 0.074 | 109.1 / 117.4 | 15.55 | 629 | 41.98 | 0.699 |
| 22 | +95 | 0 | 0.250 | 100.9 / 129.9 | 15.15 | 710 | 19.48 | 0.791 |
| 22 | 0 | 1 | 0.161 | 104.8 / 123.2 | 15.19 | 669 | 24.15 | 0.747 |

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

## How many capacitors?

Herd describes about 40 in parallel, varying with tuning. The photos show
different populations. Counting the white cylinders from left to right on
the visible face gives the following estimates.

| Photograph from the build log | Occupied positions by column | Visible face |
|---|---|---:|
| [Air-cooled assembly][air] | 6 + 6 + 6 + 1 | 19 |
| [Bucket and radiator][bucket] | Three apparently full columns and one with a gap, viewed obliquely | about 23 |
| [Water reservoir][water] | 5 + 6 + 6 + 2 | 19 |

The [close-up][detail] shows 2000 VDC and part of a code ending in 7K-F.
The markings, case proportions and six bodies across the 190 mm plate
are consistent with the [CDE 940C20P47K-F](https://www.cde.com/resources/catalogs/940C.pdf#page=3),
0.47 µF, 32 mm by 46 mm. The identification is tentative. Studs alone
do not establish the population and the far face is partly hidden.
Matching faces would give 38 or 46 parts. A 47th part would bring the
nominal bank to 22.09 µF. No photo establishes that exact count.

## Gate timing at 1,200 V

Run `python examples/pyramider.py gate`. The reference case assumes 46 parts
in parallel (21.62 µF), the same 90.17 nH loop and a coupling coefficient
of 0.161. Time starts when the switch first conducts. The isolated lossless
estimate is `V √(C/L) = 18.58 kA`. The coupled model gives a forward peak
of **18.28 kA** at the 2.14 µs sample. The solver locates current zeros
between samples.

The gate receives one pulse. Forward current flows through the IGBT and
reverse current through its antiparallel diode. As described in
[Steve Conner's OLTC FAQ](https://scopeboy.com/tesla/oltcfaq10.html),
the gate can go low during diode conduction so the transistor need not
interrupt forward current. The diode continues to conduct until current
returns to zero.

| Time from first conduction, µs | Conducting device | Signed peak, kA |
|---:|---|---:|
| 0–4.31 | IGBT | +18.28 |
| 4.31–8.63 | Diode | −17.35 |
| 8.63–12.94 | IGBT | +15.34 |
| 12.94–17.23 | Diode | −12.19 |
| 17.23–21.41 | IGBT | +8.35 |
| **21.41–25.18** | **Diode** | **−4.67** |

### Choosing the interval

The script holds the gate high for ten nominal periods to compare possible
turn-off times without feedback. At each diode current zero the primary
magnetic energy and mutual energy vanish. Subtracting the tank capacitor's
`½ C V²` from total stored energy leaves the energy in the secondary modes.
The first four diode returns give 3.76, 10.88, **14.82** and 14.01 J.
The first maximum therefore occurs at the third return, 25.18 µs, with
95.2% of the initial 15.57 J in the secondary.

The **23.30 µs** pulse ends halfway through that diode interval, giving
equal timing margin to either crossing. With an ideal switch, any falling
edge inside the interval gives the same current up to the return. The two
lowest coupled frequencies, 105.24 and 123.76 kHz, put the half-beat near
27 µs. Waiting that long with the gate high would let the IGBT conduct
again at 25.18 µs.

### Sensitivity to the bank and primary position

Each row varies one input from the first. Lift is relative to the first
secondary turn. The added resistance applies to both conducting devices.
The last column gives secondary energy at the end of the diode interval.

| Bank, µF | Lift, mm | Switch, mΩ | Peak IGBT, kA | Diode interval, µs | Gate width, µs | Secondary, J |
|---:|---:|---:|---:|---:|---:|---:|
| **21.62** | 0 | 0 | **18.28** | **21.41–25.18** | **23.30** | **14.82** |
| 17.86 | 0 | 0 | 16.61 | 19.15–22.75 | 20.95 | 8.93 |
| 18.80 | 0 | 0 | 17.05 | 19.63–23.27 | 21.45 | 10.68 |
| 20.00 | 0 | 0 | 17.58 | 20.29–23.87 | 22.08 | 12.79 |
| 22.00 | 0 | 0 | 18.45 | 21.67–25.58 | 23.62 | 15.15 |
| 22.09 | 0 | 0 | 18.48 | 21.73–25.67 | 23.70 | 15.23 |
| 21.62 | −95 | 0 | 18.49 | 55.77–59.31 | 57.54 | 14.05 |
| 21.62 | +95 | 0 | 18.02 | 12.52–15.85 | 14.18 | 15.12 |
| 21.62 | 0 | 1 | 18.07 | 21.40–25.02 | 23.21 | 12.89 |

The 38-part bank has already returned to forward conduction at 23.30 µs.
Moving the primary by half its width changes the estimated pulse width
even more. The photographs leave both quantities uncertain.

These estimates describe the unloaded waveform up to the selected current
zero. The calculation omits gate-driver delays, transistor switching
dynamics, diode recovery and any subsequent diode conduction. Establishing
a hardware setting would require the actual module ratings and measured
gate and primary current waveforms under load.

## Arc length and power at 1,200 V

[Victoria University of Wellington](https://www.wgtn.ac.nz/news/victorious/2013/spring-2013/victorious-spring-2013.pdf#page=2)
reports two-metre arcs. The report gives neither the bank voltage for those
arcs nor a measured maximum. The following comparison assumes 1,200 V
across the tank immediately before firing.

The model keeps the 90.17 nH loop fixed, so changing the bank changes both
stored energy and tuning. This separate comparison holds the ideal switch
closed for the full 1.25 ms between shots at 800 shots/s, with no recharge.
It does not apply the gate widths above.
The smooth sphere starts **no channel** from cold in any row. At 22 µF it
reaches 867 kV with the streamer's minimum branch present.

The table assumes a channel already exists at firing. Its initial length
is the [scalar streamer's](../thirdlight/discharge/streamer.py) minimum
resolved length, 5.72 mm. This tests how far it could grow once initiated.
The model uses the default 50 kΩ and 4.92 pF/m. The peaks of length and
instantaneous resistive power can occur at different times.

| Bank | µF | J/shot | Tank kW at 700–800/s | Peak length, m | Peak channel, MW | Channel J/shot | Mean channel kW at 800/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| 38 parts | 17.86 | 12.86 | 9.00–10.29 | 1.53 | 0.282 | 8.27 | 6.62 |
| 40 parts | 18.80 | 13.54 | 9.48–10.83 | 1.63 | 0.361 | 9.48 | 7.59 |
| Build estimate | 20.00 | 14.40 | 10.08–11.52 | 1.75 | 0.430 | 10.90 | 8.72 |
| 46 parts | 21.62 | 15.57 | 10.90–12.45 | 1.95 | 0.650 | 12.52 | 10.01 |
| Supplied estimate | 22.00 | 15.84 | 11.09–12.67 | 1.99 | 0.707 | 12.86 | 10.28 |
| 47 parts | 22.09 | 15.90 | 11.13–12.72 | 2.00 | 0.716 | 12.95 | 10.36 |

Tank power is initial energy times rate. Mean channel power divides the
integral of resistive heating by the shot interval. Both assume identical
shots. These runs omit switch loss, quenching, charge recovery and channel
history between shots. The agreement near 2 m depends on the seed and load
law. It cannot identify the installed bank or the actual mains draw.

[air]: https://blogger.googleusercontent.com/img/b/R29vZ2xl/AVvXsEgqjOcR4Y5rNWdDuGYoYfdFUyohUwLP_BaFyrUuKACUWII0naCSQvTiKWiUvyI66af-Aca_6DOQbmJVF7056_hobyGa38S5GCHiht7lBGZNL9ZBRFHzjLuxzSpv5mw5UCVWTiFZMtjhUwo/s0/IMG_0638.jpg
[bucket]: https://blogger.googleusercontent.com/img/b/R29vZ2xl/AVvXsEjUND7nGAvlinL0jGFO_kHhwrBcH0DknnOeOHsYvWxgvleE8_NxZucIUvFFtRZsjxo3L3NmecI9P3sirC9mVKF1jNLzui-mxM2DICwMpkbG04Q0IkZ2MtOK-QJOJBq4_bFah2vKye2IIss/s0/IMG_1165.JPG
[water]: https://blogger.googleusercontent.com/img/b/R29vZ2xl/AVvXsEjkBBeDIKc0Yc2GTu0uPZVRmSlNDq3DJEkAAmHiAXRxMcNVxrCPGCmKLwhnAPXKFJb_GR6kpUiassWIUp2yFKAopEhlPoFNqiaoIMKlFnn1_10Ww9OdtaEy6xYZXI_26sPhKpb2eICdSsQ/s0/IMG_1171.JPG
[detail]: https://blogger.googleusercontent.com/img/b/R29vZ2xl/AVvXsEg8BKGCC7w7liPnn8UwSei2f3FDVo3770eMbQZo_jGqqp1nMfJcJTEtm3csIAZfjFDIxYlpH5PfAnL_kYfgrItWP4PTtDqhPftYbu6lOVFm8LkB5pz578idg_gNBouXdemX03P-oPKXtCo/s0/poolofblood.jpg
