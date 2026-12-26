# Case study: the Eastern Voltage Research microBrute

A tabletop half-bridge DRSSTC kit, modelled from its published documents. The
design is [examples/microbrute.yaml](../examples/microbrute.yaml), and

```sh
python examples/microbrute.py            # every table below
python examples/microbrute.py tuning     # one of them
python examples/microbrute_gate.py       # the gate path and mains input, in ngspice
```

regenerates the numbers. Nothing in the model is fitted to the kit. No independent
measurement of its frequency, primary current or arc was found, so the comparisons
are with the maker's claims and with two mains currents noted on the schematic.
They test whether the model is plausible on this coil and do not validate it.

## Summary

- **Tuning.** From its published dimensions the secondary resonates at 382 kHz and the
  three-turn primary at 384 kHz, given 0.5 uH of leads. With the limiter at 2.0 V the arc
  is longest from 2.8 to 3.1 turns; the manual starts at three.
- **Arc.** 18.2 in at the 2.0 V limit, against a claim of 15 to 20 in.
- **Pulse width.** With no limit in play the arc stops growing beyond about 60 us while
  the power keeps rising, as the manual describes.
- **Disagreement.** With the inputs as assumed, the model trips on every pulse of 30 us or
  more at 2.0 V and draws 49 W at the highest rate. The schematic notes 3.30 A, which
  through the doubler is about 195 W.
- **Likely reason.** The trip is marginal: the sense reaches 2.2 V against the 2.0 V limit.
  A loop resistance of 0.25 ohm instead of the 0.15 assumed is enough to stop it, and so is
  a slower gate path. Pulses of about 80 us then draw both noted currents, though with
  an arc of 20 to 23 in, longer than claimed.
- **Still open.** The resistance and the lead length of the primary loop, how tightly the
  gate transformer is wound and whether it has the manual's turns or the schematic's. The
  arc's electrical load is itself uncertain. A higher limiter setting would explain the
  currents too. A scope trace of the primary current against the bridge output would help
  most.

## Inputs

| Quantity | Value | Standing | Source |
|---|---|---|---|
| Secondary | 30 AWG, 10 in on a 3.22 in former | published | [1] p. 28 |
| Primary | 3 close turns of 12 AWG on a 4.00 in former, 0.75 in up | published | [1] p. 28 |
| Toroid | 2.75 in x 6 in | published, reading assumed | [3] sheet 3 |
| Tank capacitor | two 0.15 uF in series | published | [3] sheet 3 |
| Bus | 115 V doubled, two 1000 uF in series | published | [3] sheet 3 |
| Current sense | 100:1, 1.6 ohm, 1N4148 bridge, 1 uF, 100 ohm | published | [3] sheet 2 |
| Limit | 0.7 V for first tests, 2.0 V in use | published | [1] pp. 35, 37 |
| Pulses | 0 to 180 us, 50 to 150 Hz | published | [2] p. 20 |
| IGBT and diode | IXGN60N60C2D1, from the TO-264 part's datasheet | published | [4] |
| Secondary turns | 909, at 0.0110 in over the enamel | derived | |
| Limiter blanking | 16 us, R2 C2 into a 74HC14 | derived | [3] sheet 1 |
| Primary leads | 0.5 uH, uncoupled | assumed | |
| Primary loop resistance | 0.15 ohm | assumed | |
| Gate path delay | 0.27 us | derived, typical parts, see below | [1] p. 24, [3], [4] to [6] |
| Mains and rectifier | 5 ohm behind a constant 325 V | assumed | |
| Heatsink, breakout tip radius | see the file | assumed | |

The documents disagree on the former: the parts list of [1] says 3.1 in. The former
dielectric is left out, its material and wall being unpublished; it would lower the
secondary resonance. The toroid is read as tube by overall diameter.

## The limiter

The sense is a peak detector, not a comparator on the current. With stock 1N4148
constants it reproduces the setpoint table printed on [3] within 10 % from 250 A
up. It lags the current by several cycles, so the primary passes the setpoint
before the trip: at the 2.0 V setting the current peaks at 308 A. A trip latches
until the next pulse.

## Resonance and tuning

The secondary resonates at 382 kHz and the three-turn primary, with its leads, at
384 kHz. Reading the 6 in of the toroid between tube centres instead gives 332 kHz.

Arc against primary turns, 90 us at 100 Hz:

| Turns | 2.5 | 2.7 | 2.8 | 2.9 | 3.0 | 3.1 | 3.2 | 3.3 | 3.5 |
|---|---|---|---|---|---|---|---|---|---|
| Arc at the 2.0 V limit, in | 7.5 | 14.2 | 18.4 | 19.3 | 18.2 | 18.4 | 16.8 | 14.6 | 14.2 |
| Arc without a limit, in | 18.9 | 20.8 | 21.8 | 23.3 | 23.8 | 24.2 | 24.8 | 25.4 | 26.5 |

With its limiter the arc is longest from 2.8 to 3.1 turns, the manual starts from three, and
the 18.2 in arc there is inside the claimed 15 to 20 in. The optimum exists because of the
limiter: off tune the current climbs faster than the arc and trips sooner. Its
position rests on the assumed lead inductance.

| Leads, uH | 0 | 0.25 | 0.5 | 0.75 | 1.0 |
|---|---|---|---|---|---|
| Arc, in, over 0.05 to 0.3 ohm | 8.0–8.6 | 15.7–17.9 | 18.2–22.1 | 15.9–16.7 | 11.7–13.7 |

Those are at three turns; a builder with other leads would retune. The loop resistance
matters little by comparison except at 0.5 uH, where 0.3 ohm stops the coil tripping.

## Pulse width

Three turns, 100 Hz:

| Pulse, us | 20 | 30 | 45 | 60 | 90 | 180 |
|---|---|---|---|---|---|---|
| Arc at the 0.7 V limit, in | 9.3 | 9.3 | 9.3 | 9.3 | 9.3 | 9.3 |
| Arc at the 2.0 V limit, in | 13.9 | 18.2 | 18.2 | 18.2 | 18.2 | 18.2 |
| Arc without a limit, in | 13.9 | 19.0 | 23.1 | 23.8 | 23.8 | 23.8 |
| Power without a limit, W | 15 | 37 | 72 | 99 | 146 | 343 |

The manual says that past some width the arc stops growing and only thickens. The
model does the same with no limit in play: beyond about 60 us the length holds
while the power keeps rising.

## Mains current

The schematic notes 1.26 A at low and 3.30 A at maximum pulse rate. It does not give the
pulse width or the limit setting. A doubler draws its current in peaks, so the power is
about half the volt-amperes: 63 W and 195 W in ngspice with 0.5 ohm of line, diode and
capacitor resistance, and 54 to 71 W and 172 to 216 W over 0.2 to 1 ohm. Watts drawn from
the bus:

| Rate, Hz | Limited at 2.0 V | Unlimited, 45 us | 90 us | 180 us | Noted |
|---|---|---|---|---|---|
| 50 | 16 | 36 | 73 | 173 | 63 |
| 150 | 49 | 107 | 218 | 507 | 195 |

A coil that trips on every pulse draws far too little to match, so the noted
currents point to a coil that was not tripping. The two are in the ratio of the pulse
rates, so one pulse width fits both, and the unlimited model puts it between 45 and 90 us.

This is the main disagreement. The tuned model reaches 2.21 V on the sense
capacitor in a 90 us pulse and so trips at the 2.0 V setting, about 28 us in. Either
the model's primary current is too high, by roughly a tenth, or the noted
currents were taken at a higher setting. The [spread](#spread-over-the-assumptions)
shows the assumed inputs are uncertain enough to account for it.

The junction stays below 91 C in every case, under the assumed heatsink.

## Spread over the assumptions

`python examples/microbrute.py spread` varies nine uncertain inputs together, in a
Sobol sample of 256 designs, at the longest pulse and highest rate (180 us, 150 Hz).
The ranges are judgements, not measurements, so the counts below describe the ranges
and are not probabilities for a real kit.

| Input | Range |
|---|---|
| Primary leads, uH | 0.1 to 1.0 |
| Primary loop resistance, ohm | 0.05 to 0.3 |
| Gate path delay, us | 0.1 to 0.5 |
| Mains and rectifier, ohm | 1 to 10 |
| Secondary turns | 880 to 940 |
| Breakout tip radius, mm | 0.2 to 2 |
| Arc sustaining gradient, kV/cm | 1.5 to 3.0 |
| Arc resistance, kohm | 25 to 100 |
| Arc growth gain | 0.2 to 0.8 |

| Result | 5 % | Median | 95 % |
|---|---|---|---|
| Peak current, no limit, A | 235 | 375 | 783 |
| Peak sense, no limit, V | 1.6 | 3.4 | 9.3 |
| Power, no limit, W | 289 | 537 | 1315 |
| Arc, no limit, in | 16.9 | 23.0 | 28.8 |
| Power at the 2.0 V limit, W | 13 | 38 | 330 |
| Arc at the 2.0 V limit, in | 8.1 | 14.8 | 24.4 |

Partial rank correlation of the unlimited results with the inputs that matter:

| Input | Peak current | Power | Arc |
|---|---|---|---|
| Gate path delay | -0.76 | -0.85 | -0.76 |
| Primary loop resistance | -0.45 | -0.31 | -0.79 |
| Primary leads | -0.21 | -0.13 | 0.78 |
| Arc sustaining gradient | 0.04 | 0.15 | -0.90 |
| Arc growth gain | -0.26 | -0.13 | 0.07 |
| Arc resistance | -0.31 | -0.29 | -0.92 |

The mains and rectifier resistance, the tip radius and the secondary turns stay at
0.21 or below. The arc's capacitance per metre is not varied.

38 of the 256 designs never trip at the 2.0 V setting. They draw 226 to 462 W at the
longest pulse, and all but 6 of the designs over 200 W with the limiter in place are among
them. A shorter pulse brings any of them down to the noted current. 16 of them stay under
380 W and give a limited arc inside the claimed 15 to 20 in. All 38 have a gate delay of at
least 0.26 us, about the 0.27 us used here, and most have short leads: a median of 0.34 uH
against 0.60 for the rest.

Those two inputs are enough with everything else as in the file. At 90 us and 100 Hz,
with the 2.0 V limit:

| Gate delay, us | 0.1 | 0.2 | 0.27 | 0.3 | 0.4 | 0.5 |
|---|---|---|---|---|---|---|
| Peak current, 0.25 uH leads, A | 411 | 391 | 435 | 322 | 241 | 211 |
| Trips | yes | yes | yes | yes | no | no |
| Arc, in | 8.8 | 11.2 | 15.7 | 18.2 | 21.5 | 19.8 |
| Peak current, 0.5 uH leads, A | 365 | 342 | 308 | 300 | 270 | 247 |
| Trips | yes | yes | yes | yes | yes | no |
| Arc, in | 13.4 | 18.6 | 18.2 | 17.9 | 19.5 | 20.6 |

So the mains currents and the 2.0 V setting can hold at once, with a gate path slower than
typical. That is a consistent explanation and not a measurement: a higher limit setting
would do as well.

## Check against ngspice

A netlist drawn from the component values, with the sense as a transformer and four 1N4148s,
trips in the same three of four cases at 0.2 and 0.4 us with both lead inductances. The peak
current and the arc agree within 0.5 %, and the peak current at 0.27 us within 0.8 %. The trip
instant agrees within 0.2 % except where the sense grazes the limit, at 0.2 us with 0.25 uH, where
1 % in the sense moves the trip by 0.65 us. The coil's inductances and the arc's load and growth
law go into both, so this tests the circuit and the switching alone.

## The gate path

The delay runs from a primary current zero to the bridge output crossing over. The
schematic names every part in it, so ngspice can add it up: the feedback transformer and
its clamps, 560 ohm into the clamp diodes of a 74HC14, a second inverter, a UCC37322 and
UCC37321, the gate transformer, 5.1 ohm and the IGBT's gate. By the time the bridge
switches the current has reversed into the outgoing device's diode, so it is the turn-on
of the incoming IGBT that ends the delay.

The two documents wind the transformer differently. The manual [1] p. 24 twists three
wires together and winds them ten turns, so the ratio is 1:1, and its text gives the gate
drive as +15 V and -15 V. The schematic [3] has a primary of ten turns, two in parallel,
and secondaries of twenty, a ratio of 1:2 and a gate drive of about 30 V either way from
the same 15 V drivers. The IGBT is rated for 20 V between gate and emitter continuously
and 30 V in transients, so the schematic's ratio would hold it past its continuous rating.
The 33 V clamps across each gate fit either drive and protect the gate at neither rating.
The study therefore takes the manual's winding. The schematic's also asks four times the
gate current of the drivers, which makes it slower.

| Delay to each stage, ns | Clamps | 74HC14 input | Drivers | Gate at 5 V | Bridge output |
|---|---|---|---|---|---|
| 1:1 as in the manual, typical parts | 18 | 102 | 156 | 215 | 277 |
| 1:2 as in the schematic, typical parts | 18 | 102 | 156 | 277 | 376 |
| 1:1, slowest logic and drivers | 18 | 127 | 247 | 307 | 373 |
| 1:2, slowest logic and drivers | 18 | 128 | 248 | 369 | 472 |

The 560 ohm resistor charging two 1N5819s is as slow as the logic and drivers together.
The delay moves by less than 10 ns between 50 and 400 A, so one value serves a whole
burst. The slow rows take the datasheet limits of the drivers, the inverters and their
thresholds all at once.

The transformer is wound by hand, and its leakage inductance is what the winding decides:

| Leakage of each secondary, uH at ten turns | 0.1 | 0.2 | 0.3 | 1 | 2 | 4 |
|---|---|---|---|---|---|---|
| 1:1, delay, ns | 261 | 277 | 263 | 278 | 334 | 375 |
| 1:2, delay, ns | 359 | 376 | 320 | 371 | 430 | 597 |

Ten turns of twisted wire on this core with short leads come to about 0.3 uH, from the
inductance of a wire pair. At that level the leakage only rings with the gate and moves
the delay by some tens of nanoseconds. Windings laid on separately reach microhenries,
and those add 0.06 to 0.2 us. The manual's advice to wind it tightly is about this.

## The delay that matches

`python examples/microbrute.py match` gives these. The shortest delay from which the kit no longer
trips at 2.0 V in a 90 us pulse, in ns; at 180 us it is up to 30 ns longer:

| Primary leads, uH | 0.10 | 0.15 | 0.25 | 0.35 | 0.50 |
|---|---|---|---|---|---|
| 0.10 ohm loop | 400 | 390 | 370 | 340 | 490 |
| 0.15 ohm loop | 380 | 370 | 340 | 310 | 440 |
| 0.25 ohm loop | 340 | 330 | 300 | 270 | 260 |

Above it the noted 3.30 A fixes the pulse width rather than the delay:

| Delay, ns | Leads, uH | Loop, ohm | Pulse for 3.30 A at 150 Hz, us | Arc, in |
|---|---|---|---|---|
| 400 | 0.25 | 0.15 | 100 to 129 | 21.5 |
| 450 | 0.25 | 0.15 | 113 to 143 | 20.8 |
| 500 | 0.15 | 0.15 | 139 to 174 | 19.5 |
| 270 | 0.50 | 0.25 | 72 to 92 | 22.7 |
| 270 | 0.35 | 0.3 | 82 to 104 | 21.6 |

The pulse range is that of the line resistance. A third of the power, at 50 Hz, is 1.26 A to
within the same uncertainty, so both noted currents come from one setting of the pulse width.

So at the 0.15 ohm assumed the match is a delay of 0.31 us or more. The schematic's
transformer reaches that with typical parts and the manual's needs slow parts or a loose
winding. With more resistance in the loop the 0.27 us used here will do, at 90 us pulses,
150 Hz and the 2.0 V limit:

| Loop, ohm | Leads, uH | Trips | Power, W | Arc, in |
|---|---|---|---|---|
| 0.15 | 0.25 | yes | 40 | 15.7 |
| 0.25 | 0.25 | yes | 42 | 15.7 |
| 0.25 | 0.35 | no | 192 | 22.1 |
| 0.25 | 0.5 | no | 212 | 22.7 |
| 0.3 | 0.25 | yes | 65 | 17.8 |
| 0.3 | 0.35 | no | 189 | 21.6 |
| 0.3 | 0.5 | no | 210 | 22.1 |

The rows that do not trip meet the noted 195 W and the 2.0 V setting together, with an arc
an inch or two over the claimed 20 in. The sense is within 1 % of the limit at 0.25 ohm and
0.5 uH, so that row is marginal. The skin effect puts the primary winding itself at only
about 0.025 ohm, so the rest would have to come from the capacitors, joints and board.

The gate path values are typical ones from datasheets, the IGBT is a simple model fitted
to its gate charge curve, and board wiring is left out. The figures are good to some tens
of nanoseconds.

## What would settle it

In order of value: the delay from a primary current zero to the bridge output
switching, which a two-channel scope shows; the resistance of the primary loop; the primary current waveform over one
pulse, from the same trace; the turns of the gate transformer; the length of the primary
leads; the secondary's resonant frequency; and the toroid's overall diameter.

## Sources

1. Eastern Voltage Research, *microBrute DRSSTC Kit Instruction Manual*, Rev 6,
   November 2021, <https://www.easternvoltageresearch.com/content/datasheets/manual_microbrute15.pdf>
2. Eastern Voltage Research, *microBrute Modulator Instruction Manual*, Rev A,
   January 2011, <https://www.easternvoltageresearch.com/content/datasheets/manual_microbrutemodulator.pdf>
3. Eastern Voltage Research, schematic SC2073, three sheets, sold separately.
4. IXYS, *IXGK60N60C2D1 / IXGX60N60C2D1*, DS99044B, 2005, and *IXGN60N60C2D1* for the gate
   charge.
5. Texas Instruments, *UCC37321, UCC37322*, SLUS504I, <https://www.ti.com/lit/ds/symlink/ucc37322.pdf>,
   and *SN74HC14*, <https://www.ti.com/lit/ds/symlink/sn74hc14.pdf>
6. Vishay, *1N5817, 1N5818, 1N5819*, 88525, <https://www.vishay.com/docs/88525/1n5817.pdf>
