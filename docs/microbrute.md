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
  is longest from 2.8 to 3 turns; the manual starts at three.
- **Arc.** 17.1 in at the 2.0 V limit, against a claim of 15 to 20 in.
- **Pulse width.** With no limit in play the arc stops growing beyond about 60 us while
  the power keeps rising, as the manual describes.
- **Disagreement.** With the inputs as assumed, the model trips on every pulse of 30 us or
  more at 2.0 V and draws 53 W at the highest rate. The schematic notes 3.30 A, which
  through the doubler is about 195 W.
- **Likely reason.** The primary leads are shorter than the 0.5 uH assumed, with either a
  slower gate path or a more resistive loop. The 0.27 us used here is what typical parts
  give. With 0.25 uH leads the kit stops tripping from 0.32 us, or at 0.27 us with 0.3 ohm
  in the loop, and pulses of about 100 us then draw both noted currents.
- **Still open.** How long the leads are, how tightly the gate transformer is wound and
  whether it has the manual's turns or the schematic's. A higher limiter setting would explain the currents too. A scope trace of the
  primary current against the bridge output would tell them apart.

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
before the trip: at the 2.0 V setting the current peaks at 326 A. A trip latches
until the next pulse.

## Resonance and tuning

The secondary resonates at 382 kHz and the three-turn primary, with its leads, at
384 kHz. Reading the 6 in of the toroid between tube centres instead gives 332 kHz.

Arc against primary turns, 90 us at 100 Hz:

| Turns | 2.5 | 2.7 | 2.8 | 2.9 | 3.0 | 3.1 | 3.2 | 3.3 | 3.5 |
|---|---|---|---|---|---|---|---|---|---|
| Arc at the 2.0 V limit, in | 7.8 | 13.6 | 17.4 | 16.8 | 17.1 | 15.7 | 15.7 | 13.8 | 11.4 |
| Arc without a limit, in | 19.8 | 20.6 | 21.3 | 21.8 | 22.5 | 22.9 | 23.5 | 24.1 | 25.0 |

With its limiter the arc is longest from 2.8 to 3 turns, the manual starts from three, and
the 17.1 in arc there is inside the claimed 15 to 20 in. The optimum exists because of the
limiter: off tune the current climbs faster than the arc and trips sooner. Its
position rests on the assumed lead inductance.

| Leads, uH | 0 | 0.25 | 0.5 | 0.75 | 1.0 |
|---|---|---|---|---|---|
| Arc, in, over 0.05 to 0.3 ohm | 8.2–8.9 | 13.8–19.4 | 16.8–17.6 | 13.3–13.9 | 11.0–12.8 |

Those are at three turns; a builder with other leads would retune. The loop resistance
matters little by comparison except at 0.25 uH, where 0.3 ohm stops the coil tripping.

## Pulse width

Three turns, 100 Hz:

| Pulse, us | 20 | 30 | 45 | 60 | 90 | 180 |
|---|---|---|---|---|---|---|
| Arc at the 0.7 V limit, in | 8.8 | 8.8 | 8.8 | 8.8 | 8.8 | 8.8 |
| Arc at the 2.0 V limit, in | 13.3 | 17.1 | 17.1 | 17.1 | 17.1 | 17.1 |
| Arc without a limit, in | 13.3 | 18.0 | 21.5 | 22.4 | 22.5 | 22.5 |
| Power without a limit, W | 17 | 40 | 78 | 112 | 170 | 332 |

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
| 50 | 18 | 39 | 85 | 166 | 63 |
| 150 | 53 | 117 | 254 | 495 | 195 |

A coil that trips on every pulse draws far too little to match, so the noted
currents point to a coil that was not tripping. The two are in the ratio of the pulse
rates, so one pulse width fits both, and the unlimited model puts it between 45 and 90 us.

This is the main disagreement. The tuned model reaches 2.55 V on the sense
capacitor and so trips at the 2.0 V setting, about 26 us into every pulse. Either
the model's primary current is too high, by roughly a quarter, or the noted
currents were taken at a higher setting. The next section shows the assumed inputs
are uncertain enough to account for it.

The junction stays below 75 C in every case, under the assumed heatsink.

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
| Arc resistance, kohm | 110 to 440 |
| Arc growth gain | 0.2 to 0.8 |

| Result | 5 % | Median | 95 % |
|---|---|---|---|
| Peak current, no limit, A | 246 | 374 | 596 |
| Peak sense, no limit, V | 1.7 | 3.4 | 6.4 |
| Power, no limit, W | 305 | 573 | 1047 |
| Arc, no limit, in | 16.2 | 21.9 | 28.1 |
| Power at the 2.0 V limit, W | 14 | 36 | 340 |
| Arc at the 2.0 V limit, in | 8.1 | 13.5 | 21.7 |

Partial rank correlation of the unlimited results with the inputs that matter:

| Input | Peak current | Power | Arc |
|---|---|---|---|
| Gate path delay | -0.73 | -0.84 | -0.82 |
| Primary loop resistance | -0.49 | -0.31 | -0.79 |
| Primary leads | 0.22 | 0.31 | 0.66 |
| Arc sustaining gradient | 0.18 | 0.22 | -0.88 |
| Arc growth gain | -0.39 | -0.20 | 0.26 |
| Arc resistance | -0.12 | 0.05 | -0.45 |

The mains and rectifier resistance, the tip radius and the secondary turns stay at
0.2 or below.

33 of the 256 designs never trip at the 2.0 V setting. They draw 231 to 429 W at the
longest pulse, and they are the only ones over 200 W with the limiter in place. A shorter
pulse brings any of them down to the noted current. 15 of them stay under 380 W and give a
limited arc inside the claimed 15 to 20 in. All 33 have a gate delay of at
least 0.28 us, just above the 0.27 us used here, and most have short leads: a median of 0.27 uH against 0.60 for the rest.

Those two inputs are enough with everything else as in the file. At 90 us and 100 Hz,
with the 2.0 V limit:

| Gate delay, us | 0.1 | 0.2 | 0.27 | 0.3 | 0.4 | 0.5 |
|---|---|---|---|---|---|---|
| Peak current, 0.25 uH leads, A | 400 | 375 | 376 | 311 | 252 | 221 |
| Trips | yes | yes | yes | yes | no | no |
| Arc, in | 9.4 | 11.2 | 13.8 | 18.5 | 19.7 | 17.6 |
| Peak current, 0.5 uH leads, A | 353 | 349 | 326 | 318 | 285 | 260 |
| Trips | yes | yes | yes | yes | yes | yes |
| Arc, in | 14.7 | 17.5 | 17.1 | 16.8 | 15.2 | 15.9 |

So the mains currents, the arc length and the 2.0 V setting can all hold at once, with
a gate path a little slower than typical and short leads. That is a consistent
explanation and not a measurement: a higher limit setting would still do as well.

ngspice agrees at 0.2 and 0.4 us with both lead inductances. Its netlist is drawn from
the component values, with the sense as a transformer and four 1N4148s, and it trips in
the same three of the four cases, with the peak current within 0.5 % and the arc within
1 %. At 0.27 us it does as well with 0.5 uH leads, and with 0.25 uH the peak current is
within 0.7 %. Near there one very short feedback pulse decides the trip: at 0.26 us with
0.25 uH leads both still trip, but a cycle apart and with peaks of 364 and 393 A. That tests the circuit and the switching. The coil's inductances and resonances and
the arc's growth law go into both.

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

The shortest delay from which the kit no longer trips at 2.0 V, in ns:

| Primary leads, uH | 0.10 | 0.15 | 0.25 | 0.35 | 0.50 |
|---|---|---|---|---|---|
| 0.10 ohm loop | 350 | 350 | 350 | 440 | 560 |
| 0.15 ohm loop | 340 | 330 | 320 | 380 | 520 |
| 0.25 ohm loop | 310 | 300 | 280 | 270 | 440 |

Above it the noted 3.30 A fixes the pulse width rather than the delay:

| Delay, ns | Leads, uH | Pulse for 3.30 A at 150 Hz, us | Power at 50 Hz, W | Arc, in |
|---|---|---|---|---|
| 340 | 0.25 | 82 to 105 | 65 | 20.4 |
| 400 | 0.25 | 92 to 117 | 65 | 19.6 |
| 450 | 0.25 | 106 to 133 | 65 | 18.7 |
| 500 | 0.15 | 136 to 171 | 65 | 17.2 |

The pulse range is that of the line resistance. The 65 W at 50 Hz is 1.26 A to within the
same uncertainty, so both noted currents come from one setting of the pulse width.

So the match is a delay of about 0.32 us or more, with leads of 0.35 uH or less. The
schematic's transformer about reaches it with typical parts and leads of 0.25 uH or less.
The manual's needs slow parts, a loose winding or more resistance in the loop. At the
0.27 us used here, 90 us pulses at 150 Hz and the 2.0 V limit:

| Loop, ohm | Leads, uH | Trips | Power, W | Arc, in |
|---|---|---|---|---|
| 0.15 | 0.25 | yes | 33 | 13.8 |
| 0.25 | 0.25 | yes | 69 | 17.0 |
| 0.25 | 0.35 | no | 215 | 20.4 |
| 0.3 | 0.25 | no | 193 | 19.4 |
| 0.3 | 0.35 | no | 211 | 19.8 |

The 0.3 ohm rows meet the noted 195 W, the claimed arc and the 2.0 V setting together. The
skin effect puts the primary winding itself at only about 0.025 ohm, so that much would
have to come from the capacitors, joints and board. With
0.5 uH leads neither gets there with typical parts, and the limiter would have to have
been set higher than 2.0 V.

The gate path values are typical ones from datasheets, the IGBT is a simple model fitted
to its gate charge curve, and board wiring is left out. The figures are good to some tens
of nanoseconds.

## What would settle it

In order of value: the delay from a primary current zero to the bridge output
switching, which a two-channel scope shows; the primary current waveform over one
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
