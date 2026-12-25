# Case study: the Eastern Voltage Research microBrute

A tabletop half-bridge DRSSTC kit, modelled from its published documents. The
design is [examples/microbrute.yaml](../examples/microbrute.yaml), and

```sh
python examples/microbrute.py            # every table below
python examples/microbrute.py tuning     # one of them
```

regenerates the numbers. Nothing in the model is fitted to the kit. No independent
measurement of its frequency, primary current or arc was found, so the comparisons
are with the maker's claims and with two mains currents noted on the schematic.
They test whether the model is plausible on this coil and do not validate it.

## Summary

- **Tuning.** From its published dimensions the secondary resonates at 382 kHz and the
  three-turn primary at 384 kHz, given 0.5 uH of leads. Three turns, where the manual
  starts, also give the longest arc with the limiter at 2.0 V.
- **Arc.** 17.5 in at the 2.0 V limit, against a claim of 15 to 20 in.
- **Pulse width.** With no limit in play the arc stops growing beyond about 60 us while
  the power keeps rising, as the manual describes.
- **Disagreement.** With the inputs as assumed, the model trips on every pulse of 30 us or
  more at 2.0 V and draws 56 W at the highest rate. The schematic notes 380 VA.
- **Likely reason.** The gate path delay is a guess and matters most. At 0.4 us rather
  than 0.2, with 0.25 uH leads, the kit does not trip and its arc is 19.7 in. ngspice
  gives the same result from the same components.
- **Still open.** A higher limiter setting would explain the currents too. A scope trace of
  the primary current against the bridge output would tell the two apart.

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
| Gate path delay | 0.2 us | assumed | |
| Mains and rectifier | 5 ohm behind a constant 325 V | assumed | |
| Heatsink, breakout tip radius | see the file | assumed | |

The documents disagree on the former: the parts list of [1] says 3.1 in. The former
dielectric is left out, its material and wall being unpublished; it would lower the
secondary resonance. The toroid is read as tube by overall diameter.

## The limiter

The sense is a peak detector, not a comparator on the current. With stock 1N4148
constants it reproduces the setpoint table printed on [3] within 10 % from 250 A
up. It lags the current by several cycles, so the primary passes the setpoint
before the trip: at the 2.0 V setting the current peaks at 349 A. A trip latches
until the next pulse.

## Resonance and tuning

The secondary resonates at 382 kHz and the three-turn primary, with its leads, at
384 kHz. Reading the 6 in of the toroid between tube centres instead gives 332 kHz.

Arc against primary turns, 90 us at 100 Hz:

| Turns | 2.5 | 2.7 | 2.8 | 2.9 | 3.0 | 3.1 | 3.2 | 3.3 | 3.5 |
|---|---|---|---|---|---|---|---|---|---|
| Arc at the 2.0 V limit, in | 6.9 | 9.3 | 14.6 | 16.5 | 17.5 | 16.0 | 16.3 | 14.3 | 11.9 |
| Arc without a limit, in | 21.7 | 22.5 | 22.4 | 22.5 | 23.0 | 23.5 | 24.1 | 24.7 | 25.7 |

With its limiter the coil is longest at the three turns the manual starts from, and
the 17.5 in arc is inside the claimed 15 to 20 in. The optimum exists because of the
limiter: off tune the current climbs faster than the arc and trips sooner. Its
position rests on the assumed lead inductance.

| Leads, uH | 0 | 0.25 | 0.5 | 0.75 | 1.0 |
|---|---|---|---|---|---|
| Arc, in, over 0.05 to 0.3 ohm | 7.4–7.8 | 10.4–14.1 | 16.9–17.5 | 14.0–14.5 | 11.3–12.1 |

Those are at three turns; a builder with other leads would retune. The loop
resistance matters little by comparison.

## Pulse width

Three turns, 100 Hz:

| Pulse, us | 20 | 30 | 45 | 60 | 90 | 180 |
|---|---|---|---|---|---|---|
| Arc at the 0.7 V limit, in | 9.1 | 9.1 | 9.1 | 9.1 | 9.1 | 9.1 |
| Arc at the 2.0 V limit, in | 14.0 | 17.5 | 17.5 | 17.5 | 17.5 | 17.5 |
| Arc without a limit, in | 14.0 | 18.8 | 22.2 | 22.9 | 23.0 | 22.9 |
| Power without a limit, W | 19 | 45 | 85 | 119 | 180 | 347 |

The manual says that past some width the arc stops growing and only thickens. The
model does the same with no limit in play: beyond about 60 us the length holds
while the power keeps rising.

## Mains current

The schematic notes 1.26 A at low and 3.30 A at maximum pulse rate, about 145 and
380 VA. It does not give the pulse width or the limit setting. Watts drawn from the
bus:

| Rate, Hz | Limited at 2.0 V | Unlimited, 45 us | 90 us | 180 us | Noted, VA |
|---|---|---|---|---|---|
| 50 | 19 | 42 | 90 | 174 | 145 |
| 150 | 56 | 127 | 269 | 518 | 380 |

A coil that trips on every pulse draws far too little to match, so the noted
currents point to a coil that was not tripping. The unlimited model spans them
between 90 and 180 us, before any allowance for power factor, which would lower
the real power.

This is the main disagreement. The tuned model reaches 2.7 V on the sense
capacitor and so trips at the 2.0 V setting, about 26 us into every pulse. Either
the model's primary current is too high, by roughly a quarter, or the noted
currents were taken at a higher setting. The next section shows the assumed inputs
are uncertain enough to account for it.

The junction stays below 66 C in every case, under the assumed heatsink.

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

33 of the 256 designs never trip at the 2.0 V setting. They draw 231 to 429 W, and
they are the only ones that draw more than 200 W with the limiter in place, so a kit
that draws the noted 380 VA at that setting is one that does not trip, unless its power
factor is below about 0.5. 15 of them also stay under 380 W and give a limited arc
inside the claimed 15 to 20 in. All 33 have a gate delay of at
least 0.28 us, above the 0.2 us assumed here, and most have short leads: a median of 0.27 uH against 0.60 for the rest.

Those two inputs are enough with everything else as in the file. At 90 us and 100 Hz,
with the 2.0 V limit:

| Gate delay, us | 0.1 | 0.2 | 0.3 | 0.4 | 0.5 |
|---|---|---|---|---|---|
| Peak current, 0.25 uH leads, A | 400 | 375 | 311 | 252 | 221 |
| Trips | yes | yes | yes | no | no |
| Arc, in | 9.4 | 11.2 | 18.5 | 19.7 | 17.6 |
| Peak current, 0.5 uH leads, A | 353 | 349 | 318 | 285 | 260 |
| Trips | yes | yes | yes | yes | yes |
| Arc, in | 14.7 | 17.5 | 16.8 | 15.2 | 15.9 |

So the mains currents, the arc length and the 2.0 V setting can all hold at once, with
a gate path about twice as slow as assumed and short leads. That is a consistent
explanation and not a measurement: a higher limit setting would still do as well.

ngspice agrees at 0.2 and 0.4 us with both lead inductances. Its netlist is drawn from
the component values, with the sense as a transformer and four 1N4148s, and it trips in
the same three of the four cases, with the peak current within 0.5 % and the arc within
1 %. That tests the circuit and the switching. The coil's inductances and resonances and
the arc's growth law go into both.

## What would settle it

In order of value: the delay from a primary current zero to the bridge output
switching, which a two-channel scope shows; the primary current waveform over one
pulse, from the same trace; the length of the primary leads; the secondary's resonant
frequency; and the toroid's overall diameter.

## Sources

1. Eastern Voltage Research, *microBrute DRSSTC Kit Instruction Manual*, Rev 6,
   November 2021, <https://www.easternvoltageresearch.com/content/datasheets/manual_microbrute15.pdf>
2. Eastern Voltage Research, *microBrute Modulator Instruction Manual*, Rev A,
   January 2011, <https://www.easternvoltageresearch.com/content/datasheets/manual_microbrutemodulator.pdf>
3. Eastern Voltage Research, schematic SC2073, three sheets, sold separately.
4. IXYS, *IXGK60N60C2D1 / IXGX60N60C2D1*, DS99044B, 2005.
