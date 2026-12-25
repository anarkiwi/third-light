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
currents were taken at a higher setting. A scope trace of the primary current would
decide it.

The junction stays below 66 C in every case, under the assumed heatsink.

## What would settle it

In order of value: the primary current waveform over one pulse, the secondary's
resonant frequency, the toroid's overall diameter, and the length of the primary
leads.

## Sources

1. Eastern Voltage Research, *microBrute DRSSTC Kit Instruction Manual*, Rev 6,
   November 2021, <https://www.easternvoltageresearch.com/content/datasheets/manual_microbrute15.pdf>
2. Eastern Voltage Research, *microBrute Modulator Instruction Manual*, Rev A,
   January 2011, <https://www.easternvoltageresearch.com/content/datasheets/manual_microbrutemodulator.pdf>
3. Eastern Voltage Research, schematic SC2073, three sheets, sold separately.
4. IXYS, *IXGK60N60C2D1 / IXGX60N60C2D1*, DS99044B, 2005.
