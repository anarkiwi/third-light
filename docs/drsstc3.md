# Case study: the Loneoceans DRSSTC 3

A full-bridge DRSSTC with sparks of about 2 m, built and measured by Gao Guangyan of
Loneoceans Laboratories [1]. The design is [examples/drsstc3.yaml](../examples/drsstc3.yaml), and

```sh
python examples/drsstc3.py          # every table below
python examples/drsstc3.py ring     # one of them: cold, ring or power
```

regenerates the numbers. The builder published measurements at each stage of the build,
so the model is checked stage by stage. Two inputs are set from low-voltage measurements,
the lead inductance and the loop resistance, and nothing is set from the high-power runs.

## Summary

- **Cold resonances agree.** The secondary comes out within 0.1 % bare and 1.2 % with its
  toroid. With the leads set at one primary tap, the three others are within 0.2 to 3.4 %.
- **The scope trace agrees in shape,** to 2 % of its peak, if the secondary was not loading
  the primary when it was taken. A loop resistance of 0.07 ohm gives the best match.
- **The 57 V current does not.** The model peaks at 78 A where 59 A was measured, though
  after the same 3.5 cycles.
- **At high power the primary current is too high.** The model reaches the 680 A limit at
  60 us. The coil did so only now and then, at about 110 us.
- **Arc length** is 1.8 to 2.2 m without the limiter, against 1.8 to over 2.1 m published. With
  it the early trips cut the model's arc to 1.4 to 1.5 m.

## Inputs

| Quantity | Value | Standing |
|---|---|---|
| Secondary | 1850 turns of 0.35 mm wire, 27.5 in on a 6.3 in former | published |
| Primary | 1/4 in tube at 12 mm, turn 5 at a radius of 6.62 in | published |
| Main toroid | 28.5 in x 6 in | published, read as overall diameter by tube |
| Second toroid | 12.6 in x 2 in, just above the winding | published, left out of the model |
| Tank capacitor | ten 3.75 uF in series, 375 nF | published, but see below |
| Bus | two 4700 uF in series | published |
| Current transformer | 1023:1 | published |
| Phase lead | trimmed for switching at the current zero, so no net delay | published |
| Heights of winding, primary and toroid | 0.34, 0.34 and 1.27 m | derived from the photograph |
| Primary leads | 1.32 uH | derived from the 71.8 kHz tap measurement |
| Primary loop resistance | 0.07 ohm | derived from the scope trace |
| IGBT | CM200DU-24F, 1.8 V at 200 A [2] | published; the split into knee and slope is assumed |
| Bus source resistance, breakout tip | 1 ohm, 3 mm | assumed |

## Cold resonances

| Secondary, kHz | Measured | Model |
|---|---|---|
| Bare | 143.3 | 143.4 |
| With toroids | 79.9 | 78.9 |

The coupling at turn 5.41 is 0.158, where the builder's JavaTC run gave 0.148.

| Primary tap | Measured, kHz | 375 nF, 1.32 uH leads | 417 nF, no leads |
|---|---|---|---|
| 5 | 78.9 | 76.6 | 77.2 |
| 5.41 | 71.8 | 71.8 | 71.7 |
| 5.5 | 70.8 | 70.7 | 70.6 |
| 5.92 | 64.0 | 66.2 | 65.6 |

The page gives the tank as 375 nF and, beside the tap frequencies, as 417 nF. Frequency
cannot tell 417 nF from 375 nF with leads, since both make the same loop. The study uses the
capacitors' marking and takes the difference as leads. The two end taps miss by 2 to 3 % in opposite
directions with either tank. The reading at 5.5 comes from the cursors of a scope
photograph, three cycles at 23.6 kHz.

## The scope trace

One photograph shows the primary current of a burst at about 50 V on turn 5. It climbs
almost evenly for seven cycles and then falls for four and a half. A primary coupled to a
tuned secondary does not do that: it hands its energy over and the current dips.

| Half cycle | 1 | 3 | 5 | 7 | 9 | 11 | 13 | 14 | 16 | 18 | 20 | 22 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Model, secondary out of reach, A | 9 | 42 | 74 | 104 | 133 | 160 | 186 | 198 | 160 | 118 | 77 | 37 |
| Model, secondary in place, A | 9 | 40 | 61 | 68 | 61 | 51 | 86 | 97 | 80 | 59 | 34 | 9 |

So the trace was taken with the secondary absent, ungrounded or otherwise not loading,
although the page does not say so. Read that way it gives the loss in the primary loop.
The trace's vertical scale is not published, so just its shape is compared:

| Loop resistance, ohm | 0.03 | 0.05 | 0.06 | 0.07 | 0.08 | 0.10 | 0.15 |
|---|---|---|---|---|---|---|---|
| RMS misfit, % of peak | 5.2 | 3.1 | 2.3 | 1.9 | 2.1 | 3.7 | 8.4 |

## The 57 V test

The builder measured 59 A peak after about 3.5 cycles at 57 V. The model with its
secondary in place peaks after 3.5 cycles too, which is where the energy has crossed over,
but at 78 A.

| Change | Coupling | Peak, A |
|---|---|---|
| None | 0.157 | 78 |
| Primary 1.5 cm higher on the winding | 0.177 | 69 |
| Primary 3 cm higher | 0.197 | 63 |
| Primary 4.5 cm higher | 0.214 | 58 |
| 0.15 ohm loop | | 73 |
| 0.25 ohm loop | | 67 |
| 0.4 ohm loop | | 60 |

Neither is a good explanation. The photograph shows the primary level with the end of the
winding to about 1 cm, and the trace excludes 0.4 ohm. The difference is left open. How the
59 A was measured, and its accuracy, are not published.

## High power

The limited rows trip at the published setting. Power is drawn from the bus.

| Run | Limit, A | Peak, A | Trip, us | Power, W | Arc, m | Published |
|---|---|---|---|---|---|---|
| 150 V rms, 135 us, 250 Hz | none | 1158 | | 4671 | 2.16 | 1.78 m, 2250 VA |
| | 680 | 670 | 60 | 891 | 1.37 | trips now and then at 110 us, always at 135 us |
| 185 V rms, 70 us, 225 Hz | none | 872 | | 1702 | 1.76 | over 1.8 m |
| | 700 | 725 | 38 | 924 | 1.40 | |
| 625 V bus, 70 us, 235 Hz | none | 1195 | | 2224 | 1.86 | over 2.1 m |
| | 842 | 890 | 46 | 1128 | 1.49 | |

The model's current rises too fast by roughly the factor seen at 57 V, so one cause could
explain both. The arc needs less current than the model gives it: the coil makes its
1.78 m at or under 680 A and the model makes 1.37 m. The published 2250 VA was read at a
pulse rate given only as below 300 Hz, and a rectifier's volt-amperes exceed its watts, so
it is a loose check on power.

The [microBrute](microbrute.md) model also trips earlier than its kit appears to. That is
two coils of different size, bridge and driver, so the coupled primary current deserves a
closer look in the model itself, beyond the inputs of either study.

## What would settle it

The primary current with the secondary in place, at a known scale; the tank's measured
capacitance; the coupling, from the split between the two resonances; and whether the
published trace was taken without the secondary.

## Sources

The photographs are the builder's and are not reproduced here.

1. Gao Guangyan, Loneoceans Laboratories, *DRSSTC 3*, 2014,
   <https://www.loneoceans.com/labs/drsstc3/>
2. Powerex, *CM200DU-24F*, datasheet.
