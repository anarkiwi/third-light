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
  67 us. The coil did so only now and then, at about 110 us.
- **No single change to the primary circuit explains all of it.** The best fit is that the
  published currents read about 24 % low. That is an inference, and the published mains power
  counts against it.
- **Arc length** is 2.0 to 2.3 m without the limiter, against 1.8 to over 2.1 m published. With
  it the early trips cut the model's arc to 1.5 to 1.7 m.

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

Neither is a good explanation, and [no other single change](#one-cause-for-both) is either. The photograph shows the primary level with the end of the
winding to about 1 cm, and the trace excludes 0.4 ohm. The difference is left open. How the
59 A was measured, and its accuracy, are not published.

## High power

The limited rows trip at the published setting. Power is drawn from the bus.

| Run | Limit, A | Peak, A | Trip, us | Power, W | Arc, m | Published |
|---|---|---|---|---|---|---|
| 150 V rms, 135 us, 250 Hz | none | 888 | | 4350 | 2.31 | 1.78 m, 2250 VA |
| | 680 | 700 | 67 | 1388 | 1.69 | trips now and then at 110 us, always at 135 us |
| 185 V rms, 70 us, 225 Hz | none | 771 | | 1930 | 1.96 | over 1.8 m |
| | 700 | 721 | 38 | 986 | 1.48 | |
| 625 V bus, 70 us, 235 Hz | none | 1066 | | 2699 | 2.13 | over 2.1 m |
| | 842 | 879 | 46 | 1308 | 1.62 | |

The model's current rises too fast by roughly the factor seen at 57 V, where there is no
arc, so one cause could explain both. The coil makes its 1.78 m at or under 680 A and the
model makes 1.69 m. The published 2250 VA was read at a
pulse rate given only as below 300 Hz, and a rectifier's volt-amperes exceed its watts, so
it is a loose check on power.

The arc's load is uncertain and matters here. These runs use the default of
[design.md](design.md) 3.4a, 50 kohm in series with 4.9 pF/m. Published loads run from 3.3
to 34 pF/m, and none tried brings the current, the arc and the trip time into line
together: 9.8 pF/m with 20 kohm, matched to a slower kind of burst, first reaches 680 A at
113 us, but then climbs to 1240 A. A spark simulated from air discharge constants
([spark_load.md](spark_load.md)) reaches 680 A at 58 to 60 us, as no spark does. The excess
current is not explained, and the spark is an unlikely cause.

## One cause for both?

`python examples/drsstc3.py primary` changes one input at a time by the amount that brings the
57 V test to 59 A, then compares the coil with everything else published. Nothing is fitted to
the other rows. The high-power runs have no limiter and are the sixth of a train of bursts, so
the arc and the bus have settled.

| | Published | As modelled | Drive x 0.77 | Switching 2.2 us late | 0.42 ohm loop | Tank impedance x 1.6 | Primary 4.2 cm up | Currents read x 0.76 |
|---|---|---|---|---|---|---|---|---|
| Trace misfit, % of peak | | 2 | 2 | 22 | 23 | 3 | 2 | 2 |
| Scope frequency, turn 5.5, kHz | 70.8 | 70.7 | 70.7 | 64.4 | 70.7 | 71.1 | 70.7 | 70.7 |
| Turn 5, kHz | 78.9 | 76.6 | 76.6 | 76.6 | 76.6 | 74.7 | 76.6 | 76.6 |
| Turn 5.92, kHz | 64.0 | 66.2 | 66.2 | 66.2 | 66.2 | 68.1 | 66.2 | 66.2 |
| 150 V rms: 680 A at, us | about 110 | 81 | 89 | 73 | 97 | peaks at 677 A | 75 | peaks at 673 A |
| 185 V rms, 70 us: peak, A | | 761 | 618 | 803 | 604 | 639 | 725 | 575 |
| 625 V bus, 70 us: peak, A | limit 842 | 1055 | 860 | 996 | 834 | 790 | 959 | 798 |
| 200 V rms, 70 us, 225 Hz: power, W | about 2400 VA | 2382 | 1138 | 796 | 2118 | 1603 | 1426 | 2382 |

- **Late switching and loop loss are ruled out** by the scope pictures.
- **Tank impedance is unlikely.** It needs 236 nF where ten 3.75 uF capacitors in series make
  375 nF, and it doubles the error in the spacing of the taps. The builder's own current
  estimate also implies about 13 uH, which is what the model has.
- **Primary height is unlikely.** It needs a coupling near 0.21 where the builder's calculation
  gave 0.148, and the current still rises too early.
- **A weaker drive** fits the pictures and the 625 V run, but passes 680 A at 89 us. The loss
  is the same share at 57 V and 425 V, so it is not a fixed drop in the switches. No cause for
  it is known.
- **Currents that read low** fit the timing best. The reading climbs to 648 A at 108 us and
  peaks at 673 A at 123 us, within 1 % of a limit the coil tripped now and then at 110 us and
  always at 135 us. The limiter and the 57 V reading would have to share the error. Both could
  come from a current transformer and its burden, but how the 59 A was read is not published.
  Against it, 2382 W from 2400 VA needs a power factor near one, which a rectifier into
  capacitors does not have, and the arcs come out longer than published at 150 V.

## What would settle it

The current transformers' burden, or one burst read by them and by a second probe, would
test the likeliest explanation directly. Beyond that:

the primary current with the secondary in place, at a known scale; the current into the arc
and the top voltage during a burst; the tank's measured
capacitance; the coupling, from the split between the two resonances; and whether the
published trace was taken without the secondary.

## Sources

The photographs are the builder's and are not reproduced here.

1. Gao Guangyan, Loneoceans Laboratories, *DRSSTC 3*, 2014,
   <https://www.loneoceans.com/labs/drsstc3/>
2. Powerex, *CM200DU-24F*, datasheet.
