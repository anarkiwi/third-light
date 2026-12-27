# Case study: the Loneoceans DRSSTC 3

A full-bridge DRSSTC with sparks of about 2 m, built and measured by Gao Guangyan of
Loneoceans Laboratories [1]. The design is [examples/drsstc3.yaml](../examples/drsstc3.yaml), and

```sh
python examples/drsstc3.py          # every table below
python examples/drsstc3.py ring     # one of them: cold, ring, power, primary or mains
```

regenerates the numbers. The builder published measurements at each stage of the build,
so the model is checked stage by stage. Two inputs are set from low-voltage measurements,
the lead inductance and the loop resistance, and nothing is set from the high-power runs.

## Summary

- **Cold resonances agree.** The secondary comes out within 0.1 % bare and 2.1 % with its
  two toroids, where the main toroid alone gave 1.2 %. With the leads set at one primary tap,
  the three others are within 0.2 to 3.4 %.
- **The scope trace agrees in shape,** to 2 % of its peak, if the secondary was not loading
  the primary when it was taken. A loop resistance of 0.07 ohm gives the best match.
- **The 57 V current does not.** The model peaks at 79 A where 59 A was measured, though
  after the same 3.5 cycles.
- **At high power the primary current is too high.** The model reaches the 680 A limit at
  82 us. The coil did so only now and then, at about 110 us.
- **No single change to the primary circuit explains all of it.** A drive 24 % weaker comes
  nearest the timing and has no known cause. Published currents that read 25 % low would leave
  the 150 V run 8 % short of a limit the coil always reached.
- **Arc length** is 2.0 to 2.2 m without the limiter, against 1.8 to over 2.1 m published. With
  it the early trips cut the model's arc to 1.5 to 1.9 m.

## Inputs

| Quantity | Value | Standing |
|---|---|---|
| Secondary | 1850 turns of 0.35 mm wire, 27.5 in on a 6.3 in former | published |
| Primary | 1/4 in tube at 12 mm, turn 5 at a radius of 6.62 in | published |
| Main toroid | 28.5 in x 6 in | published, read as overall diameter by tube |
| Second toroid | 12.6 in x 2 in, just above the winding | published; taken as resting on the winding's end |
| Tank capacitor | ten 3.75 uF in series, 375 nF | published, but see below |
| Bus | two 4700 uF in series | published |
| Current transformer | 1023:1 | published |
| Phase lead | trimmed for switching at the current zero, so no net delay | published |
| Heights of winding, primary and toroid | 0.34, 0.34 and 1.27 m | derived from the photograph |
| Primary leads | 1.32 uH | derived from the 71.8 kHz tap measurement |
| Primary loop resistance | 0.07 ohm | derived from the scope trace |
| IGBT | CM200DU-24F, 1.8 V at 200 A [2] | published; the split into knee and slope is assumed |
| Bus source resistance, breakout tip | 1 ohm, 3 mm | assumed |
| Mains | 60 Hz into a doubler behind 1 ohm | the doubler is published, the rest assumed |

## Cold resonances

| Secondary, kHz | Measured | Model |
|---|---|---|
| Bare | 143.3 | 143.4 |
| With the main toroid alone | | 78.9 |
| With both toroids | 79.9 | 78.3 |

The second toroid lowers the model by 0.9 %, away from the measurement: 1.2 % under it with
the main toroid alone and 2.1 % with both. Its height is not published. Standing 4 cm higher it
gives back 0.3 %, and twice the sections and three times the top-load rings give back 0.2 %.

The coupling at turn 5.41 is 0.157, where the builder's JavaTC run gave 0.148.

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
| Model, secondary in place, A | 9 | 40 | 61 | 69 | 62 | 44 | 64 | 79 | 74 | 60 | 37 | 10 |

So the trace was taken with the secondary absent, ungrounded or otherwise not loading,
although the page does not say so. Read that way it gives the loss in the primary loop.
The trace's vertical scale is not published, so just its shape is compared:

| Loop resistance, ohm | 0.03 | 0.05 | 0.06 | 0.07 | 0.08 | 0.10 | 0.15 |
|---|---|---|---|---|---|---|---|
| RMS misfit, % of peak | 5.2 | 3.1 | 2.3 | 1.9 | 2.1 | 3.7 | 8.4 |

The copper of the primary's own turns comes to 0.023 ohm at 71.8 kHz by
[design.md](design.md) 3.5a, a third of that 0.07 ohm. The rest is in the leads, the joints, the
capacitors and the bridge, none of which the page describes well enough to compute.

## The 57 V test

The builder measured 59 A peak after about 3.5 cycles at 57 V. The model with its secondary in
place peaks after 3.5 cycles too, which is where the energy has crossed over, but at 79 A.
How the 59 A was measured, and its accuracy, are not published.

## High power

The limited rows trip at the published setting. Power is drawn from the bus.

| Run | Limit, A | Peak, A | Trip, us | Power, W | Arc, m | Published |
|---|---|---|---|---|---|---|
| 150 V rms, 135 us, 250 Hz | none | 826 | | 4088 | 2.24 | 1.78 m, 2250 VA |
| | 680 | 700 | 82 | 1938 | 1.87 | trips now and then at 110 us, always at 135 us |
| 185 V rms, 70 us, 225 Hz | none | 731 | | 2004 | 1.98 | over 1.8 m |
| | 700 | 715 | 38 | 1047 | 1.51 | |
| 625 V bus, 70 us, 235 Hz | none | 1008 | | 2821 | 2.17 | over 2.1 m |
| | 842 | 867 | 46 | 1394 | 1.65 | |

The model's current rises too fast by roughly the factor seen at 57 V, where there is no
arc, so one cause could explain both. The coil makes its 1.78 m at or under 680 A and the
model makes 1.87 m. The published 2250 VA was read at a
pulse rate given only as below 300 Hz, and a rectifier's volt-amperes exceed its watts, so
it is a loose check on power.

These runs use the default arc load of [design.md](design.md) 3.4a, 50 kohm in series with
4.9 pF/m. Published loads run from 3.3 to 34 pF/m, and none tried brings the current, the arc and
the trip time into line together. A spark simulated from air discharge constants reaches 680 A no
later than no spark does, [spark_load.md](spark_load.md#on-two-coils), so the arc is an unlikely
cause.

## At the wall

The page gives one mains reading, about 2400 VA at 200 V rms, 70 us and 225 Hz. With the
rectifier of [design.md](design.md) 3.2b, a doubler on a 60 Hz supply, the settled coil draws:

| Source resistance, ohm | Power, W | Apparent power, VA | Power factor | Mains current, A rms | Bus, V |
|---|---|---|---|---|---|
| 0.25 | 2263 | 3909 | 0.58 | 19.5 | 525 to 543 |
| 0.5 | 2153 | 3353 | 0.64 | 16.8 | 510 to 528 |
| 1.0 | 1985 | 2806 | 0.71 | 14.0 | 489 to 504 |
| Published | | about 2400 | | | |

The supply's resistance is not published and neither is its frequency. Over the range tried the
model draws 17 to 63 % more volt-amperes than the coil did, and the bus stands 4 to 14 % under
the 566 V an unloaded doubler would hold, which the stiff bus of the tables above does not show.
A supply with leakage inductance would draw fewer volt-amperes for the same watts. The excess is
in the same direction as the primary current's.

## One cause for both?

`python examples/drsstc3.py primary` changes one input at a time by the amount that brings the
57 V test to 59 A, then compares the coil with everything else published. Nothing is fitted to
the other rows. The high-power runs have no limiter and are the sixth of a train of bursts, so
the arc and the bus have settled.

| | Published | As modelled | Drive x 0.76 | Switching 2.1 us late | 0.43 ohm loop | Tank impedance x 1.6 | Primary 4.5 cm up | Currents read x 0.75 |
|---|---|---|---|---|---|---|---|---|
| Trace misfit, % of peak | | 2 | 2 | 21 | 23 | 3 | 2 | 2 |
| Scope frequency, turn 5.5, kHz | 70.8 | 70.7 | 70.7 | 64.6 | 70.7 | 71.1 | 70.7 | 70.7 |
| Turn 5, kHz | 78.9 | 76.6 | 76.6 | 76.6 | 76.6 | 74.7 | 76.6 | 76.6 |
| Turn 5.92, kHz | 64.0 | 66.2 | 66.2 | 66.2 | 66.2 | 68.1 | 66.2 | 66.2 |
| 150 V rms: 680 A at, us | about 110 | 90 | 97 | 73 | 105 | peaks at 590 A | 76 | peaks at 626 A |
| 185 V rms, 70 us: peak, A | | 725 | 571 | 795 | 558 | 620 | 665 | 543 |
| 625 V bus, 70 us: peak, A | limit 842 | 996 | 807 | 989 | 786 | 764 | 889 | 746 |
| 200 V rms, 70 us, 225 Hz: power, W | about 2400 VA | 2462 | 1168 | 862 | 2127 | 1694 | 1378 | 2462 |

| Explanation | Verdict | Reason |
|---|---|---|
| Late switching | ruled out | the scope pictures show another frequency and shape |
| More loop loss | ruled out | the scope trace shows another shape |
| Tank impedance | unlikely | needs about 235 nF where the ten capacitors make 375 nF, doubles the error in the spacing of the taps, and the builder's own current estimate implies the model's 13 uH |
| Primary height | unlikely | needs a coupling a third above the model's, which is already over the 0.148 the builder calculated, the photograph shows the primary level with the winding's end to about 1 cm, and the current still rises too early |
| Weaker drive | nearest the timing | fits the pictures and passes 680 A at 97 us, but the 625 V run then stops short of its limit; the same share is lost at 57 V and 425 V, so it is no fixed drop in the switches, and no cause is known |
| Currents that read low | possible in part | see below |

If the published currents read low by all of the 57 V excess, the 150 V run peaks at a reading
of 626 A, 8 % short of a limit the coil tripped now and then at 110 us and always at 135 us. The
limiter and the 57 V reading would share the error, as they would from a current transformer and
its burden, so a smaller error of that kind is not excluded. Against it, the model draws 2462 W
from a stiff bus where 2400 VA was published, and 2000 to 2300 W at 2800 to 3900 VA through a
rectifier, [above](#at-the-wall); the arc at 150 V comes out
longer than published too. Each change was tried alone, so several smaller errors together are
possible.

With the main toroid alone the model's secondary sat 0.9 % higher and the same study read
differently: 680 A at 81 us as modelled, and currents reading 24 % low peaked within 1 % of the
limit. The verdicts above therefore rest on a top-load capacitance known to about that much.

## What would settle it

The current transformers' burden, or one burst read by them and by a second probe, tests the
likeliest explanation directly. After that: the primary current with the secondary in place, at a
known scale; whether the published trace was taken without the secondary; the coupling, from the
split between the two resonances; the tank's measured capacitance; and the current into the arc
with the top voltage during a burst.

## Sources

The photographs are the builder's and are not reproduced here.

1. Gao Guangyan, Loneoceans Laboratories, *DRSSTC 3*, 2014,
   <https://www.loneoceans.com/labs/drsstc3/>
2. Powerex, *CM200DU-24F*, datasheet.
