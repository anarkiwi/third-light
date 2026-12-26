# Study: the electrical load of a spark

What load a spark puts on a coil, simulated from published air discharge constants and
compared with the measurements behind the default of [design.md](design.md) 3.4a.

```sh
python examples/spark_load.py            # every table below
python examples/spark_load.py wires      # one of them: wires, breakout or coil
```

It is a study and not a channel model of the library. Nothing in it is fitted to the
measurements it is compared with.

## Summary

- **Wires: supported.** A bare wire on the coils' own toroids adds 4.2 to 6.8 pF/m over the
  thicknesses tried, where 4.6 to 6.7 was measured.
- **The current measured at the breakout [1]: supported in size, not in detail.** The model
  gives 1.3 to 1.9 A at the 120 kV derived from the post, against 2.4 A. It gives 2.7 A at
  150 kV. The resistance agrees. The phase is 65 to 69 degrees against 45 to 60.
- **The load matched on a coil [2], the default: neither confirmed nor excluded.** The model
  passes through 5 pF only in a narrow range of voltage where the spark barely conducts, and
  has two to three times the resistance there. A spark in full conduction loads the coil
  with 10 to 30 pF. The source does not give its voltage or frequency.
- **A constant load is the wrong shape.** The load depends far more on voltage than on
  length, and rises by orders of magnitude over some tens of kilovolts.

## Model

Every segment of a branched tree, grown by the breakdown model of design.md 3.4c, is a hot
core inside a cloud of its own charge.

| Part | Rule | Constant | Source |
|---|---|---|---|
| Cloud | charge spreads until its field falls to the streamer stability field | 4.5 kV/cm; 10 for negative streamers | [3], [4] |
| Unheated core | the same field along it, whatever the current | 4.5 kV/cm | [3] |
| Heating | Rompe and Weizel: conductance as the root of the action passed | 0.5 to 2 cm2/(V2 s), 1 used | [5] |
| Steady core, 2 to 500 mA | field falling from 3000 to 300 V/cm | as given | [6] |
| Steady core, 1 to 10 A | resistance A / I^1.84 | 1.24e4 | [7] |
| Tip speed | 1500 cm/s times the root of the excess tip potential | as given | [3] |

The charge in a cloud moves only where the field is at its limit, so it lags the core's
potential round a loop. The loop has a fixed shape whatever its size, and its fundamental is
used. Each radio cycle is a phasor problem on the toroid's rings, the tree and their images
in the ground. The cloud radii and core resistances are iterated to consistency within it.

Two currents come out. The one entering the spark is what a resistor at the breakout reads.
The coil supplies less, because the spark's charge drives some charge off the toroid, and
that is the load a circuit model has.

The steady core first used the leader law of [3], a field of 300 V A/cm over the current.
That law is stated for 1 to 100 A. Carried down to the tenths of an ampere here it holds the
field so high that the spark never conducts, so the measured columns of [6] replaced it.
That was decided from its stated range, before any comparison with the coils.

## Wires

Capacitance added per metre, pF/m. The pages do not give the wire's thickness or how it hung.

| Coil | Wire, m | Measured | Out, 1 mm radius | Out, 0.25 mm | Hanging, 0.25 mm |
|---|---|---|---|---|---|
| DRSSTC 1 | 0.46 | 5.3 | 6.1 | 4.8 | 4.1 |
| DRSSTC 1 | 0.76 | 6.7 | 6.8 | 5.5 | 4.1 |
| DRSSTC 2 | 1.22 | 4.6 | 6.0 | 4.9 | 3.8 |
| DRSSTC 3 | 1.5 | 5.1 | 5.1 | 4.2 | 3.8 |

The length of the DRSSTC 3 wire and the heights of the first two toroids are assumed.

## The current at the breakout

An arc of about 80 cm at 140 kHz. The post gives a conductance of 20 uA/V, which with its
peak current of 2.4 A is 120 kV, and 90 kohm in parallel with 19 pF. That is 28 kohm in series
with 27 pF. The current entering the spark, 200 us into a burst:

| Case | Current, A | Phase, deg | R, kohm | C, pF |
|---|---|---|---|---|
| Measured, at the peak | 2.4 | 45 to 60 | 28 | 27 |
| Central | 1.88 | 69 | 23 | 19 |
| The same, at 100 us | 1.35 | 67 | 36 | 14 |
| Growing from nothing, 0.62 m long by then | 1.12 | 68 | 40 | 12 |
| Cloud edge at 10 kV/cm | 1.61 | 69 | 27 | 16 |
| Half or twice the action constant | 1.88 | 69 | 23 | 19 |
| More branches | 1.80 | 69 | 24 | 18 |
| Fewer branches | 1.32 | 69 | 33 | 13 |
| Another tree | 1.60 | 69 | 27 | 16 |
| 90 kV | 0.77 | 59 | 61 | 11 |
| 150 kV | 2.65 | 73 | 17 | 21 |

The action constant sets how fast the core heats and not where it settles.

## The load on a coil

A 40 in spark, as the coil sees it 100 us into a burst. The published match is 50 kohm with
5 pF.

| Top voltage, kV | Cold, 150 kHz | Hot, 150 kHz | Cold, 300 kHz | Hot, 300 kHz |
|---|---|---|---|---|
| 50 | none | none | none | 615 kohm, 1.0 pF |
| 60 | none | 1180 kohm, 1.0 pF | none | 96 kohm, 4.4 pF |
| 80 | 142 kohm, 5.2 pF | 112 kohm, 7.2 pF | 23 kohm, 13.7 pF | 11 kohm, 24.6 pF |
| 100 | 57 kohm, 10.2 pF | 27 kohm, 23.1 pF | 12 kohm, 21.6 pF | 6 kohm, 30.2 pF |
| 120 | 33 kohm, 15.8 pF | 14 kohm, 29.5 pF | 8 kohm, 26.1 pF | 4 kohm, 33.2 pF |

A cold channel is one an earlier burst left in place and a hot one still conducts as a steady
discharge would. A coil may hold its spark near the bottom of this range by itself, since a
load that climbs so steeply stops the voltage rising. That is an inference and has not been
simulated with a coil.

## Limits

- The toroid has no breakout point. The voltage at which the spark takes hold is set by the
  field at the toroid, and is the same for a 0.4 m spark, so a point would lower it.
- The voltage is imposed. The coil's own response to the load is left out.
- The branching is the breakdown model's and is not compared with photographs.
- Positive and negative half cycles have one stability field, though the two differ.
- The measurements are one coil each, from forum posts.

## What would settle it

The current into the breakout and the top voltage together through a burst, on a coil whose
dimensions, breakout point and frequency are known.

## Sources

1. "Uspring", "An arc measurement," 4hv.org forum, 2013, p. 1,
   <https://web.archive.org/web/20240121073917/https://4hv.org/e107_plugins/forum/forum_viewtopic.php?id=153922>
2. S. Ward, the same thread, p. 3.
3. E. M. Bazelyan, Yu. P. Raizer, "The mechanism of lightning attraction and the problem
   of lightning initiation by lasers," *Phys. Usp.* 43(7), 2000, <https://ufn.ru/ufn00/ufn00_7/ufn007d.pdf>
4. "A computational study of accelerating, steady and fading negative streamers in ambient
   air," 2022, <https://arxiv.org/abs/2204.02698>
5. "Energy partitioning in electrostatic discharge with variable series load resistor," 2025,
   <https://arxiv.org/abs/2509.05791>
6. Z. Machala et al., "DC glow discharge in atmospheric pressure air," 2004,
   <https://enviro.fmph.uniba.sk/rrkkiidd/Machala-JAOT04.pdf>
7. C. L. da Silva et al., "The plasma nature of lightning channels and the resulting nonlinear
   resistance," *J. Geophys. Res. Atmos.* 124, 2019, <https://par.nsf.gov/servlets/purl/10197474>
