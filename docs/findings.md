# Findings

What the studies of real coils support, and what they leave open. Each line links to the
page with its numbers, inputs and sources. The comparisons use published measurements.

## Supported by measurements

| Finding | Agreement | Page |
|---|---|---|
| Secondary resonance from dimensions, DRSSTC 3 | 0.1 % bare, 1.2 % with its toroid | [drsstc3](drsstc3.md#cold-resonances) |
| Primary resonance by tap, leads set at one tap | 0.2 to 3.4 % | [drsstc3](drsstc3.md#cold-resonances) |
| Shape of an unloaded primary's burst current | 2 % of its peak, loop resistance fitted | [drsstc3](drsstc3.md#the-scope-trace) |
| Capacitance a wire adds to a toroid | 4.2 to 6.8 pF/m against 4.6 to 6.7 | [spark_load](spark_load.md#wires) |

The circuit and the switching also agree with ngspice, which tests the arithmetic and not
the coils: [microbrute](microbrute.md#check-against-ngspice).

## Usable, with care

| Finding | Why care is needed | Page |
|---|---|---|
| Default spark load, 50 kohm and 5 pF per 40 in | matched by one builder on one coil; a simulated 1.8 m spark in full conduction is nearer 30 pF, so it may be too light for large coils | [spark_load](spark_load.md#the-load-on-a-coil) |
| Arc length, 18 in on the microBrute and 2.0 to 2.3 m on the DRSSTC 3 unlimited | near the 15 to 20 in claimed and the 1.8 to 2.1 m published, but it follows the spark's assumed constants | [microbrute](microbrute.md#spread-over-the-assumptions), [drsstc3](drsstc3.md#high-power) |
| microBrute gate delay, 0.27 us | added up from datasheets, for a transformer wound by hand | [microbrute](microbrute.md#the-gate-path) |

## Inferred from tuning

[Pyramider](pyramider.md) needs about 90 nH in the complete primary loop if its
22 µF bank is tuned to the 113 kHz secondary. The estimated 150 mm internal
turn accounts for about 80 nH. The secondary turn count follows from the same
frequency and the photographed proportions.

## Not explained

- **The DRSSTC 3's primary current is a third too high** at 57 V, where there is no spark, and
  reaches the 680 A limit too early at high power. No single change to the primary circuit
  accounts for everything published. Published currents that read about 24 % low fit the timing
  best, and the published mains power counts against that. [drsstc3](drsstc3.md#one-cause-for-both)
- **The DRSSTC 3 draws more from the wall than published,** 2700 to 3800 VA against about 2400
  at 200 V rms, over a fourfold range of assumed supply resistance.
  [drsstc3](drsstc3.md#at-the-wall)
- **A spark does not account for it.** One simulated from air discharge constants leaves the time
  to 680 A as it is with no spark. [spark_load](spark_load.md#on-two-coils)
- **The microBrute model trips at its working limit** on pulses of 30 us or more, where the noted
  mains current needs a coil that does not. The margin is about a tenth, and 0.25 ohm in the
  primary loop instead of the assumed 0.15 removes it. [microbrute](microbrute.md#mains-current)

## What would settle them

| Measurement | Coil | Settles |
|---|---|---|
| Burden of the current transformers, and how the 59 A was read | DRSSTC 3 | whether the published currents read low |
| Whether the scope trace was taken with the secondary in place | DRSSTC 3 | the loop resistance taken from it |
| Height of the second toroid | DRSSTC 3 | whether the published top load can be modelled; resting on the winding it lowers the resonance 0.9 % |
| Primary current against the bridge output on one scope | microBrute | gate delay, loop resistance and the trip |
| Current into the breakout with the top voltage, through a burst | any of known dimensions | the spark's load |
