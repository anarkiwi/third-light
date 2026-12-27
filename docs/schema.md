# Design schema

A design is a YAML mapping loaded by `thirdlight.geometry.Design.from_yaml`.
All lengths are metres, measured from the ground plane at z = 0.

| Key | Meaning |
|---|---|
| `secondary.radius` | winding radius to wire centre |
| `secondary.length` | axial length of the winding |
| `secondary.turns` | total turns |
| `secondary.wire_diameter` | bare conductor diameter |
| `secondary.base` | height of the bottom turn |
| `primary.inner_radius` | radius of the first turn |
| `primary.turns` | turns, fractional allowed |
| `primary.pitch` | radial gain per turn (0 for a helix) |
| `primary.rise` | axial gain per turn (0 for a flat spiral) |
| `primary.base` | height of the first turn |
| `primary.wire_diameter` | conductor or tube diameter; unused once `band_width` is set |
| `primary.band_width` | flat strap extent along the winding axis, 0 for round conductor |
| `primary.band_thickness` | flat strap extent across it, the radial one for a strap on edge |
| `top_load` | one part as a mapping, or a list of them sharing the top node |
| `top_load.kind` | `toroid`, `sphere`, `cage` or `ring` |
| `top_load.major_radius` | toroid centreline radius |
| `top_load.minor_radius` | toroid tube radius |
| `top_load.radius` | sphere radius |
| `top_load.height` | height of the top-load centre |
| `top_load.rings`, `top_load.wire_radius` | a `cage`: wires spaced evenly round the toroid `major_radius`, `minor_radius`, `height` names, and their radius |
| `top_load.points` | a `cage` by its wires' own `[radius, height]` pairs, in place of the toroid |
| `top_load.radius`, `top_load.height`, `top_load.wire_radius` | a `ring`: one wire about the axis |
| `breakout.radius` | breakout point tip radius; the point is a sphere on the top node |
| `breakout.kind` | `ring` for a wire about the axis in place of the point, with the keys of a top-load ring |
| `breakout.height` | height of the tip centre, clear of the top load |
| `former.outer_radius` | winding former outer radius; the wire sits outside it |
| `former.inner_radius` | bore radius, 0 for a solid rod |
| `former.length` | axial length of the former |
| `former.base` | height of the former's bottom face |
| `former.permittivity` | relative permittivity, default 2.56 (polystyrene) |
| `former.loss_tangent` | effective loss tangent of the modal capacitance, default 0; it adds tan d/(omega c_m) to each mode's damping, so the share of the modal field the former holds is the caller's to apply |
| `grounded` | list of conductors held at ground in the charge solve, each a part as `top_load`'s; default none |
| `ground_primary` | hold the primary's turns at ground in the charge solve, default false |
| `top_capacitance` | lumped capacitance from the top node to ground, F, default 0 |
| `ground_plane` | image a conducting plane at z = 0 |
| `sections` | secondary ring sections, 50–400 |
| `top_load_sections` | rings around the top-load surface |
| `breakout_sections` | rings around the breakout point |
| `former_sections` | bands around the former's closed meridian contour |

`thirdlight.geometry.Design.from_yaml` reads the keys above. A file that also
carries the drive sections below is a complete machine, loaded by
`thirdlight.machine.Machine.from_yaml`; the tank capacitance and the phase lead
are resolved against the first secondary mode at load time. Key names avoid bare
`on` and `off`, which YAML 1.1 reads as booleans.

| Key | Meaning |
|---|---|
| `modes` | secondary eigenmodes carried into the time domain, 1–16 |
| `tank.capacitance` | primary series capacitance, F |
| `tank.tune` | in place of `capacitance`: primary resonance as a multiple of mode 1 |
| `tank.resistance` | primary loop resistance including tank ESR, ohm; left out, it is the winding's and the leads' own AC resistance at the secondary's first mode plus the ESR, design.md 3.5a |
| `tank.dissipation_factor` | tank capacitor DF, default 0. Its ESR, DF/(omega C) at the driven resonance, is separated out of `tank.resistance` for the loss ledger rather than added to it, and is capped at it |
| `tank.inductance` | override the primary inductance taken from the geometry |
| `tank.leads` | the pair of round leads to the primary, `length`, `spacing` between centres and `diameter`, m; their two-wire inductance adds to `tank.wiring` and their resistance joins a defaulted `tank.resistance` |
| `tank.wiring` | inductance of the primary leads, H, default 0; in series with the primary, uncoupled to the secondary, and included when `tank.tune` sets the capacitance |
| `bus.capacitance` | DC bus reservoir, F; omit for a stiff bus held at the driver's voltage |
| `bus.resistance` | rectifier and mains series resistance, ohm; positive with a reservoir |
| `mains.voltage` | rms mains voltage at the rectifier, V; the section is optional and only `Machine.draw` reads it |
| `mains.resistance` | series resistance of supply, variac and rectifier, ohm; positive |
| `mains.frequency` | mains frequency, Hz, default 50 |
| `mains.doubler` | true for a voltage doubler, default false for a full bridge |
| `mains.drop` | diode drop in the charging path, V, default 0 |
| `bridge.igbt.v0`, `bridge.igbt.r` | IGBT knee voltage and slope resistance |
| `bridge.diode.v0`, `bridge.diode.r` | anti-parallel diode, same form |
| `bridge.igbt.turn_on`, `bridge.igbt.turn_off` | switching-energy fits, each a mapping of the five keys below; omitted fits are zero, and only the IGBT's are read |
| `bridge.diode.recovery` | reverse-recovery energy fit, the same mapping; only the diode's is read |
| `...coefficients` | ascending polynomial in amperes, J at the test point: `[a0, a1, a2]` is a0 + a1 I + a2 I^2 |
| `...alpha` | linear junction-temperature coefficient of the fit, per kelvin, default 0 |
| `...v_test` | datasheet blocking voltage the fit was taken at, V; omit it for a fit that is not voltage scaled |
| `...exponent` | voltage exponent Kv, default 1 for the linear form; measured IGBTs run 1.3 to 1.4 and diode recovery about 0.6 |
| `...tj_test` | datasheet junction temperature the fit was taken at, C, default 125 |
| `bridge.igbt.zth`, `bridge.diode.zth` | junction-to-case thermal impedance of that device, a branch mapping of the four keys below; omitted, the junction is its own case |
| `...resistances` | rung thermal resistances from the junction outwards, K/W |
| `...capacitances` | rung heat capacities, J/K, one per resistance |
| `...time_constants` | in place of `capacitances`: rung tau in seconds, C = tau/R, which is how a Zth table reads |
| `...foster` | true for the parallel R-C rungs a datasheet publishes, false (default) for a Cauer ladder of nodes |
| `thermal.ambient` | ambient temperature, C, default 25 |
| `thermal.sink` | case, interface and heatsink path from the bridge module to ambient, the same branch mapping; both devices stand on it |
| `thermal.coil` | secondary winding to ambient; it takes the winding and former dielectric loss |
| `thermal.capacitor` | tank capacitor to ambient; it takes the ESR loss |
| `bridge.full` | true for a full bridge, false for a half bridge |
| `driver.lead_angle` | current-transformer phase lead in degrees at mode 1 |
| `driver.delay` | comparator plus gate propagation delay, s |
| `driver.dead_time` | dead time inserted at each polarity reversal, s |
| `driver.bus` | flat bus voltage, V, when there is no ramp |
| `driver.ramp.initial`, `.final`, `.rise` | QCW bus envelope measured from each burst start |
| `driver.limiter.threshold` | overcurrent comparator reference, V on the hold capacitor; `Limiter.held` gives the voltage a steady current reaches |
| `driver.limiter.burden` | current-transformer burden resistance, ohm |
| `driver.limiter.ratio` | current-transformer turns ratio, default 100 |
| `driver.limiter.capacitance`, `.bleed` | hold capacitor, F, and the resistor across it, ohm |
| `driver.limiter.blanking` | time from the burst start within which a trip stops the bridge at once rather than at the next crossing, s, default 0 |
| `driver.limiter.saturation`, `.thermal`, `.ohmic` | rectifier diode saturation current, A, emission coefficient times thermal voltage, V, and series resistance, ohm; default a 1N4148 |
| `driver.interrupter.on_time` | burst length, s |
| `driver.interrupter.frequency` | bursts per second |
| `driver.interrupter.notes` | in place of `frequency`: `[[start, duration, midi note], ...]` |

Every thermal key defaults, so a design without them loads and runs; a
machine with no networks at all has no temperatures to report and says so.
Junction temperature, the settled interrupter cycle and the loss/temperature
fixed point are `thirdlight.machine.Machine.temperatures()`, described in §3.6 of
`docs/design.md`.

The streamer is not part of the schema. It is built from a loaded machine by
`thirdlight.machine.Machine.streamer()`, which carries the calibrated constants
of `thirdlight.discharge.streamer` and needs the driven frequency the machine
already knows; keyword arguments override any of them.

`thirdlight.io.to_dict` writes a `Design` back to the geometry keys above,
omitting every field left at its default, and `thirdlight.io.dump` writes that as
YAML; `Design.from_dict` of the result is the design it came from. A built
`Machine` does not round trip, since loading has already resolved `tank.tune`
into a capacitance and `driver.lead_angle` into a phase lead. What a sweep varies
is the mapping `thirdlight.io.load` returns, and what it records is that mapping.

See `examples/` for complete designs.
