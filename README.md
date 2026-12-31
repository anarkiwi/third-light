# third-light

Multiphysics solid-state Tesla coil (SSTC / DRSSTC / QCW) simulator. Python with
CUDA acceleration (CuPy + Numba CUDA), CPU fallback.

## Install

```sh
pip install -e ".[dev]"          # CPU
pip install -e ".[dev,cuda]"     # + CuPy, CUDA 12
```

Extras: `io` (xarray, pandas, pyarrow) for labelled output, `viz` (matplotlib)
for plots; `dev` carries both.

Backend selection: `THIRDLIGHT_BACKEND=cuda|cpu`, default auto.

## Use

```python
from thirdlight.geometry import Design
from thirdlight.secondary import resonance, coupling
from thirdlight.em.losses import primary_resistance, quality_factor

design = Design.from_yaml("examples/sstc.yaml")   # top_load parts and grounded ones: schema.md
modes = resonance(design, modes=4)
modes.f              # resonant frequencies, Hz
modes.v              # modal voltage profiles over modes.z
coupling(design, modes)      # primary-to-mode k
quality_factor(design, modes)  # unloaded Q
primary_resistance(design.primary, modes.f[0])  # winding's AC ohms, tank.resistance's default
```

```python
from thirdlight.machine import Machine

machine = Machine.from_yaml("examples/drsstc.yaml")
result = machine.run(200e-6)   # bridge, tank and modes, event stepped
result.primary_current         # A, sampled at every step and switching instant
result.top_voltage             # V
result.sense                   # V held by driver.limiter, the overcurrent trip, if any
```

```python
losses = result.losses(tj=110.0)  # component-resolved energy ledger, J
losses.igbt, losses.diode         # device conduction, by kind
losses.primary, losses.esr        # primary loop, tank capacitor ESR
losses.winding, losses.former     # per secondary mode, and the former dielectric
losses.total                      # conduction total, equal to result.dissipation
losses.switching.total            # commutation energy, additive to it
```

```python
from scipy.optimize import differential_evolution

from thirdlight import batch

frame = batch.sweep(spec, {"top_load.major_radius": [0.14, 0.15, 0.16],
                           "tank.tune": [0.95, 1.0, 1.05]}, workers=4)
frame.to_xarray()                     # the same, as a labelled cube
frame["frequency"]                    # per point; an infeasible point is NaN

obj = batch.objective(spec, {"primary.turns": (4.0, 8.0)},
                      lambda m: abs(m.frequency - 3.0e5))
differential_evolution(obj, obj.bounds)   # or an Optuna trial over obj.names

batch.sweep(spec, {"driver.bus": [120.0, 200.0, 350.0]},   # spark length vs power,
            observe=batch.spark, workers=3)                # one worker per point
```

```python
from thirdlight.solver import batched

packed = batched.pack([machine, other, third])   # design-major, one dtype
out = batched.run(packed, 200e-6)                # no Python in the interval loop
out.peak_current, out.input_energy, out.trip     # per design
batched.run(packed, 200e-6, x0=out.state)        # the next pulse, from where that one ended

packed = batched.pack(machines, streamers=[m.streamer() for m in machines])  # reach= to override
batched.run(packed, 200e-6).peak_length          # with an arc on each
batched.run(packed, 200e-6, record=True).results # each a Result, as simulate returns
```

```python
from thirdlight import io, viz

io.to_dict(design)                    # design back to the YAML schema, defaults omitted
io.dump(design, "design.yaml")
io.to_dataset(result)                 # xarray Dataset over time and mode
io.to_frame(result)                   # the same, flat and indexed by time
io.to_parquet(result, "run.parquet")

viz.waveforms(result)                 # primary current and top voltage
viz.mode_shapes(modes)                # modal voltage profiles along the coil
viz.losses(result.losses())           # component energy ledger
viz.temperatures(hot)                 # settled cycle, mean and swing
viz.channel(result.channel_state)     # grown tree over its electrode, in 3-D
```

```python
from thirdlight.discharge import Growth, calibration

machine.breakout().voltage        # top voltage that breaks the electrode out, V
streamer = machine.streamer()     # lumped channel load, the default
arc = machine.arc()               # or one whose resistance follows the arc law, design.md 3.4f
result = machine.run(200e-6, streamer=streamer)
result.length                     # streamer length, m, per sample
result.streamer_power             # channel dissipation, W
result.channel_state              # what the next burst carries over
calibration.operating_point(machine, streamer)   # cycle mean power, spark length
wall = machine.draw(streamer)     # with a mains: section; .power, .apparent_power, .power_factor

grown = machine.channel(Growth(step=0.05, radius=1e-3))  # DBM tree in place of the length
machine.run(200e-6, streamer=grown, rng=0)   # its load and resistance from the tree
```

Default channel model: the scalar one. The grown tree reads below the published
spark-length band and flattens the within-coil exponent, docs/design.md §3.4e.

```python
from thirdlight.pair import Pair, Twin

towers = Pair(design, other, separation=1.2)   # centre to centre, m
towers.frequencies, towers.detune   # the two isolated f1, and their fractional detune
towers.mutual                       # mutual capacitance between the towers, F
towers.coupling                     # c_mutual / c_self, the fractional splitting
towers.split.f                      # the two coupled-mode frequencies, Hz
towers.locks                        # modes shared between the towers, not localised
towers.bridges(reach, other_reach)  # antiphase drive spans towers.gap

twin = Twin(machine, other_machine, separation=1.2)   # both driven, started in antiphase
twin.pair                           # the cold Pair of the two machines
result = twin.run(200e-6)           # two bridges and drivers, every mode, one time base
result.a.primary_current, result.b.top_voltage   # each tower's own Result
result.energy                       # both towers and the capacitance between them
sparks = twin.run(200e-6, streamers=(machine.streamer(), other_machine.streamer()))
sparks.length, sparks.streamer_power   # per tower, as sparks.a.length and sparks.b.length
sparks.arc, sparks.arc_current         # channels that span twin.pair.gap join; gap=math.inf never
Twin(machine, other_machine, 1.2, polarity=(1, 1))   # started in phase
```

```python
from thirdlight import acoustics

audio = acoustics.render(result, machine.driver.interrupter, 2.0)  # Pa at 1 m, 48 kHz
acoustics.write_wav("spark.wav", audio)   # normalised 16-bit mono
```

```python
hot = machine.temperatures(streamer)  # settled interrupter cycle, C
hot.peak["igbt"]                      # peak junction temperature, what kills a die
hot.mean["igbt"], hot.ripple["igbt"]  # cycle mean and the swing on top of it
hot.peak["coil"], hot.peak["capacitor"]   # winding and tank capacitor
hot.converged                         # false for a coil in thermal runaway
```

Implemented: EM matrices and the ladder eigen-solve, the dielectric former and
Medhurst proximity correction, the bridge, driver and exponential integrator,
breakout, the streamer load and its length dynamics, switching-energy and
component-resolved loss extraction, the Foster/Cauer thermal networks,
junction temperature and settled interrupter cycle that consume it, and the
schema round trip, labelled output, plots, design-space sweeps and the optimiser
glue, the batched stepper on both targets, the thermoacoustic spark audio, the
side-by-side pair with its mutual capacitance and coupled modes and its two
driven machines in the time domain, and the
discharge tree: filament electrostatics, dielectric-breakdown growth, the grown
tree as a channel model on the solver and its three-dimensional plot (roadmap
phases 1 to 8). JavaTC import is dropped, not deferred: no public source
documents its saved format, so a parser guessed at it could be validated against
nothing. Open items are
listed in docs/design.md §7.1.

## Test

```sh
pytest                                   # host
docker build --target cpu -t tl . && docker run --rm tl
docker build --target spice -t tl-spice . && docker run --rm tl-spice   # against ngspice
docker build --target lint -t tl-lint . && docker run --rm tl-lint
```

## Docs

- [docs/design.md](docs/design.md): physics models, numerical core, validation plan, references.
- [docs/schema.md](docs/schema.md): YAML design schema.
- [docs/findings.md](docs/findings.md): what the studies support, what they leave open and what would settle it.
- [docs/microbrute.md](docs/microbrute.md): case study of a commercial DRSSTC kit from its published documents.
- [docs/drsstc3.md](docs/drsstc3.md): case study of a 2 m spark DRSSTC against its builder's measurements.
- [docs/pyramider.md](docs/pyramider.md) covers the single-shot discharge of Pyramider, a water-cooled off-line Tesla coil.
- [docs/spark_load.md](docs/spark_load.md): the electrical load of a spark, simulated and compared with measurements.

## License

Apache 2.0, see [LICENSE](LICENSE).
