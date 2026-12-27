# third-light: implementation design

Multiphysics simulator for solid-state Tesla coils (SSTC, DRSSTC, QCW-DRSSTC).
Python front end, CUDA back end (CuPy + Numba CUDA), NumPy/Numba CPU fallback.

## 1. Scope

Inputs: coil geometry, top load, primary, bridge topology, semiconductor
datasheet parameters, driver settings (phase lead, interrupter/MIDI program,
QCW ramp), bus supply. Outputs per run: resonant frequencies and modes,
coupling, primary/secondary/top-load waveforms, streamer length and load,
IGBT loss and junction temperature, capacitor and wire heating, spark audio.
Batch mode evaluates thousands of design variants in parallel on one GPU for
sweeps and optimisation.

Fidelity target: match the existing quasi-static tool chain (JavaTC, tssp,
acmi) on inductance, capacitance and resonant frequency to about 1 %, match
SPICE on the lumped circuit within what a netlist of real devices adds (§5), and match
published spark
length versus power data within the spread of that data.

Out of scope: full-wave 3D Maxwell solves (the coil is electrically small,
height/wavelength < 0.1), spark-gap coils except as a validation case, and
detailed plasma chemistry.

## 2. Physics domains

| Domain | Model | Primary references |
|---|---|---|
| Magnetostatics | Filament/ring mutual inductance by complete elliptic integrals (Maxwell), assembled into dense L matrix over secondary sections, primary turns and top-load ring | acmi [4], Knight [10] |
| Electrostatics | Axisymmetric method of moments: ring charges on secondary, top load, breakout point, ground-plane images; potential coefficient matrix P, Maxwell capacitance C = P^-1. The winding former is an equivalent bound surface charge on its own boundary, radiating in the same vacuum Green's function | tssp [3], Medhurst [9], Voitkāns [7] |
| Conductor loss | Skin and proximity AC resistance per section from the exact cylinder diffusion solution (Butterworth [27]), the proximity term scaled to Medhurst's measured phi [9]; tank capacitor ESR; form dielectric loss | [27], [11], [9] |
| Secondary dynamics | N-section coupled L/C ladder from the matrices above; modal reduction to M eigenmodes for time domain; full ladder for voltage-profile studies | tssp [3], Voitkāns [7], Denicolai [1] |
| Primary circuit + bridge | Half/full bridge as piecewise-linear switch states; Vce(sat) = V0 + r·I; body/anti-parallel diode; dead time; DC bus C with rectifier ripple | Denicolai [1], de Queiroz [5], [6] |
| Driver/control | Primary current transformer feedback, phase-lead (UD2.x style), comparator + gate delay, interrupter (pulse width, PRF, MIDI note → PRF), QCW bus ramp or phase-shift modulation | Ward [12], Loneoceans [13], Kaizer [14], Burnett [15] |
| Streamer load | Lumped R_s in series with C_s(ℓ): Ward's 50 kΩ with 5 pF per 40 in by default, Fritz's 220 kΩ with 1 pF/ft before it; length ℓ(t) evolves with top voltage and per-bang energy; QCW channel persistence | Fritz [8], Freau law [16] |
| Breakout/corona | Surface field from the MoM solve; onset via Peek-type critical field with surface factor | Peek [17] |
| Streamer geometry (phase 6) | Dielectric breakdown model, growth probability ∝ φ^η, fast Laplacian growth on GPU; segment charges feed back into C matrix | NPW [18], Kim et al. [19] |
| Semiconductor thermal | E_on(I,Tj), E_off(I,Tj), E_rr polynomial fits from datasheet; conduction ∫Vce·I dt; Foster or Cauer rungs from junction to case to sink to ambient, exact-exponential between bursts | [20], [21] |
| Acoustics | Thermoacoustic simple source: the far-field pressure is the time derivative of the channel dissipation, delayed and 1/r | Teraguchi [22] |
| Coil pairs | Two coils solved on their own axisymmetric problems and coupled at their top electrodes alone: each electrode a point charge at its charge-weighted centroid, one mutual potential coefficient with its ground-plane image, and the two-node Maxwell capacitance the coupled modes come out of | Maxwell coefficients as §3.1, tssp [3], Voitkāns [7] |

## 3. Numerical core

### 3.1 Geometry → matrices (once per design)

1. Discretise secondary into N sections (N = 50–400), each a ring at radius
   a_k, height z_k, carrying n_k turns. Primary: one ring per turn (flat spiral,
   helical, conical). Top load: toroid or sphere surface as rings; breakout
   point as a small sphere on the same node; a top load of several parts or of
   wire is §3.1b. A conductor enters the self terms
   only through the self geometric mean distance of its cross-section, so a
   rectangular primary strap is the round wire of radius exp(-3/2)(w + t)
   (Rosa [28]), exact as t/w -> 0 and 0.25 % low at worst; which side is w and which
   is t is only which one lies along the winding axis.
2. L matrix: L_ij = n_i n_j M_ring(a_i, a_j, |z_i − z_j|) using
   M = μ0 √(a_i a_j) [(2/κ − κ) K(κ) − (2/κ) E(κ)]; diagonal via Lyle/Rayleigh
   self-inductance of a finite-width ring. K, E via AGM in a Numba CUDA
   kernel; O(N²) elements per design, batched over designs on a 2D grid.
3. P matrix: ring-charge potential coefficients (elliptic integral K), image
   rings for the ground plane, optional grounded structure (§3.1c). A dielectric former
   enters as bound band charges b on its boundary, satisfying
   sigma_b = 2 eps0 lam E_n with lam = (eps_r - 1)/(eps_r + 1) and E_n the
   principal-value normal field of every charge; eliminating b leaves
   P_eff = P_cc + P_cb (I - G A F_bb)^-1 G A F_bc, so nothing downstream of P
   changes. The self term of the normal-field operator is fixed by Gauss's law
   rather than dropped: a unit charge on a closed surface sends 1/(2 eps0)
   through it, which pins the area-weighted column sums and hence the diagonal,
   and is worth an order of convergence. Point-to-band integrals use a sinh
   grading (Johnston-Elliott), without which the wire sitting one wire radius off
   the former wall makes P indefinite. C = P^-1 by Cholesky (P is SPD) in float64
   via cuSOLVER (`cupy.linalg`), batched.
   Medhurst's C_L is *not* this matrix: it is the lumped equivalent of the
   resonating coil, and at l/D = 1, D = 10 cm his 4.6 pF is below the 5.56 pF of
   the inscribed sphere, so no static capacitance can equal it. The static
   uniform-potential extraction is checked against the sphere and toroid instead;
   Medhurst is a cross-check on f_res after step 5.
4. R vector: per-section AC resistance at f_res from [11]; iterated once after
   the first eigen-solve because R depends on f.
5. Eigen-solve of the ladder (generalised problem with L and C) →
   f_res, mode shapes v_m(z), effective inductance/capacitance per mode, k
   between primary and mode 1. Keep M = 4–16 modes for time domain.

### 3.1a Phase-1 residuals and what closed them

The air-only model ran f_res 2–9 % above Medhurst's C_L across l/D = 1..5,
one-signed. Medhurst wound every coil on a solid polystyrene rod, eps_r = 2.56
(Knight [10] §4), and the bound-charge former of §3.1 step 3 moves f_res by
−9.3, −5.3, −3.4 and −1.9 % at l/D = 1, 2, 3 and 5: the right sign and the right
size, closing the residual at l/D = 1–2 and overshooting at l/D >= 3. That the
overshoot grows with l/D is consistent with the published Medhurst table in
circulation being up to 8.8 % above Medhurst's own regression for l/D >= 2.5, so
part of that column is transcription rather than physics. The dielectric operator
itself is validated where a closed form exists — a conducting sphere inside a
concentric dielectric shell, every interface dielectric-to-vacuum — where its own
contribution to the error is below 1e-4 and the residual is the conductor
discretisation the air model already carried.

Against the thirteen bare air-cored coils tssp publishes with measurements [3],
f1 lands at 3.7 % rms and is unbiased, mean +0.05 %, against tssp's own 2.2 % rms
on the same coils; the twenty-three published overtones f3..f13 land at 1.4 % rms
and 3.8 % worst. That f1 is the weak mode and the overtones are not points at what
neither model carries: tssp images a ground plane of the coil's own height in
radius where this model images an infinite one, and neither carries the formers,
whose material tssp publishes for no coil. Higher modes hold their charge along
the winding rather than at its ends, so they see little of either. The two coils
tssp itself misses worst, sk16b55 at -3.7 % and sk20b49 at -5.0 %, this model
misses by -3.5 % and -4.7 %, which puts that residual in the measurements or in
the published geometry rather than in either model. Denicolai's Thor, measured at
80.22 mH, comes out at 79.35 mH from a filament sum over its 939 turns.

Winding AC resistance is exact for skin effect and for proximity in a uniform
transverse field, but that formulation omits the neighbouring turns'
eddy-current reaction and holds the field factor at its infinite-solenoid value
u = pi^2. Its high-frequency excess over the straight wire is then pi^2 (d/s)^2/2,
which is +0.6 %, +16 % and +74 % above Medhurst's measured phi at d/s = 0.2, 0.5
and 1.0, and carries no l/D dependence at all, over which his phi spans 23 % at
d/s = 0.8. Extending the theory would be circular — his d/s <= 0.3 cells are
themselves Butterworth's — so the proximity term is instead scaled by the ratio
of his measured excess to the model's, interpolated over his Table VIII in d/s
and in l/D compactified as x/(1+x). The scaling is a constant per coil, exact in
the asymptotic regime he tabulated and immaterial below it, where the proximity
term is O(q^4); it absorbs both the eddy reaction and the finite-length field
factor. R_ac then reproduces Table VIII to 7e-5 over every measured cell, and the
close-wound infinite solenoid falls from Butterworth's 5.94 without the reaction
field to Medhurst's 3.41 with it.

Mode 1 converges to 0.1 % by 200 sections. Higher modes converge more slowly —
the 4th is still 6 % short of the uniform-line 1:3:5:7 ratio at 400 sections —
which sets the section count needed for the M = 4..16 modal reduction of §3.3.

### 3.1b Electrodes of more than one part

The top node carries a list of coaxial parts: toroids, spheres and cages of round wire. Each
is discretised into rings as before and all of them share the top node, so nothing downstream
of the ring list changes and a list of one part is that part bit for bit. Clearances between
parts, the breakout and the winding are taken from each part's meridian circles.

A cage is rings of wire on an envelope, each wire one ring of the charge solve with its own
radius. Wires of radius r at a spacing s screen as a solid surface set back by
(s/2π) ln(s/2πr) behind them, Maxwell's grid, so at r = s/2π the cage's capacitance is its
envelope's and a thinner wire's is a smaller envelope's. One ring alone is a thin torus.

A ring of the charge solve gives a wire only its mean field q/(ε0 A). A thin wire standing in
a field E across it carries that mean plus 2E cos θ around its section, so its peak is the
mean plus twice the field across it: that of every other ring and image at the wire's centre,
and of its own curvature, q (ln(8a/r) − 3/2)/(8π²ε0a²) for a wire bent to a radius a. That
is the field Peek's threshold is tested against on a cage's wires, at the wire's own radius,
so a grid screening one side carries 1 + s/(2πr) of the field it screens and a ring standing
off a toroid's rim breaks out first. A breakout given as a ring is the same part. The grown
channel of §3.4c roots on the rim of the outermost part where there is no point.

Everything stays axisymmetric: a cage of straight bars, a spiral, or a point to one side is
not this.

### 3.1c Grounded structure and a lumped top capacitance

The charge solve held two potentials, the winding's and zero on the ground plane. A conductor
held at ground near the coil is a third kind of ring: it joins the potential matrix with the
rest and its row of the node map is empty, so C = T^T P^-1 T carries the charge it draws from
the winding and the top load and nothing else changes. `grounded` lists such parts, the parts of
§3.1b, and `ground_primary` adds the primary's own turns, which sit at the bridge's potential
and so at ground beside the secondary's. Both are off unless asked for, and off is the design
as it was, bit for bit. The breakout field is read from the electrode's own rows, and a
grounded part's field is not tested: a strike rail that breaks out is not modelled.

`top_capacitance` is added to the top node's own entry of C, for a load the geometry does not
describe. It shifts the modes and holds no surface, so it carries no field.

### 3.2 Time domain: piecewise-LTI exponential integrator

State x = [i_p, i_1..i_M, v_Cp, v_1..v_M], with v_bus last when the bus is a
reservoir rather than stiff, and thermal states to come in phase 4. Input
u = [drop, i_load, v_supply]. The modal equivalents l_m, c_m are referred to the
top node, so the modes are C-orthogonal and L is an arrowhead matrix — primary
self, modal self, and the mutuals k_m √(L_p l_m) — while a load current at the
top node forces every mode identically:

    L di/dt = e_p (σ g v_bus + drop) − R_σ i − v
    dv_Cp/dt = i_p / C_p,   dv_m/dt = (i_m − i_load) / c_m
    C_bus dv_bus/dt = (v_supply − v_bus) / R_s − σ g i_p

with g the bridge's swing per unit bus voltage, 1 full and 1/2 half. A stiff bus
drops the last row and carries σ g v_supply as an input column instead. Each
bridge configuration σ ∈ {+V, −V, freewheel, open} and each diode
conduction state gives a constant (A_σ, B_σ); the conducting device's
differential resistance sits in R_σ and its constant drop in u, and σ appears in
both A and B, so the stack is five: an IGBT or a diode conducting at either
polarity, and the blocked bridge. Instead of tabulating propagators
at a fixed step and its binary subdivisions, each A_σ is diagonalised once per
design:

    A_σ = V_σ Λ_σ V_σ^-1
    Φ_σ(t) = V_σ e^{Λ_σ t} V_σ^-1
    Γ_σ(t) = V_σ Λ_σ^-1 (e^{Λ_σ t} − I) V_σ^-1 B_σ   (rows with Λ ≈ 0 use t)
    x_{n+1} = Φ_σ(h) x_n + Γ_σ(h) u_n

The propagator is then available at *arbitrary* t for one complex diagonal
scaling and two n×n matvecs. Switching events (zero-crossings of the phase-led
feedback signal plus gate delay, dead time, interrupter edges, diode turn-on
and turn-off) are located by interpolating the relevant linear functional of x
within the step and propagating by the exact sub-step, so event timing is
exact rather than quantised to h/2^J; a step containing an event costs two
propagations instead of one plus J. No re-factorisation is ever needed inside a
run. h = T_res/256 (≈ 13 ns at 300 kHz).

Storage per design is one complex n×n pair (V_σ, V_σ^-1) and one complex n
eigenvalue vector per switch state, against (J+1) real n×n propagators for the
tabulated scheme: about 5× less at J = 8, and independent of the event-timing
accuracy demanded.

RLC bridge states are diagonalisable in practice but A_σ can be defective or
near-defective. The decomposition is accepted only when cond(V_σ) is below a
threshold; otherwise that state falls back to a scaling-and-squaring Padé
propagator tabulated at h and h/2^j, j = 1..32, composed by the semigroup rule on
the binary expansion of the requested sub-step, rounded to nearest so a dyadic
step is exact. Both paths are checked against `scipy.linalg.expm`. The two are
not equally conditioned: in raw [i, v] coordinates 1/c_m spans eleven decades and
the composed Padé path sheds three digits to cancellation where the diagonalised
path holds 1e-12, so a state that falls back wants the energy-normalised scaling
`secondary.py` already applies to the modes.

A crossing search evaluates one functional at many sub-steps of an interval
whose state and held input do not move, so the state's coordinates in the
eigenbasis and the functional's row against it are constant across the search:
y = V^-1 x and w = c^T V are formed once and every trial after that is a
diagonal scaling and a dot, O(n) against the O(n^2) of propagating the state and
then taking the functional of it. On the CPU that is worth about 1 %, because the
loop is interpreter bound rather than matvec bound: a 5.7x larger state costs
only 21 % more time, so the flops the reformulation removes were never what the
run was spending. It is the whole inner cost of the batched kernel of §3.3
instead, where there is no interpreter.

The bracket a functional standing on its own zero needs is noise limited at the
bottom. Its value at a small s is reconstructed from terms of the size of the
state, so the cancellation that leaves it near zero floors its relative accuracy,
and below the s at which the true value falls under that floor a search can enter
spuriously and report a crossing there rather than none at all. That costs
nothing in the case the bracket exists for, where the state part of the
functional is exactly zero because a commutation pinned i_p to it.

Both ends of the sub-step are exact: Φ(0) = I and Γ(0) = 0 are returned as such
rather than reconstructed, because the event locator brackets a functional
against the value it started from and a switching instant pins that value to
zero. A functional standing on that zero and leaving it in the direction the new
conduction state admits is not crossing, though: the crossing due is the one it
comes back to, so the locator brackets past the departure. Reporting the instant
it is standing on returns a zero-length step, and the run then loops on it.

Which devices conduct is a complementarity problem, not a schedule. Both bridge
polarities present the same network to the tank, so only three linear circuits
exist: IGBT conducting, diode conducting, and the blocked bridge, where nothing
is forward biased and i_p is pinned to zero with the tank charge frozen. The
blocked state drops the primary row and column of L, leaving the modes ringing on
their own l_m. Leaving it is a two-candidate admissibility test: a polarity is
taken when the loop equation it implies gives a di_p/dt of that same sign, so the
diode dead zone at |v_loop| < n_dev V0 and the reverse conduction driven by the
modes' induced EMF both fall out rather than being cased on.

Nonlinear branches (saturating Vce, corona) enter as current injections
evaluated from x_n with their own small explicit ODE, and the input column
u[1] carries any load the caller supplies. The streamer is not one of them.
Its R_s C_s is 0.7 µs at a metre but 0.3 ns at the length where the branch first
matters, so a held injection would be unstable exactly where a channel starts,
and the damping it applies to the modes would depend on h — which is the very
quantity a spark-length fit reads. It is one more row of the state space
instead, and C_s, which moves on the bang timescale rather than the RF one, is
quantised geometrically: the propagators are rebuilt when it has drifted 2 %, a
few hundred times in a bang against 10^4 steps, and quartering the quantisation
moves the settled length by 4e-4. Charge is what carries across a level change
while the channel grows, and voltage while it cools and takes the charge of the
recombined part away with it; both directions release energy, so a change can
never create any.

Slow inputs (QCW bus ramp, MIDI PRF schedule) are zero-order-held per step.

Justification: the circuit is linear except at switch instants and the top
node, so a matrix-exponential scheme is both cheaper and more accurate than
generic stiff ODE integration; it also removes the trapezoidal ringing SPICE
shows on hard switching. Diagonalising rather than tabulating keeps that
exactness at the event instants, where the tabulated scheme is only accurate
to h/2^J.

### 3.2a Overcurrent limiter

A burdened current transformer drives a diode bridge into a hold capacitor and
its bleed, and a comparator trips on the held voltage. The burden reflects into
the primary as its resistance over the turns ratio squared, far below the tank's
own, so the sense is an observer of i_p and not a state of the network: no
propagator changes and the current is untouched until the trip. The bridge
current is the Shockley law of two junctions in series with the burden, whose
closed form is a Wright omega function; the capacitor advances over each interval
by the midpoint rule on the current the integrator already has at both ends.

The held voltage lags the current by several cycles, because the diodes charge
the capacitor through the burden for only part of each half cycle. A current that
climbs through the setpoint therefore peaks above it, which a bare threshold on
i_p would miss.

A feedback pulse shorter than the gate delay is dropped, the later crossing
superseding the command the earlier one left pending. A driver that passed it would
part from this model where the beat envelope nears zero and the current reverses only
briefly; loaded by an arc the microBrute's does not.

A trip latches until the next burst. The bridge stops at the next negative-going
feedback crossing, after the gate delay, which is the clock edge of the usual
flip-flop synchroniser; within `blanking` of the burst start it stops at once, as
drivers do that hold the flip-flop's preset through the start of the burst. The
batched stepper carries the same sense and latch, with the Wright omega function
evaluated in the kernel.

### 3.2b Mains and rectifier

The bus reservoir of §3.2 is charged from a constant voltage. A coil on the wall charges it
through a rectifier from v = √2 V sin ωt, so current flows only near the crests, the bus rides
up and down between them, and the wall supplies more volt-amperes than watts.

`circuit.Mains` is the rms voltage, the frequency, one series resistance for the supply, variac
and rectifier, a diode drop, and whether the rectifier is a bridge or a doubler charging the two
halves of the bus on alternate half cycles. A mains cycle is thousands of RF cycles and a burst
is a small part of one, so the two are not stepped together. The settled burst of §3.4 is run on
a stiff bus at a few voltages; what it takes scales as the square of the voltage between them.
The reservoir is then marched over the mains samples, each step the exact exponential of the
capacitor against the source held over it, conducting where that would put charge in, with each
burst an energy taken at once at the voltage the bus then stands at. Real power is the mean of
v i, the rms current comes from the heat it leaves in the source resistance, and the power factor
is their ratio. `Machine.draw` returns these with the bus's least and greatest voltage.

The source is a resistance alone. A real supply's leakage inductance widens the conduction angle
and raises the power factor, so with it left out the volt-amperes here are an upper bound for a
given resistance.

### 3.3 GPU execution model

Two paths, same algorithm:

* Single design, full ladder (n ≈ 2N+8 ≈ 800): CuPy dense matvec per step;
  memory-bound, ~1 ms of coil time per second of GPU time at 300 kHz.
* Batch of B designs, modal model (n ≤ 32): one thread per design, with the
  design indexing the last axis of every packed array, so the threads of a warp
  read consecutive addresses of the same matrix element and every load
  coalesces. The per-design eigenbasis for S = 5 switch states is 2·S·n²
  complex64 = 80 KB — far over any shared-memory budget, so it stays in global
  memory and streams through L1/L2, with only the state vector and the S·n
  eigenvalues resident per design. B = 10^4 designs is then 0.8 GB of basis,
  which sets the practical batch size; wider sweeps are chunked. The
  tabulated-propagator alternative would need several times that and would not
  fit. B = 10^4 designs × 10 ms QCW burst ≈ 10 s on a mid-range GPU.

  An earlier draft put one warp on each design and one lane on each state row,
  reducing the matvec by warp shuffle, in order to coalesce those basis reads.
  Two things retired it. The event locator of §3.2 works in eigen coordinates,
  so the basis is touched twice per interval rather than once per bisection
  trial, and the traffic the warp layout existed to smooth is no longer the
  inner cost. And a design-major layout coalesces just as well with one thread
  per design, wastes no lanes on a state shorter than a warp, and needs no
  shuffle — which is what lets the CPU and CUDA paths compile from one source,
  so the CPU path validates the exact algorithm the GPU runs. With no GPU in CI
  that verifiability decides it.

  Complex data is carried as separate real and imaginary float arrays rather
  than a complex dtype. The same source then runs in float64 or float32 for the
  precision gate below, and asks neither compiler for complex support.

Thermal states use their own exact-exponential update between bursts, because
their time constants are 10^3–10^6 times the electrical ones. Per-burst energies
enter it as the mean power of each of a burst's sub-intervals rather than as one
impulse: §3.6 refines that, since a burst comparable with the fastest rung is not
resolved by a single one and the subdivision costs a propagation per window.

Elliptic integrals, potential coefficients, event stepping and DBM growth are
written as scalar and flat-array functions compiled by `numba.njit` for the CPU
and `numba.cuda.jit` for the GPU from one source; dense linear algebra
(Cholesky, eigen-solve, matvec) goes through an array-namespace handle `xp`
bound to NumPy/SciPy or CuPy. The two mechanisms are deliberately separate:
Numba's CPU and CUDA targets do not share a namespace, so kernels are
dispatched per backend and only the library-level linear algebra is
namespace-generic.

gateburner supplies the build, because device code cannot call an `@njit`
dispatcher. `gateburner.kernels.source` compiles a function for the CPU where it
stands and recompiles it for CUDA with every source it calls resolved to that one's
device build. `backend.context` launches the batched stepper at the precision it was
packed in. Its clock, totals, final state and channel length stay in double, as named in the
kernel's `wide` arguments. Sources take `nextafter`, `fmin` and `fmax` from
gateburner, since no one spelling types on both targets.

The batched stepper carries the scalar channel of §3.4. The channel's capacitance is
already quantised into levels, and a level moves one row of the state matrix, so
packing diagonalises every switch state at every level up to a reach and the
kernel only changes which set it indexes. A run whose spark passes the reach is
refused. Left unstated, the reach is the longest any of the designs can grow: the channel's
equilibrium length at `Machine.voltage_ceiling`. A bridge of gain g on a bus V puts in at most
gV|i_p|, and the primary current holds at least ½ L_s i_p² with L_s the primary's leakage
inductance, so a burst of on time T from rest stores under (gVT)²/2L_s; all of it on the modal
capacitances in phase is √(2E Σ 1/c_m) at the top. The bound holds for one burst from rest and
is several times what a coil reaches, which costs levels and never a refused run.

The basis is therefore larger by the level count, which is logarithmic in the
reach over the immaterial length and inverse in the level tolerance: hundreds of
levels, so an arc batch is chunked to far fewer designs than the figure above.

A recorded run returns each design's samples as the `Result` the reference stepper
makes, so the ledger of §3.5 and the thermal cycle of §3.6 read either. The batch is
stepped once to count the samples and again to keep them, which sizes the tape exactly.
`thermal.equilibria` settles many designs this way and shares its passes with
`equilibrium`.

Precision: float64 for matrix assembly, inversion and eigen-solve; float32
optional for stepping, gated by a conservation-of-energy check on a lossless test
circuit. P conditioning is benign — cond(P) grows linearly at about 3.3 per ring,
reaching only 1.4e3 at N = 400 — so Cholesky retains twelve digits. The real
failure mode is geometric: P loses positive definiteness when rings overlap
(conductor radius above the ring spacing), which surfaces as a Cholesky error
rather than silent error.

### 3.4 Breakout and streamer length dynamics

The surface field is linear in the state the integrator already carries, so no
part of the MoM is re-entered per step. Ring potentials are the modal shapes
scaled by the modal top-node voltages, ring charges are the potential solve
applied to those, and Gauss at a conductor turns charge into field; the chain
collapses to one (electrode rings x modes) matrix built once per design, against
which Peek's threshold is evaluated per ring at its own component's curvature.
The breakout point is a sphere on the end of a stalk, tied to the top node with
the top load; the stalk carries far less field than the tip and is left out.

That field needs one correction. A sphere's polar band is a disc rather than a
ring -- its radius is half its width at every section count -- so the ring model
puts 10.6 % too little charge on it, and refining the sphere only makes a smaller
cap of the same shape. An isolated sphere's field is uniform and known, so the
sphere's own solve calibrates the error, which is local: applied to a breakout
point mounted over a coil the corrected coarse pole field lands within 0.02 % of
the refined solution, against 10.6 % low without it. A toroid's bands are all
slender and need nothing.

Per bang: a channel starts when the electrode surface field reaches the Peek
threshold, and once one exists its own tip carries the field, so growth then
continues on the top voltage alone. ℓ grows at a rate proportional to the excess
of that voltage over the gradient E ℓ the channel needs to sustain itself, and
decays with a channel-cooling time constant, so the PRF dependence is what the
duty cycle leaves rather than a parameter of its own. Both regimes of (|v| − Eℓ)+
are linear, so a step is one exponential rather than a sub-stepped integration.
The load is R_s + C_s(ℓ) on the top node (§3.4a), carried as a state of the
piecewise-linear system rather than as an injection, for the reasons in §3.2.
Phase 6 replaces the ℓ scalar with the DBM tree and derives C_s from segment
charges.

### 3.4a Phase-3 residuals, and what the published data does and does not pin

No coiler source states a spark-length law. Freau's 1.7 in/√P [16] is a
spark-gap result, and it appears in JavaTC's documentation in that context;
Ward's design guide [12] and Kaizer's [14] carry no spark-length formula at all.
What the builders do publish is coils: input power and measured spark length
together, from which k = L/√P is 1.2 to 2.1 in/√W across the DRSSTCs that
publish both [12], [13], [14], with two systematic caveats. Ward's figures are
wattmeter readings at the outlet, on a coil he separately measured at 0.64 power
factor, while Kaizer's and Slawinski's are V·I products, so part of the spread is
watts against VA. And the small coils saturate against their own winding length:
Ward puts racing sparks at about three times it, and the coils furthest below the
band are the ones nearest that limit.

Within one coil the law is steeper than √P. Ward's DRSSTC-0.5 table [12], the one
published set that varies power at fixed geometry over a useful range, runs
0.254 m at 33 W to 0.457 m at 180 W: an exponent of 0.341, with k falling 1.74 to
1.34. This model's sweep of the example machine predicts 0.271, and its own k
falls 2.28 to 1.38 over 180 W to 1.6 kW. The points from 450 W up lie inside the
published band, the one at 270 W on its upper edge and the one at 180 W a tenth
above it, so the model's sparks are on the long side at low power. Nothing
in the length dynamics puts that exponent there: it comes out of the circuit,
where the channel's own loading holds the top voltage back as the bus rises.

The two constants §3.4 nominates as the fitted ones are not the ones that matter.
A DRSSTC bang is long enough for the channel to reach the length its top voltage
sustains, so the model is ceiling limited at V/E: raising the growth gain 7.5x
moves the settled length by 9 %, quadrupling the cooling time moves it by 4 %,
and a least-squares fit against the band pushes both to their bounds without
improving the residual. Both are therefore set at their physical scales — the
gain at a channel velocity of 2.8e5 m/s at 700 kV, inside the published leader
range, the cooling time at the channel's own 0.5 ms — and the constant that sets
the answer is the sustaining gradient, which is not fitted. At the 5 kV/cm of a
cold positive streamer the model falls below the published band; at the 1.5 to 3 kV/cm coilers measure across long Tesla sparks, whose
channels are thermalised leaders rather than cold streamers, it lands in the
band. 2 kV/cm is the value used.

One double count is known and left standing: R_s is the channel's own
resistance, so i R_s already accounts for part of the gradient along it and the
E ℓ term accounts for it again. At the operating point i R_s is about a quarter of
the top voltage. Phase 6 removes the question by growing the channel geometrically
instead.

The load itself is the least certain input. What is published, as a series pair:

| Source | Basis | R, kΩ | C, pF/m |
|---|---|---|---|
| Fritz [8] | a rule of thumb, no measurement given | 220 | 3.3 |
| Ward [29], short bursts, 40 in | a circuit model matched to measured primary current, secondary current and top voltage | 50 | 4.9 |
| Ward [29], QCW, 6 ft, the same coil | as above | 20 | 9.8 |
| Loneoceans [30], a wire in place of the arc | measured detuning, on three coils | | 4.6–6.7 |
| "Uspring" [31], 2.5 ft | inferred from coil currents at the end of a 200 µs burst | 64 | 17–20 |
| "Uspring" [29], 80 cm | current measured at the breakout, at the peak of a 600 µs burst | 28 | 34 |

The default is Ward's short-burst pair, taken together: it is fitted to measurements
of a coil, its capacitance agrees with the wires, and its bursts are the kind the
model is used for. The spread of the table is real, since the load grows as a burst
goes on, and a pair of constants cannot follow it. These are forum and builders'
pages, one coil each, without stated uncertainty. [spark_load.md](spark_load.md)
simulates the load from air discharge constants and compares it with them.

### 3.4b Filament electrostatics of the discharge tree

The channel is a set of straight segments, each carrying its total charge spread
uniformly along it, so its potential is the closed form
ln((R1 + R2 + L)/(R1 + R2 − L)) / (4 π ε0 L) in the distances to the two
endpoints. The symmetric form is used rather than the projection form because
nothing in it cancels away from the wire. The singular diagonal is the same
expression on the wire surface at the segment midpoint, where R1 = R2;
rationalising its denominator gives the algebraically identical
2 ln((√(L² + 4 r_w²) + L) / (2 r_w)) / (4 π ε0 L), which holds full precision at
any aspect ratio where the difference form loses ten digits at r_w/L = 1e−5, and
which tends to 2 ln(L/r_w) with no special case. Ground is the image segment of
opposite charge, exactly as it is the image ring for the rings.

The tree and the electrode share one potential coefficient matrix ordered
[rings, segments]. The ring-ring block is §3.1's own, unchanged; the
segment-segment block is the filament kernel point matched at segment midpoints;
and the ring-segment block needs nothing new, because the ring potential is
axisymmetric and depends on a three-dimensional field point only through
(hypot(x, y), z). The Green's function is reciprocal, so one triangle and one
off-diagonal block are evaluated and the rest is their transpose, which leaves
the matrix symmetric and Cholesky-solvable like the ring matrix alone.

Holding every ring and every segment at unit potential — the tree is an
equipotential for the electrostatic problem, the drop along it being the
reduction below — the total charge is the loaded system's capacitance, and the
channel's contribution is what it adds, C(rings + tree) − C(rings). That is what
replaces a per-unit-length constant that knows nothing about the electrode the
channel hangs off; a 1 m channel on the example toroid comes out at twice Fritz's
1 pF/ft.

The resistance comes from the same charges rather than from a lumped 220 kΩ.
Segment k has R_k = ρ L_k / A over the channel cross section and carries the
charging current of everything at and below it, so the series resistance
dissipating that distribution's power is Σ_k R_k (q_k/Q)². The subtree charges
q_k need no path walk and no ancestor matrix: growth appends nodes, so every
parent has a lower index than its child and one reverse scatter-add over
segments accumulates every subtree sum in O(n).

### 3.4c Dielectric breakdown growth of the tree

The tree is grown rather than prescribed, by the Niemeyer-Pietronero-Wiesmann
model [18] solved the way [19] does it. Electrode and channel are one conductor
set at unit potential, so §3.4b's mixed solve already carries every source
charge and the potential anywhere else is their superposition: there is no
lattice, and no grid Laplace solve per step, which is the whole reason the
filament operator exists. Each node offers candidate sites one step h away along
a Fibonacci spiral over a forward cone about its own segment direction — the
compact deterministic quasi-uniform set, containing the axis itself so that a
channel under a dominant field goes straight on rather than zig-zagging between
two tied neighbours — and the root uses the seed direction. One dense
matrix-vector product of the candidate-to-source coefficients against the charge
vector gives the potential at every candidate at once.

Three rejections define what a site may be. Below the ground plane or inside the
electrode is geometry. Within one step of an existing node is the off-lattice
form of a lattice site being occupied once, and it is not optional: with the
channel radius as the exclusion instead, a cluster packs fifty times denser than
its own step and no dimension it produces means anything. A channel core may not
cross the grounded plane either, where its own image would cancel its self term.
The mean field driving a step is (V − φ)/h at unit channel potential, and a
candidate below the critical propagation field cannot break down: that is what
terminates growth, and it is the geometric replacement for §3.4a's E ℓ
sustaining gradient. Among the admissible, probability goes as field^η, with η
[18]'s own exponent and not fitted; the weights are formed relative to the
largest field, which is the same distribution and does not overflow at large η.

The incremental factor is what makes the model usable. Refactorising the
(rings + segments) system each step is O(n³) per step and O(n⁴) over a growth,
which is unusable at any interesting size. Growth appends, so a segment appends
a row and column at the end of the matrix and no permutation is needed: bordering
[[P, b], [bᵀ, d]] leaves the old Cholesky factor untouched, and the new row is
one triangular solve L c = b and one square root √(d − c·c). That is O(n²) per
step, O(n³) over the growth, and BLAS-2 throughout, with the factor living in a
buffer sized for the whole growth so that no append reallocates. It is exact,
not approximate, and §5 checks it against a dense `scipy.linalg.cholesky` of the
assembled matrix at several points through a growth: the assembly's point
matching is not reciprocal, so the border is taken with the field at the
lower-indexed midpoint exactly as the dense assembly takes it. The candidate pool
is maintained the same way, one new column of coefficients per segment and one
block of rows per node, so no coefficient is recomputed and no pool rebuilt; a
step costs O(n) kernel evaluations against the O(n²) of the factor. Where two
channels would interpenetrate the bordered matrix comes out indefinite, which is
the exact statement that the model cannot carry that segment, so the candidate is
dropped and another drawn rather than screened by a geometric threshold.

This estimator does not resolve D against published values at sizes reachable in
a test budget, and that is stated rather than worked around. Measured by
R_g ~ N^(1/D) over one cluster's own growth, the reading in space rises with the
cluster: η = 0 goes 3.20, 3.63, 3.70 over 300, 600 and 800 segments and η = 1
goes 2.74, 2.98, 3.02, all three seeds each. Both sit at or above the embedding
dimension, which is impossible asymptotically, so the absolute number is a
finite-size reading and not a dimension.

Three candidate calibrations were tried against that and none holds. The η = 0
limit is not one: its reading moves with N as fast as anything it would correct,
so the implied factor is 0.94 at 300 segments and 0.81 at 800, and any η = 1
value derived through it moves with it. It is not a calibration in principle
either — `Growth.cone` is a forward hemisphere about each node's own direction,
which is a forward-biased branching tree and not isotropic Eden growth, and
nothing forces its dimension to the embedding dimension. Opening the cone to the
full sphere, which is genuinely isotropic, does not rescue it: η = 0 then reads
3.39, 3.63, 3.62 over the same sizes, no nearer 3 and no better converged. And
the planar restriction cannot discriminate η at all: over six seeds at 600
segments η = 0 reads 2.234 ± 0.142 and η = 1 reads 2.262 ± 0.147, indistinguishable
and in the wrong order, so nothing about [18]'s 1.75 can be said either way from
it. The planar mode is kept because the needle limit is measured in it.

What survives is the ordering [18] pins, and §5 checks that and nothing more:
in space D falls with η, 3.12 > 2.45 > 1.73 over η = 0, 3 and 6 at 300 segments
and five seeds each, a separation of five to six standard errors that holds at
every size measured and widens with N. Branching count does not carry the
ordering — the fork fraction is 0.29, 0.28, 0.24 across those same η, inside its
own spread — so it is not claimed. The other end is sharp: at large η growth
collapses to one channel, a fork per thirty segments and D → 1.08. Resolving the
absolute dimension needs clusters an order of magnitude larger than a 60 s test,
and is an open residual of the same kind as §3.4a's.

### 3.4d The grown tree as a channel model on the solver

The stepper asked the streamer for a level, a capacitance and a length, and took
its resistance from a constant beside them. It now asks a channel model for the
same things about a state it does not own: `initial` makes the state, `advance`
carries it over one interval, `level` quantises it, `capacitance_at` and
`resistance_at` size the branch of that level, and `extent` is the scalar spark
length the result records. The scalar model answers all six about a float and
its own constants -- `resistance_at` returns one resistance at any level -- so a
run driven by it is bit for bit the run it was before, which §5 pins against the
model's own methods rather than against recorded numbers. What the branch was
built at is now recorded per sample beside its capacitance, since a grown
channel's resistance moves with it.

Growth is clocked rather than stepped. The DBM adds one segment per step and the
circuit advances in time, so a segment of length h takes h / v at the leader
velocity v; §3.4a already fixes that scale, its channel velocity of 2.8e5 m/s at
700 kV, which is the growth gain 0.4 m/s per volt the scalar model carries and
not a new constant. The fractional segment left over is carried between circuit
steps, so the mean rate is the velocity rather than the velocity quantised down
to whole segments per step; a step that stalls is field limited rather than clock
limited, and drops the remainder instead of spending it on the step after.

The resistive drop is what this buys. §3.4a's double count -- a lumped resistance
carrying part of the channel gradient that the E ℓ term charges again -- is
retired by there being no E ℓ term: growth stops where the tip field falls below
the critical propagation field, and for that to bite mid-burst the tip potential
has to fall along the channel. Node k sits at V − i R_path(k), with R_path the
root-to-node resistance of every node at once, one forward prefix pass over
segments in the order growth appends them, the exact mirror of the reverse pass
`subtree_charges` uses and O(n) like it: no path is walked and no ancestor matrix
is formed. The segment sources sit at the mean of their own two endpoints, the
point their charge is matched at, so §3.4b's mixed solve carries the drop as well
as the geometry, and the field the growth rule compares against the critical one
is in V/m rather than per unit channel potential. The per-metre resistance is
Fritz's own 220 kΩ read as the gradient it always was, ρ = π r² × 220 kΩ/m at
the channel radius, so the model reuses his number instead of fitting one.

Cooling prunes. Growth appends, so the youngest segments are the highest indices
and the decay drops a suffix: the reach the channel stays hot enough to hold is
refreshed to the extent by every tip and decays with the channel's own cooling
time, and the tree keeps the longest prefix whose extent is within half a growth
step of it. That is O(n) with no rebuild -- the bordered factor truncates, the
candidate pool drops the sites of nodes that no longer exist and the columns of
segments that no longer exist -- and every parent still precedes its child, so
the survivor is a `Tree` and the prefix it grew through is the prefix it decays
back through, level for level, which is why the stage cache is revisited rather
than rebuilt.

Two constructions the moving resistance forces. The floor is one. The scalar
model holds the branch while omega R C sits below a fraction of its own 1 / R,
and with R fixed that is a statement about the capacitance alone, which is why it
can be written as a length; here R is the tree's, so the floor is taken against
the branch actually built, omega R_eq(tree) C(tree) against the same fraction,
and the capacitance ladder above it keeps its geometric origin because a level
still has to determine the branch. Against a nominal resistance instead the
example channel's first segment is released into a material branch at an
admittance of 5.3e-4, half the floor it was meant to clear. The other is the
ledger's channel term, in §3.5.

The series resistance does not rise monotonically with the tree. Lengthening a
chain raises it and branching lowers it, the parallel paths dividing the charging
current between them; that is a thing a lumped 220 kΩ cannot say and a channel
grown geometrically says by construction, so §5 checks the rise along a chain and
claims it nowhere else.

What remains open is size. A bang reachable inside a test budget grows tens of
segments rather than the few hundred of a real one: the cost is the circuit's,
256 steps per cycle against one segment per h / v, and a coupled bang costs what
the scalar one costs to within a quarter either way, the tree's growth being paid
for by the stages it does not have to build.

### 3.4e Phase-6 residuals, and what the grown channel changes

§3.4a's measurement, repeated with the tree in place of the scalar length. Over
the same three bus points on the same example machine the grown channel settles
at 0.45, 0.52 and 0.58 m for 207 W, 570 W and 1.23 kW -- k = 1.23, 0.85 and
0.65 in/√W, against the published 1.2 to 2.1 [12], [13], [14] and against the
scalar model's own 2.28, 1.91 and 1.53 at the same buses. Only the lowest-power
point is inside the band, and the seed does not explain the distance to it: over
three seeds the three points read 1.23-1.34, 0.75-0.97 and 0.57-0.65. The
within-coil exponent is 0.00 to 0.14 over those seeds against Ward's 0.341 and
the scalar model's 0.271. The grown channel reproduces the published data worse
than the scalar one on both counts, so the scalar model stays the default;
both remain usable and swept alike, `Machine.streamer` and `Machine.channel`
through one `batch.spark`.

What is wrong is the shape, not the load, the clock or the gradient. The
cluster's own path length is 5.3 to 9.5 m where its extent is 0.43 to 0.55: at
[18]'s η = 1 over `Growth.cone`'s forward hemisphere the channel reaches 6 to
8 % of the length of the wire it is made of, forking 31 to 51 times in 106 to
189 segments, and §3.4c's estimator reads D = 2.8 to 3.6 on it, the same
finite-size reading §3.4c leaves unresolved. That is also what flattens the law.
The growth clock makes the segment count linear in the drive, N = v V t / h, so
N goes as √P at a fixed burst length, and the reach of a cluster of N segments
goes as N^(1/D); the within-coil exponent is therefore 0.5/D, which is 0.14 to
0.18 at the dimension these clusters read and would be Ward's 0.341 only at
D ≈ 1.5. The measured exponents scatter 0.00 to 0.27 about it across seeds and
growth steps.

The extent is not converged in the growth step either, and the step is a
discretisation rather than a constant of the physics: at identical physics k
falls 1.59, 1.23, 0.78 at the lowest power and 0.71, 0.65, 0.50 at the highest
as h goes 0.10, 0.05, 0.025 m, a tortuous cluster of a given path length being
shorter the finer it is resolved. That is not a tolerance to be refined away:
N goes as 1/h at a fixed drive and reach as h N^(1/D), so the reach goes as
h^(1 − 1/D) and falls to nothing as the step does. The model has no continuum
limit in h, and there is no h at which the sweep sits in the band.

Two things move it, neither a calibration. η is not one of them: at η = 6 the
coupled cluster is still 11 to 15 % straight and still forks 21 to 33 times, and
k only reaches 1.59, 1.13 and 0.74. The cone is: restricted to 0.5 rad, a leader
that cannot turn sharply, growth is a needle -- D = 1.01 to 1.08, no forks at
all, 77 to 92 % straight -- and it reaches 1.03 to 1.14 m for k = 2.82, 2.01 and
1.35, straddling the band. It lands there for the scalar model's own reason: an
unbranched channel stops where its tip field falls below the critical
propagation field, which is §3.4a's V/E ceiling read at the tip rather than
along the whole channel, and its three lengths sit within a fifth of it. Nothing
in the published data discriminates between the two shapes: coilers publish a
length and a power, never a tortuosity, so no source distinguishes a 1.2 m
leader from the 9 m of channel a D = 3 cluster spends reaching 0.5 m.

§3.4a's double count is removed in principle and not in practice. There is no
E ℓ term in the grown model at all -- the gradient enters once, as the field a
candidate has to be crossed at, and the resistance is the tree's own path
resistance rather than a lumped 220 kΩ beside it -- but the double count was not
what was holding the scalar model's agreement together. Removing it costs a
factor of two in spark length and the whole of the power law, because the length
the scalar model reports is a leader's and the length the grown model reports is
a fractal cluster's reach. The residual §3.4a leaves standing, that the
sustaining gradient which lands in the band is below the cold-streamer value, is
not settled here; it is exchanged for §3.4c's open question about the absolute
dimension, which now has a second measurement riding on it.

The between-burst map is the model's own. The gap is one undriven `advance` of
the state the run leaves, which for the scalar model is the analytic decay of
the length ODE it always was and for the tree is §3.4d's cooling prune, so what
carries over between the bursts of a cycle is a tree rather than a number; the
iteration stops on `resolution`, the seed length a burst cannot tell from none,
which is the immaterial length for one model and one growth step for the other.
§3.6's settled cycle carries its channel over the same way, by the same call.

Cost decides what can be checked rather than the physics. An operating point is
two bursts, the burst and the one seeded by what the gap leaves of it, and the
points of a sweep are independent, so the sweep is three worker processes of
`batch.sweep` over `driver.bus`: 5.9 s wall and 16.8 s CPU for the three points,
against 7.0 s and 20.1 s for the same sweep driven by the scalar model, and
11.2 s and 22.4 s at h = 0.025 m with the segment cap raised to 2048. The grown
channel is not what makes a bang expensive, and §3.4d's size residual is smaller
than it looked on a test-sized burst: the example machine's own 150 µs bang
reaches 106 to 189 segments over the three bus points at h = 0.05 m, and 462 of
a 512-segment buffer at h = 0.02, so the hundreds of segments a real bang
carries are reachable at a growth step of a few centimetres.

### 3.4f A channel whose conductance is a state

§3.4a's table is one coil loading its spark with 50 kΩ in a short burst and
20 kΩ in a long one, which a constant cannot follow. `discharge.ArcChannel` is
a second scalar model on §3.4d's interface whose conductance g is a state of
the first-order arc law, Mayr's [32] in the form Kizilcay and Pniok [33] and
Johns, Aggarwal and Song [34] give it for a long arc in air:

    dg/dt = (G - g) / τ,    G = |i| / (u(I) ℓ),    u = u₁ I^-n,    τ = β I^α / ℓ

with i the channel current, I its peak over the cycle and ℓ the length. G is
the conductance a steady arc settles at, so u is its stationary gradient. The
branch is rebuilt at R = 1/g as g moves through levels geometric in the same
tolerance as the capacitance's, a stage being one level of each. The length
law is §3.4's with the sustaining gradient replaced by the drop the conductance
itself gives, |i| / (g ℓ), which removes §3.4a's double count: the channel's
resistance is the only account of the gradient along it. With τ → 0 and n = 0
the drop is u₁ and the length is the scalar model's exactly.

The update holds the current over an interval, where the law is linear in g and
a step is one exponential. I is not tracked across zero crossings, which a
branch that is rebuilt as it heats can chatter through: the branch's capacitor
integrates its current, so at the driven frequency its voltage is the current's
quadrature and I² = i² + (ω C v_C)² at every sample. A conductance floor of a
thousandth of the branch's own susceptance stands in for the residual
ionisation a cold channel starts from; a burst does not depend on it, on the
tolerance or on the step, to five parts in a thousand.

The constants are not fitted here. The defaults are [34]'s secondary arc,
u = 75 I^-0.4 V/cm for 1 to 55 A peak and τ = 2.51e-3 I^1.4 / ℓ seconds with ℓ
in centimetres, in SI u₁ = 7.5e3 V/m and β = 2.51e-5 s·m. [34] itself was not
obtainable: both are taken from [35] and from a review [36] that prints β as
2.51e-3 in its nomenclature and 2.51e-5 in a later table, the same number per
centimetre and per metre, so β is unverified against its primary source. Per
centimetre it gives 0.4 ms at 20 A over 4 m, and read per metre 40 ms, longer
than the half cycle the law is used within. [33]'s own form, u = u₀ + r₀|i| with
0.9 kV/m and 40 mΩ/m and τ = 0.25 ms (ℓ / 0.2 m)^-0.4, was read from its
author's later paper [37] and is a different stationary law, not built.

These laws were fitted to 50 Hz arcs of amperes to kiloamperes and metres, and
are used here at 100 kHz and up, around an ampere. Two things follow on the
example machine. The time constant is tens of microseconds, a few cycles, so the
conductance follows the burst envelope and carries no memory from one burst to
the next. And the stationary gradient is 3 to 6 kV/m, forty times below the
2 kV/cm §3.4a takes from measured Tesla sparks, so the channel is no longer
ceiling limited at V/E and its length is set by the growth gain and cooling
time that §3.4a found did not matter: on their defaults the 150 µs burst grows
3.9 m where the scalar model gives 1.2 m and the coil publishes about that. The
length constants would have to be refitted for this model, which
`calibration.fit` does for any model carrying them, and has not been.

Against §3.4a's table the resistance falls the right way and lands low. At the
end of the 150 µs burst the median over the cycle is 20 kΩ at 2.5 A, and with
the burst stretched to 600 µs it is 9 kΩ at 6.3 A, where Ward's fits are 50 and
20 kΩ: the same constants give the long burst the lighter load, by a similar
factor, since u falls with current, and both sit a factor of two to three
below. Per metre the model is 5 kΩ/m against the table's 20 to 80. The scalar
model stays the default, and the batched stepper carries it alone.

### 3.5 Loss extraction

Conduction loss is already in the state space and comes back out of it by
subtraction. The primary loop resistance of a bridge state is tank.resistance
plus n_dev r of the device conducting in it, and tank.resistance is itself the
rest of the loop plus the tank capacitor's ESR, DF/(omega C) at the driven
resonance, so the device differential, the capacitor and the loop separate
analytically instead of being re-derived; the modal rows split the same way into
the winding resistance and the series equivalent tan d/(omega c_m) of the
former's dielectric conductance, tan d the material's times §3.5b's share. The constant part of the device drop is the
input column u[0] the run already recorded, so n_dev v0 |i_p| needs nothing
either. Every weight is a function of the recorded bridge state alone, which
makes the ledger a post-pass over a Result: IGBT and diode conduction, primary
loop, tank ESR, per-mode winding, former dielectric and streamer channel, whose
total is Result.dissipation to rounding -- the quantity the burst energy balance
of §5 already validates.

One term of that ledger is not a trapezoid. The channel is a series R-C branch
whose R C falls below the step while the channel is short -- a grown channel's
resistance falls with its own length where a lumped constant does not -- so the
relaxation that follows a change of branch is faster than a step, and a
trapezoid of its power over-counts that relaxation by 2 dt / R C, which at a
level change is the whole of the energy: on a driven tree channel it leaves 2.0 %
of the bus energy unaccounted, falling only first order with the step. The branch
is one first-order state, so its interval is integrated in closed form instead --
exactly for its own dynamics, with the top voltage linear across the interval as
every other weight in the ledger is held across it -- which is O(1) per interval
and needs nothing a run does not already record. The residual it leaves is 2.7e-5
on that run, and second order. The correction is not confined to the grown
channel: it moves the length model's own dissipation by 2.1e-4 relative and cuts
its energy residual threefold, so a run's ledger is deliberately not the number
it was, where every series, every other observable and the final state are.

Switching energy is not separable that way because it is not in there at all.
The piecewise-linear state space carries no transition dynamics, so a
commutation costs nothing in it, and adding a switching term to that balance
would open the ledger rather than close it. It is attributed afterwards, at the
instants the event stepper resolved exactly, and reported beside the total
rather than inside it. E_on, E_off and E_rr are low-order polynomials in current
with a linear junction-temperature coefficient, scaled against the datasheet's
test voltage by (V/V_test)^Kv: the app-note form of [20] and [21]. At Kv = 1,
the default, that is the closed form of a linear voltage/current transition
overlap; [20] quotes 1.3 to 1.4 for an IGBT and about 0.6 for a diode's E_rr,
so the exponent is a parameter of the fit rather than fixed.

The bridge polarity is what the attribution reads. A change of conducting kind
at one polarity is the handover between IGBTs and the diodes gated across them,
which happens at the current zero those IGBTs already stand at and costs
nothing. A change of polarity is the hard commutation: the IGBT leaving
conduction turns off the current it was carrying, and the one entering takes the
current off the opposite leg's diodes against the whole bus and recovers them.
Every device in series with the tank commutates together, two in a full bridge
and one in a half, and each blocks the bus itself, so the swing gain does not
enter. Under ZCS both fall on the current zero and cost nothing; a phase lead
turns off into current and turns on soft, and a gate delay does the reverse,
which is the asymmetry that kills the IGBTs of a lagging DRSSTC.

Junction temperature is an argument with a default, not a state of the run. The
default applies each fit at its own test temperature, extrapolating nothing; §3.6
carries the networks that produce a real one and passes it back in. It is one
temperature for every fit, the junction the outer loop tracks, so a diode
recovering at its own junction is evaluated at the IGBT's.

### 3.5a The primary loop from its geometry

`tank.resistance` was a number the user supplied. `losses.primary_resistance` computes the
winding's own share at a frequency, and a tank given no resistance takes it, with its
leads' and its capacitor's ESR, at the secondary's first mode. An explicit value always wins.

Round conductor is §3.5's secondary treatment turn by turn: the isolated wire's skin ratio, and
the exact cylinder's eddy loss in the field the other turns put across it, that field taken
from the loops' closed form at the wire's centre. A turn's own curvature field is left out.

A flat strap has no such closed form, its current crowding to the edges of the band. Its
cross-section is cut into cells graded to an eighth of a skin depth at every face, each cell a
ring with its own DC resistance and its inductance to every other from §3.1; the cells of a
turn share its voltage and the turns share the current, and the loop's impedance is one complex
solve, the volume filament method of Weeks et al. [38]. Skin effect, edge crowding and the
turns' proximity all come out of that solve and none is a separate factor. Above the skin depth
a strap carries 1.2 to 1.7 times the loss of its perimeter a skin depth thick, more the
thinner it is.

`tank.leads` is the pair of round conductors to the primary: μ0 l acosh(D/d)/π of inductance,
added to `tank.wiring`, and a resistance by the same skin and proximity terms as a round turn's
with its partner's field 1/(2πD).

What this accounts for is the copper of the winding and its leads. Joints, the bridge's
busbars, the capacitor's own leads and anything coupled to the primary are not in it, and on
the DRSSTC 3 the winding comes to a third of the loop resistance its scope trace gives,
[drsstc3.md](drsstc3.md).

### 3.5b The former's share of the field

A former's loss tangent is its material's, and only the field inside the material is lost in
it. The share of a mode's electric energy that the former holds comes from the bound-charge
solve of §3.1 without a field integral. At fixed charge an increase of permittivity lowers the
stored energy by the energy density it acts on, dW = −½ ∫ dε E², so the energy inside the
dielectric is −ε_r ∂W/∂ε_r, a quadratic form of the ring charges on the derivative of P. That
derivative is one more solve against the matrix the polarisation already factors, since ε_r
enters only through λ = (ε_r − 1)/(ε_r + 1).

`former.loss_tangent` times that share is the loss tangent each mode's capacitance carries,
where it used to be applied whole. As ε_r goes to one the share goes to the field energy of
that volume of empty space, which is what a vanishing dielectric holds, and not to zero.

The bound-charge solve assumes free charge lies outside the dielectric. A winding laid directly
on its former sits on the boundary, where the band model's share moves by a tenth with the
band count; standing off by more than a turn pitch it is resolved. The enamel and any coating
on the wire are not modelled.

### 3.6 Thermal networks and junction temperature

The two forms of thermal impedance in circulation are one state space. A Cauer
ladder's rungs are physical nodes: capacitance i is node i's heat capacity and
resistance i carries heat to the next node, the last onto whatever the branch
stands on. A Foster chain's rungs are the fitted Zth a datasheet publishes: each
R parallel C carries the whole flow, so its states are temperature differences
and only their sum is a rise. Both assemble through one primitive -- a rung is an
edge between two terminals, adding g (e − f)(e − f)^T to G, Cauer between
successive nodes and Foster onto the reference -- which leaves
C dT/dt = −G T + S p as the only equation and a Foster-to-Cauer synthesis
unnecessary. A branch's terminal is one row vector doing double duty: it reads
the temperature at the top of the branch and, transposed, spreads a flow entering
there, so the injection matrix and the observation matrix are the same S and
reciprocity is structural rather than checked. Two dies over the case, sink and
ambient path of their own module is then a group of branches on a shared path,
and the coil and the tank capacitor are groups of one. An energy E into a port is
the state jump C^-1 S E, and the port temperature is ambient + S^T T.

Propagation is §3.2's machinery over intervals 10^3 to 10^6 times longer:
A = −C^-1 G is diagonalised once and evaluated at each interval a cycle needs. A
burst enters as the energy of each of its sub-intervals, held as a mean power
across the sub-interval rather than lumped at its start, which is the exact
solution for the power it stands for and the impulse in the limit. One impulse
per burst does not resolve a burst comparable with the fastest rung -- 150 µs
against a die's 0.7 ms -- and the subdivision removes that for one propagation
per window. The windows are cut at equal steps measured against the burst's own
end rather than the run's, so a boundary lands where the junction peaks instead
of the energy being averaged across it; that alignment is worth more than an
order of magnitude of window count. Their energies are §3.5's ledger evaluated on
the slices and not a second arithmetic: consecutive windows share their boundary
sample, so every interval closes in exactly one and every commutation is
attributed to exactly one, and the windows sum to the run. The default of 16 is
the smallest count whose settled peak is within 1e-4 of its own rise of the four
times finer one: it lands at 2.2e-5 where 8 misses at 1.3e-4, 4 at 1.9e-4 and one
impulse at 2.5e-3, and the whole subdivision costs 20 propagations of a 13-state
network.

A repeated interrupter cycle is an affine map T_end = Φ T_start + q, Φ the
product of its segment propagators, so the settled cycle is the fixed point
(I − Φ)^-1 q -- solved, not iterated to: the sink's own time constant is 10^4
cycles of the example machine, which is what iterating would have to run through.
The cycle mean falls out in closed form and needs no quadrature at all, since a
settled cycle returns the heat it stored, leaving G times the mean state equal to
S times the mean power: the mean is the DC state at the mean power. The peak is
what decides whether a die survives, and it is the ripple that puts it there --
the example settles at a 176 C mean junction with a 44 K swing across the
cycle, so its die peaks at 209 C on 144 W of the 264 W it dissipates.

Temperature re-enters the losses twice: each switching fit carries its own
coefficient, and the winding's resistivity sets R_dc and hence the modal Q, so
the network is rebuilt through `from_modes` off the eigen-solve the machine
already holds, for the cost of one resistance sweep. That makes an outer fixed
point around the closed-form one, one burst per pass at the last pass's junction
and winding temperature; the diode and the tank capacitor are outputs of it
rather than inputs. Its loop gain is not small -- at the example's lagging driver
a kelvin at the junction returns 0.38 of one, so plain iteration needs seven
passes to 1e-3 where the secant through the last two passes' residuals needs four
-- and a gain of one or more is thermal runaway, which has no fixed point at all
and is reported as unconverged rather than iterated over. A channel seeded from
the previous burst rides the same loop, which is §3.4's own fixed point.

What has no network is stated rather than hidden: the primary loop resistance is
busbar and the streamer channel is in the air, so neither enters one. No
published worked example of a junction-temperature calculation was reproducible
here -- [20], whose switching example §3.5 does reproduce, stops at total device
loss and publishes no Zth rungs -- so every check in §5 is analytic or
self-consistent, and none of it is fitted.

### 3.7 Spark acoustics

A spark channel is a heat release in air, and in linear acoustics that is a
volume source and nothing else. Heat at rate P into a gas of ratio gamma at
ambient p0 displaces V = (gamma - 1) E / (gamma p0) with E the integral of P --
the constant-pressure expansion of an ideal gas, (gamma - 1) / gamma of the heat
doing the work p0 dV and the rest raising the internal energy -- and a simple
source of volume V radiates p = rho0 Vddot(t - r/c) / (4 pi r). With
c^2 = gamma p0 / rho0 the two collapse to

    p(r, t) = (gamma - 1) Pdot(t - r/c) / (4 pi c^2 r)

so the radiated pressure is the time derivative of the channel dissipation §3.5
already carries, delayed by the propagation time and falling as 1/r. Ambient air
and the run's own `streamer_power` are the only inputs; there is no constant left
in it to fit.

The run is event-stepped, so the source is resampled onto the audio grid through
its own energy: each sample is the mean power over the interval it covers, taken
as the difference of the energy interpolated at the sample edges. That energy is
§3.5's own trapezoid, so the resampling creates no heat and loses none, and the
mean is a boxcar whose nulls sit at every multiple of the sample rate, which is
what keeps the carrier ripple at twice the resonant frequency -- ultrasound, and
absorbed within centimetres of the channel -- from folding into the band rather
than being decimated out of it. What survives is the burst envelope, which the
grid resolves. Pdot is then a centred difference of that, the composite stencil
(P_k+2 + 2 P_k+1 - 2 P_k-1 - P_k-2) / 8h, which deviates from the derivative by
5 h^2 P'''(t) / 12: local and second order, where a spectral derivative would
impose on a burst a periodicity it has not got.

A MIDI program is 10^4 bangs, so the placement of them is one scatter-add and not
a loop. The burst starts are the schedule's own edges that leave the gate enabled
-- the array §3.2 already synchronises on -- their offsets are rint(t * rate),
and the whole train is one `bincount` of the signature broadcast over every
offset at once. A fixed PRF then puts the spectrum exactly on the PRF comb and a
`Melody` puts each note span on its own, which is what §5 checks. Output is
normalised 16-bit mono PCM through the standard library's `wave`.

### 3.8 Two coils standing side by side

A pair of towers is not one axisymmetric problem, but at the separations one is
built at it is two: neither tower perturbs the other's own solve, so the pair is
the two single-coil solves of §3.1 plus one coupling term, taken at the top node
because that is where essentially all of a grounded quarter-wave resonator's
charge sits.

The top electrode reduces to a point charge at the charge-weighted centroid
height of its own unit-potential solve. Two such charges at separation s and
heights h_a, h_b have the mutual potential coefficient

    p12 = (1/sqrt(s^2 + (h_a - h_b)^2) - 1/sqrt(s^2 + (h_a + h_b)^2)) / 4 pi eps0

whose second term is the ground plane's image of the other electrode, screening
the coupling by s/2h where there is a plane and absent where there is not. That
is the leading order in electrode size over separation. It omits the electrodes'
own multipoles, second order in a/s against it, and it carries no inductive
coupling between the two windings at all: the near field of a grounded
quarter-wave resonator is dominantly electric at the top, and the windings'
mutual inductance is far weaker at these separations than the electrodes' mutual
capacitance.

P = [[1/c_a, p12], [p12, 1/c_b]] over the two coils' mode-1 top-referred modal
capacitances closes the network. C = P^-1 is the Maxwell capacitance matrix, its
off-diagonal the mutual capacitance -C[0,1], and with the modal inductances to
ground the pair's two resonances are diag(1/l_a, 1/l_b) v = omega^2 C v. Scaled
by diag(sqrt(l_a), sqrt(l_b)) that is a standard symmetric problem, whose
eigenvectors are orthonormal in the tower basis and so measure directly how much
of each mode sits on each tower, where the generalised solve's vectors are
normalised to unit modal energy instead.

Two numbers place a pair: the detune |f_a - f_b| over the mean of the two
isolated frequencies, and the coupling -C[0,1] / sqrt(C_00 C_11), which for
identical coils is the fractional mode splitting to leading order. The splitting
is the two-level sqrt(detune^2 + coupling^2), so the mixing angle turns on their
ratio alone: the modes delocalise over both towers once the coupling exceeds the
detune and localise one to a tower once it does not, which is the locking
criterion, and the participation ratio 1/sum(v^4) crosses 4/3 at that threshold.

The in-phase mode drives no current through the mutual capacitance, but it does
not sit at the isolated f0 either: two electrodes held at the same potential
screen one another, so the in-phase branch of C^-1 is c/(1 + c p12) rather than
c and the mode lifts above f0 by as much as the antiphase mode falls below it, to
first order. The lumped picture that holds each branch capacitance fixed misses
that screening; the two agree on the splitting, which is what a pair is tuned by.

A pair driven in antiphase bridges the sum of the two coils' reaches to ground,
those being the settled lengths of §3.4: the gap sees the sum of the two terminal
voltages, so each channel need only cover its own coil's reach.

Two driven towers in the time domain are the two machines' own state spaces of
§3.2 laid end to end, x = [x_a, x_b] and u = [u_a, u_b], with one branch between
them. The Maxwell matrix less the towers' own mode-1 capacitances,

    E = C - diag(c_a, c_b)

is what standing beside one another adds to the two top nodes: the mutual
capacitance -E_ab between them and a second-order rise in each own coefficient. It
draws i = E dV/dt from the top nodes, V the two top potentials, each the sum of
its tower's modal voltages. A top-node current forces every mode identically,
§3.2, so every modal row of either tower gains -i / c_m. That puts dV/dt on both
sides, and it is solved for once when the networks are joined:

    dV/dt = (I + S E)^-1 J,   S = diag(sum_m 1/c_m)

with J the rate each top would move at alone, the sum of its tower's modal rows.
What is left is explicit, and one constant matrix on the uncoupled pair's rates:

    dx/dt = (I + W K T) (A x + B u),   K = E (I + S E)^-1

with T summing each tower's modal voltages into V and W putting -1/c_m on those
rows, the same for every bridge state and touching no other row of either tower.
The stored energy gains (1/2) V^T E V, and a join is refused where diag(1/S) + E
is not positive definite, which is where that energy would be indefinite.

With one mode a tower S is 1/c and dV/dt = C^-1 i = P i, the P of this section
exactly: the cold pair rings at the split, and an identical pair moving together
is, tower for tower, a lone machine on its branch capacitance c/(1 -+ c p12).
With more, the higher modes meet the branch through the top node's own
driving-point impedance, which is what the modal equivalents are the series
Foster form of. Coupling charges instead, with sum_m c_m v_m read as the
top-node charge, agrees for one mode and fails beyond it: c_m is 1/v_top^2 at
unit modal energy and not the mode's electrode charge per volt, it grows without
bound as a mode's top voltage falls, and the modes with the least to do with the
top node would then carry the coupling.

Each tower keeps its own bridge, so the stack of §3.2 is five by five, one
propagator per pair of bridge states. The two drivers are independent state
machines over the one interval loop: an interval runs to the earliest of either
sequencer's next command, either interrupter's edge and either primary current's
zero, and comparator crossings are handed to their sequencers earliest first, so
a command that shortens the interval never precedes a crossing already taken. A
lone machine is the one-bridge case of the same loop. A start polarity signs a
driver's seed pulse and mirrors every command after it, the limiter's stop
included, which starts a pair in antiphase or in phase; unlike interrupters are
just the two drivers' own.

A blocked bridge's return to conduction is tested where an interval starts and
is not located inside one, and the limiter's sense advances by a rule of the
interval; both are so in a lone run. A pair's intervals are cut by either
tower's events, so a tower far from its neighbour repeats its lone run to
rounding while its bridge is driven and to the step through a ring-down that
re-enters conduction.

Each tower may carry a channel of §3.4 on its own top node: its own series R-C
branch to ground, length state, breakout margin and capacitance levels. The
branch is added to a tower before the towers are joined, because the current it
draws is part of the rate J its top would move at alone, and the branch between
the tops is solved against that. A stage of the pair is then one level per
tower, and since a pair has twenty-five bridge states and visits few of them at
any level, a stage's propagators are built as they are first stepped in. With
one mode an identical pair's channels are, tower for tower, the lone machine's
on its branch capacitance, to rounding. With more they are that to about a
hundredth at a coupling of a tenth: the branch is a capacitor on the top node
and forces every mode, where the lone machine with it folded into mode 1 leaves
the higher modes as they were. Far apart each tower grows the channel it grows
alone to first order in the step and not to rounding, a channel growing on the
top voltage held over an interval and a pair's intervals being cut by either
tower's events. A tower's breakout margin is its own electrode's and does not
see its neighbour.

Two channels that between them span the air gap are one arc. The lengths are
scalars and are taken to point at each other, so the channels join where they
sum to `Pair.gap` while the voltage between the tops exceeds what each channel's
gradient needs over its own share of that reach; towers in phase have no such
voltage and never join. The two branches to ground are then replaced by one
conductance between the top nodes, the two channels' resistances in series, so
the arc carries (V_a - V_b) / (R_a + R_b). It stays, whatever the voltage does,
until the lengths have cooled short of the gap, the lengths going on under
their own top voltages meanwhile, and the branches to ground then return
uncharged. What the channels' capacitances held at the join goes to the loss
ledger, as a cooling channel's does, and the arc's heat is the trapezoid of its
power over each interval, shared between the towers as its resistance is. Left
out are the joined channel's own capacitance to ground and the charge on it, any
gradient along the arc beyond its resistance, and where two channels actually
meet, which is geometry a length does not carry: a grown tree, §3.4d, never
joins. With the scalar model the arc is its two constant resistances.

## 4. Package layout

```
thirdlight/
  backend.py       array-namespace handle and kernel launch context
  geometry.py      coil, primary, top-load and ground descriptions; discretisation
  em/inductance.py ring mutual/self inductance kernels, L matrix
  em/capacitance.py ring-charge MoM, P/C matrices, surface field
  em/losses.py     AC resistance, ESR, dielectric loss
  secondary.py     ladder assembly, eigen-solve, modal reduction
  circuit/         bridge, tank, bus, diode/IGBT companion models, state-space builder
  control/         feedback CT, phase lead, comparator/delay, interrupter, MIDI, QCW ramp
  discharge/       breakout, Fritz load, length dynamics, arc law, filament tree, DBM growth
  thermal/         loss extraction; Foster and Cauer networks, junction temperature
  solver/          expm precompute, event stepping, CUDA and CPU kernels
  batch.py         design-space expansion, sweep runner, Optuna/scipy objective glue
  acoustics.py     thermoacoustic simple source, burst rendering, WAV output
  pair.py          two coils side by side: electrode coupling, coupled modes, the driven pair
  io/              YAML design schema round trip, xarray/parquet output
  viz/             waveform, mode-shape, field, streamer and 3-D channel plots
```

Backend selection: `THIRDLIGHT_BACKEND=cuda|cpu`, default auto.

Dependencies: numpy, scipy, numba, cupy-cuda12x (extra `[cuda]`), xarray,
pyyaml, matplotlib; optional optuna; dev: pytest, pytest-xdist, pytest-cov,
black, pylint; the ngspice executable for circuit cross-checks.

## 5. Validation suite

| Check | Reference | Tolerance |
|---|---|---|
| Single-ring and coaxial-loop inductance | closed form | 1e-10 rel |
| Segment self GMD | ln g = ln w - 3/2, `scipy.integrate.quad` of the double integral | 1e-12 abs |
| Rectangle self GMD | `scipy.integrate.dblquad` of ln g = <ln\|r - r'\|> over the section | Rosa 0.25 % low at worst, 0.18-0.21 % at t/w = 1, 1/2, 1/10 |
| Solenoid inductance | Wheeler, acmi published examples | 1 % |
| Isolated sphere and toroid capacitance | closed form; Kelvin image series for a sphere over a plane | 0.25/N, 1 % |
| Dielectric-coated sphere capacitance | closed form for a conducting sphere in a concentric shell | 1 %, dielectric operator alone below 1e-4 |
| Bound-charge field operator | Gauss's law: area-weighted column sums of F_bb are 1/(2 eps0) | 1e-12 rel |
| Solenoid f_res | Medhurst C_L via the eigen-solve | see §3.1a |
| Solenoid f_res | tssp measured air-cored coils [3] | f1 within 4 % rms, overtones within 2 % rms |
| Solenoid inductance | Denicolai's measured 80.22 mH on Thor [1] | 1.5 %, the derived-geometry spread |
| Coupling k | acmi | 1 % |
| Peek critical field | uniform-field limit as the electrode grows | 0.1 % |
| Sphere surface field | uniform on an isolated sphere, once corrected | 1e-9 rel |
| Electrode field functional | a direct potential solve at the same modal state | 1e-11 rel |
| Lumped 4th-order DRSSTC transient | every constant-mode interval against `scipy.integrate.solve_ivp` DOP853 at rtol 1e-13 | 1e-9 rel |
| Bridge, tank and modes | ngspice at the same gate instants, a split-capacitor half bridge drawn from components, bare and with a held arc | 3e-3 rms, 2e-3 on the peak |
| Self-oscillation and limiter trip | ngspice, a current transformer into four 1N4148s and a latched stop | 2e-3 on the trip time, 5e-3 on the peak |
| Burst with a growing arc | ngspice at two gate delays and two lead inductances; the growth law is this model's own, restated | 5e-3 on trip and peak, 1e-2 on the length |
| Complete energy transfer | de Queiroz integer mode ratios [5]; achievable only when n - m is odd, so (3,2) and (5,4), not (5,3) | 1e-6 of the initial energy |
| Phase-lead/ZCS behaviour | gate edges on the current zero crossings with no delay; tau = tan(omega t_d)/omega restores them | 5 % of the gate delay |
| Winding AC resistance | Butterworth's Tables I and II [27] for the uncorrected model | 5e-4 |
| Winding AC resistance | Medhurst's Table VIII over every measured d/s and l/D [9] | 1e-3 |
| Unloaded secondary Q | Denicolai measured 326 at 65.6 kHz [1]; Kaizer tabulations [14] | within the published band |
| Switching-energy fit | the closed form of a linear transition overlap, integral v i dt | 1e-12 rel |
| Conduction loss | closed form for a sinusoid through v0 + r i over whole half cycles | 1e-6 rel, the trapezoid's own order |
| Component loss ledger | its own total against Result.dissipation | 1e-12 rel |
| Commutation attribution | the gate and state history: instant, sign and count of every event | exact |
| Switching-energy scaling | the blocking-voltage power law and the temperature coefficient reproduced | 1e-14 rel |
| IGBT switching loss | the worked example of the Renesas app note [20] §5, its inverter averaging supplied by the test | 5 %, lands at 0.2 % |
| Event locator | a functional leaving its own zero crosses half a period on | 1e-9 rel |
| Streamer length ODE | `solve_ivp` DOP853, both regimes of (|v| - E l)+ | 1e-9 rel |
| Streamer branch | `solve_ivp` DOP853 on the augmented state space | 1e-9 rel |
| Streamer branch equations | dv_m/dt = (i_m - i_s)/c_m per mode, dv_s/dt = i_s/C_s | 1e-12 rel |
| Burst energy ledger | bus energy in against dissipation and storage | 1e-4, first order in h |
| Channel capacitance levels | settled length against 10x finer quantisation | 5e-3 |
| Overcurrent sense | setpoint table on Eastern Voltage Research schematic SC2073, 250 A to 1 kA | 10 %, stock diode constants |
| Spark length vs power | published DRSSTC k = 1.2..2.1 in/sqrt(W) [12], [13], [14] | inside the band, §3.4a |
| Filament potential | `scipy.integrate.quad` of the point-charge integral along the segment | 1e-10 rel, lands at 4e-16 |
| Distant filament | the point charge 1/(4 pi eps0 d), second order in L/d | 4.2e-4, 4.2e-6, 4.2e-8 at d/L = 10, 100, 1000 |
| Filament self term | 2 ln(L / rw) in the thin-wire limit | (rw/L)^2 rel |
| Mixed ring/segment matrix | its own transpose | 1e-12 rel, exact by construction |
| Filament image | zero potential on the z = 0 plane | 1e-12 rel, exact |
| Closed polygon of filaments | thin-torus closed form, second order in 1/N | error quartered per doubling, 2.2e-4 at N = 128 |
| Straight channel capacitance | prolate spheroid closed form | 10 %, the cylinder-spheroid shape difference; lands at 5.1 % |
| Straight channel refinement | its own value at twice the segment count | 1e-2, lands at 1.3e-3 |
| Series resistance reduction | sum R_k for a chain charged at its tip; R_t + R_b/2 for a symmetric fork | 1e-12 rel |
| Subtree charges | a naive per-node ancestor walk on a random tree | exact |
| Incremental bordered factor | `scipy.linalg.cholesky` of the assembled mixed matrix, through a growth | 1e-10 rel, lands at 9e-15 |
| Growth dimension vs eta | D falls with eta [18]; eta = 0, 3, 6 in space, five seeds each | the ordering only, 3.12 > 2.45 > 1.73; absolute D unresolved, 3.4c |
| Needle limit, eta large | unbranched, D -> 1 | one fork per 30 segments, D = 1.08 |
| Grown tree structure | parents precede children, above ground, outside the electrode, every segment one step | exact, 1e-15 on the length |
| Growth termination | the step cap at zero critical field; a short tree above it; none above the electrode's own | exact |
| Grown channel load | `channel_load` against segment count | capacitance rising, series resistance positive |
| Scalar channel through the generalised seam | the same run driven through the pre-generalisation calls; every series against the model's own level, capacitance and constant | bit for bit, the ledger's own quadrature apart, 3.5 |
| Scalar length through the seam | the length re-integrated from `Streamer.advance` at each interval's own voltage and margin | 1e-9 rel |
| Path resistance | a naive per-node ancestor walk, summed root first | exact |
| Tip potential | the drive less i R_path at every node, and the drive itself at zero current | exact |
| Growth clock | segments grown over a span against v t / h at 3.4a's velocity, in thirds of a segment | the carried remainder, 9 or 10 of 10 |
| Channel resistivity | `series_resistance` of a one-metre channel against Fritz's 220 kOhm | 1e-12 rel |
| Arc law, stationary | a held current against u = 75 I^-0.4 V/cm, at 1, 5 and 55 A | 1e-12 rel |
| Arc law, step response | 1/e of the gap left one time constant after a current step, in 1, 7 and 500 steps; the constant itself in the published units | 1e-9 rel; 1e-12 rel |
| Arc law, no memory | tau -> 0 at a fixed gradient against the scalar model's length under random voltages and currents | 1e-12 rel |
| Arc current amplitude | i^2 + (omega C v_C)^2 of a sinusoid through the series R-C at thirteen phases | 1e-12 rel |
| Arc-law burst | bus energy against dissipation and storage as the branch is rebuilt; the burst against a quarter step, a quarter tolerance and a tenth of each floor | 1e-4, and 1e-5 at a quarter step; 5e-3 |
| Arc load against burst length | the resistance late in a 600 us burst against a 150 us one on the same constants | under 0.8 of it, as [29]'s 20 against 50 kOhm |
| Pruning | the decayed tree against the grown one's prefix, and the root left behind | prefix exact; extent within half a growth step |
| Coupled bang | the tree at every interval of a run that breaks out on its own | valid `Tree` throughout, extent monotone, segments one step |
| Grown-channel levels | the stages a decaying channel lands on, against the ones it grew through | no stage rebuilt |
| Grown-channel ledger | bus energy in against dissipation and storage, the branch material for most of the run | 1e-4 at the nominal step, 1e-5 at a quarter of it |
| Branch interval energy | `scipy.integrate.solve_ivp` DOP853 of the branch's own ODE, at R C from 11 to 0.001 of the interval | 1e-9 rel |
| Branch floor | the level against the branch's own omega R C, and the branch each level is built at | exact; the ladder within half a level |
| Grown-channel determinism | a run against itself at one seed, and against another seed | bit for bit; different |
| Between-burst carryover | the state a run leaves against the extent it reports, a length or a tree; the burst the cooled tree seeds | exact; a longer settled extent |
| Grown spark length vs power | published DRSSTC k = 1.2..2.1 in/sqrt(W) [12], [13], [14], over a process pool | k falling 1.23, 0.85, 0.65 and so below the band; exponent under 0.30, 3.4e |
| Grown channel in three dimensions | the segment collection against the tree's own endpoints and charges, the ring collection against the electrode | exact |
| Top load of one part | a list of one toroid against the toroid alone | bit for bit |
| Cage capacitance | 4, 8 and 64 wires of radius s/2π on a toroid against the solid toroid | falling; 5e-4 rel at 64 |
| Thin cage | 64 wires of radius 0.05 and 0.02 of their spacing against the toroid set back by (s/2π) ln(s/2πr) | 5e-4 rel |
| Thin ring field | `wire_field` of one ring against a toroid of 1024 bands, r/a from 0.005 to 0.02 | 4 (r/a)² |
| Grid enhancement | a cage's outward wire against 1 + s/(2πr) of the field of the toroid it screens | first order in the spacing; 1 % at 128 wires |
| Rim breakout | a ring standing off a toroid against the toroid alone | breaks out on the ring, at under half the top voltage |
| Grounded shell | a sphere at 1 V inside a grounded one against 4πε0 ab/(b − a), sections doubled and extrapolated | first order; 1e-3 rel |
| Induced charge | the charge a closed grounded shell takes against the charge it encloses, and the reduced solve against the whole one | equal and opposite to 1e-3; 1e-10 rel |
| Far grounded ring | the ladder's C with a grounded ring carried away, against none | falling with distance; under 1e-9 rel at the far end |
| Grounded Maxwell matrix | C with a grounded rail and with the primary grounded | positive definite; the gain over none positive semidefinite |
| Grounding left off | the design with the options at their defaults against the design without them | bit for bit |
| Lumped top capacitance | a mode's shift against half the added share of its energy, and the heavy limit | first order; the top node pinned |
| Loop field | Smythe's closed form against the curl of the mutual inductance's potential, and the on-axis expansion | 1e-7 and 1e-6 rel |
| Round primary, DC | `primary_resistance` at 1 mHz against ρl/A | 1e-9 rel |
| Round turn, skin depth | one turn at 0.1 to 10 MHz against ρl/(πdδ) | above it, by under 1.5 δ/d |
| Neighbour's field | a turn's neighbour on a growing loop against Ampere's 1/(2πp) | converging; 1e-3 at a 100 m loop |
| Strap, DC | the filament solve at 1 mHz against ρ2π/(w ln(r_o/r_i)) | (t/a)² rel |
| Strap, skin depth | R against √f, and against ρl/(δ × perimeter) | √f within 8 %; 1.1 to 2 times the perimeter value, more when thin |
| Strap mesh | the solve at twice the cells | 1 % |
| Leads | the pair's inductance against μ0 l ln(2D/d)/π well apart, and its resistance at DC | converging; 2ρl/A |
| Tank default | a tank with no resistance against the winding, leads and ESR summed; with one given | exact; the given value |
| Rectifier, resistive load | a vanishing reservoir against V²/R, V/R and unity power factor | 1e-6, 2e-4 |
| Rectifier cut-off | the angle conduction stops at against π − atan(ωRC) as the source stiffens | converging; 5e-3 rad |
| Capacitor-input filter | ripple, conduction angle and power factor against `scipy.integrate.solve_ivp` of the same circuit | power factor 1e-4; ripple first order in the step |
| Mains energy | the wall's energy against the bursts', the source's heat and the reservoir's change, bridge and doubler | 1e-3 rel |
| Doubler | one current pulse a half cycle of alternating sign, and the bus above 1.5 times the peak | exact signs; pulses equal to 1e-2 |
| Machine on the mains | each burst's energy against the stiff-bus bursts at the bus's least and greatest voltage | within them |
| Former's share, shell | a dielectric shell round a charged sphere against its span of 1/r over ε_r, at ε_r from 1.0001 to 10 | first order in the bands; 5e-3 rel |
| Former's share, embedded | a shell from 1.01 to 500 radii against the same | 1e-2 rel |
| Former's share, slope | the share against ε_r v (∂C/∂ε_r) v by central difference of the whole ladder | 1e-6 rel |
| Former's share, mesh | a tube standing off its winding at 96 and 384 bands | 5e-3 rel |
| Former loss | the modal damping against tan δ times the share over ω c_m | 1e-12 rel |
| Voltage ceiling | the peak top voltage of the example machines' bursts against `voltage_ceiling`, and its scaling in bus and on time | below it; linear in each |
| Packed reach | the default against the longest design's equilibrium at its ceiling, an explicit one, and a machine with no interrupter | equal; overrides; the constant |
| Propagator Φ_σ(t), Γ_σ(t) | `scipy.linalg.expm` of the augmented matrix | 1e-12 rel |
| Energy conservation | lossless circuit, float32 stepping | 1e-4 over 10^6 steps |
| Foster step response | its own closed form Zth(t) = sum R (1 - exp(-t/tau)) | 1e-12 rel |
| Cauer ladder | `scipy.integrate.solve_ivp` DOP853 at rtol 1e-13 | 1e-9 rel |
| One-rung network | the Foster and Cauer assemblies of the same rung | 1e-12 rel |
| Thermal DC limit | Ohm's law sum(R) P, through a branch and through the path two dies share | 1e-12 rel |
| Thermal energy conservation | heat in against what the capacities hold and what left by the ambient node, `expm` of the augmented block | 1e-12 rel |
| Cycle-mean temperature | the same augmented `expm` integrated over the settled cycle | 1e-9 rel |
| Periodic steady state | direct iteration of the cycle map to convergence | 1e-9 rel |
| Burst subdivision | the settled peak against four times finer; a network slow against the burst against one impulse | 1e-4 of the rise; 1e-5 rel |
| Window energies | the windows of a run against the ledger of the whole | 1e-12 rel |
| Temperature feedback | the fixed point reached from ambient and from 200 C | 1 % |
| Bus reservoir | first-order charging against its own R_s C_bus; energy traded with the circuit exactly | 1e-8, 1e-9 |
| Design-schema round trip | `from_dict(to_dict(d))` against the design, over every component shape | exact |
| Labelled run output | every dataset and frame series against the `Result` property it names | exact |
| Plot content | every artist's data against the array it stands for | exact |
| Sweep expansion | the axis product and order, and the frame's own unstacked cube | exact |
| Sweep observables | each against the built network it is read back off | exact |
| Objective | the machine built by hand at the same point; a rejected point is a wall | exact |
| Batched stepper | every design's observables and final state against `simulate` | 1e-9, lands at 1e-12 |
| Batched interval count | the intervals each design takes, against `simulate`'s own | exact |
| Batched burst edges | the padded edge table against `Interrupter.edges` | exact |
| Batched arc | spark length, energies and state with a scalar channel, against `simulate` | 1e-9 |
| Batched operating points | settled power and length of each design, against `operating_point` alone | 1e-6 |
| Batched history | every sample, the stored energy and the loss ledger against `simulate` | 1e-9 |
| Batched temperatures | each design's settled cycle against `equilibrium` alone | 1e-6 |
| Batched packing | every design the model does not carry rejected, by cause | exact |
| Per-target build | each kernel compiled once, in dependency order, seeing its own siblings | exact |
| Device build | every kernel of the CUDA build constructs, which needs no device | exact |
| Thermoacoustic volume | the ideal gas heated at constant pressure, m R dT / p0 | 1e-12 rel |
| Inverse distance, retarded time | half the pressure at twice the range; the arrival shifted by r/c on the grid | 1e-12 rel; exact |
| Radiated pressure | the closed-form composite stencil of the resampling and the centred difference, for a Gaussian pulse | 1e-12 of the terms it differences |
| Differentiation truncation | its own leading 5 h^2 P'''/12 against the analytic derivative | 2 %, lands at 0.03 % |
| Source resampling | the audio samples' own sum against the ledger's channel integral | 1e-12 rel |
| Radiated acoustic energy | 2 pi^1.5 K^2 A^2 / (rho0 c s), the sphere integral of p^2 / (rho0 c) for a Gaussian pulse | 1.25 (h/s)^2, lands at 5.4e-4 |
| Burst spectrum | the DFT of an exact number of PRF periods is the PRF comb | off-comb below 1e-12 of it, lands at 7e-17 |
| Melody pitch | each note span's dominant bin against `note_frequency` | exact |
| Burst placement | the scatter-add against a per-burst loop, interrupter and melody | 1e-12 rel |
| Spark WAV | the samples read back through `wave` against the normalised waveform | the int16 step |
| Electrode centroid | the sphere's own centre with no ground plane, and below it with one | 1e-12 rel; the shift signed |
| Two-tower mutual capacitance | the far-field two-sphere 4 pi eps0 a_a a_b / s | second order in a/s: 6.7e-3, 6.7e-5, 6.7e-7 at s/a = 10, 100, 1000, on that order to 1 % |
| Ground-plane screening | strictly weaker coupling with a plane; the free-space limit far above it | first order in s/2h, to (s/2h)^2 |
| Identical-coil split | f0 sqrt(1 +- c p12), and f_anti = f_in / sqrt(1 + 2 c_mutual / c_ground) | 1e-12 rel, lands at rounding |
| Uncoupled pair | C exactly diagonal at p12 = 0, and the two isolated frequencies | exact; 1e-15 through the eigen-solve's sqrt round trip |
| Avoided crossing | sqrt(detune^2 + coupling^2) over a detune sweep at fixed coupling | second order in the coupling: 2e-6 at 0.002, 2e-4 at 0.02 |
| Mode localisation | the participation ratio's 4/3 crossing against the locking criterion | agree outside 1e-3 of the threshold |
| Pair symmetry and monotonicity | the split under a swap of the two coils; mutual capacitance and splitting against separation | 1e-12 rel; monotone |
| Cold pair in the time domain | one charged top node ringing both towers, fitted on cosines at the split; a cold identical twin's sum and difference on the damped branches | 1e-9 of the peak; antiphase below |
| Higher modes at the top node | an identical two-mode pair against the zeros of the top node's admittance with the branch capacitance on it | 1e-9 of the peak |
| Pair symmetry reduction | an identical pair in antiphase and in phase against a lone machine on c/(1 -+ c p12) built by `from_modes`, a limiter ending the burst | 1e-9 at every bridge event |
| Decoupled pair | unlike towers under unlike interrupters at a separation whose coupling is below rounding, each against its lone run | 1e-9 at every bridge event of its burst |
| Pair energy | a lossless two-mode pair's stored energy, the branch included; a driven pair's bus energy against dissipation and storage | 1e-10; 1e-4, and 1e-5 at a quarter step, as a lone run |
| Pair locking in the time domain | the peak share a cold tower takes from its neighbour against coupling^2 / (coupling^2 + detune^2), and 1/2 against the locking criterion | first order in the coupling |
| Start polarity | the gate sequence and the limiter's stop under a mirrored script | exact |
| Channels on an identical pair | each tower against a lone machine on c/(1 -+ c p12) under the same channel model: one mode; two modes | 1e-9 at every bridge event; 1e-2 on the peaks, lands at 6e-3, the towers mirrored to 1e-9 |
| Channels on a decoupled pair | unlike towers with unlike channels, and one without, each against its lone run | 1e-4 on the length, lands at 2e-5 and falls with the step |
| Pair energy with channels | bus energy against dissipation and storage, both channels and their level changes included | 1e-4, and 1e-5 at a quarter step |
| A conductance between the tops | a lossless identical pair ringing through it: antiphase a parallel r, l, c at alpha = 1 / (r c) on the branch capacitance, in phase undamped | 1e-9 of the peak |
| Channels joining into an arc | the run against the same one with no gap until the join; the arc's current against (V_a - V_b) / (R_a + R_b); no join in phase | bit for bit; 1e-12; exact |
| Pair energy through an arc | bus energy against dissipation and storage across the join, the arc and its going out | 1e-4, and 1e-5 at a quarter step |

## 6. Engineering constraints

* Any test or example script completes under 60 s CPU; GPU tests are marked
  and skipped without a device. Coverage > 85 % is achieved on the CPU path.
* black, pylint (no unused imports/vars), pytest-xdist `-n auto`.
* CI runs in Docker; multistage image: CUDA runtime base → Python deps →
  source. GitHub-hosted runners exercise the CPU path; a self-hosted GPU
  runner (or manual workflow) runs the CUDA suite.
* Dependabot for pip and GitHub Actions.
* Fixtures: measured coil data cached from public sources with attribution;
  no copyrighted datasheets committed, only fitted coefficients.

## 7. Roadmap

0. Repo scaffold, CI, Docker, schema, backend switch. Done.
1. EM matrices, eigen-solve, validation against acmi/Wheeler/Medhurst. Done.
1a. Dielectric former in the MoM, and validation against air-cored measured
   coils (tssp, Denicolai), to close the Medhurst f_res residual; Medhurst Φ
   interpolation for close-wound AC resistance. Done; both are documented in
   §3.1a.
2. Circuit + driver + exponential integrator, SSTC and DRSSTC, SPICE parity.
   Done, against two references. `solve_ivp` integrates the state matrices the
   network builds, on every interval, which tests the propagators and not the
   matrices. ngspice runs a netlist drawn from component values, which tests the
   matrices, the bridge and the driver; it has a CI job of its own.
3. Streamer load and length dynamics, breakout, spark-length calibration. Done;
   the residuals and what the published data pins are in §3.4a.
4. Thermal and loss models. Done; the QCW bus ramp and the MIDI interrupter came
   with the driver in phase 2, so what was left here was the thermal side.
4a. Switching-energy device fits, commutation attribution and the
   component-resolved loss ledger. Done; §3.5. Validated on the analytic and
   self-consistent references of §5, and on [20]'s own worked example, whose
   inverter averaging the test supplies because this model has no equivalent
   of it.
4b. Foster and Cauer junction networks, the junction-temperature state and the
   between-burst thermal update, consuming 4a's per-component energies. Done;
   §3.6. Both impedance forms assemble into one state space rather than one
   being synthesised into the other, the settled interrupter cycle is solved in
   closed form rather than iterated to, and the loss/temperature loop is a
   secant on its own residual. No published worked example of a junction
   temperature was cleanly reproducible, so its validation is analytic and
   self-consistent throughout.
4c. Design-schema round trip, labelled xarray/parquet output of a run, and the
   plotting layer. Done. A sweep varies the spec mapping and records the variant,
   so what round trips is the design rather than a built machine, which has
   already resolved its tuning and its phase lead and carries a network no
   mapping describes. JavaTC import moves to phase 6: it is a browser-form tool
   whose saved format no public source documents, and a parser guessed at it
   could not be validated against anything.
5a. Design-space expansion, the sweep runner and the optimiser glue. Done. An
   axis moves the geometry the modes come out of, so every point rebuilds the
   machine, where the drive sweep of §3.4a reuses the one network it was built
   with; the sweep frame is indexed by its axes, so it unstacks into a labelled
   cube for nothing. Infeasibility is part of a design space rather than an
   error: a breakout point inside the top load and rings overlapping until P is
   indefinite are alike a NaN row, and a wall an optimiser walks away from. The
   objective is a plain callable over a vector, which is all either scipy or
   Optuna needs, so neither is imported.
5b. Batched stepping: a design space packed design-major and stepped by one
   kernel with no Python in the interval loop. Done, on both targets. What the
   batched model does not carry is rejected at pack time rather than
   approximated: a grown channel, whose tree is not a scalar state; a caller's
   load callback; and any switch state
   whose propagator fell back to Pade, which has no eigenbasis to pack. What no
   machine without a GPU can check is checked anyway: the CPU build, through the
   identical per-target mechanism of §3.3, reproduces `simulate` bit for bit and
   to 1e-12 against its observables, and every kernel of the device build
   constructs. What is left to the `cuda` job is the PTX compile and the launch,
   since compiling a device call tree needs a driver.
5c. One analysis on both steppers. The batched stepper carries the limiter, note
   schedules, the scalar channel, runs that follow on from one another and recorded
   histories, so the ledger, the operating point and the thermal cycle read either.
   `simulate` stays as the reference the batch is tested against. What is left is in
   §7.1.
6. DBM streamer geometry, acoustics and 3D visualisation. Done; §3.4b, §3.4c,
   §3.4d, §3.4e and §3.7. The channel is grown rather than prescribed, its load
   is the filament electrostatics of the tree and the electrode together rather
   than a capacitance per unit length, [18]'s rule is solved off-lattice against
   one incrementally bordered Cholesky factor with no grid Laplace solve, and the
   grown tree drives the solver as a channel model beside the scalar one, which
   is untouched by it. Recalibrated against the published spark lengths the grown
   channel reads below the band and flattens the within-coil exponent, §3.4e's
   measurement and not a target, so the scalar model stays the default and both
   stay usable and swept alike. The channel plot is `viz`'s one three-dimensional
   view, segments coloured by the charges the mixed solve already carries.
   JavaTC import is dropped rather than deferred, for §4c's reason unchanged: it
   is a browser-form tool whose saved format no public source documents, so a
   guessed parser could be validated against nothing, where everything else here
   is checked against a published reference or a closed form. Parsing JavaTC's
   text report output, which is documented by example, would be defensible as a
   source of benchmark fixtures alone; it is not built here.
7. Two coils side by side. Done; §3.8. A pair is two single-coil solves and one
   potential coefficient rather than a new geometry, because at the separations
   a pair is built at neither tower perturbs the other's own axisymmetric
   problem, and the detune and the coupling it reduces to are what say whether
   the two towers lock and how far the antiphase pair reaches.
8. Two driven coils in the time domain. Done; §3.8. The pairing is one branch on
   the two top nodes and no new integrator: the two machines' state spaces are
   joined once, and the interval loop that steps a lone machine steps both
   bridges under their own drivers. Each tower takes its own channel model, and
   two channels that span the gap become one arc between the tops.
   What a pair does not carry is in §7.1.
9. A channel whose conductance is a state. Done; §3.4f. A second scalar model
   on the channel-model interface, the first-order arc law with constants from
   the fault-arc literature and none fitted here, so a long burst loads the coil
   more lightly than a short one. It lands below the published coil loads and
   its length constants are not refitted; the scalar model stays the default.
10. Top loads of several parts and of wire. Done; §3.1b. The top node carries a
   list of coaxial toroids, spheres and wire cages, a cage's wire being one ring
   of the charge solve whose surface field adds what stands across it, so a
   breakout ring at the rim is a part like any other. The DRSSTC 3's second
   toroid is back in its example, which moves the model away from the measured
   resonance, [drsstc3.md](drsstc3.md).
11. Grounded structure and a lumped top capacitance. Done; §3.1c. Conductors
   held at ground enter the charge solve as rings with no node, the primary's
   turns among them on request, and a capacitance the geometry does not
   describe is added at the top node. All of it is off by default.
12. The primary loop from its geometry. Done; §3.5a. The winding's AC resistance
   at the driven frequency is computed, round wire by skin and proximity and a
   strap by a filament solve of its cross-section, and is the default where a
   tank names none; leads are a two-wire line. What the copper does not account
   for is in §7.1.
13. Mains and rectifier. Done; §3.2b. The bus reservoir is charged through a
   bridge or a doubler from the mains sinusoid behind one resistance, the settled
   burst an energy taken from it at the bus's own voltage, which gives the rms
   mains current, real power, volt-amperes, power factor and bus ripple of a
   settled machine. On the DRSSTC 3 it draws more than was published,
   [drsstc3.md](drsstc3.md#at-the-wall).
14. Dielectric loss from the field. Done; §3.5b. The former's share of each
   mode's electric energy comes from the derivative of the potential matrix in
   the permittivity, one more solve of the bound-charge system, so
   `former.loss_tangent` is the material's. Wire insulation is in §7.1.

### 7.1 Open

Each item is listed here and nowhere else in this roadmap.

- **The arc-law channel.** §3.4f's length constants are the scalar model's and are not refitted to
  it, its time constant's coefficient is unverified against [34], and the batched stepper does not
  carry it.
- **Electrodes off the axis.** §3.1b's parts are rings about the axis. A point to one side, a cage
  of straight bars and a spiral are not, and a cage wire's field is the thin-wire limit, good
  while the wire is thin beside its spacing and its ring.
- **Grounded parts.** §3.1c's carry charge and no breakout test, so a strike rail that sparks
  first is not modelled, and they are rings about the axis like every other part.
- **Primary loop loss.** §3.5a's default is the copper of the winding and its leads. Joints,
  busbars and the capacitor's leads are not in it, and no published strap resistance was found
  to check the filament solve against, which stands on its limits alone.
- **The mains.** §3.2b's source is a resistance with no inductance, a burst is an energy taken at
  once, and neither a ramped bus nor a pair is carried.
- **Dielectric loss.** §3.5b's share is not mesh-independent for a winding laid directly on its
  former, and the wire's enamel and coating hold field that no part of the model carries.
- **Sweeps on the batch.** `batch.performance`, `batch.spark`, `calibration.sweep` and
  `calibration.fit` step one design at a time.
- **Choosing the target.** It follows whether a GPU is present and not the batch size, and a batch
  is not split to fit memory.
- **Packing** diagonalises on the host and dominates a short arc run. Its default reach bounds
  one burst from rest; a train that pumps the secondary from burst to burst can pass it, and is
  then refused and wants an explicit `reach`.
- **Designs of unlike shape** are refused by the batch, not grouped.
- **Grown channels.** The absolute fractal dimension, §3.4c, needs clusters an order of magnitude
  larger than a 60 s test and §3.4e's exponent rides on it. A bang reaches 106 to 189 segments on
  the example machine at a 5 cm growth step and 462 of a 512-segment buffer at 2 cm, §3.4e, the
  circuit's own step count being what a finer channel costs. A batched one waits for a use.
- **A spark whose load follows its voltage.** It is a study, [spark_load.md](spark_load.md), and
  not a channel model: some half cycles do not settle and no measured burst has tested it.
- **Pairs.** A tower's breakout does not see its neighbour, an arc between the electrodes has no
  capacitance of its own, and neither the settled operating point, the thermal cycle nor the
  batched stepper takes a pair.
  A grown channel on a tower goes through the same seam and is unchecked.
- **The coils' disagreements** with what was published are in [findings.md](findings.md).

## 8. Existing tools surveyed

| Tool | What it does | Reuse |
|---|---|---|
| JavaTC (Anderson) | Full quasi-static coil design incl. mutual inductance, Medhurst, toroid C, tuning | benchmark values; the input format is dropped, §7 |
| TeslaMap (Wilson) | Fast SGTC design calculator | benchmark values |
| tssp (Nicholson et al.) | Precision self-resonant solenoid model, distributed L/C, measured validation | method, validation data |
| acmi (Nicholson) | Air-core mutual inductance for concentric windings | method, validation data |
| MANDK (Denicolai) | Lumped Tesla transformer model plus measured coil | validation data |
| drsstcd / mrn (de Queiroz) | Multiple-resonance network design and simulation | mode-ratio validation |
| ngspice | Lumped circuit reference | validation, §5 |
| openEMS (Liebig) | EC-FDTD field solver, Python API | optional full-wave cross-check of top-load field |
| FEMM | 2D axisymmetric FEM, widely used by coilers | optional cross-check |
| NVIDIA Warp | GPU kernel DSL | evaluated; Numba CUDA chosen for NumPy compatibility and CPU fallback |

## 9. References

1. M. Denicolai, *Tesla Transformer for Experimentation and Research*, Licentiate thesis, Helsinki University of Technology, 2001. https://research.aalto.fi/en/publications/tesla-transformer-for-experimentation-and-research/
2. M. Denicolai, "Optimal performance for Tesla transformers," *Rev. Sci. Instrum.* 73(9), 2002.
3. P. Nicholson et al., Tesla Secondary Simulation Project. http://www.abelian.org/tssp/
4. P. Nicholson, acmi: Air Core Mutual Inductances. http://abelian.org/acmi/
5. A. C. M. de Queiroz, "Multiple resonance networks," *IEEE Trans. Circuits Syst. I* 49(2), 240–244, 2002; "Designing an ideal double resonance solid-state Tesla coil." https://www.coe.ufrj.br/~acmq/tesla/drsstc.html
6. A. C. M. de Queiroz, "Generalized LC multiple resonance networks." https://www.semanticscholar.org/paper/0aa234e2e59b44554bcb8032436aa5b44e24db4f
7. J. Voitkāns, A. Voitkāns, "Tesla Coil Theoretical Model and its Experimental Verification," *Electrical, Control and Communication Engineering* 7(1), 11–19, 2014. https://ecce-journals.rtu.lv/ecce/article/view/ecce-2014-0018
8. T. Fritz, streamer load model (220 kΩ + ~1 pF/ft), Tesla Coil Mailing List, 2002–2005. https://www.pupman.com/listarchives/2005/Feb/msg00064.html
9. R. G. Medhurst, "H.F. Resistance and Self-Capacitance of Single-Layer Solenoids," *Wireless Engineer*, Feb./Mar. 1947.
10. D. W. Knight, "The self-resonance and self-capacitance of solenoid coils" and "An introduction to the art of solenoid inductance calculation." https://hamwaves.com/inductance/doc/knight.p1.pdf
11. E. Fraga, C. Prados, D.-X. Chen, "Practical Model and Calculation of AC Resistance of Long Solenoids," *IEEE Trans. Magn.* 34(1), 205–212, 1998. An equivalent-tube model, not a skin/proximity split; not obtainable open access, so [27] is implemented instead.
12. S. Ward, "A General Guide to DRSSTC Design"; Universal Driver UD2.x. https://www.stevehv.4hv.org/drsstc_design.htm , https://github.com/WaskaLabs/Universal_Driver_29_X
13. Loneoceans Laboratories, UD2.7C driver and ramped/QCW SSTC notes. https://loneoceans.com/labs/sales/ud27/index.htm , https://www.loneoceans.com/labs/sstc3/
14. Kaizer Power Electronics, DRSSTC design guide and phase-lead test notes. https://kaizerpowerelectronics.dk/tesla-coils/drsstc-design-guide/
15. R. Burnett, Tesla coil and SSTC operation notes. https://www.richieburnett.co.uk/
16. J. Freau, spark length law L[in] = 1.7 √P[W]; summarised in T. Paulin, *Formulas for Tesla Coils* v3.0. https://www.mv.helsinki.fi/home/tpaulin/FormulasForTeslaCoils.pdf
17. F. W. Peek, *Dielectric Phenomena in High Voltage Engineering*, 1915 (Peek's law). https://en.wikipedia.org/wiki/Peek%27s_law
18. L. Niemeyer, L. Pietronero, H. J. Wiesmann, "Fractal Dimension of Dielectric Breakdown," *Phys. Rev. Lett.* 52(12), 1033–1036, 1984. https://doi.org/10.1103/PhysRevLett.52.1033
19. T. Kim, J. Sewall, A. Sud, M. C. Lin, "Fast Simulation of Laplacian Growth," *IEEE CG&A* 27(2), 2007. http://gamma.cs.unc.edu/FRAC/laplacian_large.pdf
20. Renesas AN, "IGBT Loss Calculation"; ROHM AN, "Estimation of switching losses in IGBTs." https://www.renesas.com/en/document/apn/igbt-loss-calculation
21. IPST 2005, "Approximate Loss Formulae for Estimation of IGBT Switching Losses." https://www.ipstconf.org/papers/Proc_IPST2005/05IPST184.pdf
22. Teraguchi et al., "Development of musical solid-state Tesla coil based on pulse repetition frequency method," *Electron. Commun. Jpn.*, 2019. https://doi.org/10.1002/ecj.12196
23. "Tesla Transformer and its Response with Square Wave and Sinusoidal Excitations," *ACES Journal*. https://journals.riverpublishers.com/index.php/ACES/article/view/10411
24. "Simulation and Analysis of the Optimal Electric Field from Modifications to the Winding Design for the Tesla Transformer," *Energies* 18(2), 339, 2025 (FEM of secondary field). https://www.mdpi.com/1996-1073/18/2/339
25. openEMS. https://www.openems.de/ ; CuPy. https://docs.cupy.dev/ ; Numba CUDA. https://numba.readthedocs.io/ ; NVIDIA Warp. https://developer.nvidia.com/warp-python
26. JavaTC. http://www.classictesla.com/java/javatc.html ; TeslaMap. https://www.teslamap.com/
27. S. Butterworth, "Effective Resistance of Inductance Coils at Radio Frequency," *Experimental Wireless & The Wireless Engineer*, Apr./May 1926 (eq. 21, Tables I, II and IV). https://www.g6yb.com/g3ynh/zdocs/refs/
28. E. B. Rosa, "The Self and Mutual Inductances of Linear Conductors," *Bulletin of the Bureau of Standards* 4(2), 301-344, 1908 (geometric mean distances, §§2-3). https://nvlpubs.nist.gov/nistpubs/bulletin/04/nbsbulletinv4n2p301_A2b.pdf
29. "An arc measurement," 4hv.org forum, 2013: "Uspring" on currents measured inside the top load (p. 1), S. Ward on series loads matched to a coil in short bursts and QCW (p. 3, correcting p. 2). https://web.archive.org/web/20240121073917/https://4hv.org/e107_plugins/forum/forum_viewtopic.php?id=153922
30. Loneoceans Laboratories, DRSSTC 1, 2 and 3, secondary frequencies with a wire on the top load. https://www.loneoceans.com/labs/drsstc1/ , https://www.loneoceans.com/labs/drsstc2/ , https://www.loneoceans.com/labs/drsstc3/
31. "A streamer load measurement with a DRSSTC," 4hv.org forum, 2012. https://web.archive.org/web/20240121073817/https://4hv.org/e107_plugins/forum/forum_viewtopic.php?id=137883
32. O. Mayr, "Beiträge zur Theorie des statischen und des dynamischen Lichtbogens," *Archiv für Elektrotechnik* 37(12), 588–608, 1943.
33. M. Kizilcay, T. Pniok, "Digital simulation of fault arcs in power systems," *European Transactions on Electrical Power* 1(1), 55–60, 1991.
34. A. T. Johns, R. K. Aggarwal, Y. H. Song, "Improved techniques for modelling fault arcs on faulted EHV transmission systems," *IEE Proc. Generation, Transmission and Distribution* 141(2), 148–154, 1994. Not obtained; its constants are taken from [35] and [36].
35. K. Ngamsanroaj, S. Premrudeepreechacharn, secondary arc modelling for single-pole reclosing, *Int. Conf. on Power Systems Transients*, 2009. https://www.ipstconf.org/papers/Proc_IPST2009/09IPST059.pdf
36. M. Abasi, A. Rahmatifar, A. A. Ghadimi, review of arc fault parameters, modelling and software implementation, *Results in Engineering* 28, 107897, 2025.
37. M. Kizilcay, P. La Seta, "Digital simulation of fault arcs in medium-voltage distribution networks," *Power Systems Computation Conference*, 2005.
38. W. T. Weeks, L. L. Wu, M. F. McAllister, A. Singh, "Resistive and inductive skin effect in rectangular conductors," *IBM J. Res. Dev.* 23(6), 652–660, 1979. https://doi.org/10.1147/rd.236.0652
