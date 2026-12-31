# lau-fluid-dynamics

Version: 0.1.0

A Rust crate of small 1D and 2D fluid sketches on structured grids: viscous Burgers in 1D, a 2D collocated projection loop, 2D Euler with Lax–Friedrichs averaging, D2Q9 lattice Boltzmann, 2D scalar advection-diffusion, point vortices, stream-function / potential helpers, Reynolds-number classification, a lid-driven cavity wrapper, and a coupled 2D field model.

The solvers in this crate are 1D or 2D. `NavierStokes1D` integrates the 1D viscous Burgers equation. `NavierStokes2D` is a 2D explicit sketch with a pressure-projection loop.

## Modules

| Module | Types | What the source implements |
|---|---|---|
| `navier_stokes` | `NavierStokes1D`, `NavierStokes2D` | 1D viscous Burgers; 2D collocated predict / Jacobi pressure / correct loop |
| `euler` | `EulerSolver` | 2D compressible fields; Lax–Friedrichs neighbor average plus central flux differences; simplified energy update |
| `lattice_boltzmann` | `LatticeBoltzmannD2Q9` | D2Q9, BGK collision, streaming, bounce-back, rectangular solids |
| `advection_diffusion` | `AdvectionDiffusionSolver` | 2D upwind advection, central diffusion, and an extra stabilization term |
| `vortex` | `PointVortex`, `VortexSheet`, `VortexSystem` | Regularized Biot–Savart velocities; RK2 midpoint stepping |
| `potential` | `StreamFunction`, `VelocityPotential` | Grid values and finite-difference velocity / vorticity / Laplacian |
| `flow_regime` | `ReynoldsNumber`, `FlowRegime` | `Re = U L / ν` and pipe friction-factor formulas |
| `cavity` | `LidDrivenCavity` | Wrapper around `NavierStokes2D` plus wall overwrites |
| `agent_flow` | `AgentFlowModel` | Steps `NavierStokes2D`, copies `u,v` into the scalar solver, then steps LBM on its own |

Crate-root re-exports: `NavierStokes1D`, `NavierStokes2D`, `EulerSolver`, `LatticeBoltzmannD2Q9`, `AdvectionDiffusionSolver`, `PointVortex`, `VortexSheet`, `VortexSystem`, `StreamFunction`, `VelocityPotential`, `ReynoldsNumber`, `FlowRegime`, `LidDrivenCavity`, `AgentFlowModel`.

`AgentFlowParams` is public on `agent_flow` and is not re-exported at the crate root.

## Install

```toml
[dependencies]
lau-fluid-dynamics = "0.1.0"
```

```sh
cargo add lau-fluid-dynamics
```

Dependencies in `Cargo.toml`: `nalgebra` 0.33 with `serde-serialize`, and `serde` 1 with `derive`. Edition 2021.

## Quick start

```rust
use lau_fluid_dynamics::*;
use lau_fluid_dynamics::agent_flow::AgentFlowParams;

// 1D viscous Burgers
let mut burgers = NavierStokes1D::new(100, 0.01, 1.0);
burgers.init_sine(1.0);
let dt = burgers.stable_dt(0.5);
burgers.advance(dt, 100);
println!("KE = {}", burgers.kinetic_energy());

// 2D projection loop, Taylor–Green initial field
let mut ns2d = NavierStokes2D::new(32, 32, 0.01, 1.0, 1.0);
ns2d.init_taylor_green(1.0);
ns2d.advance(0.001, 100, 50); // dt, steps, Jacobi iterations
println!("Max divergence = {}", ns2d.max_divergence());

// D2Q9 lattice Boltzmann
let mut lbm = LatticeBoltzmannD2Q9::new(50, 50, 0.8);
lbm.init_equilibrium(1.0, 0.1, 0.0);
lbm.add_rectangular_obstacle(20, 20, 30, 30);
lbm.advance(200);
println!("KE = {}", lbm.kinetic_energy());

// Point vortices
let mut sys = VortexSystem::new();
sys.add_vortex(0.0, 0.5, 1.0);
sys.add_vortex(0.0, -0.5, -1.0);
println!("Hamiltonian = {}", sys.hamiltonian());
sys.advance(0.01, 50);

// Reynolds number
let re = ReynoldsNumber::new(10.0, 1.0, 0.01);
println!("Re = {}, regime = {}", re.re, re.regime());
println!("Friction factor = {}", re.friction_factor_pipe(0.001));

// Lid-driven cavity wrapper
let mut cavity = LidDrivenCavity::new(32, 100.0, 1.0);
let dt = cavity.stable_dt(0.3);
cavity.advance(dt, 500, 50);
let (vx, vy, omega) = cavity.primary_vortex();
println!("Primary vortex at ({:.2}, {:.2}), ω={:.3}", vx, vy, omega);

// Scalar advection-diffusion
let mut ad = AdvectionDiffusionSolver::new(50, 50, 0.1, 1.0, 1.0);
ad.set_uniform_velocity(0.5, 0.0);
ad.init_gaussian(0.25, 0.5, 0.05, 1.0);
let dt = ad.stable_dt(0.5);
ad.advance(dt, 100);

// Potential / stream function
let mut vp = VelocityPotential::new(50, 50, 1.0, 1.0);
vp.init_source(0.5, 0.5, 1.0);
let (_u, _v) = vp.velocity();

let mut sf = StreamFunction::new(50, 50, 1.0, 1.0);
sf.init_vortex(0.5, 0.5, 5.0, 0.1);

// Coupled field model
let params = AgentFlowParams {
    agent_count: 100.0,
    agent_speed: 1.0,
    domain_size: 10.0,
    interaction_strength: 0.5,
};
let mut model = AgentFlowModel::new(32, params);
model.init_uniform(1.0, 0.5, 0.0);
model.advance(0.01, 50, 20);
let summary = model.summary();
println!("Regime: {}, density variance: {:.4}", summary.regime, summary.density_variance);
```

The example above prints a divergence diagnostic. The stepper itself does not stop on a divergence residual.

## API

### `NavierStokes1D` — viscous Burgers

`∂u/∂t + u ∂u/∂x = ν ∂²u/∂x²`

| Method | Behavior in source |
|---|---|
| `new(n, viscosity, length)` | `n` points, `dx = length / (n - 1)` |
| `init_cosine` / `init_sine` | periodic sine/cosine samples; later steps force endpoints to 0 |
| `stable_dt(cfl)` | `min(cfl * dx / max_vel, 0.5 dx² / ν)`; `max_vel` uses `fold(0.0, max)` with no absolute value |
| `step` / `advance` | first-order upwind advection, central diffusion, endpoints set to 0 |
| `total_momentum` / `kinetic_energy` | `Σ u dx` and `½ Σ u² dx` |

There is no pressure unknown and no projection step in this type.

### `NavierStokes2D` — 2D collocated projection loop

The source comment says “staggered grid.” Storage is collocated: `u`, `v`, and `pressure` are each length `nx * ny`, indexed by `j * nx + i`. Spacing is `length / (n - 1)`.

| Method | Behavior in source |
|---|---|
| `new(nx, ny, viscosity, length_x, length_y)` | zero fields |
| `init_uniform` / `init_taylor_green` | fill `u` and `v` |
| `step(dt, pressure_iters)` | interior predict, Jacobi pressure for a fixed iteration count, interior correct |
| `advance(dt, steps, pressure_iters)` | repeated `step` |
| `divergence` / `max_divergence` / `vorticity` | centered differences on interior nodes; boundary values stay 0 |
| `kinetic_energy` | `½ Σ (u² + v²) dx dy` over every stored node |
| `total_mass` | `u.len() * dx * dy`, independent of the velocity values |

One `step`:

1. Predict interior `u*` and `v*` with central advection and a 5-point Laplacian. Pressure is omitted. Boundary velocities are left unchanged.
2. Set interior `rhs = (∇·u*) / dt` with centered differences.
3. Run Jacobi for exactly `pressure_iters` sweeps. Boundary pressure is copied from the neighboring interior node (zero-gradient copy). There is no residual stop.
4. Correct interior velocity by `u ← u* - dt ∇p`. Boundary velocity is still unchanged.

`NavierStokes2D::step` does not apply wall boundary conditions. `LidDrivenCavity::step` calls `solver.step` and then overwrites the four walls.

### `EulerSolver`

Stores `density`, `momentum_x`, `momentum_y`, and `energy` on an `nx * ny` grid. Pressure is `(γ - 1) (E - ½ ρ (u² + v²))`. Sound speed is `sqrt(γ p / ρ)` with `p` floored at `1e-10`.

`init_sod_shock_tube` writes a left/right density and pressure jump along `x` and sets momenta to 0.

Each interior update replaces the cell by the average of the four neighbors, then subtracts `dt` times centered flux differences. Density and momentum fluxes use the usual Euler expressions. The energy update is labeled simplified in the source: it advects `E` with velocity and does not use the `(E + p) u` flux. Those energy-flux locals are computed and then unused. Boundary cells are not updated.

### `LatticeBoltzmannD2Q9`

Nine velocities, weights `4/9`, `1/9`, `1/36`. Viscosity is `(τ - 0.5) / 3`. Collision is BGK on fluid nodes. Streaming bounce-backs at the domain edge. Solid nodes skip collision and then take bounce-back values from post-collision opposite directions.

`total_mass` sums nodal densities. `kinetic_energy` sums `½ ρ (ux² + uy²)` with no cell area.

### `AdvectionDiffusionSolver`

2D field `φ` with stored velocity arrays. `step` uses upwind first derivatives, a central Laplacian, and an extra term `tau_supg * |u| * residual`. Boundaries copy the neighboring interior value.

The `tau_supg` expression in source is

```text
h / (2 |u|) * min(1/(Pe_h + 1e-10), 1).coth() - 1 / max(Pe_h + 1e-10, 1e-10)
```

with `Pe_h = |u| h / (2 D)`. Operator precedence applies `coth` to `min(1/Pe_h, 1)`. The local `coth` helper, for `|x| ≥ 1e-4`, returns `exp(2|x|) + 1/(exp(2|x|) - 1)`.

`peclet_number(L)` is `max(|u|_∞, |v|_∞) * L / D`.

### Vortex types

`PointVortex::velocity_at` uses circulation over `2π (r² + core²)`, default core `0.01`. `VortexSystem::step` is RK2 midpoint. Circulation values are stored constants; `step` moves positions only.

`hamiltonian` sums `- Γ_i Γ_j / (4π) * ln(r² + core_i²)` over pairs `j > i`. Linear impulse is `(Σ Γ y, -Σ Γ x)`. Angular impulse is `-Σ Γ (x² + y²)`.

### Stream function and velocity potential

`StreamFunction::velocity` uses centered `∂ψ/∂y` and `-∂ψ/∂x` where those stencils fit; other nodes stay 0. `from_velocity_u` integrates `u * dy` up each column from `ψ = 0` on the bottom row.

`VelocityPotential::velocity` uses centered differences of `φ`. `init_source` writes `m/(2π) ln(r)` with `r` floored at `0.01`. `laplacian` is a 5-point stencil on interior nodes.

### Reynolds number and regimes

`regime()`:

- `Re < 1` → Creeping
- `Re < 2300` → Laminar
- `Re < 4000` → Transitional
- otherwise Turbulent

`is_laminar` is `re < 2300`, so creeping values also return true. `is_turbulent` is `re ≥ 4000`.

`friction_factor_pipe`:

- `Re < 1` returns `64.0`
- `Re < 2300` returns `64 / Re`
- otherwise Swamee–Jain: `0.25 / (log10(|e/D / 3.7 + 5.74 / Re^0.9|))²`

The source comment says “Moody correlation.”

### `LidDrivenCavity`

Unit square. `ν = lid_velocity * 1 / reynolds`. Construction does not apply wall values; callers use `apply_boundary_conditions` or `step`. `primary_vortex` returns the interior cell of largest `|ω|`. Centerline helpers copy `u` or `v` along the middle index. There is no comparison against a published cavity table in this crate.

### `AgentFlowModel`

`new` builds a square `NavierStokes2D`, a scalar solver with diffusivity `0.5 * interaction_strength`, and an LBM solver with `τ = 3 * interaction_strength + 0.5`. Reynolds number is `agent_speed * domain_size / interaction_strength`.

`init_uniform` writes the same density and velocity into the scalar field, the 2D flow, and LBM. `init_clustered` writes a Gaussian into the scalar field only; `agent_count` is used there as the Gaussian amplitude.

`step` advances the 2D flow, copies `u,v` into the scalar solver, steps the scalar field, then steps LBM. LBM densities and velocities are not written back into `flow` or `property`. `detect_clusters` returns every cell whose scalar value exceeds a threshold.

## Tests

The source defines 73 `#[test]` functions. All 73 are in `tests/integration_tests.rs`. `src/` contains 0 test functions.

What those tests actually assert, counted from the file:

- 6 of 73 tests exercise `NavierStokes1D`. 1 of those 6 (`test_ns1d_diffusion_decays`) advances the solver and checks that kinetic energy dropped. 0 of 6 check `total_momentum`.
- 6 of 73 tests exercise `NavierStokes2D`. 1 of those 6 calls `step`, and that test asserts only `time > 0`. 1 of those 6 checks `max_divergence < 0.1` on the Taylor–Green initial field and never steps.
- 7 of 73 tests exercise `EulerSolver`. The Sod test checks initial left and right densities and never calls `step`. The mass test allows 10% drift on a uniform rest field after 5 steps.
- 9 of 73 tests exercise LBM. The obstacle test checks the solid mask and never steps bounce-back. The mass-conservation test uses a rest field and a 5% tolerance.
- 6 of 73 tests exercise advection-diffusion. 0 of 6 inspect the stabilization coefficient.
- 8 of 73 tests exercise vortex types. Circulation conservation follows because `step` never changes stored `circulation`. Linear impulse is checked only on an empty system. Hamiltonian is checked to 10% after 5 steps.
- 5 of 73 tests exercise stream function / potential on mostly uniform fields.
- 11 of 73 tests exercise Reynolds-number classification and one laminar friction-factor value.
- 6 of 73 tests exercise the cavity wrapper. 0 of 6 compare a centerline to a published benchmark. The step test asserts only `time > 0`. The centerline test checks length and the lid value before any advance.
- 9 of 73 tests exercise `AgentFlowModel`. The step test asserts only `flow.time > 0`.

## Limits

- The crate implements 1D and 2D sketches only.
- `NavierStokes1D` is viscous Burgers with upwind advection and zero endpoints.
- `NavierStokes2D` stores collocated arrays, updates only interior nodes, applies no velocity boundary conditions, and runs a fixed number of Jacobi sweeps.
- `total_mass` on `NavierStokes2D` returns domain area from the array length, not a mass computed from the fields.
- The cavity type is a boundary-condition wrapper around that 2D sketch. It does not ship reference data or an error against a published profile.
- The Euler energy update advects `E` and does not apply the conservation-form energy flux printed in the file header.
- The scalar stabilization term uses `h/(2|u|) * min(1/(Pe_h + 1e-10), 1).coth() - 1 / max(Pe_h + 1e-10, 1e-10)`. For `|x| ≥ 1e-4`, the local helper returns `exp(2|x|) + 1/(exp(2|x|) - 1)`; below that it returns `1/x + x/3`.
- LBM implements D2Q9 weights, BGK, streaming, and bounce-back. The tests do not check recovery of a Navier–Stokes solution.
- `AgentFlowModel` advances LBM beside the continuum fields and does not feed LBM back into those fields.
- CI in `.github/workflows/ci.yml` runs `cargo clippy -- -D warnings`.

## Proving ground

Measured on the ProArt proving ground, 2026-12-29:

- cargo test on ProArt (CARGO_BUILD_JOBS=2): 73 passed, 0 failed.
- cargo clippy --all-targets: rc=0, 13 warning lines.
- no example/bench in repo; test counts above are the measured record.

Re-run on 2026-12-30 while reviewing this README: cargo test gave 73 passed, 0 failed, and 0 doc-tests; cargo clippy --all-targets gave rc=0 with 13 warning lines. Same numbers.

## License

MIT
