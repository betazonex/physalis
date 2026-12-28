# Physalis

Physalis is an OpenPBR material lab and glass-box CPU path tracer built in pure
Rust. Its goal is to let you tune a material, inspect how it scatters light, and
follow the decisions that turn a camera ray into a pixel.

- **Pure Rust.** The core builds on Linux and macOS without C or C++ build
  dependencies or system GUI packages.
- **Glass-Box First.** A generic `PathRecorder` provides hooks for individual
  path events. The material lab will pair path inspection with live BRDF lobe
  cross-sections and White Furnace diagnostics.
- **Cross-platform desktop.** The Iced and wgpu desktop shell hosts
  viewports and an inspector for the material lab.

## Workspace

| Crate | Role |
| --- | --- |
| `physalis-math` | Shared vectors and rays |
| `physalis-bsdf` | OpenPBR parameters and scattering diagnostics |
| `physalis-mtlx` | MaterialX interchange for an OpenPBR subset |
| `physalis-scene` | Native `.physalis.json` scene documents |
| `physalis-render` | CPU path tracer, recording hooks, and denoiser boundary |
| `physalis-cli` | Command-line entry point |
| `physalis-gui` | Desktop entry point |

## Roadmap

| Milestone | Scope |
| --- | --- |
| M0 - Bootstrap | Workspace, API skeletons, native scene stub, and CI |
| M1 - Rendering core | CPU path tracing, OpenPBR scattering, and diagnostic evaluation |
| M2 - Desktop material lab | Iced and wgpu preview, material editor, and live diagnostic plots |
| M3 - Scene and material interchange | Expand the native scene format and implement the OpenPBR MaterialX subset |
| M4 - Render refinement | Improve performance and convergence, and evaluate optional denoising |

The desktop shell lets you switch between Render, 3D Glass-Box, and Overlay
viewports or place Render and 3D Glass-Box side by side. See
[the architecture](docs/architecture.md) for the crate graph and planned APIs.

## Build and test

Use stable Rust with the `rustfmt` and `clippy` components. The workspace
uses Rust 2024 and declares Rust 1.88 as its minimum supported version.

```sh
cargo build --workspace
cargo run -p physalis-cli -- --help
cargo run -p physalis-gui
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
```

Run the M1 verification commands from the workspace root:

```sh
cargo run --release -p physalis-render --example noop_overhead
cargo run --release -p physalis-cli -- furnace --sweep --samples 262144 --seed 29 --tolerance 0.01
```

The benchmark checks for bit-identical RGB pixels and reports paired timings
against the same path loop compiled without recording hooks. The furnace
sweep reports directional albedo and standard error for each material, angle,
and roughness. Add `--json` for machine-readable output. The tolerance limits
the measured energy excess above unit albedo across the entire sweep.

## License

Physalis is dual-licensed under [MIT](LICENSE-MIT) OR
[Apache-2.0](LICENSE-APACHE), at your option.
