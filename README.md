# Physalis

Physalis is an OpenPBR material lab and glass-box CPU path tracer built in pure
Rust. Its goal is to let you tune a material, inspect how it scatters light, and
follow the decisions that turn a camera ray into a pixel.

- **Pure Rust.** The workspace builds on Linux, macOS, and Windows without C or
  C++ build dependencies or Linux development packages.
- **Glass-Box First.** A generic `PathRecorder` hooks into individual path
  events with zero-overhead static dispatch for production passes and full
  per-bounce inspection in the desktop app and CLI.
- **Desktop Material Lab (`v0.1`).** The Iced 0.14 and `wgpu` desktop app
  combines progressive CPU path tracing, a linear HDR WGSL viewport, OpenPBR
  editing, live BRDF/furnace diagnostics, 3D ray visualization, and A/B
  snapshot comparison.

## Features

- **Progressive CPU path tracer & WGSL HDR viewport:** Real-time exposure
  control (`-8.0` to `+8.0 EV`), `Fit` / `1:1` pixel-grid display, interactive
  pan/zoom and camera orbit/pan/dolly, and `Render`, `3D Glass-Box`, `Overlay`,
  and `Split` viewport layouts.
- **OpenPBR Surface 1.1.1:** Uniform base, anisotropic GGX specular, dielectric
  transmission, coat, fuzz, Airy thin-film iridescence, thin-walled glass and
  subsurface scattering, and solid random-walk subsurface scattering with
  optional Dwivedi guiding. Mesh emission converts nit to radiometric units at
  683 lm/W and accounts for one-way coat and fuzz attenuation. Geometry opacity
  applies to camera paths and shadow transmittance. Meshes support vertex
  normals and tangents.
- **MaterialX 1.39:** Import and export uniform OpenPBR materials in the CLI
  and desktop Material Lab. The pure-Rust `roxmltree` reader handles units and
  converts `lin_rec709`, `acescg`, and `srgb_texture` values.
- **Live diagnostics:** Polar BRDF lobe cross-sections (total and per-lobe
  luminance, cosine-weighted and log-radius toggles, ideal delta event
  indicators) paired with a White Furnace directional albedo sweep and
  PASS/FAIL energy-conservation badge.
- **Pixel Ray Inspector & 3D Glass-Box viewport:** Click any pixel in the live
  render to trace sample paths, step through individual surface hits, inspect
  normals, lobes, BSDF/PDF/MIS weights, and NEE shadow rays, and visualize rays
  in 3D or overlaid on the render.
- **A/B Snapshot Comparison:** Freeze the current linear HDR frame as Snapshot
  A with capture metadata (scene, dimensions, SPP, capture exposure, and
  MIS/NEE/Multiscatter flags), then compare against Live (B) via `Live (B)`,
  `Snapshot (A)`, `Split Wipe (A | B)` with an interactive draggable divider,
  or `Abs Difference` (`|A - B|` with `1–16x` gain).
- **Scene and image I/O:** Built-in preview scenes (`Material Ball`, `Furnace
  Diffuse`, `Furnace Conductor`, `Furnace Glass`, `M3 Verification`), native
  `.physalis.json` open and save (including sample scenes in `scenes/`), and
  linear `.exr` or tonemapped `.png` export.

## Quick start

### Launch from source

Use stable Rust with the `rustfmt` and `clippy` components. The workspace uses
Rust 2024 and declares Rust 1.88 as its minimum supported version.

```sh
# Launch the desktop Material Lab
cargo run --release -p physalis-gui

# Show CLI subcommands and options
cargo run --release -p physalis-cli -- --help

# Render a sample scene or built-in preset to PNG or linear EXR
cargo run --release -p physalis-cli -- render scenes/material-ball.physalis.json --width 480 --height 320 --spp 64 --output material-ball.png
cargo run --release -p physalis-cli -- render scenes/cornell-box.physalis.json --width 400 --height 400 --spp 64 --output cornell-box.exr
cargo run --release -p physalis-cli -- render --builtin material-ball --width 480 --height 320 --spp 64 --output preview.png

# Inspect a single pixel's traced paths as JSON
cargo run --release -p physalis-cli -- inspect-pixel scenes/cornell-box.physalis.json --width 256 --height 256 --spp 8 --x 128 --y 128

# Compare two linear EXR renders
cargo run --release -p physalis-cli -- diff first.exr second.exr
```

Sample native scenes are included in
[scenes/material-ball.physalis.json](scenes/material-ball.physalis.json) and
[scenes/cornell-box.physalis.json](scenes/cornell-box.physalis.json) and can be
opened directly in `physalis-gui` via **Open scene** or rendered with
`physalis-cli`.

## Desktop controls & shortcuts

### Viewport mouse controls

- **Render canvas (`Image` mode):** Left-click to inspect a pixel in Live (B);
  drag to pan; scroll to zoom around the cursor.
- **Render canvas (`Camera` mode):** Left-click to inspect a pixel in Live (B);
  left-drag to orbit; right-drag to pan; scroll to dolly.
- **3D Glass-Box viewport (standalone or in `Split`):** Left-drag to orbit;
  right-drag to pan; scroll to dolly. Pixel ray picking is available in the
  Render canvas (`Render`, `Overlay`, or the Render pane of `Split`, excluding
  `Snapshot (A)` and wipe-divider drags) and not in the standalone 3D view.
- **Split Wipe (`A | B`):** Drag the vertical divider directly on the canvas or
  use the `0–100%` wipe slider. Divider drags do not trigger pixel picking.

### Keyboard shortcuts

| Key | Action |
| --- | --- |
| `Space` | Pause or resume progressive rendering |
| `R` | Reset the render camera to the scene's home view |
| `A` | Toggle between `Live (B)` and `Snapshot (A)` (selects `Snapshot (A)` first from Wipe or Difference) |
| `C` | Capture or recapture Snapshot A from the current render |
| `1` | Switch viewport to `Render` |
| `2` | Switch viewport to `3D Glass-Box` |
| `3` | Switch viewport to `Overlay` |
| `4` | Switch viewport to `Split` (`Render` + `3D Glass-Box`) |
| `Esc` | Clear the selected pixel and ray overlay |

Modified key presses (`Ctrl`, `Shift`, `Alt`, `Super`/`Cmd`) and key repeats are
ignored, and shortcuts are suppressed while a text input has focus.

## Supported platforms

| Platform | Architecture | Distribution | Graphics & OS notes |
| --- | --- | --- | --- |
| Linux | `x86_64` | Prebuilt `.tar.gz` release & Cargo source build | Vulkan / GL via `wgpu`; X11 or XWayland windowing and XDG Desktop Portal file dialogs; pure-Rust build |
| macOS | `aarch64` | Prebuilt `.tar.gz` release & Cargo source build | Metal via `wgpu`; native file dialogs |
| macOS | `x86_64` | Cargo source build | Metal via `wgpu`; native file dialogs |
| Windows | `x86_64` (`x86_64-pc-windows-msvc`) | Prebuilt `.zip` release & Cargo source build | DX12 / Vulkan via `wgpu` (including WARP); native file dialogs; release `physalis-gui.exe` hides the console window |

**Windows SmartScreen note:** Prebuilt Windows release binaries are currently
unsigned, so Windows SmartScreen may display an unrecognized-app warning on
first launch. You can verify the release checksum in `SHA256SUMS.txt` and choose
to run the binary, or build directly from source with Cargo.

## Workspace

| Crate | Role |
| --- | --- |
| `physalis-math` | Shared vectors, transforms, samplers, and rays |
| `physalis-bsdf` | OpenPBR parameters, scattering, and diagnostic evaluation |
| `physalis-mtlx` | MaterialX interchange for uniform OpenPBR Surface 1.1.1 |
| `physalis-scene` | Native `.physalis.json` scene documents, BVH, and built-in presets |
| `physalis-render` | CPU path tracer, recording hooks, EXR/PNG I/O, and denoiser boundary |
| `physalis-cli` | Command-line entry point (`render`, `furnace`, `inspect-pixel`, `diff`, `mtlx`) |
| `physalis-gui` | Desktop Material Lab entry point |

See [the architecture](docs/architecture.md) for the crate dependency graph,
desktop module layout, shader pipeline, and CI/release workflows.

## Roadmap

| Milestone | Status | Scope |
| --- | --- | --- |
| M0 - Bootstrap | Completed | Workspace, API skeletons, native scene stub, and CI |
| M1 - Rendering core | Completed | CPU path tracing, OpenPBR scattering, path recording, and BSDF diagnostics |
| M2 - Desktop Material Lab (`v0.1`) | Completed | Iced/wgpu HDR viewport, Material Lab, live diagnostic plots, Pixel Ray Inspector, 3D Glass-Box, A/B comparison, and release packaging |
| M3 - Scene and material interchange | Completed | Uniform OpenPBR Surface 1.1.1, MaterialX 1.39, and verification presets |
| M4 - Render refinement | Planned | Improve performance and convergence, and evaluate optional OIDN through the `Denoiser` trait |

2D image textures, image-based normal maps, and MaterialX
`<nodegraph>`, `<image>`, and `<normalmap>` are deferred.

## Build, test, and verify

```sh
cargo build --workspace
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
```

Run the M3 verification commands from the workspace root.

```sh
cargo run --release -p physalis-render --example noop_overhead
cargo run --release -p physalis-cli -- furnace --sweep --spp 262144 --seed 0 --tolerance 0.01
cargo test --release -p physalis-render --test volume white_subsurface_sphere_high_spp -- --ignored --nocapture
cargo run --release -p physalis-cli -- render --builtin m3-verification --width 480 --height 320 --spp 64 --sss-guiding --output m3.exr
```

The benchmark checks for bit-identical RGB pixels and reports paired timings
against the same path loop compiled without recording hooks. The furnace sweep
reports directional albedo and standard error for each material, angle, and
roughness, with three azimuths for anisotropic materials. Add `--json` for
machine-readable output. The tolerance limits the measured energy excess
above unit albedo across the entire sweep. Run the gallery render with and
without `--sss-guiding` to compare the two solid subsurface estimators.

## License

Physalis is dual-licensed under [MIT](LICENSE-MIT) OR
[Apache-2.0](LICENSE-APACHE), at your option. The bundled IBM Plex fonts are
licensed under the
[SIL Open Font License 1.1](crates/physalis-gui/assets/fonts/OFL.txt)
(packaged as `OFL.txt` in release archives).
