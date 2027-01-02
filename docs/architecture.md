# Physalis architecture

Physalis combines an OpenPBR material lab with a glass-box CPU path tracer. The
workspace is pure Rust (`edition = "2024"`, MSRV Rust `1.88`,
`unsafe_code = "forbid"`), with Iced 0.14 and `wgpu` v27 powering the desktop
application.

## Workspace dependencies

Each row lists the direct dependencies within the workspace. Dependencies
always point to an earlier row, so the graph is acyclic.

| Crate | Direct workspace dependencies |
| --- | --- |
| `physalis-math` | None |
| `physalis-bsdf` | `physalis-math` |
| `physalis-mtlx` | `physalis-bsdf` |
| `physalis-scene` | `physalis-math`, `physalis-bsdf`, `physalis-mtlx` |
| `physalis-render` | `physalis-math`, `physalis-bsdf`, `physalis-scene` |
| `physalis-cli` | `physalis-bsdf`, `physalis-math`, `physalis-mtlx`, `physalis-scene`, `physalis-render` |
| `physalis-gui` | `physalis-render`, `physalis-bsdf`, `physalis-mtlx`, `physalis-scene`, `physalis-math` |

`physalis-math` shares `glam` vectors, transforms, samplers, and ray types.
`physalis-bsdf` owns serializable OpenPBR parameters that both the renderer and
MaterialX interchange use. Front ends depend on these shared libraries.

## Glass-Box First recording

`PathTracer<R: PathRecorder>` owns its recorder. The integrator calls typed
hooks for primary rays, surface hits, next-event estimation, scattering,
environment misses, emitter hits, and termination. The recorder interface also
defines a hook for subsurface events. `TraceRecorder` groups events by sample
and bounce, recording the radiance and `TerminateReason` for each completed
path. `render_pixel_trace` uses it to expose a selected pixel's paths to front
ends such as `physalis-cli inspect-pixel` and the desktop Pixel Ray Inspector.

The default `NoOpRecorder` occupies zero bytes and provides empty, always-inlined
hooks. Static dispatch lets the optimizer remove the hooks and any event values
used solely by them. Tiled frame rendering uses this specialization and shares
the pixel sampling loop with recorded re-traces.

## OpenPBR scattering and volume transport

`physalis-bsdf` implements uniform OpenPBR Surface 1.1.1 scattering with base
diffuse, anisotropic GGX, dielectric transmission, coat, fuzz, and Airy
thin-film interference. It also handles thin-walled glass and thin-walled
diffuse subsurface transmission. `physalis-scene` carries optional vertex
normals and tangents used to build shading frames and orient anisotropy.

`physalis-render` tracks solid dielectric and subsurface media with a medium
stack. Its homogeneous random walk uses the material radius, RGB radius
scale, and phase anisotropy. Optional Dwivedi guiding biases flight distances
and directions while accounting for the proposal densities in throughput.
Lossless white media use the unguided limit of that proposal.

## Mesh emission and visibility

OpenPBR emission converts luminance to radiance at 683 lumens per watt. A
present surface emits on both sides through one coat and fuzz transmission leg.
The compiled scene samples placed emissive triangles by world-space area times
their uncoated luminance and opacity. At extreme power ratios the distribution
mixes in uniform triangle selection so visible low-power emitters remain
practical to sample. The resulting discrete bin masses are shared by
next-event estimation and hit-side MIS. The distribution occupies one light
selection slot alongside explicit emitters and the environment. Direct
emitter hits and next-event estimation use the same shading frame and
solid-angle density for MIS.

Camera and scattering rays sample geometry opacity before shading. An absent
surface leaves throughput and scatter depth unchanged. Traversal resumes with
an exclusive double-precision hit parameter and a stable triangle order.
Direct light sampling integrates emitter opacity and shadow transmittance
deterministically. At coplanar endpoints, explicit area lights take precedence
over meshes using the triangle planes to resolve differences in ray parameters.
All-hole shadow paths use ordinary emitter MIS. Paths with at least one
straight-through thin-sheet delta use unit weight for direct light sampling
from the preceding continuous vertex, within the remaining scatter budget.
The corresponding BSDF paths defer endpoint emission to that estimator when
it is enabled and can sample the emitter. Rough transmission and bulk
refraction remain path-scattering events.

## Progressive rendering

`ProgressiveFramebuffer` keeps linear sums and sample counts for each pixel.
The integrator schedules tiles on Rayon and adds samples in absolute index
order within each pixel. Whole-frame and region passes use the same engine.
`resolve` averages the samples into a linear RGB image for display or export.

## BSDF diagnostics

`OpenPbrBsdf` validates material parameters and builds directional albedo tables
once per material. The evaluator and sampler share the local shading frame,
with `+Z` pointing toward the exterior. The sampler reports solid-angle
densities for continuous scattering and probability masses for delta events.

`physalis-bsdf::diagnostics` serves both `physalis-cli` and `physalis-gui`.
`lobe_cross_section` and `adaptive_lobe_cross_section` sample the continuous
BSDF and its cosine-weighted lobe contributions in the plane of incidence.
`white_furnace` and `white_furnace_with_cancel_check` integrate the BSDF under
a unit environment, including delta events, with a deterministic sampler. They
report outgoing radiance, directional albedo and its standard error, and the
largest measured albedo excess. Directional albedo removes the transmission IOR
factor so the energy bound applies from either medium. The CLI sweep covers
base materials, anisotropy in multiple azimuths, coat, fuzz, thin film, and
thin-walled materials and their combinations. The solid white-volume sphere
test checks transport through the interior under uniform unit radiance.
The M3 Verification gallery also drives the paired no-op recorder benchmark.

## Desktop application (`physalis-gui`)

The desktop Material Lab uses `iced 0.14` (`wgpu` v27, `canvas`, `tokio`,
`advanced`, `x11`, `advanced-shaping`), bundled IBM Plex fonts, and pure-Rust
`rfd` dialogs. In release builds on Windows, `crates/physalis-gui/src/main.rs`
enables `#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]` so
launching `physalis-gui.exe` does not open a console window.

### Module layout

`physalis-gui` exposes three reusable library modules in `lib.rs` (shared with
integration tests) and organizes the desktop UI in binary modules under
`crates/physalis-gui/src/`:

| Module | Responsibility |
| --- | --- |
| `gpu_bytes` (lib) | Safe little-endian packing (`pack_vec4`, `pack_mat4`, 16-byte WGSL alignment) under `unsafe_code = "forbid"` |
| `render_worker` (lib) | Background progressive CPU render thread, generation-ordered cancellation/pause mailbox, and immutable `FrameSnapshot` updates |
| `trace_worker` (lib) | Dedicated latest-wins background pixel tracing thread (`INSPECT_SPP` `1..=64`) keeping click latency independent of diagnostics |
| `app` | Iced application setup, top/scene/status toolbars, viewport layout, and inspector tabs (`Material`, `Render`, `Diagnostics`, `Paths`) |
| `state` | `AppState`, `Message`, `ViewportMode`, `InspectorTab`, `ScenePreset`, `PixelInspector`, subscriptions, and deterministic state reducer |
| `comparison` | A/B comparison state (`Comparison`, `ComparisonMode`, `Snapshot`, `SnapshotMetadata`), immutable `Arc<FrameSnapshot>` capture, wipe (`0..=1`) and gain (`1..=16`) clamping |
| `shortcuts` | Single-key shortcut mapping (`Space`, `R`, `A`, `C`, `1`–`4`, `Esc`), modifier/repeat filtering, and widget-focus suppression via `focusable::count()` |
| `render_canvas` + `render_canvas.wgsl` + `display_color.wgsl` | `iced::widget::shader::Program` for linear HDR display, exposure tonemapping, A/B comparison modes, wipe-divider dragging, mouse gestures, and pixel picking |
| `glass_viewport` + `glass_viewport.wgsl` + `glass_geometry` | Depth-tested 3D wireframe and ray-path renderer (`GlassPipeline`, `GlassView`, `SceneLines`, lobe color coding, hit/normal/NEE markers) |
| `viewport` | `ViewportTransform` for `Fit` / `1:1` HiDPI pixel-grid snapping, cursor-anchored zoom, pan, and raster hit-testing |
| `camera_controller` | Orbit, pan, dolly, home reset, and aspect-ratio tracking for both render and standalone 3D Glass-Box cameras |
| `material` | OpenPBR parameter descriptors, 6 quick presets, incremental `Prepared` scene updates, and single-in-flight coalescing `Compiler` |
| `settings` | Validated desktop render `Settings` (`RenderConfig`, `multiscatter`, `exposure`) and numeric text-input parsing (`NumberInputs`) |
| `diagnostics_worker` + `diagnostics_plots` | Generation-coalesced background diagnostics worker and cached Iced Canvas plots (`PolarPlot`, `FurnacePlot`) |
| `file_io` | `FileDialog` trait, `NativeDialog` backed by `rfd`, async `FileJob` open/save/export, and atomic staged `replace_file` writes |
| `fonts` | Bundled `IBM Plex Sans` (Regular/Medium) and `IBM Plex Mono` (Regular) embedded via `include_bytes!` |

### Background workers and coalescing

- **BSDF compilation (`material::Compiler`):** At most one edit compilation runs
  at a time; edits during an in-flight compile advance the desired revision so
  completion immediately launches one job for the latest parameters.
- **Progressive rendering (`render_worker::RenderWorker`):** Receives prepared
  `CompiledScene` updates and enforces strict generation ordering across scene,
  material, camera, and setting changes. Completed passes are wrapped in
  immutable `Arc<FrameSnapshot>` buffers so A/B capture freezes Snapshot A
  without copying pixels.
- **Diagnostics (`diagnostics_worker::DiagnosticsWorker`):** Reuses the compiled
  `OpenPbrBsdf`, coalesces requests by generation, and cancels obsolete furnace
  sweeps between trials. The Polar BRDF plot evaluates continuous lobe luminance
  and delta events in the plane of incidence; the White Furnace plot shows
  exterior RGB and luminance with `±1σ` error bars and computes its PASS/FAIL
  badge from the full two-sided sweep (`8192` trials per angle, seed `0`,
  `0.01` tolerance) after a `256`-trial preview.
- **Pixel tracing (`trace_worker::TraceWorker`):** Runs on its own thread with a
  latest-wins watch channel so pixel clicks remain responsive while diagnostics
  or progressive passes run.

### Rendering and WGSL shader architecture

`RenderCanvas` implements Iced's custom `shader::Program` and owns both the HDR
tonemap/comparison pipeline (`CanvasPipeline`) and the 3D line pipeline
(`GlassPipeline`):

- **Linear HDR upload:** Live (`live_hdr`) and frozen snapshot (`snapshot_hdr`)
  frames are uploaded into `wgpu::TextureFormat::Rgba32Float` textures. Uploads
  track the last `Weak<FrameSnapshot>` pointer so unchanged frames are not
  re-uploaded, and pack `f32` channels using safe `to_le_bytes()` loops with
  zero `unsafe` code.
- **Two-bind-group layout & `textureLoad`:** `render_canvas.wgsl` uses exactly
  two bind groups (`@group(0)` for the 64-byte `Display` uniform buffer packed
  with `gpu_bytes::pack_vec4`; `@group(1)` for `live_hdr` and `snapshot_hdr`
  unfilterable float textures). Sampling uses `textureLoad` against each
  texture's own `textureDimensions`, which works on downlevel adapters including
  DX12 WARP without requiring float filtering and aligns differently sized A/B
  frames by normalized image coordinates in `Split Wipe` and `Abs Difference`
  modes. In `Snapshot (A)` mode, viewport framing uses Snapshot A's own
  dimensions and aspect ratio.
- **Exposure, A/B diff, and linear/sRGB target parity:** `render_canvas.wgsl`
  applies overflow-safe Reinhard tonemapping by folding exposure and `|A - B|`
  gain (`1–16x`) into the knee denominator. Both `render_canvas.wgsl` and
  `glass_viewport.wgsl` share `display_color.wgsl` (`palette_rgb`), checking
  `format.is_srgb()` so UI overlays (crosshair marker, wipe divider, ray lines)
  and tonemapped image pixels match identically on both linear and sRGB
  swapchain targets.
- **3D Glass-Box depth pass:** `GlassPipeline` renders scene wireframes and
  traced paths as `LineList` primitives with a `Depth32Float` buffer using
  reversed-Z (`CompareFunction::GreaterEqual`) and an infinite far plane, either
  standalone (`3D Glass-Box` / `Split`) or composited over `Live (B)`
  (`Overlay`).

## Native scenes and MaterialX

`.physalis.json` is the native scene format. It stores OpenPBR materials,
camera, environment, lights, meshes, and optional mesh instances. Desktop saves
include an optional `render` object with `config`, `multiscatter`, and
`exposure` fields; opening a document without `render` preserves the desktop's
current render settings. Sample scenes ship in `scenes/`
(`scenes/material-ball.physalis.json` and `scenes/cornell-box.physalis.json`).
The renderer's EXR and PNG writers export linear HDR pixels and
exposure-adjusted Reinhard sRGB pixels, respectively.

`.mtlx` is the interchange format for the MaterialX 1.39 uniform OpenPBR Surface
1.1.1 parameter set. `physalis-mtlx` provides a pure-Rust `roxmltree`-backed reader
and a deterministic XML writer that translate between `<surfacematerial>` /
`<open_pbr_surface>` documents and `OpenPbrParams`, handling distance/luminance
unit conversions, color space conversions (`lin_rec709`, `acescg` / `lin_ap1`,
`srgb_texture`, and `none` for data inputs), structured line/column diagnostics,
and strict security limits (16 MiB size cap, DTD/XXE and XInclude rejection).
`physalis-cli` exposes `mtlx validate`, `mtlx inspect`, and `mtlx convert`, and
supports direct `.mtlx` material loading in `render`, `inspect-pixel`, and
`furnace`. Native JSON remains in `physalis-scene` and the material model in
`physalis-bsdf`. The desktop app can open and save the selected material as
MaterialX. The M3 interchange scope covers uniform inputs. 2D image textures,
image-based normal maps, and MaterialX `<nodegraph>`, `<image>`, and
`<normalmap>` are deferred.

## Denoiser boundary

The renderer exposes a `Denoiser` trait for optional post-processing of a
linear RGB image. Implementations receive image dimensions and input/output
buffers and report backend-specific errors. Future work in M4 may evaluate an
optional OIDN integration through this boundary while keeping the core pure
Rust.

## Platform support, CI, and release packaging

### Platform backends

- **Linux (`x86_64`):** Uses X11 (or XWayland) via Iced's `x11` feature and XDG
  Desktop Portal file dialogs via `rfd` (`xdg-portal` + `tokio`), loading
  desktop libraries at runtime so no C/C++ toolchain or Linux GUI `-dev`
  packages are required to compile.
- **macOS (`aarch64`, `x86_64`):** Uses Metal via `wgpu` and native AppKit file
  dialogs via `rfd`.
- **Windows (`x86_64-pc-windows-msvc`):** Uses DX12/Vulkan via `wgpu`
  (including WARP compatibility via unfilterable `Rgba32Float` `textureLoad`),
  native Win32 file dialogs via `rfd`, and `windows_subsystem = "windows"` in
  release builds.

### Workflows

| Workflow | Trigger | Purpose |
| --- | --- | --- |
| `.github/workflows/ci.yml` | Push to `main`, pull requests, manual | Runs `cargo fmt --check`, `cargo clippy --locked`, and `cargo test --locked` on `ubuntu-latest` with `CC=/bin/false`, `CXX=/bin/false`, and `PKG_CONFIG=/bin/false` to enforce the pure-Rust build guarantee |
| `.github/workflows/macos-verify.yml` | Manual (`workflow_dispatch`) | On-demand `fmt`, `clippy`, and `test` verification on `macos-latest` |
| `.github/workflows/windows-verify.yml` | Manual (`workflow_dispatch`) | On-demand `fmt`, `clippy`, and `test` verification on `windows-latest` |
| `.github/workflows/release.yml` | Tag push `v*`, manual (`workflow_dispatch`) | Builds and packages release archives for Windows `x86_64` (`.zip`), Linux `x86_64` (`.tar.gz`, with the pure-Rust env guard), and macOS `aarch64` (`.tar.gz`) |

Each archive created by `.github/workflows/release.yml` bundles `physalis-gui`,
`physalis-cli`, `README.md`, `LICENSE-MIT`, `LICENSE-APACHE`, `OFL.txt`, and
`scenes/`. Every matrix job extracts its archive, asserts all required files
are present and non-empty, and smoke-tests the packaged `physalis-cli` against
both sample scenes. A downstream job generates and verifies `SHA256SUMS.txt`.
Manual `workflow_dispatch` runs upload all archives and checksums as workflow
artifacts without creating a GitHub Release; `v*` tag pushes run the final
publish job (the only job granted `contents: write`) to attach all archives and
`SHA256SUMS.txt` to the GitHub Release.

## Milestones

| Milestone | Status | Scope |
| --- | --- | --- |
| M0 - Bootstrap | Completed | Seven crates, recording and denoising interfaces, JSON round trips, and Linux/macOS CI |
| M1 - Rendering core | Completed | CPU integrator, OpenPBR scattering, path event emission, and BSDF diagnostic evaluation |
| M2 - Desktop Material Lab (`v0.1`) | Completed | Iced/wgpu HDR viewport, Material Lab, Canvas diagnostics, Pixel Ray Inspector, 3D Glass-Box, A/B comparison, `rfd` dialogs, and cross-platform release packaging |
| M3 - Scene and material interchange | Planned | Expand native scenes and implement MaterialX import and export for the supported OpenPBR subset |
| M4 - Render refinement | Planned | Improve performance and convergence, and evaluate optional denoising |
