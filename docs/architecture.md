# Physalis architecture

Physalis combines an OpenPBR material lab with a CPU path tracer. The core is
pure Rust. Desktop graphics will display the CPU render and the material
diagnostics.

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
| `physalis-cli` | `physalis-render` |
| `physalis-gui` | `physalis-render`, `physalis-bsdf`, `physalis-scene` |

`physalis-math` shares glam vectors and a ray type. `physalis-bsdf` owns
serializable OpenPBR parameters that both the renderer and MaterialX
interchange can use. Front ends depend on these shared libraries.

## Glass-Box First recording

`PathTracer<R: PathRecorder>` owns its recorder. Once the integrator is in
place, it will call typed hooks for the primary ray, surface hits, next-event
estimation, surface scattering, subsurface scattering, misses, and termination.
`TerminateReason` captures how the path ended. A diagnostic recorder can retain
events for a selected pixel and expose them to a front end.

The default `NoOpRecorder` occupies zero bytes and provides empty, always-inlined
hooks. Static dispatch lets the optimizer remove the hooks and any event
values used solely by them. The hot path can use this specialization without
allocating a recording buffer or performing a runtime recorder check. M0
defines the hooks and recorder storage. The integrator will wire them in during M1.

## BSDF diagnostics

`physalis-bsdf::diagnostics` holds the data shared by render tools and the desktop
editor. A `LobeSlice` describes a cross-section for a fixed outgoing direction
and a set of incident directions in the local shading frame. These samples
will drive live BRDF plots. A `FurnaceSample` records the outgoing linear RGB
estimate under unit incident radiance. This White Furnace test will help check
energy conservation and identify missing energy in materials expected to
preserve it.

## Desktop application

M2 will add Iced for application state and controls. Its Shader widget will
use wgpu to present the progressively updated CPU render, and its Canvas widget
will draw lobe cross-sections, White Furnace results, and path overlays.
The application will use rfd for native open and save dialogs. The desktop crate
is a placeholder in M0, so the workspace builds without desktop libraries.

## Native scenes and MaterialX

`.physalis.json` is the native scene format. M0 supports a JSON document
containing a material list of OpenPBR parameter records. Geometry, cameras,
lights, and asset references can extend the native schema as their types are
implemented.

`.mtlx` is the interchange format for a planned subset of OpenPBR Surface
materials. `physalis-mtlx` translates between that subset and `OpenPbrParams`,
so scene code owns native JSON and the BSDF crate owns the material model.
The M0 parse and export APIs return `MtlxError::Unsupported`.

## Denoiser boundary

The renderer exposes a `Denoiser` trait for optional post-processing of a
linear RGB image. Implementations receive the image dimensions and input and
output buffers, and report backend-specific errors. Future work may evaluate
an optional OIDN integration through this boundary. The core builds with pure
Rust dependencies.

## Milestones

| Milestone | Planned deliverables |
| --- | --- |
| M0 - Bootstrap | Seven crates, recording and denoising interfaces, JSON round trips, and Linux and macOS CI |
| M1 - Rendering core | CPU integrator, OpenPBR scattering, path event emission, and BSDF diagnostic evaluation |
| M2 - Desktop material lab | Iced controls, wgpu preview, Canvas diagnostics, and rfd dialogs |
| M3 - Scene and material interchange | Expand native scenes and implement MaterialX import and export for the supported OpenPBR subset |
| M4 - Render refinement | Improve performance and convergence, and evaluate optional denoising |
