use std::fs;
use std::path::PathBuf;
use std::time::Duration;

use iced::futures::{StreamExt, future::BoxFuture};
use iced_runtime::{Action, task::into_stream};
use physalis_bsdf::BsdfOptions;
use physalis_math::Rgb;
use physalis_render::{CompiledScene, Framebuffer, preview_srgb, render};

use super::*;
use crate::file_io::tests::TestDir;
use crate::settings::{MAX_BOUNCES, MAX_DIMENSION, MAX_SPP, MAX_VOLUME_SCATTERS};

fn paused_state() -> AppState {
    let mut state = AppState::initial();
    state.paused = true;
    state.worker = Some(RenderWorker::spawn_empty().unwrap());
    state.reduce(Message::SelectPreset(ScenePreset::ALL[0]));
    finish_compile(&mut state);
    state
}

fn finish_compile(state: &mut AppState) {
    let job = state
        .compiler
        .next(&state.source, &state.materials, state.settings.multiscatter)
        .expect("pending compilation");
    state.reduce(Message::Compiled(job.revision, job.run()));
}

#[test]
fn comparison_captures_only_the_current_frame_and_keeps_hdr_and_metadata_frozen() {
    let mut state = paused_state();
    let make_frame = |generation, version, width, height| {
        Arc::new(FrameSnapshot {
            generation,
            version,
            width,
            height,
            spp: version as u32,
            samples_per_second: 0.0,
            rgba: [3.5, 0.25, 0.5, 1.0].repeat((width * height) as usize),
        })
    };
    state.reduce(Message::ComparisonSelected(ComparisonMode::Wipe));
    state.reduce(Message::ToggleComparison);
    state.reduce(Message::CaptureSnapshot);
    assert!(state.comparison.snapshot().is_none());
    assert_eq!(state.comparison.mode(), ComparisonMode::Live);

    let first = make_frame(state.generation, 1, 2, 3);
    state.reduce(Message::Exposure(2.0));
    state.reduce(Message::FrameUpdate(RenderUpdate::Frame(Arc::clone(
        &first,
    ))));
    state.reduce(Message::CaptureSnapshot);
    let snapshot = state.comparison.snapshot().unwrap();
    assert!(Arc::ptr_eq(&snapshot.frame, &first));
    assert_eq!(snapshot.frame.rgba[0..4], [3.5, 0.25, 0.5, 1.0]);
    assert_eq!(snapshot.metadata.scene, "Material Ball");
    assert_eq!(snapshot.metadata.exposure, 2.0);
    assert_eq!(snapshot.metadata.nee, state.settings.config.enable_nee);
    assert_eq!(snapshot.metadata.mis, state.settings.config.enable_mis);
    assert_eq!(snapshot.metadata.multiscatter, state.settings.multiscatter);
    assert!(!state.comparison.dimensions_differ(state.frame.as_deref()));

    for mode in ComparisonMode::ALL {
        state.reduce(Message::ComparisonSelected(mode));
        assert_eq!(state.comparison.mode(), mode);
    }
    state.reduce(Message::ToggleComparison);
    assert_eq!(state.comparison.mode(), ComparisonMode::Snapshot);
    state.reduce(Message::ToggleComparison);
    assert_eq!(state.comparison.mode(), ComparisonMode::Live);
    state.reduce(Message::ComparisonSelected(ComparisonMode::Wipe));
    state.reduce(Message::Exposure(-1.0));
    state.reduce(Message::Nee(!state.settings.config.enable_nee));
    state.reduce(Message::CaptureSnapshot);
    assert!(Arc::ptr_eq(
        &state.comparison.snapshot().unwrap().frame,
        &first
    ));
    let next = make_frame(state.generation, 2, 3, 2);
    state.reduce(Message::FrameUpdate(RenderUpdate::Frame(Arc::clone(&next))));
    assert!(state.comparison.dimensions_differ(state.frame.as_deref()));
    assert_eq!(state.comparison.snapshot().unwrap().metadata.exposure, 2.0);
    state.reduce(Message::CaptureSnapshot);
    assert_eq!(state.comparison.mode(), ComparisonMode::Wipe);
    let snapshot = state.comparison.snapshot().unwrap();
    assert!(Arc::ptr_eq(&snapshot.frame, &next));
    assert_eq!(snapshot.frame.spp, 2);
    assert_eq!(snapshot.metadata.exposure, -1.0);
    assert_eq!(snapshot.metadata.nee, state.settings.config.enable_nee);
    assert!(!state.comparison.dimensions_differ(state.frame.as_deref()));
    state.reduce(Message::ClearSnapshot);
    assert!(state.comparison.snapshot().is_none());
    assert_eq!(state.comparison.mode(), ComparisonMode::Live);
}

#[test]
fn clear_pixel_invalidates_the_pending_trace_and_overlay() {
    let mut state = paused_state();
    state.pixel_inspector.pixel = Some([4, 8]);
    state.request_trace();
    let id = state.pixel_inspector.revision;
    state.reduce(Message::ClearPixel);
    state.reduce(Message::TraceUpdate(TraceUpdate {
        id,
        result: Ok(Arc::new(PixelTrace {
            x: 4,
            y: 8,
            radiance: Rgb::ZERO,
            samples: vec![],
        })),
    }));
    assert!(state.pixel_inspector.pixel.is_none());
    assert!(state.pixel_inspector.trace.is_none());
    assert!(state.pixel_inspector.lines.is_empty());
    assert!(state.pixel_inspector.status.is_none());
}

fn assert_diagnostics_uses_render_material(state: &AppState) -> Arc<OpenPbrBsdf> {
    let target = state.diagnostics_target.as_ref().unwrap();
    let scene = &state.compiler.prepared.as_ref().unwrap().scene;
    assert!(Arc::ptr_eq(
        target,
        scene.material_bsdf(state.active_material.unwrap()).unwrap()
    ));
    Arc::clone(target)
}

#[test]
fn diagnostics_retarget_compiled_materials_and_reject_stale_updates() {
    let mut state = paused_state();
    state.diagnostics_worker = Some(DiagnosticsWorker::spawn().unwrap());
    state.refresh_diagnostics(true);
    let first = assert_diagnostics_uses_render_material(&state);
    let startup = state.diagnostics_generation;
    state.reduce(Message::SelectMaterial(1));
    let selected = assert_diagnostics_uses_render_material(&state);
    assert!(!Arc::ptr_eq(&first, &selected));
    let selected_generation = state.diagnostics_generation;
    assert!(selected_generation > startup);
    state.reduce(Message::SelectMaterial(1));
    state.reduce(Message::SelectMaterial(100));
    assert_eq!(state.diagnostics_generation, selected_generation);

    let polar = Arc::new(PolarData {
        theta_degrees: 30.0,
        slice: None,
        events: vec![],
    });
    let update = DiagnosticsUpdate {
        generation: selected_generation,
        polar: Arc::clone(&polar),
        furnace: None,
    };
    state.reduce(Message::DiagnosticsUpdate(update.clone()));
    assert!(Arc::ptr_eq(state.polar.as_ref().unwrap(), &polar));

    state.reduce(Message::CosineWeighted(true));
    state.reduce(Message::LogRadialScale(true));
    state.reduce(Message::LobeVisible(Curve::Total, false));
    assert!(state.polar_options.weighted && state.polar_options.logarithmic);
    assert!(!state.polar_options.visible(Curve::Total));
    assert_eq!(state.diagnostics_generation, selected_generation);
    state.reduce(Message::IncidentAngle(f32::NAN));
    assert_eq!(state.polar_options.theta_degrees, 30.0);
    state.reduce(Message::IncidentAngle(500.0));
    assert_eq!(state.polar_options.theta_degrees, 180.0);
    assert!(state.diagnostics_generation > selected_generation);
    state.reduce(Message::DiagnosticsUpdate(update.clone()));
    assert!(state.polar.is_none());
    assert!(Arc::ptr_eq(
        &selected,
        &assert_diagnostics_uses_render_material(&state)
    ));

    state.reduce(Message::EditMaterial(Parameter::SpecularRoughness, 0.73));
    state.reduce(Message::DiagnosticsUpdate(update.clone()));
    assert!(state.diagnostics_target.is_none() && state.polar.is_none());
    finish_compile(&mut state);
    let edited = assert_diagnostics_uses_render_material(&state);
    assert!(!Arc::ptr_eq(&selected, &edited));
    assert!(Arc::ptr_eq(
        &first,
        state
            .compiler
            .prepared
            .as_ref()
            .unwrap()
            .scene
            .material_bsdf(0)
            .unwrap(),
    ));

    state.reduce(Message::MaterialPreset(QuickPreset::ClearGlass));
    finish_compile(&mut state);
    let glass = assert_diagnostics_uses_render_material(&state);
    assert!(!Arc::ptr_eq(&edited, &glass));
    state.reduce(Message::ResetMaterial);
    finish_compile(&mut state);
    let reset = assert_diagnostics_uses_render_material(&state);
    assert!(!Arc::ptr_eq(&glass, &reset));

    state.reduce(Message::Multiscatter(false));
    assert!(state.diagnostics_target.is_none());
    finish_compile(&mut state);
    let single = assert_diagnostics_uses_render_material(&state);
    assert!(!Arc::ptr_eq(&reset, &single));

    state.reduce(Message::SelectPreset(ScenePreset(
        presets::Preset::FurnaceConductor,
    )));
    assert!(state.polar.is_none() && state.furnace.is_none());
    assert!(state.diagnostics_target.is_none());
    finish_compile(&mut state);
    let conductor = assert_diagnostics_uses_render_material(&state);
    assert_eq!(state.active_material, Some(0));
    assert!(!Arc::ptr_eq(&single, &conductor));
    state.reduce(Message::DiagnosticsUpdate(update));
    assert!(state.polar.is_none());

    let mut updates = state.diagnostics_worker.as_ref().unwrap().updates();
    let mut refined_at_current_generation = |state: &mut AppState| {
        let update = crate::diagnostics_worker::tests::next(
            &mut updates,
            state.diagnostics_generation,
            crate::diagnostics_worker::Stage::Refined,
        );
        state.reduce(Message::DiagnosticsUpdate(update));
        state.furnace.as_ref().unwrap().sweep.report.samples[0]
    };
    let single_scatter = refined_at_current_generation(&mut state);
    state.reduce(Message::Multiscatter(true));
    finish_compile(&mut state);
    let compensated = refined_at_current_generation(&mut state);
    assert_eq!(
        single_scatter.sample_count,
        physalis_bsdf::diagnostics::FURNACE_SPP
    );
    assert_eq!(compensated.sample_count, single_scatter.sample_count);
    assert!(
        compensated.directional_albedo.luminance() > single_scatter.directional_albedo.luminance()
    );
}

#[test]
fn all_openpbr_controls_are_validated_and_reset_only_the_active_material() {
    let mut state = paused_state();
    state.reduce(Message::SelectMaterial(1));
    state.reduce(Message::SelectMaterial(12));
    assert_eq!(state.active_material, Some(1));
    let baseline = state.materials.clone();

    for field in Parameter::ALL {
        let range = field.range();
        let candidate = if matches!(field, Parameter::TransmissionDispersionAbbeNumber) {
            42.5
        } else if matches!(field, Parameter::EmissionLuminance) {
            1250.0
        } else {
            0.62
        };
        let value = if (field.value(&baseline[1]) - candidate).abs() < 1e-4 {
            (*range.start() + *range.end()) * 0.25
        } else {
            candidate
        };
        state.reduce(Message::EditMaterial(field, value));
        assert_ne!(field.value(&baseline[1]), value, "{field:?}");
        assert_eq!(field.value(&state.materials[1]), value, "{field:?}");
        for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            state.reduce(Message::EditMaterial(field, invalid));
            assert_eq!(field.value(&state.materials[1]), value, "{field:?}");
        }
        state.reduce(Message::EditMaterial(field, -100_000.0));
        assert_eq!(
            field.value(&state.materials[1]),
            *range.start(),
            "{field:?}"
        );
        state.reduce(Message::EditMaterial(field, 100_000.0));
        assert_eq!(field.value(&state.materials[1]), *range.end(), "{field:?}");
        state.materials[1].validate().unwrap();
    }
    assert!(!state.materials[1].geometry_thin_walled);
    state.reduce(Message::EditMaterialThinWalled(true));
    assert!(state.materials[1].geometry_thin_walled);
    state.materials[1].validate().unwrap();
    assert_eq!(state.materials[0], baseline[0]);

    for preset in QuickPreset::ALL {
        state.reduce(Message::MaterialPreset(preset));
        let params = &state.materials[1];
        assert_eq!(*params, preset.params());
        match preset {
            QuickPreset::Matte => assert_eq!(params.specular_weight, 0.0),
            QuickPreset::Plastic => assert_eq!(params.base_metalness, 0.0),
            QuickPreset::Gold | QuickPreset::RoughMetal => assert_eq!(params.base_metalness, 1.0),
            QuickPreset::ClearGlass | QuickPreset::FrostedGlass => {
                assert_eq!(params.transmission_weight, 1.0);
            }
            QuickPreset::CarPaint => {
                assert!(params.coat_weight > 0.0 && params.base_metalness > 0.0);
            }
            QuickPreset::Velvet => assert!(params.fuzz_weight > 0.0),
            QuickPreset::SoapBubble => {
                assert!(params.thin_film_weight > 0.0 && params.geometry_thin_walled);
            }
            QuickPreset::JadeSss => {
                assert!(params.subsurface_weight > 0.0 && !params.geometry_thin_walled);
            }
            QuickPreset::ThinLeaf => {
                assert!(params.subsurface_weight > 0.0 && params.geometry_thin_walled);
            }
            QuickPreset::EmissiveGlass => {
                assert!(params.emission_luminance > 0.0 && params.transmission_weight > 0.0);
            }
        }
        params.validate().unwrap();
        OpenPbrBsdf::new(params).unwrap();
    }
    state.reduce(Message::ResetMaterial);
    assert_eq!(state.materials, baseline);
}

#[test]
fn material_sections_toggle_and_report_active_m3_features() {
    let mut state = paused_state();
    assert!(state.material_sections.is_expanded(MaterialSection::Base));
    assert!(
        state
            .material_sections
            .is_expanded(MaterialSection::Specular)
    );
    for section in [
        MaterialSection::Transmission,
        MaterialSection::Subsurface,
        MaterialSection::Coat,
        MaterialSection::Fuzz,
        MaterialSection::ThinFilm,
        MaterialSection::Emission,
        MaterialSection::Geometry,
    ] {
        assert!(!state.material_sections.is_expanded(section));
    }

    for section in MaterialSection::ALL {
        let before = state.material_sections.is_expanded(section);
        state.reduce(Message::ToggleMaterialSection(section));
        assert_eq!(state.material_sections.is_expanded(section), !before);
        state.reduce(Message::ToggleMaterialSection(section));
        assert_eq!(state.material_sections.is_expanded(section), before);
    }

    let soap = QuickPreset::SoapBubble.params();
    assert!(MaterialSection::ThinFilm.is_active(&soap));
    assert!(MaterialSection::Geometry.is_active(&soap));
    assert!(!MaterialSection::Coat.is_active(&soap));
    let car_paint = QuickPreset::CarPaint.params();
    assert!(MaterialSection::Coat.is_active(&car_paint));
    let velvet = QuickPreset::Velvet.params();
    assert!(MaterialSection::Fuzz.is_active(&velvet));
    let jade = QuickPreset::JadeSss.params();
    assert!(MaterialSection::Subsurface.is_active(&jade));
    let emissive = QuickPreset::EmissiveGlass.params();
    assert!(MaterialSection::Emission.is_active(&emissive));
    assert!(MaterialSection::Transmission.is_active(&emissive));
}

#[test]
fn preset_switches_refresh_the_scene_camera_generation_and_material_baseline() {
    let mut state = paused_state();
    for preset in ScenePreset::ALL {
        state.reduce(Message::SelectMaterial(1));
        let previous = state.generation;
        state.reduce(Message::SelectPreset(preset));
        let expected = presets::scene(preset.0, state.camera.camera().aspect_ratio).unwrap();
        assert_eq!(state.preset, Some(preset));
        assert_eq!(*state.source, expected);
        assert_eq!(state.active_material, Some(0));
        assert_eq!(state.camera.camera(), expected.camera);
        assert!(state.compiler.pending);
        state.reduce(Message::EditMaterial(Parameter::BaseWeight, 0.1));
        state.reduce(Message::ResetMaterial);
        assert_eq!(state.materials, expected.materials);
        finish_compile(&mut state);
        assert!(state.generation > previous);
    }

    let empty = Arc::new(Scene::default());
    state.install_scene(empty, None, None);
    state.reduce(Message::SelectMaterial(0));
    state.reduce(Message::ResetMaterial);
    state.reduce(Message::MaterialPreset(QuickPreset::Gold));
    assert_eq!(state.active_material, None);
    assert!(state.materials.is_empty());
}

#[test]
fn compile_jobs_coalesce_edits_reject_stale_results_and_install_the_latest_options() {
    let mut state = paused_state();
    let start = state.generation;
    state.reduce(Message::EditMaterial(Parameter::SpecularRoughness, 0.2));
    let stale = state
        .compiler
        .next(&state.source, &state.materials, state.settings.multiscatter)
        .unwrap();

    state.reduce(Message::EditMaterial(Parameter::SpecularRoughness, 0.8));
    state.reduce(Message::SelectMaterial(1));
    state.reduce(Message::EditMaterial(Parameter::BaseColor(0), 0.9));
    state.reduce(Message::Multiscatter(false));
    for _ in 0..5 {
        assert!(
            state
                .compiler
                .next(&state.source, &state.materials, false)
                .is_none()
        );
    }
    let stale_revision = stale.revision;
    state.reduce(Message::Compiled(stale_revision, stale.run()));
    assert!(state.compiler.pending);
    assert_eq!(state.generation, start);

    let latest = state
        .compiler
        .next(&state.source, &state.materials, false)
        .unwrap();
    assert!(latest.revision > stale_revision);
    state.reduce(Message::Compiled(latest.revision, latest.run()));
    assert!(!state.compiler.pending);
    assert!(
        state
            .compiler
            .next(&state.source, &state.materials, false)
            .is_none()
    );
    assert_eq!(state.generation, start + 1);

    // Queue a camera/config-only request before the worker can accept the scene request.
    state.reduce(Message::NumberInput(Number::Width, "20".into()));
    state.reduce(Message::NumberInput(Number::Height, "18".into()));
    state.reduce(Message::NumberInput(Number::Samples, "1".into()));
    state.reduce(Message::ApplyNumbers);
    assert_worker_matches_edited_scene(&mut state);
}

fn assert_worker_matches_edited_scene(state: &mut AppState) {
    let mut updates = state.worker.as_ref().unwrap().updates();
    state.reduce(Message::TogglePause);
    let frame = runtime().block_on(async {
        tokio::time::timeout(Duration::from_secs(10), async {
            loop {
                match updates.next().await.unwrap() {
                    RenderUpdate::Frame(frame) => break frame,
                    RenderUpdate::Failed { error, .. } => panic!("render failed: {error}"),
                    RenderUpdate::Started(_) => {}
                }
            }
        })
        .await
        .unwrap()
    });
    assert_eq!(frame.generation, state.generation);
    let mut source = (*state.source).clone();
    source.camera = state.camera.camera();
    source.materials = state.materials.clone();
    let reference = render(
        &CompiledScene::new_with_options(
            source,
            BsdfOptions {
                multiscatter: state.settings.multiscatter,
            },
        )
        .unwrap(),
        &state.settings.config,
    )
    .unwrap();
    assert_eq!(frame.rgba.len(), reference.pixels.len() * 4);
    assert!(
        frame
            .rgba
            .as_chunks::<4>()
            .0
            .iter()
            .zip(reference.pixels)
            .all(|(&[r, g, b, a], rgb)| Rgb::new(r, g, b) == rgb && a == 1.0)
    );
}

#[test]
fn switching_scenes_while_a_compile_is_running_rejects_the_old_scene_result() {
    let mut state = paused_state();
    state.reduce(Message::MaterialPreset(QuickPreset::Gold));
    let old = state
        .compiler
        .next(&state.source, &state.materials, true)
        .unwrap();
    state.reduce(Message::SelectPreset(ScenePreset(
        presets::Preset::FurnaceGlass,
    )));
    let generation = state.generation;
    state.reduce(Message::Compiled(old.revision, old.run()));
    assert_eq!(state.generation, generation);
    assert_eq!(state.materials.len(), 1);
    assert!(state.compiler.prepared.is_none());
    finish_compile(&mut state);
    assert!(state.generation > generation);
}

#[test]
fn integrator_settings_restart_render_but_exposure_does_not() {
    let mut state = paused_state();
    assert!(!state.settings.config.enable_sss_guiding);
    assert_eq!(state.settings.config.max_volume_scatters, 1024);
    for message in [
        Message::Nee(false),
        Message::Mis(false),
        Message::SssGuiding(true),
        Message::Sampler(SamplerKind::Independent),
    ] {
        let generation = state.generation;
        state.reduce(message);
        assert_eq!(state.generation, generation + 1);
    }
    assert!(!state.settings.config.enable_nee);
    assert!(!state.settings.config.enable_mis);
    assert!(state.settings.config.enable_sss_guiding);
    assert_eq!(state.settings.config.sampler_kind, SamplerKind::Independent);
    state.reduce(Message::SssGuiding(false));
    assert!(!state.settings.config.enable_sss_guiding);
    state.reduce(Message::Sampler(SamplerKind::Sobol));
    assert_eq!(state.settings.config.sampler_kind, SamplerKind::Sobol);

    for (number, input) in [
        (Number::Width, "999999".to_string()),
        (Number::Height, "0".to_string()),
        (Number::Samples, "999999".to_string()),
        (Number::Bounces, "999999".to_string()),
        (Number::VolumeScatters, "999999".to_string()),
        (Number::Seed, u64::MAX.to_string()),
    ] {
        state.reduce(Message::NumberInput(number, input));
    }
    state.reduce(Message::ApplyNumbers);
    let config = state.settings.config;
    assert_eq!((config.width, config.height), (MAX_DIMENSION, 1));
    assert_eq!(config.spp, MAX_SPP);
    assert_eq!(config.max_bounces, MAX_BOUNCES);
    assert_eq!(config.max_volume_scatters, MAX_VOLUME_SCATTERS);
    assert_eq!(config.seed, u64::MAX);
    assert_eq!(state.camera.camera().aspect_ratio, MAX_DIMENSION as f32);

    let generation = state.generation;
    state.reduce(Message::NumberInput(Number::Height, "-1".into()));
    state.reduce(Message::ApplyNumbers);
    assert!(state.settings_error.is_some());
    assert_eq!(state.settings.config, config);
    state.reduce(Message::Exposure(100.0));
    assert_eq!(state.settings.exposure, *EXPOSURE_RANGE.end());
    state.reduce(Message::Exposure(f32::NAN));
    state.reduce(Message::Exposure(f32::INFINITY));
    assert_eq!(state.settings.exposure, *EXPOSURE_RANGE.end());
    state.reduce(Message::Exposure(-2.5));
    assert_eq!(state.settings.exposure, -2.5);
    assert_eq!(state.generation, generation);

    state.reduce(Message::Multiscatter(false));
    assert!(state.compiler.pending);
    assert_eq!(state.generation, generation);
    finish_compile(&mut state);
    assert_eq!(state.generation, generation + 1);
}

struct MockDialog(Option<PathBuf>);

impl FileDialog for MockDialog {
    fn choose(&self, _: FileAction) -> BoxFuture<'static, Option<PathBuf>> {
        Box::pin(std::future::ready(self.0.clone()))
    }
}

fn runtime() -> tokio::runtime::Runtime {
    tokio::runtime::Builder::new_current_thread()
        .enable_time()
        .build()
        .unwrap()
}

fn drive(state: &mut AppState, first: Task<Message>, dialog: &impl FileDialog) {
    runtime().block_on(async {
        let mut tasks = vec![first];
        while let Some(task) = tasks.pop() {
            if let Some(mut stream) = into_stream(task) {
                while let Some(action) = stream.next().await {
                    let Action::Output(message) = action else {
                        panic!("expected a reducer message");
                    };
                    tasks.push(state.update(message, dialog));
                }
            }
        }
    });
}

fn file(state: &mut AppState, action: FileAction, path: Option<PathBuf>) -> String {
    let dialog = MockDialog(path);
    let task = state.update(Message::File(action), &dialog);
    assert!(state.file_busy());
    assert!(state.reduce(Message::File(action)).is_none());
    drive(state, task, &dialog);
    assert!(!state.file_busy());
    state.file_status.clone().unwrap()
}

#[test]
fn edited_scene_and_render_settings_round_trip_and_open_errors_preserve_the_scene() {
    let dir = TestDir::new();
    let path = dir.path("edited.json");
    fs::write(&path, b"previous scene").unwrap();
    let mut original = paused_state();
    original.reduce(Message::SelectMaterial(1));
    original.reduce(Message::MaterialPreset(QuickPreset::FrostedGlass));
    original.reduce(Message::Multiscatter(false));
    original.reduce(Message::CanvasGesture(Gesture::Dolly(1.0)));
    original.reduce(Message::Nee(false));
    original.reduce(Message::Mis(false));
    original.reduce(Message::Exposure(-1.25));
    original.reduce(Message::Sampler(SamplerKind::Independent));
    original.reduce(Message::NumberInput(Number::Width, "80".into()));
    original.reduce(Message::NumberInput(Number::Height, "40".into()));
    original.reduce(Message::NumberInput(Number::Seed, "345".into()));
    original.reduce(Message::ApplyNumbers);
    assert!(
        original.compiler.pending,
        "save snapshots edits before compilation"
    );

    assert!(file(&mut original, FileAction::Save, Some(path.clone())).starts_with("Saved"));
    let json = fs::read_to_string(&path).unwrap();
    let native = Scene::from_json(&json).unwrap();
    assert_eq!(native.materials, original.materials);
    assert_eq!(native.camera, original.camera.camera());
    assert!(file(&mut original, FileAction::Save, None).contains("cancelled"));
    let wrong = dir.path("edited.png");
    fs::write(&wrong, b"keep").unwrap();
    assert!(file(&mut original, FileAction::Save, Some(wrong.clone())).contains(".json"));
    assert_eq!(fs::read(wrong).unwrap(), b"keep");
    assert!(
        file(
            &mut original,
            FileAction::Save,
            Some(dir.path("missing/save.physalis.json"))
        )
        .contains("failed")
    );

    let mut loaded = paused_state();
    let old_material = assert_diagnostics_uses_render_material(&loaded);
    let generation = loaded.generation;
    assert!(file(&mut loaded, FileAction::Open, Some(path)).starts_with("Opened"));
    assert!(!Arc::ptr_eq(
        &old_material,
        &assert_diagnostics_uses_render_material(&loaded)
    ));
    assert!(loaded.generation > generation);
    assert_eq!(*loaded.source, native);
    assert_eq!(loaded.camera.camera(), original.camera.camera());
    assert_eq!(loaded.settings, original.settings);
    assert_eq!(loaded.preset, None);
    assert_eq!(loaded.active_material, Some(0));
    loaded.reduce(Message::SelectMaterial(1));
    loaded.reduce(Message::MaterialPreset(QuickPreset::Gold));
    loaded.reduce(Message::ResetMaterial);
    assert_eq!(loaded.materials, native.materials);
    finish_compile(&mut loaded);

    let generation = loaded.generation;
    let source = loaded.source.clone();
    assert!(file(&mut loaded, FileAction::Open, None).contains("cancelled"));
    let invalid = dir.path("invalid.physalis.json");
    for text in [
        "invalid JSON",
        r#"{"materials":[],"render":{"config":{"width":0}}}"#,
        r#"{"materials":[],"instances":[{"mesh_index":1,"transform":[1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]}]}"#,
    ] {
        fs::write(&invalid, text).unwrap();
        assert!(file(&mut loaded, FileAction::Open, Some(invalid.clone())).contains("failed"));
        assert!(Arc::ptr_eq(&loaded.source, &source));
        assert_eq!(loaded.generation, generation);
        assert_eq!(loaded.materials, native.materials);
        assert_eq!(loaded.settings, original.settings);
        assert_eq!(loaded.camera.camera(), native.camera);
    }
}

#[test]
fn legacy_scene_loads_and_a_late_open_cannot_clobber_a_new_preset() {
    let dir = TestDir::new();
    let path = dir.path("legacy.physalis.json");
    fs::write(&path, r#"{"materials":[]}"#).unwrap();
    let mut state = paused_state();

    let dialog = MockDialog(Some(path.clone()));
    let open = state.update(Message::File(FileAction::Open), &dialog);
    state.reduce(Message::SelectPreset(ScenePreset(
        presets::Preset::FurnaceDiffuse,
    )));
    drive(&mut state, open, &dialog);
    assert!(state.file_status.as_ref().unwrap().contains("superseded"));
    assert_eq!(
        state.preset,
        Some(ScenePreset(presets::Preset::FurnaceDiffuse))
    );
    assert!(file(&mut state, FileAction::Open, Some(path)).starts_with("Opened"));
    assert!(!state.compiler.pending);
    assert!(state.materials.is_empty());
    assert_eq!(state.active_material, None);
    assert!(state.diagnostics_target.is_none());
    assert_eq!(state.settings, Settings::default());
}

#[test]
fn exports_round_trip_linear_exr_and_exposure_mapped_png_and_report_errors() {
    let dir = TestDir::new();
    let mut state = paused_state();
    for action in [FileAction::Exr, FileAction::Png] {
        assert!(state.reduce(Message::File(action)).is_none());
        assert!(state.file_status.as_ref().unwrap().contains("No frame"));
    }
    let linear = [Rgb::new(0.18, 2.0, 16.0), Rgb::new(0.001, 0.0, 0.5)];
    let frame = Arc::new(FrameSnapshot {
        generation: state.generation,
        version: 1,
        width: 2,
        height: 1,
        spp: 1,
        samples_per_second: 1.0,
        rgba: linear
            .iter()
            .flat_map(|&rgb| {
                let [r, g, b] = rgb.to_array();
                [r, g, b, 1.0]
            })
            .collect(),
    });
    state.reduce(Message::FrameUpdate(RenderUpdate::Frame(frame)));
    state.reduce(Message::Exposure(2.5));

    let exr = dir.path("test.exr");
    assert!(file(&mut state, FileAction::Exr, Some(exr.clone())).starts_with("Exported"));
    let resolved = Framebuffer::read_exr(exr).unwrap();
    assert_eq!((resolved.width, resolved.height), (2, 1));
    assert_eq!(resolved.pixels, linear);

    let png = dir.path("test.png");
    assert!(file(&mut state, FileAction::Png, Some(png.clone())).starts_with("Exported"));
    let decoded = image::open(png).unwrap().into_rgb8();
    let expected: Vec<_> = linear
        .into_iter()
        .flat_map(|rgb| preview_srgb(rgb, 2.5).map(|channel| (255.0 * channel).round() as u8))
        .collect();
    assert_eq!(decoded.dimensions(), (2, 1));
    assert_eq!(decoded.into_raw(), expected);
    let renderer_error = Framebuffer::new(2, 1, linear.to_vec())
        .unwrap()
        .write_png(dir.path("missing/direct.png"), 2.5)
        .unwrap_err();
    assert!(matches!(
        renderer_error,
        physalis_render::RenderError::Png(_)
    ));

    let wrong = dir.path("wrong.png");
    fs::write(&wrong, b"keep").unwrap();
    assert!(file(&mut state, FileAction::Exr, Some(wrong.clone())).contains(".exr"));
    assert_eq!(fs::read(&wrong).unwrap(), b"keep");
    let extensionless = dir.path("extensionless");
    assert!(file(&mut state, FileAction::Png, Some(extensionless.clone())).contains(".png"));
    assert!(!extensionless.exists());

    let readonly = dir.path("readonly.exr");
    fs::write(&readonly, b"existing HDR").unwrap();
    let permissions = fs::metadata(&readonly).unwrap().permissions();
    let mut read_only_permissions = permissions.clone();
    read_only_permissions.set_readonly(true);
    fs::set_permissions(&readonly, read_only_permissions).unwrap();
    let status = file(&mut state, FileAction::Exr, Some(readonly.clone()));
    fs::set_permissions(&readonly, permissions).unwrap();
    assert!(status.contains("read-only"));
    assert_eq!(fs::read(readonly).unwrap(), b"existing HDR");

    assert!(file(&mut state, FileAction::Png, None).contains("cancelled"));
    for (action, path) in [
        (FileAction::Png, "missing/test.png"),
        (FileAction::Exr, "missing/test.exr"),
    ] {
        assert!(file(&mut state, action, Some(dir.path(path))).contains("failed"));
    }
    state.reduce(Message::Restart);
    assert!(state.frame.is_some());
    assert!(state.reduce(Message::File(FileAction::Png)).is_none());
}

#[test]
fn delayed_open_preserves_concurrent_document_edits() {
    let dir = TestDir::new();
    let path = dir.path("incoming.json");
    fs::write(&path, r#"{"materials":[]}"#).unwrap();
    let dialog = MockDialog(Some(path));

    for edit in [
        Message::EditMaterial(Parameter::BaseWeight, 0.25),
        Message::CanvasGesture(Gesture::Dolly(1.0)),
        Message::Nee(false),
        Message::Multiscatter(false),
        Message::Exposure(1.0),
        Message::NumberInput(Number::Width, "800".into()),
    ] {
        let mut state = paused_state();
        state.reduce(Message::NumberInput(Number::Width, "20".into()));
        state.reduce(Message::NumberInput(Number::Height, "18".into()));
        state.reduce(Message::NumberInput(Number::Samples, "1".into()));
        state.reduce(Message::ApplyNumbers);
        let task = state.update(Message::File(FileAction::Open), &dialog);
        let revision = state.document_revision;
        state.reduce(edit);
        assert!(state.document_revision > revision);
        let source = Arc::clone(&state.source);
        let materials = state.materials.clone();
        let camera = state.camera.camera();
        let settings = state.settings;
        let width = state.numbers.value(Number::Width, settings.config);
        let expected_compile = state.compiler.pending;
        let previous_generation = state.generation;
        let previous_scene = Arc::clone(&state.compiler.prepared.as_ref().unwrap().scene);
        assert_eq!(
            expected_compile,
            materials != source.materials || !settings.multiscatter
        );

        drive(&mut state, task, &dialog);
        assert_eq!(
            state.file_status.as_deref(),
            Some("Open scene superseded by document edits")
        );
        assert!(Arc::ptr_eq(&source, &state.source));
        assert_eq!(state.materials, materials);
        assert_eq!(state.camera.camera(), camera);
        assert_eq!(state.settings, settings);
        assert_eq!(state.numbers.value(Number::Width, settings.config), width);
        assert!(!state.compiler.pending);
        assert_eq!(
            state.generation,
            previous_generation + u64::from(expected_compile)
        );
        let applied_scene = &state.compiler.prepared.as_ref().unwrap().scene;
        assert_eq!(
            !Arc::ptr_eq(&previous_scene, applied_scene),
            expected_compile
        );
        if expected_compile {
            assert_worker_matches_edited_scene(&mut state);
        }
    }
}

#[test]
fn mtlx_export_and_import_round_trip_and_surface_warnings_and_errors() {
    let dir = TestDir::new();
    let mut state = paused_state();
    state.reduce(Message::SelectMaterial(1));
    state.reduce(Message::MaterialPreset(QuickPreset::CarPaint));
    state.reduce(Message::EditMaterial(Parameter::FuzzWeight, 0.25));
    state.reduce(Message::EditMaterial(Parameter::ThinFilmWeight, 0.4));
    state.reduce(Message::EditMaterial(Parameter::ThinFilmThickness, 0.45));
    state.reduce(Message::EditMaterial(Parameter::EmissionLuminance, 350.0));
    state.reduce(Message::EditMaterial(Parameter::GeometryOpacity, 0.85));
    state.reduce(Message::EditMaterialThinWalled(true));
    finish_compile(&mut state);
    let expected_params = state.materials[1].clone();

    let mtlx_path = dir.path("car_paint.mtlx");
    let status = file(&mut state, FileAction::ExportMtlx, Some(mtlx_path.clone()));
    assert!(status.starts_with("Exported"));
    assert!(!state.file_status_is_error);
    assert!(state.mtlx_error.is_none());
    let xml = fs::read_to_string(&mtlx_path).unwrap();
    assert_eq!(physalis_mtlx::parse_openpbr(&xml).unwrap(), expected_params);

    // Wrong extension on export must fail without clobbering existing files.
    let wrong = dir.path("not_mtlx.json");
    fs::write(&wrong, b"keep").unwrap();
    let bad_ext = file(&mut state, FileAction::ExportMtlx, Some(wrong.clone()));
    assert!(bad_ext.contains(".mtlx"));
    assert!(state.file_status_is_error);
    assert_eq!(fs::read(&wrong).unwrap(), b"keep");

    // Cancel preserves state cleanly.
    assert!(file(&mut state, FileAction::ExportMtlx, None).contains("cancelled"));
    assert!(!state.file_status_is_error);

    // Import exported .mtlx into material slot 0 and confirm recompile.
    state.reduce(Message::SelectMaterial(0));
    let before_generation = state.generation;
    let imported_status = file(&mut state, FileAction::ImportMtlx, Some(mtlx_path.clone()));
    assert!(imported_status.contains("Imported car_paint from car_paint.mtlx"));
    assert!(!state.file_status_is_error);
    assert!(state.mtlx_warnings.is_empty());
    assert!(state.mtlx_error.is_none());
    assert_eq!(state.materials[0], expected_params);
    assert!(!state.compiler.pending);
    assert!(state.generation > before_generation);

    // Import .mtlx with non-fatal MtlxWarning (unknown uniform input + gamut clamping).
    let warning_path = dir.path("with_warnings.mtlx");
    fs::write(
        &warning_path,
        r#"<?xml version="1.0" encoding="UTF-8"?>
<materialx version="1.39" colorspace="acescg">
  <open_pbr_surface name="SR_Warn" type="surfaceshader">
    <input name="base_color" type="color3" value="1.0, 0.0, 0.0" />
    <input name="unknown_extra_param" type="float" value="0.5" />
    <input name="coat_weight" type="float" value="0.7" />
  </open_pbr_surface>
  <surfacematerial name="WarnMat" type="material">
    <input name="surfaceshader" type="surfaceshader" nodename="SR_Warn" />
  </surfacematerial>
</materialx>
"#,
    )
    .unwrap();
    let warn_status = file(&mut state, FileAction::ImportMtlx, Some(warning_path));
    assert!(warn_status.contains("Imported WarnMat from with_warnings.mtlx"));
    assert!(warn_status.contains("warning"));
    assert!(!state.file_status_is_error);
    assert!(state.mtlx_error.is_none());
    assert!(state.mtlx_warnings.len() >= 2);
    assert!(
        state
            .mtlx_warnings
            .iter()
            .any(|w| w.kind == physalis_mtlx::MtlxWarningKind::IgnoredInput)
    );
    assert!(
        state
            .mtlx_warnings
            .iter()
            .any(|w| w.kind == physalis_mtlx::MtlxWarningKind::GamutClamped)
    );
    assert_eq!(state.materials[0].coat_weight, 0.7);
    state.reduce(Message::DismissMtlxWarnings);
    assert!(state.mtlx_warnings.is_empty());

    // Import invalid .mtlx documents and verify structured MtlxError surfacing without clobbering.
    let saved_material = state.materials[0].clone();
    let invalid_cases = [
        (
            "dtd.mtlx",
            "<!DOCTYPE materialx><materialx version=\"1.39\"/>",
            "DTD",
        ),
        (
            "nodegraph.mtlx",
            r#"<materialx version="1.39"><nodegraph name="NG"><image name="tex" type="color3"><input name="file" type="filename" value="albedo.png" /></image><output name="out" type="color3" nodename="tex" /></nodegraph><open_pbr_surface name="SR" type="surfaceshader"><input name="base_color" type="color3" nodegraph="NG" output="out" /></open_pbr_surface></materialx>"#,
            "unsupported",
        ),
        (
            "unresolved.mtlx",
            r#"<materialx version="1.39"><open_pbr_surface name="SR" type="surfaceshader"><input name="base_color" type="color3" nodename="missing_node" /></open_pbr_surface></materialx>"#,
            "unresolved",
        ),
        (
            "out_of_range.mtlx",
            r#"<materialx version="1.39"><open_pbr_surface name="SR" type="surfaceshader"><input name="coat_weight" type="float" value="2.5" /></open_pbr_surface></materialx>"#,
            "range",
        ),
    ];
    for (name, content, expected_substr) in invalid_cases {
        let bad_path = dir.path(name);
        fs::write(&bad_path, content).unwrap();
        let err_status = file(&mut state, FileAction::ImportMtlx, Some(bad_path));
        assert!(state.file_status_is_error, "{name}: {err_status}");
        assert!(state.mtlx_error.is_some(), "{name}");
        assert!(
            err_status
                .to_lowercase()
                .contains(&expected_substr.to_lowercase()),
            "{name}: {err_status}"
        );
        assert_eq!(state.materials[0], saved_material);
    }

    // Export fails with MtlxError::InvalidOptions on subnormal float.
    state.materials[0].base_weight = f32::from_bits(1);
    let subnormal_status = file(
        &mut state,
        FileAction::ExportMtlx,
        Some(dir.path("subnormal.mtlx")),
    );
    assert!(state.file_status_is_error);
    assert!(matches!(
        state.mtlx_error,
        Some(physalis_mtlx::MtlxError::InvalidOptions { .. })
    ));
    assert!(subnormal_status.contains("subnormal"));
    state.materials[0] = saved_material;

    // Concurrent edit supersedes an in-flight .mtlx import.
    let dialog = MockDialog(Some(mtlx_path));
    let task = state.update(Message::File(FileAction::ImportMtlx), &dialog);
    state.reduce(Message::EditMaterial(Parameter::BaseWeight, 0.33));
    drive(&mut state, task, &dialog);
    assert!(state.file_status.as_deref().unwrap().contains("superseded"));
    assert_eq!(state.materials[0].base_weight, 0.33);

    // Empty scene refuses Import/Export .mtlx cleanly without launching a dialog.
    state.install_scene(Arc::new(Scene::default()), None, None);
    for action in [FileAction::ImportMtlx, FileAction::ExportMtlx] {
        assert!(state.reduce(Message::File(action)).is_none());
        assert!(state.file_status_is_error);
        assert!(
            state
                .file_status
                .as_deref()
                .unwrap()
                .contains("No active material")
        );
    }
}

#[test]
fn furnace_lobe_visibility_toggles_without_restarting_diagnostics() {
    let mut state = paused_state();
    state.diagnostics_worker = Some(DiagnosticsWorker::spawn().unwrap());
    state.refresh_diagnostics(true);
    let generation = state.diagnostics_generation;
    for lobe in [LobeKind::Coat, LobeKind::Fuzz, LobeKind::Subsurface] {
        assert!(state.furnace_options.visible(lobe));
        state.reduce(Message::FurnaceLobeVisible(lobe, false));
        assert!(!state.furnace_options.visible(lobe));
        assert_eq!(state.diagnostics_generation, generation);
        state.reduce(Message::FurnaceLobeVisible(lobe, true));
        assert!(state.furnace_options.visible(lobe));
    }
}
