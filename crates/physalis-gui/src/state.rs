use std::fmt;
use std::sync::Arc;

use iced::{Subscription, Task, widget::canvas};
use physalis_bsdf::{LobeKind, OpenPbrBsdf, OpenPbrParams};
use physalis_gui::render_worker::{FrameSnapshot, RenderUpdate, RenderWorker};
use physalis_gui::trace_worker::{INSPECT_SPP, TraceRequest, TraceUpdate, TraceWorker};
use physalis_mtlx::{MtlxError, MtlxWarning};
use physalis_render::{PixelTrace, RenderConfig, SamplerKind};
use physalis_scene::{Camera, Scene, presets};

use crate::camera_controller::CameraController;
use crate::comparison::{Comparison, ComparisonMode, SnapshotMetadata};
use crate::diagnostics_plots::{Curve, FurnaceOptions, PolarOptions};
use crate::diagnostics_worker::{DiagnosticsUpdate, DiagnosticsWorker, FurnaceData, PolarData};
use crate::file_io::{FileAction, FileDialog, FileJob, FileOutcome};
use crate::glass_geometry::{SceneLines, Vertex, path_lines};
use crate::glass_viewport::GlassView;
use crate::material::{
    Compiler, MaterialSection, MaterialSections, Parameter, Prepared, QuickPreset,
};
use crate::render_canvas::{EXPOSURE_RANGE, Gesture, InteractionMode};
use crate::settings::{Number, NumberInputs, Settings};
use crate::shortcuts::{self, Shortcut};
use crate::viewport::ViewportTransform;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) enum ViewportMode {
    #[default]
    Render,
    GlassBox3D,
    Overlay,
}

impl ViewportMode {
    pub(crate) const ALL: [Self; 3] = [Self::Render, Self::GlassBox3D, Self::Overlay];

    pub(crate) const fn label(self) -> &'static str {
        match self {
            Self::Render => "Render",
            Self::GlassBox3D => "3D Glass-Box",
            Self::Overlay => "Overlay",
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) enum InspectorTab {
    #[default]
    Material,
    Render,
    Diagnostics,
    PathInspector,
}

impl InspectorTab {
    pub(crate) const ALL: [Self; 4] = [
        Self::Material,
        Self::Render,
        Self::Diagnostics,
        Self::PathInspector,
    ];

    pub(crate) const fn label(self) -> &'static str {
        match self {
            Self::Material => "Material",
            Self::Render => "Render",
            Self::Diagnostics => "Diagnostics",
            Self::PathInspector => "Paths",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ScenePreset(pub(crate) presets::Preset);

impl ScenePreset {
    pub(crate) const ALL: [Self; 5] = [
        Self(presets::Preset::MaterialBall),
        Self(presets::Preset::FurnaceDiffuse),
        Self(presets::Preset::FurnaceConductor),
        Self(presets::Preset::FurnaceGlass),
        Self(presets::Preset::M3Verification),
    ];
}

impl fmt::Display for ScenePreset {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self.0 {
            presets::Preset::MaterialBall => "Material Ball",
            presets::Preset::FurnaceDiffuse => "Furnace Diffuse",
            presets::Preset::FurnaceConductor => "Furnace Conductor",
            presets::Preset::FurnaceGlass => "Furnace Glass",
            presets::Preset::M3Verification => "M3 Verification",
        })
    }
}

#[derive(Clone)]
pub(crate) enum Message {
    Shortcut(Shortcut),
    CaptureSnapshot,
    ClearSnapshot,
    ComparisonSelected(ComparisonMode),
    ToggleComparison,
    WipePosition(f32),
    DifferenceGain(f32),
    ViewportSelected(ViewportMode),
    SplitViewToggled(bool),
    InspectorTabSelected(InspectorTab),
    FrameUpdate(RenderUpdate),
    DiagnosticsUpdate(DiagnosticsUpdate),
    IncidentAngle(f32),
    CosineWeighted(bool),
    LogRadialScale(bool),
    LobeVisible(Curve, bool),
    FurnaceLobeVisible(LobeKind, bool),
    Exposure(f32),
    SelectPreset(ScenePreset),
    SelectMaterial(usize),
    ToggleMaterialSection(MaterialSection),
    EditMaterial(Parameter, f32),
    EditMaterialThinWalled(bool),
    MaterialPreset(QuickPreset),
    ResetMaterial,
    Compiled(u64, Result<Prepared, String>),
    Nee(bool),
    Mis(bool),
    SssGuiding(bool),
    Multiscatter(bool),
    Sampler(SamplerKind),
    NumberInput(Number, String),
    ApplyNumbers,
    File(FileAction),
    FileCompleted(FileOutcome),
    DismissMtlxWarnings,
    TogglePause,
    Restart,
    InteractionMode(InteractionMode),
    Fit,
    OneToOne,
    ResetCamera,
    CanvasGesture(Gesture),
    GlassGesture(Gesture),
    MatchRenderCamera,
    InspectPixel { pixel: [u32; 2], generation: u64 },
    ClearPixel,
    InspectSpp(u32),
    TraceUpdate(TraceUpdate),
    SelectSample(usize),
    SelectBounce(Option<usize>),
    AllPaths(bool),
}

pub(crate) struct PixelInspector {
    pub(crate) pixel: Option<[u32; 2]>,
    pub(crate) spp: u32,
    pub(crate) trace: Option<Arc<PixelTrace>>,
    pub(crate) sample: usize,
    pub(crate) bounce: Option<usize>,
    pub(crate) all_paths: bool,
    pub(crate) status: Option<String>,
    lines: Arc<Vec<Vertex>>,
    revision: u64,
    worker: Result<TraceWorker, String>,
}

impl PixelInspector {
    fn new() -> Self {
        Self {
            pixel: None,
            spp: 8,
            trace: None,
            sample: 0,
            bounce: None,
            all_paths: true,
            status: None,
            lines: Arc::default(),
            revision: 0,
            worker: Err("Pixel inspector is unavailable.".into()),
        }
    }

    fn rebuild(&mut self, scale: f32) {
        self.lines = Arc::new(self.trace.as_ref().map_or_else(Vec::new, |trace| {
            path_lines(trace, self.sample, self.bounce, self.all_paths, scale)
        }));
    }
}

pub(crate) struct AppState {
    pub(crate) comparison: Comparison,
    pub(crate) viewport_mode: ViewportMode,
    pub(crate) split_view: bool,
    pub(crate) inspector_tab: InspectorTab,
    pub(crate) interaction_mode: InteractionMode,
    pub(crate) transform: ViewportTransform,
    pub(crate) frame: Option<Arc<FrameSnapshot>>,
    pub(crate) paused: bool,
    pub(crate) settings: Settings,
    pub(crate) numbers: NumberInputs,
    pub(crate) preset: Option<ScenePreset>,
    pub(crate) materials: Vec<OpenPbrParams>,
    pub(crate) active_material: Option<usize>,
    pub(crate) material_sections: MaterialSections,
    pub(crate) file_status: Option<String>,
    pub(crate) file_status_is_error: bool,
    pub(crate) mtlx_warnings: Vec<MtlxWarning>,
    pub(crate) mtlx_error: Option<MtlxError>,
    pub(crate) settings_error: Option<String>,
    pub(crate) polar_options: PolarOptions,
    pub(crate) furnace_options: FurnaceOptions,
    pub(crate) polar: Option<Arc<PolarData>>,
    pub(crate) furnace: Option<Arc<FurnaceData>>,
    pub(crate) polar_cache: canvas::Cache,
    pub(crate) furnace_cache: canvas::Cache,
    pub(crate) diagnostics_error: Option<String>,
    pub(crate) pixel_inspector: PixelInspector,
    glass_scene: Arc<SceneLines>,
    glass_camera: CameraController,
    glass_matched: bool,
    source: Arc<Scene>,
    document_revision: u64,
    camera: CameraController,
    worker: Option<RenderWorker>,
    diagnostics_worker: Option<DiagnosticsWorker>,
    diagnostics_target: Option<Arc<OpenPbrBsdf>>,
    diagnostics_generation: u64,
    compiler: Compiler,
    generation: u64,
    error: Option<String>,
    file_active: Option<(FileAction, u64)>,
}

impl AppState {
    pub(crate) fn new() -> (Self, Task<Message>) {
        let mut app = Self::initial();
        match RenderWorker::spawn_empty() {
            Ok(worker) => app.worker = Some(worker),
            Err(error) => app.error = Some(error.to_string()),
        }
        match DiagnosticsWorker::spawn() {
            Ok(worker) => app.diagnostics_worker = Some(worker),
            Err(error) => app.diagnostics_error = Some(error.to_string()),
        }
        app.pixel_inspector.worker = TraceWorker::spawn().map_err(|error| error.to_string());
        app.select_preset(ScenePreset::ALL[0]);
        let task = app.compile_task();
        (app, task)
    }

    fn initial() -> Self {
        let settings = Settings::default();
        let mut camera = CameraController::new(Camera::default());
        camera.sync_resolution(settings.config.width, settings.config.height);
        Self {
            comparison: Comparison::default(),
            viewport_mode: ViewportMode::default(),
            split_view: false,
            inspector_tab: InspectorTab::default(),
            interaction_mode: InteractionMode::default(),
            transform: ViewportTransform::default(),
            frame: None,
            paused: false,
            settings,
            numbers: NumberInputs::default(),
            preset: None,
            materials: Vec::new(),
            active_material: None,
            material_sections: MaterialSections::default(),
            file_status: None,
            file_status_is_error: false,
            mtlx_warnings: Vec::new(),
            mtlx_error: None,
            settings_error: None,
            polar_options: PolarOptions::default(),
            furnace_options: FurnaceOptions::default(),
            polar: None,
            furnace: None,
            polar_cache: canvas::Cache::new(),
            furnace_cache: canvas::Cache::new(),
            diagnostics_error: None,
            pixel_inspector: PixelInspector::new(),
            glass_scene: Arc::new(SceneLines::build(&Scene::default())),
            glass_camera: CameraController::new(camera.camera()),
            glass_matched: false,
            source: Arc::new(Scene::default()),
            document_revision: 0,
            camera,
            worker: None,
            diagnostics_worker: None,
            diagnostics_target: None,
            diagnostics_generation: 0,
            compiler: Compiler::default(),
            generation: 0,
            error: None,
            file_active: None,
        }
    }

    pub(crate) fn subscription(&self) -> Subscription<Message> {
        let render = self
            .worker
            .as_ref()
            .map_or_else(Subscription::none, |worker| {
                worker.subscription().map(Message::FrameUpdate)
            });
        let diagnostics = self
            .diagnostics_worker
            .as_ref()
            .map_or_else(Subscription::none, |worker| {
                worker.subscription().map(Message::DiagnosticsUpdate)
            });
        let trace = self.pixel_inspector.worker.as_ref().map_or_else(
            |_| Subscription::none(),
            |worker| worker.subscription().map(Message::TraceUpdate),
        );
        Subscription::batch([render, diagnostics, trace, shortcuts::subscription()])
    }

    pub(crate) fn pixel_marker(&self) -> Option<[u32; 2]> {
        self.current_frame()?;
        self.pixel_inspector.pixel
    }

    pub(crate) fn current_frame(&self) -> Option<&Arc<FrameSnapshot>> {
        self.frame.as_ref().filter(|frame| {
            !self.compiler.pending
                && self.compiler.prepared.is_some()
                && frame.generation == self.generation
        })
    }

    pub(crate) fn status(&self) -> String {
        let current_frame = self.current_frame();
        let stale_preview = if self.frame.is_some() && current_frame.is_none() {
            " · Showing previous render"
        } else {
            ""
        };
        if self.compiler.pending {
            return format!("Preparing materials…{stale_preview}");
        }
        if let Some(error) = &self.error {
            return format!("Render error · {error}{stale_preview}");
        }
        let spp = current_frame.map_or(0, |frame| frame.spp);
        let status = if self.paused {
            "Paused"
        } else if spp == self.settings.config.spp {
            "Complete"
        } else {
            "Rendering"
        };
        let rate = current_frame.map_or(0.0, |frame| frame.samples_per_second);
        format!(
            "{status} · {spp}/{} SPP · {rate:.0} samples/s{stale_preview}",
            self.settings.config.spp
        )
    }

    pub(crate) fn file_busy(&self) -> bool {
        self.file_active.is_some()
    }

    pub(crate) fn update(&mut self, message: Message, dialog: &impl FileDialog) -> Task<Message> {
        if let Message::Shortcut(shortcut) = message {
            return shortcuts::dispatch(shortcut);
        }
        let file = self.reduce(message).map_or_else(Task::none, |job| {
            let selection = dialog.choose(job.action());
            Task::perform(job.run(selection), Message::FileCompleted)
        });
        Task::batch([file, self.compile_task()])
    }

    fn reduce(&mut self, message: Message) -> Option<FileJob> {
        match message {
            Message::Shortcut(_) => {
                unreachable!("shortcuts are dispatched through the widget tree")
            }
            Message::CaptureSnapshot => {
                if let Some(frame) = self.current_frame() {
                    self.comparison.capture(
                        Arc::clone(frame),
                        SnapshotMetadata {
                            scene: self.preset.map_or_else(
                                || "Imported scene".into(),
                                |preset| preset.to_string(),
                            ),
                            exposure: self.settings.exposure,
                            mis: self.settings.config.enable_mis,
                            nee: self.settings.config.enable_nee,
                            multiscatter: self.settings.multiscatter,
                        },
                    );
                }
            }
            Message::ClearSnapshot => self.comparison.clear(),
            Message::ComparisonSelected(mode) => self.comparison.select(mode),
            Message::ToggleComparison => self.comparison.toggle(),
            Message::WipePosition(value) => self.comparison.set_wipe(value),
            Message::DifferenceGain(value) => self.comparison.set_gain(value),
            Message::ViewportSelected(mode) => {
                self.viewport_mode = mode;
                self.split_view = false;
            }
            Message::SplitViewToggled(split) => self.split_view = split,
            Message::InspectorTabSelected(tab) => self.inspector_tab = tab,
            Message::FrameUpdate(update) => match update {
                RenderUpdate::Frame(frame) if frame.generation == self.generation => {
                    self.frame = Some(frame);
                }
                RenderUpdate::Failed { generation, error } if generation == self.generation => {
                    self.error = Some(error.to_string());
                }
                _ => {}
            },
            Message::DiagnosticsUpdate(update) => self.apply_diagnostics(update),
            Message::IncidentAngle(angle) if angle.is_finite() => {
                let angle = angle.clamp(0.0, 180.0);
                if self.polar_options.theta_degrees != angle {
                    self.polar_options.theta_degrees = angle;
                    self.refresh_diagnostics(true);
                }
            }
            Message::IncidentAngle(_) => {}
            Message::CosineWeighted(weighted) => {
                if self.polar_options.weighted != weighted {
                    self.polar_options.weighted = weighted;
                    self.polar_cache.clear();
                }
            }
            Message::LogRadialScale(logarithmic) => {
                if self.polar_options.logarithmic != logarithmic {
                    self.polar_options.logarithmic = logarithmic;
                    self.polar_cache.clear();
                }
            }
            Message::LobeVisible(curve, visible) => {
                if self.polar_options.visible(curve) != visible {
                    self.polar_options.set_visible(curve, visible);
                    self.polar_cache.clear();
                }
            }
            Message::FurnaceLobeVisible(lobe, visible) => {
                if self.furnace_options.visible(lobe) != visible {
                    self.furnace_options.set_visible(lobe, visible);
                    self.furnace_cache.clear();
                }
            }
            Message::Exposure(exposure) => {
                if exposure.is_finite() {
                    let exposure = exposure.clamp(*EXPOSURE_RANGE.start(), *EXPOSURE_RANGE.end());
                    if self.settings.exposure != exposure {
                        self.settings.exposure = exposure;
                        self.document_revision += 1;
                    }
                }
            }
            Message::SelectPreset(preset) => self.select_preset(preset),
            Message::SelectMaterial(index) => {
                if index < self.materials.len() {
                    self.active_material = Some(index);
                    self.refresh_diagnostics(false);
                }
            }
            Message::ToggleMaterialSection(section) => self.material_sections.toggle(section),
            Message::EditMaterial(field, value) => {
                self.edit_material(|params, _| field.set(params, value));
            }
            Message::EditMaterialThinWalled(thin_walled) => {
                self.edit_material(|params, _| params.geometry_thin_walled = thin_walled);
            }
            Message::MaterialPreset(preset) => {
                self.edit_material(|params, _| *params = preset.params());
            }
            Message::ResetMaterial => {
                self.edit_material(|params, baseline| params.clone_from(baseline));
            }
            Message::Compiled(revision, result) => match self.compiler.complete(revision, result) {
                Some(Ok(())) => {
                    self.request_render();
                    self.refresh_diagnostics(false);
                }
                Some(Err(error)) => {
                    self.error = Some(error);
                    self.request_trace();
                }
                None => {}
            },
            Message::Nee(enable_nee) => self.set_config(RenderConfig {
                enable_nee,
                ..self.settings.config
            }),
            Message::Mis(enable_mis) => self.set_config(RenderConfig {
                enable_mis,
                ..self.settings.config
            }),
            Message::SssGuiding(enable_sss_guiding) => self.set_config(RenderConfig {
                enable_sss_guiding,
                ..self.settings.config
            }),
            Message::Sampler(sampler_kind) => self.set_config(RenderConfig {
                sampler_kind,
                ..self.settings.config
            }),
            Message::Multiscatter(enabled) => {
                if self.settings.multiscatter != enabled {
                    self.settings.multiscatter = enabled;
                    self.invalidate_materials();
                }
            }
            Message::NumberInput(number, input) => {
                self.numbers.edit(number, input);
                self.document_revision += 1;
            }
            Message::ApplyNumbers => match self.numbers.apply(self.settings.config) {
                Ok(config) => {
                    self.settings_error = None;
                    self.set_config(config);
                }
                Err(error) => self.settings_error = Some(error),
            },
            Message::File(action) => return self.begin_file(action),
            Message::FileCompleted(outcome) => self.complete_file(outcome),
            Message::DismissMtlxWarnings => self.mtlx_warnings.clear(),
            Message::TogglePause => self.set_paused(!self.paused),
            Message::Restart => {
                if self.compiler.prepared.is_none() && !self.compiler.pending {
                    self.compiler.invalidate();
                    self.refresh_diagnostics(false);
                }
                self.request_render();
                self.set_paused(false);
            }
            Message::InteractionMode(mode) => self.interaction_mode = mode,
            Message::Fit => self.transform.fit(),
            Message::OneToOne => self.transform.one_to_one(),
            Message::ResetCamera => {
                if self.camera.reset() {
                    self.document_revision += 1;
                    self.request_render();
                }
            }
            Message::CanvasGesture(gesture) => self.apply_gesture(gesture),
            Message::GlassGesture(gesture) => {
                if move_camera(&mut self.glass_camera, gesture) {
                    self.glass_matched = false;
                }
            }
            Message::MatchRenderCamera => {
                self.glass_camera = CameraController::new(self.camera.camera());
                self.glass_matched = true;
            }
            Message::InspectPixel { pixel, generation } => {
                if let Some(frame) = self.current_frame()
                    && frame.generation == generation
                    && pixel[0] < frame.width
                    && pixel[1] < frame.height
                {
                    self.pixel_inspector.pixel = Some(pixel);
                    self.pixel_inspector.sample = 0;
                    self.pixel_inspector.bounce = None;
                    self.inspector_tab = InspectorTab::PathInspector;
                    self.request_trace();
                }
            }
            Message::InspectSpp(spp) => {
                let spp = spp.clamp(*INSPECT_SPP.start(), *INSPECT_SPP.end());
                if spp != self.pixel_inspector.spp {
                    self.pixel_inspector.spp = spp;
                    self.request_trace();
                }
            }
            Message::ClearPixel => {
                self.pixel_inspector.pixel = None;
                self.pixel_inspector.sample = 0;
                self.pixel_inspector.bounce = None;
                self.request_trace();
            }
            Message::TraceUpdate(update) => self.apply_trace(update),
            Message::SelectSample(sample) => {
                self.pixel_inspector.sample = sample;
                self.pixel_inspector.bounce = None;
                self.pixel_inspector.rebuild(self.glass_scene.scale);
            }
            Message::SelectBounce(bounce) => {
                self.pixel_inspector.bounce = bounce;
                self.pixel_inspector.rebuild(self.glass_scene.scale);
            }
            Message::AllPaths(all) => {
                self.pixel_inspector.all_paths = all;
                self.pixel_inspector.rebuild(self.glass_scene.scale);
            }
        }
        None
    }

    fn select_preset(&mut self, preset: ScenePreset) {
        match presets::scene(preset.0, self.camera.camera().aspect_ratio) {
            Ok(scene) => self.install_scene(Arc::new(scene), Some(preset), None),
            Err(error) => self.error = Some(error.to_string()),
        }
    }

    fn install_scene(
        &mut self,
        source: Arc<Scene>,
        preset: Option<ScenePreset>,
        prepared: Option<Prepared>,
    ) {
        self.document_revision += 1;
        self.preset = preset;
        self.materials.clone_from(&source.materials);
        self.active_material = (!self.materials.is_empty()).then_some(0);
        self.mtlx_warnings.clear();
        self.mtlx_error = None;
        self.camera = CameraController::new(source.camera);
        self.camera
            .sync_resolution(self.settings.config.width, self.settings.config.height);
        self.glass_scene = Arc::new(SceneLines::build(&source));
        self.glass_camera = CameraController::new(self.camera.camera());
        self.glass_matched = false;
        self.source = source;
        self.transform.fit();
        self.compiler.replace_scene(prepared);
        self.request_render();
        self.refresh_diagnostics(false);
    }

    fn edit_material(&mut self, edit: impl FnOnce(&mut OpenPbrParams, &OpenPbrParams)) {
        if let Some(index) = self.active_material
            && let Some(params) = self.materials.get_mut(index)
        {
            let original = params.clone();
            edit(params, &self.source.materials[index]);
            if *params != original {
                self.invalidate_materials();
            }
        }
    }

    fn invalidate_materials(&mut self) {
        self.document_revision += 1;
        self.compiler.invalidate();
        self.request_trace();
        self.sync_worker_pause();
        self.refresh_diagnostics(false);
    }

    fn refresh_diagnostics(&mut self, angle_changed: bool) {
        let target = if self.compiler.pending {
            None
        } else {
            self.active_material
                .and_then(|index| self.compiler.prepared.as_ref()?.scene.material_bsdf(index))
                .cloned()
        };
        let target_changed = match (&self.diagnostics_target, &target) {
            (Some(old), Some(new)) => !Arc::ptr_eq(old, new),
            (None, None) => false,
            _ => true,
        };
        if target_changed || angle_changed {
            self.polar = None;
            self.polar_cache.clear();
            if target_changed && self.furnace.take().is_some() {
                self.furnace_cache.clear();
            }
            if let Some(worker) = &self.diagnostics_worker {
                self.diagnostics_generation =
                    worker.request(target.clone(), self.polar_options.theta_degrees);
            }
            self.diagnostics_target = target;
        }
    }

    fn apply_diagnostics(&mut self, update: DiagnosticsUpdate) {
        if update.generation != self.diagnostics_generation || self.diagnostics_target.is_none() {
            return;
        }
        if self
            .polar
            .as_ref()
            .is_none_or(|old| !Arc::ptr_eq(old, &update.polar))
        {
            self.polar = Some(update.polar);
            self.polar_cache.clear();
        }
        if let Some(furnace) = update.furnace
            && self
                .furnace
                .as_ref()
                .is_none_or(|old| !Arc::ptr_eq(old, &furnace))
        {
            self.furnace = Some(furnace);
            self.furnace_cache.clear();
        }
    }

    pub(crate) fn diagnostics_status(&self) -> &str {
        if let Some(error) = &self.diagnostics_error {
            error
        } else if self.compiler.pending {
            "Preparing material…"
        } else if self.diagnostics_target.is_some() {
            "Computing…"
        } else if self.active_material.is_some() {
            "Material unavailable."
        } else {
            "No active material."
        }
    }

    fn compile_task(&mut self) -> Task<Message> {
        let Some(job) =
            self.compiler
                .next(&self.source, &self.materials, self.settings.multiscatter)
        else {
            return Task::none();
        };
        let revision = job.revision;
        Task::perform(
            async {
                tokio::task::spawn_blocking(move || job.run())
                    .await
                    .map_err(|error| error.to_string())?
            },
            move |result| Message::Compiled(revision, result),
        )
    }

    fn set_config(&mut self, config: RenderConfig) {
        if config != self.settings.config {
            self.document_revision += 1;
            self.settings.config = config;
            self.camera.sync_resolution(config.width, config.height);
            self.request_render();
        }
    }

    fn set_paused(&mut self, paused: bool) {
        self.paused = paused;
        self.sync_worker_pause();
    }

    fn sync_worker_pause(&self) {
        if let Some(worker) = &self.worker {
            worker.set_paused(
                self.paused || self.compiler.pending || self.compiler.prepared.is_none(),
            );
        }
    }

    pub(crate) fn light_label(&self, index: usize) -> &'static str {
        match self.source.lights.get(index) {
            Some(physalis_scene::Light::TriangleArea(_)) => "Area light",
            Some(physalis_scene::Light::Point(_)) => "Point light",
            Some(physalis_scene::Light::Directional(_)) => "Directional light",
            None => "Light",
        }
    }

    pub(crate) fn glass_view(&self, overlay: bool) -> Option<GlassView> {
        if overlay && self.current_frame().is_none() {
            return None;
        }
        Some(GlassView {
            camera: if overlay {
                self.camera.camera()
            } else {
                self.glass_camera.camera()
            },
            scene: Arc::clone(&self.glass_scene),
            paths: Arc::clone(&self.pixel_inspector.lines),
            match_aspect: overlay || self.glass_matched,
        })
    }

    fn request_trace(&mut self) {
        let inspector = &mut self.pixel_inspector;
        let config = self.settings.config;
        inspector.revision += 1;
        inspector.trace = None;
        inspector.status = None;
        inspector.rebuild(self.glass_scene.scale);
        inspector.pixel = inspector
            .pixel
            .filter(|&[x, y]| x < config.width && y < config.height);
        let request = inspector.pixel.and_then(|pixel| {
            inspector.status = Some("Preparing scene…".into());
            if self.compiler.pending {
                return None;
            }
            let Some(prepared) = &self.compiler.prepared else {
                inspector.status = Some(
                    self.error
                        .clone()
                        .unwrap_or_else(|| "Scene unavailable.".into()),
                );
                return None;
            };
            inspector.status = Some(match &inspector.worker {
                Ok(_) => "Tracing pixel…".into(),
                Err(error) => error.clone(),
            });
            Some(TraceRequest {
                id: inspector.revision,
                scene: Arc::clone(&prepared.scene),
                camera: self.camera.camera(),
                config,
                pixel,
                spp: inspector.spp,
            })
        });
        if let Ok(worker) = &inspector.worker {
            worker.request(request);
        }
    }

    fn apply_trace(&mut self, update: TraceUpdate) {
        let inspector = &mut self.pixel_inspector;
        if update.id != inspector.revision {
            return;
        }
        match update.result {
            Ok(trace) => {
                inspector.sample = inspector.sample.min(trace.samples.len().saturating_sub(1));
                inspector.bounce = inspector.bounce.filter(|&bounce| {
                    trace
                        .samples
                        .get(inspector.sample)
                        .is_some_and(|sample| bounce < sample.hits.len())
                });
                inspector.trace = Some(trace);
                inspector.status = None;
                inspector.rebuild(self.glass_scene.scale);
            }
            Err(error) => inspector.status = Some(error.to_string()),
        }
    }

    fn request_render(&mut self) {
        self.request_trace();
        if !self.compiler.pending
            && let Some(worker) = &self.worker
            && let Some(prepared) = &self.compiler.prepared
        {
            self.generation = worker.request_scene(
                Arc::clone(&prepared.scene),
                self.camera.camera(),
                self.settings.config,
            );
            self.error = None;
        }
        self.sync_worker_pause();
    }

    fn begin_file(&mut self, action: FileAction) -> Option<FileJob> {
        if self.file_busy() {
            return None;
        }
        let job = match action {
            FileAction::Open => FileJob::Open(self.settings),
            FileAction::Save => FileJob::Save {
                source: Arc::clone(&self.source),
                materials: self.materials.clone(),
                camera: self.camera.camera(),
                settings: self.settings,
            },
            FileAction::ImportMtlx => {
                let Some(material_index) = self.active_material else {
                    self.file_status = Some("No active material to import into.".into());
                    self.file_status_is_error = true;
                    return None;
                };
                FileJob::ImportMtlx { material_index }
            }
            FileAction::ExportMtlx => {
                let Some((material_index, material)) = self.active_material.and_then(|index| {
                    self.materials
                        .get(index)
                        .map(|params| (index, params.clone()))
                }) else {
                    self.file_status = Some("No active material to export.".into());
                    self.file_status_is_error = true;
                    return None;
                };
                FileJob::ExportMtlx {
                    material,
                    material_index,
                }
            }
            FileAction::Exr | FileAction::Png => {
                let Some(frame) = self.current_frame().cloned() else {
                    self.file_status = Some("No frame is available for the current render.".into());
                    self.file_status_is_error = true;
                    return None;
                };
                FileJob::Export {
                    frame,
                    exposure: self.settings.exposure,
                    action,
                }
            }
        };
        self.file_status = Some(format!("{}…", action.label()));
        self.file_status_is_error = false;
        self.mtlx_error = None;
        self.file_active = Some((action, self.document_revision));
        Some(job)
    }

    fn complete_file(&mut self, outcome: FileOutcome) {
        let Some((action, revision)) = self.file_active.take() else {
            return;
        };
        self.file_status_is_error = false;
        self.file_status = Some(match outcome {
            FileOutcome::Cancelled => format!("{} cancelled", action.label()),
            FileOutcome::Failed(error) => {
                self.file_status_is_error = true;
                format!("{} failed · {error}", action.label())
            }
            FileOutcome::MtlxFailed { filename, error } => {
                self.file_status_is_error = true;
                let summary = format!("{} failed · {filename}: {error}", action.label());
                self.mtlx_error = Some(error);
                summary
            }
            FileOutcome::Written(status) => {
                self.mtlx_error = None;
                if action == FileAction::ExportMtlx {
                    self.mtlx_warnings.clear();
                }
                status
            }
            FileOutcome::Opened(_) if revision != self.document_revision => {
                "Open scene superseded by document edits".into()
            }
            FileOutcome::Opened(opened) => {
                self.settings = opened.settings;
                self.numbers = NumberInputs::default();
                self.settings_error = None;
                self.install_scene(
                    Arc::clone(&opened.scene),
                    None,
                    Some(opened.prepared.clone()),
                );
                format!("Opened {}", opened.filename)
            }
            FileOutcome::ImportedMtlx(imported)
                if revision != self.document_revision
                    || imported.material_index >= self.materials.len() =>
            {
                "Import .mtlx superseded by document edits".into()
            }
            FileOutcome::ImportedMtlx(imported) => {
                self.materials[imported.material_index] = imported.material.params.clone();
                self.mtlx_warnings = imported.material.warnings.clone();
                self.mtlx_error = None;
                self.invalidate_materials();
                let warning_count = self.mtlx_warnings.len();
                if warning_count == 0 {
                    format!(
                        "Imported {} from {}",
                        imported.material.display_name(),
                        imported.filename
                    )
                } else {
                    format!(
                        "Imported {} from {} ({warning_count} warning{})",
                        imported.material.display_name(),
                        imported.filename,
                        if warning_count == 1 { "" } else { "s" }
                    )
                }
            }
        });
    }

    fn apply_gesture(&mut self, gesture: Gesture) {
        let camera_changed = match gesture {
            Gesture::ImagePan(delta) => {
                self.transform.pan(delta);
                false
            }
            Gesture::ImageZoom { stops, at, size } => {
                self.transform.zoom_at(stops, at, size);
                false
            }
            gesture => move_camera(&mut self.camera, gesture),
        };
        if camera_changed {
            self.document_revision += 1;
            self.request_render();
        }
    }
}
fn move_camera(camera: &mut CameraController, gesture: Gesture) -> bool {
    match gesture {
        Gesture::Orbit(delta) => camera.orbit(-delta.x * 0.008, delta.y * 0.008),
        Gesture::CameraPan(delta) => camera.pan(delta.x, delta.y),
        Gesture::Dolly(stops) => camera.dolly(stops),
        Gesture::ImagePan(_) | Gesture::ImageZoom { .. } => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn moving_the_camera_while_paused_retains_only_the_preview_from_the_previous_generation() {
        let mut state = AppState::initial();
        let scene = presets::scene(
            presets::Preset::MaterialBall,
            state.camera.camera().aspect_ratio,
        )
        .unwrap();
        let prepared = Prepared::compile(&scene, scene.materials.clone(), true, None).unwrap();
        state.worker = Some(RenderWorker::spawn_empty().unwrap());
        state.install_scene(Arc::new(scene), None, Some(prepared));
        state.reduce(Message::TogglePause);
        state.request_render();
        let previous = Arc::new(FrameSnapshot {
            generation: state.generation,
            version: 1,
            width: 1,
            height: 1,
            spp: state.settings.config.spp,
            samples_per_second: 400.0,
            rgba: vec![0.0, 0.0, 0.0, 1.0],
        });
        state.reduce(Message::FrameUpdate(RenderUpdate::Frame(previous.clone())));
        let position = state.camera.camera().position;

        state.reduce(Message::CanvasGesture(Gesture::Dolly(1.0)));

        assert_ne!(state.camera.camera().position, position);
        assert!(state.generation > previous.generation);
        assert!(Arc::ptr_eq(state.frame.as_ref().unwrap(), &previous));
        assert_eq!(
            state.status(),
            format!(
                "Paused · 0/{} SPP · 0 samples/s · Showing previous render",
                state.settings.config.spp
            )
        );
        state.reduce(Message::FrameUpdate(RenderUpdate::Frame(previous.clone())));
        assert!(state.status().ends_with("Showing previous render"));

        state.reduce(Message::TogglePause);
        let current = Arc::new(FrameSnapshot {
            generation: state.generation,
            version: 2,
            width: 1,
            height: 1,
            spp: 1,
            samples_per_second: 20.0,
            rgba: vec![1.0; 4],
        });
        state.reduce(Message::FrameUpdate(RenderUpdate::Frame(current.clone())));
        assert!(Arc::ptr_eq(state.frame.as_ref().unwrap(), &current));
        let current_status = state.status();
        assert_eq!(
            current_status,
            format!(
                "Rendering · 1/{} SPP · 20 samples/s",
                state.settings.config.spp
            )
        );

        state.reduce(Message::FrameUpdate(RenderUpdate::Frame(previous)));

        assert!(Arc::ptr_eq(state.frame.as_ref().unwrap(), &current));
        assert_eq!(state.status(), current_status);
    }

    #[test]
    fn paused_orbit_retraces_selection_and_rejects_stale_preview_input() {
        assert_stale_preview_is_inert(|state| {
            state.reduce(Message::CanvasGesture(Gesture::Orbit(iced::Vector::new(
                32.0, 8.0,
            ))));
        });
    }

    #[test]
    fn scene_switch_retraces_selection_and_rejects_stale_preview_input() {
        assert_stale_preview_is_inert(|state| {
            install_preset(state, presets::Preset::FurnaceDiffuse);
        });
    }

    fn install_preset(state: &mut AppState, preset: presets::Preset) {
        let scene = presets::scene(preset, state.camera.camera().aspect_ratio).unwrap();
        let prepared = Prepared::compile(&scene, scene.materials.clone(), true, None).unwrap();
        state.install_scene(Arc::new(scene), None, Some(prepared));
    }

    fn assert_stale_preview_is_inert(change: impl FnOnce(&mut AppState)) {
        let mut state = AppState::initial();
        state.worker = Some(RenderWorker::spawn_empty().unwrap());
        state.set_paused(true);
        install_preset(&mut state, presets::Preset::MaterialBall);
        let trace_worker = TraceWorker::spawn().unwrap();
        let mut updates = trace_worker.updates();
        state.pixel_inspector.worker = Ok(trace_worker);
        let config = state.settings.config;
        let preview = Arc::new(FrameSnapshot {
            generation: state.generation,
            version: 1,
            width: config.width,
            height: config.height,
            spp: 1,
            samples_per_second: 0.0,
            rgba: Vec::new(),
        });
        state.reduce(Message::FrameUpdate(RenderUpdate::Frame(Arc::clone(
            &preview,
        ))));
        let pixel = [config.width / 2, config.height / 2];
        state.reduce(Message::InspectPixel {
            pixel,
            generation: preview.generation,
        });
        assert_eq!(state.pixel_marker(), Some(pixel));
        let first_trace = state.pixel_inspector.revision;

        change(&mut state);
        assert!(Arc::ptr_eq(state.frame.as_ref().unwrap(), &preview));
        assert!(state.current_frame().is_none());
        assert!(state.pixel_marker().is_none());
        let retrace = state.pixel_inspector.revision;
        assert!(retrace > first_trace);
        state.reduce(Message::InspectPixel {
            pixel: [0, 0],
            generation: preview.generation,
        });
        assert_eq!(state.pixel_inspector.pixel, Some(pixel));
        assert_eq!(state.pixel_inspector.revision, retrace);

        let update = tokio::runtime::Builder::new_current_thread()
            .enable_time()
            .build()
            .unwrap()
            .block_on(async {
                tokio::time::timeout(
                    std::time::Duration::from_secs(5),
                    updates.wait_for(|update| update.as_ref().is_some_and(|u| u.id == retrace)),
                )
                .await
                .unwrap()
                .unwrap()
                .clone()
                .unwrap()
            });
        state.reduce(Message::TraceUpdate(update));
        let trace = state.pixel_inspector.trace.as_ref().unwrap();
        assert_eq!([trace.x, trace.y], pixel);
        assert!(state.pixel_marker().is_none());

        let current = FrameSnapshot {
            generation: state.generation,
            version: 2,
            width: preview.width,
            height: preview.height,
            spp: preview.spp,
            samples_per_second: preview.samples_per_second,
            rgba: Vec::new(),
        };
        state.reduce(Message::FrameUpdate(RenderUpdate::Frame(Arc::new(current))));
        assert_eq!(state.pixel_marker(), Some(pixel));
        state.reduce(Message::InspectPixel {
            pixel: [0, 0],
            generation: preview.generation,
        });
        assert_eq!(state.pixel_marker(), Some(pixel));
        state.reduce(Message::InspectPixel {
            pixel: [0, 0],
            generation: state.generation,
        });
        assert_eq!(state.pixel_marker(), Some([0, 0]));
    }

    #[test]
    fn pixel_inspector_rejects_stale_results_and_retraces_after_edits() {
        let mut state = AppState::initial();
        let scene = presets::scene(presets::Preset::MaterialBall, 1.5).unwrap();
        let prepared = Prepared::compile(&scene, scene.materials.clone(), true, None).unwrap();
        state.install_scene(Arc::new(scene), None, Some(prepared));
        let config = state.settings.config;
        state.frame = Some(Arc::new(FrameSnapshot {
            generation: state.generation,
            version: 1,
            width: config.width,
            height: config.height,
            spp: 1,
            samples_per_second: 0.0,
            rgba: Vec::new(),
        }));
        state.reduce(Message::InspectPixel {
            pixel: [42, 43],
            generation: state.generation,
        });
        let first = state.pixel_inspector.revision;
        let update = |id, [x, y]: [u32; 2]| {
            Message::TraceUpdate(TraceUpdate {
                id,
                result: Ok(Arc::new(PixelTrace {
                    x,
                    y,
                    radiance: physalis_math::Rgb::ZERO,
                    samples: Vec::new(),
                })),
            })
        };
        state.reduce(Message::InspectPixel {
            pixel: [12, 13],
            generation: state.generation,
        });
        state.reduce(update(first, [42, 43]));
        assert!(state.pixel_inspector.trace.is_none());
        let second = state.pixel_inspector.revision;
        state.reduce(update(second, [12, 13]));
        assert_eq!(state.pixel_inspector.trace.as_ref().unwrap().x, 12);
        assert_eq!(state.inspector_tab, InspectorTab::PathInspector);

        state.reduce(Message::Nee(!config.enable_nee));
        assert!(state.pixel_inspector.revision > second);
        assert!(state.pixel_inspector.trace.is_none());
        assert_eq!(state.pixel_inspector.pixel, Some([12, 13]));
        let third = state.pixel_inspector.revision;
        state.invalidate_materials();
        state.reduce(update(third, [12, 13]));
        assert!(state.pixel_inspector.trace.is_none());
        assert_eq!(
            state.pixel_inspector.status.as_deref(),
            Some("Preparing scene…")
        );
        state.reduce(Message::InspectSpp(200));
        assert_eq!(state.pixel_inspector.spp, 64);
        state.set_config(RenderConfig {
            width: 10,
            ..config
        });
        assert!(state.pixel_inspector.pixel.is_none());
    }

    #[test]
    fn glass_camera_is_independent_and_can_match_the_render_camera() {
        let mut state = AppState::initial();
        let camera = state.camera.camera();
        let revision = state.pixel_inspector.revision;
        state.reduce(Message::GlassGesture(Gesture::Dolly(1.0)));
        assert_ne!(state.glass_view(false).unwrap().camera, camera);
        assert_eq!(state.camera.camera(), camera);
        assert_eq!(state.pixel_inspector.revision, revision);
        state.reduce(Message::MatchRenderCamera);
        let glass = state.glass_view(false).unwrap();
        assert_eq!(glass.camera, camera);
        assert!(glass.match_aspect);
    }

    #[test]
    fn viewport_switches_and_split_preserves_the_selected_mode() {
        let mut state = AppState::initial();
        assert_eq!(state.viewport_mode, ViewportMode::Render);
        assert!(!state.split_view);
        for mode in [
            ViewportMode::GlassBox3D,
            ViewportMode::Overlay,
            ViewportMode::Render,
        ] {
            state.reduce(Message::ViewportSelected(mode));
            assert_eq!(state.viewport_mode, mode);
            state.reduce(Message::SplitViewToggled(true));
            assert!(state.split_view);
            state.reduce(Message::SplitViewToggled(false));
            assert!(!state.split_view);
            assert_eq!(state.viewport_mode, mode);
        }
        state.reduce(Message::SplitViewToggled(true));
        state.reduce(Message::ViewportSelected(ViewportMode::Overlay));
        assert!(!state.split_view);
        assert_eq!(state.viewport_mode, ViewportMode::Overlay);
    }

    #[test]
    fn inspector_tabs_switch_independently_of_the_viewport() {
        let mut state = AppState::initial();
        assert_eq!(state.inspector_tab, InspectorTab::Material);
        state.reduce(Message::SplitViewToggled(true));
        for tab in InspectorTab::ALL {
            state.reduce(Message::InspectorTabSelected(tab));
            assert_eq!(state.inspector_tab, tab);
            assert!(state.split_view);
        }
    }
}

#[cfg(test)]
#[path = "state_tests.rs"]
mod milestone_tests;
