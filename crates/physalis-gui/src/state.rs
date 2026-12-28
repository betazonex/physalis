use std::fmt;
use std::sync::Arc;

use iced::Subscription;
use physalis_gui::render_worker::{FrameSnapshot, RenderUpdate, RenderWorker};
use physalis_render::RenderConfig;
use physalis_scene::{Camera, presets};

use crate::camera_controller::CameraController;
use crate::render_canvas::{Gesture, InteractionMode};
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

    pub(crate) const fn placeholder(self) -> &'static str {
        match self {
            Self::Render => "CPU render preview",
            Self::GlassBox3D => "Scene and path visualization",
            Self::Overlay => "Render and path overlay",
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) enum InspectorTab {
    #[default]
    Material,
    Diagnostics,
    PathInspector,
}

impl InspectorTab {
    pub(crate) const ALL: [Self; 3] = [Self::Material, Self::Diagnostics, Self::PathInspector];

    pub(crate) const fn label(self) -> &'static str {
        match self {
            Self::Material => "Material",
            Self::Diagnostics => "Diagnostics",
            Self::PathInspector => "Path Inspector",
        }
    }

    pub(crate) const fn placeholder(self) -> &'static str {
        match self {
            Self::Material => "OpenPBR material controls will appear here.",
            Self::Diagnostics => "Lobe plots and White Furnace results will appear here.",
            Self::PathInspector => "Recorded pixel paths will appear here.",
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) enum Resolution {
    Draft,
    #[default]
    Preview,
    Wide,
}

impl Resolution {
    pub(crate) const ALL: [Self; 3] = [Self::Draft, Self::Preview, Self::Wide];

    fn size(self) -> (u32, u32) {
        match self {
            Self::Draft => (320, 240),
            Self::Preview => (480, 320),
            Self::Wide => (640, 360),
        }
    }
}

impl fmt::Display for Resolution {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (width, height) = self.size();
        write!(f, "{width} × {height}")
    }
}

#[derive(Debug, Clone)]
pub(crate) enum Message {
    ViewportSelected(ViewportMode),
    SplitViewToggled(bool),
    InspectorTabSelected(InspectorTab),
    FrameUpdate(RenderUpdate),
    Exposure(f32),
    Resolution(Resolution),
    TogglePause,
    Restart,
    InteractionMode(InteractionMode),
    Fit,
    OneToOne,
    ResetCamera,
    CanvasGesture(Gesture),
}

pub(crate) struct AppState {
    pub(crate) viewport_mode: ViewportMode,
    pub(crate) split_view: bool,
    pub(crate) inspector_tab: InspectorTab,
    pub(crate) resolution: Resolution,
    pub(crate) exposure: f32,
    pub(crate) interaction_mode: InteractionMode,
    pub(crate) transform: ViewportTransform,
    pub(crate) frame: Option<Arc<FrameSnapshot>>,
    pub(crate) paused: bool,
    camera: CameraController,
    worker: Option<RenderWorker>,
    config: RenderConfig,
    generation: u64,
    error: Option<String>,
}

impl AppState {
    pub(crate) fn new() -> Self {
        let mut app = Self::initial();
        let scene = presets::scene(
            presets::Preset::MaterialBall,
            app.camera.camera().aspect_ratio,
        );
        match scene {
            Ok(scene) => {
                app.camera = CameraController::new(scene.camera);
                match RenderWorker::spawn(scene) {
                    Ok(worker) => {
                        app.worker = Some(worker);
                        app.request_render();
                    }
                    Err(error) => app.error = Some(error.to_string()),
                }
            }
            Err(error) => app.error = Some(error.to_string()),
        }
        app
    }

    fn initial() -> Self {
        let resolution = Resolution::default();
        let (width, height) = resolution.size();
        let mut camera = CameraController::new(Camera::default());
        camera.sync_resolution(width, height);
        Self {
            viewport_mode: ViewportMode::default(),
            split_view: false,
            inspector_tab: InspectorTab::default(),
            resolution,
            exposure: 0.0,
            interaction_mode: InteractionMode::default(),
            transform: ViewportTransform::default(),
            frame: None,
            paused: false,
            camera,
            worker: None,
            config: RenderConfig {
                width,
                height,
                ..RenderConfig::default()
            },
            generation: 0,
            error: None,
        }
    }

    pub(crate) fn subscription(&self) -> Subscription<Message> {
        self.worker
            .as_ref()
            .map_or_else(Subscription::none, |worker| {
                worker.subscription().map(Message::FrameUpdate)
            })
    }

    pub(crate) fn status(&self) -> String {
        let current_frame = self
            .frame
            .as_ref()
            .filter(|frame| frame.generation == self.generation);
        let stale_preview = if self.frame.is_some() && current_frame.is_none() {
            " · Showing previous render"
        } else {
            ""
        };
        if let Some(error) = &self.error {
            return format!("Render error · {error}{stale_preview}");
        }
        let spp = current_frame.map_or(0, |frame| frame.spp);
        let status = if self.paused {
            "Paused"
        } else if spp == self.config.spp {
            "Complete"
        } else {
            "Rendering"
        };
        let rate = current_frame.map_or(0.0, |frame| frame.samples_per_second);
        format!(
            "{status} · {spp}/{} SPP · {rate:.0} samples/s{stale_preview}",
            self.config.spp
        )
    }

    pub(crate) fn update(&mut self, message: Message) {
        match message {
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
            Message::Exposure(exposure) => self.exposure = exposure,
            Message::Resolution(resolution) if resolution != self.resolution => {
                self.resolution = resolution;
                (self.config.width, self.config.height) = resolution.size();
                self.camera
                    .sync_resolution(self.config.width, self.config.height);
                self.request_render();
            }
            Message::Resolution(_) => {}
            Message::TogglePause => self.set_paused(!self.paused),
            Message::Restart => {
                self.request_render();
                self.set_paused(false);
            }
            Message::InteractionMode(mode) => self.interaction_mode = mode,
            Message::Fit => self.transform.fit(),
            Message::OneToOne => self.transform.one_to_one(),
            Message::ResetCamera => {
                if self.camera.reset() {
                    self.request_render();
                }
            }
            Message::CanvasGesture(gesture) => self.apply_gesture(gesture),
        }
    }

    fn set_paused(&mut self, paused: bool) {
        self.paused = paused;
        if let Some(worker) = &self.worker {
            worker.set_paused(paused);
        }
    }

    fn request_render(&mut self) {
        if let Some(worker) = &self.worker {
            self.generation = worker.request(self.camera.camera(), self.config);
            self.error = None;
        }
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
            Gesture::Orbit(delta) => self.camera.orbit(-delta.x * 0.008, delta.y * 0.008),
            Gesture::CameraPan(delta) => self.camera.pan(delta.x, delta.y),
            Gesture::Dolly(stops) => self.camera.dolly(stops),
        };
        if camera_changed {
            self.request_render();
        }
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
        state.camera = CameraController::new(scene.camera);
        state.worker = Some(RenderWorker::spawn(scene).unwrap());
        state.update(Message::TogglePause);
        state.request_render();
        let previous = Arc::new(FrameSnapshot {
            generation: state.generation,
            version: 1,
            width: 1,
            height: 1,
            spp: state.config.spp,
            samples_per_second: 400.0,
            rgba: vec![0.0, 0.0, 0.0, 1.0],
        });
        state.update(Message::FrameUpdate(RenderUpdate::Frame(previous.clone())));
        let position = state.camera.camera().position;

        state.update(Message::CanvasGesture(Gesture::Dolly(1.0)));

        assert_ne!(state.camera.camera().position, position);
        assert!(state.generation > previous.generation);
        assert!(Arc::ptr_eq(state.frame.as_ref().unwrap(), &previous));
        assert_eq!(
            state.status(),
            format!(
                "Paused · 0/{} SPP · 0 samples/s · Showing previous render",
                state.config.spp
            )
        );
        state.update(Message::FrameUpdate(RenderUpdate::Frame(previous.clone())));
        assert!(state.status().ends_with("Showing previous render"));

        state.update(Message::TogglePause);
        let current = Arc::new(FrameSnapshot {
            generation: state.generation,
            version: 2,
            width: 1,
            height: 1,
            spp: 1,
            samples_per_second: 20.0,
            rgba: vec![1.0; 4],
        });
        state.update(Message::FrameUpdate(RenderUpdate::Frame(current.clone())));
        assert!(Arc::ptr_eq(state.frame.as_ref().unwrap(), &current));
        let current_status = state.status();
        assert_eq!(
            current_status,
            format!("Rendering · 1/{} SPP · 20 samples/s", state.config.spp)
        );

        state.update(Message::FrameUpdate(RenderUpdate::Frame(previous)));

        assert!(Arc::ptr_eq(state.frame.as_ref().unwrap(), &current));
        assert_eq!(state.status(), current_status);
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
            state.update(Message::ViewportSelected(mode));
            assert_eq!(state.viewport_mode, mode);
            state.update(Message::SplitViewToggled(true));
            assert!(state.split_view);
            state.update(Message::SplitViewToggled(false));
            assert!(!state.split_view);
            assert_eq!(state.viewport_mode, mode);
        }
        state.update(Message::SplitViewToggled(true));
        state.update(Message::ViewportSelected(ViewportMode::Overlay));
        assert!(!state.split_view);
        assert_eq!(state.viewport_mode, ViewportMode::Overlay);
    }

    #[test]
    fn inspector_tabs_switch_independently_of_the_viewport() {
        let mut state = AppState::initial();
        assert_eq!(state.inspector_tab, InspectorTab::Material);
        state.update(Message::SplitViewToggled(true));
        for tab in InspectorTab::ALL {
            state.update(Message::InspectorTabSelected(tab));
            assert_eq!(state.inspector_tab, tab);
            assert!(state.split_view);
        }
    }
}
