use iced::widget::{
    Row, button, canvas, checkbox, column, container, pick_list, row, scrollable, shader, slider,
    space, text, text_input, toggler,
};
use iced::{Border, Color, Element, Fill, Theme, alignment};

use physalis_bsdf::{LobeKind, OpenPbrParams};
use physalis_gui::trace_worker::INSPECT_SPP;
use physalis_render::{BounceTrace, LightSource, SamplerKind, TerminateReason};

use crate::comparison::{ComparisonMode, GAIN_RANGE, WIPE_RANGE};
use crate::glass_geometry::lobe_color;

use crate::diagnostics_plots::{
    Curve, FURNACE_LEGEND, FurnacePlot, INCIDENT, PolarPlot, furnace_verdict, tick_text,
    visible_events,
};
use crate::diagnostics_worker::{PREVIEW_SPP, Stage, TOLERANCE};
use crate::file_io::FileAction;
use crate::fonts;
use crate::material::{Parameter, QuickPreset};
use crate::render_canvas::{EXPOSURE_RANGE, InteractionMode, RenderCanvas};
use crate::settings::Number;
use crate::state::{AppState, InspectorTab, Message, ScenePreset, ViewportMode};

const INK: Color = Color::from_rgb8(230, 234, 239);
const MUTED: Color = Color::from_rgb8(159, 171, 186);
const ACCENT: Color = Color::from_rgb8(159, 222, 199);
const CHROME: Color = Color::from_rgb8(25, 30, 38);
const VIEWPORT: Color = Color::from_rgb8(14, 18, 24);
const OUTLINE: Color = Color::from_rgb8(47, 56, 68);

pub(crate) fn run() -> iced::Result {
    let mut app = iced::application(
        AppState::new,
        |state: &mut AppState, message| state.update(message, &crate::file_io::NativeDialog),
        view,
    )
    .title("Physalis Material Lab")
    .subscription(AppState::subscription)
    .theme(Theme::Dark)
    .window_size((1200.0_f32, 760.0_f32))
    .default_font(fonts::UI);
    for face in fonts::FACES {
        app = app.font(face);
    }
    app.run()
}

fn view(state: &AppState) -> Element<'_, Message> {
    let mut modes = Row::new().spacing(4);
    for mode in ViewportMode::ALL {
        modes = modes.push(selection(
            mode.label(),
            !state.split_view && state.viewport_mode == mode,
            Message::ViewportSelected(mode),
        ));
    }
    let toolbar = container(
        row![
            text("Physalis Material Lab")
                .font(fonts::UI_MEDIUM)
                .size(20),
            space::horizontal(),
            modes,
            toggler(state.split_view)
                .label("Split view")
                .on_toggle(Message::SplitViewToggled),
        ]
        .spacing(20)
        .align_y(alignment::Vertical::Center),
    )
    .padding([10, 16])
    .width(Fill)
    .style(|_| surface(CHROME));

    let viewport_host: Element<'_, Message> = if state.split_view {
        row![render_viewport(state, false), glass_viewport(state)]
            .spacing(8)
            .width(Fill)
            .height(Fill)
            .into()
    } else {
        match state.viewport_mode {
            ViewportMode::Render => render_viewport(state, false),
            ViewportMode::GlassBox3D => glass_viewport(state),
            ViewportMode::Overlay => render_viewport(state, true),
        }
    };
    let workspace = row![viewport_host, inspector(state)]
        .spacing(8)
        .padding(8)
        .height(Fill);
    let status = container(
        column![
            text(state.status())
                .font(fonts::MONO)
                .size(12)
                .color(ACCENT),
            row![
                shortcut_hint("Space Pause/Resume · R Reset camera"),
                shortcut_hint("A Toggle A/B · C Capture A"),
                shortcut_hint("1 Render · 2 3D Glass-Box · 3 Overlay · 4 Split"),
                shortcut_hint("Esc Clear pixel"),
            ]
            .spacing(12)
            .wrap(),
        ]
        .spacing(3),
    )
    .padding([7, 16])
    .width(Fill)
    .style(|_| surface(CHROME));
    column![toolbar, scene_toolbar(state), workspace, status]
        .height(Fill)
        .into()
}

fn shortcut_hint(label: &'static str) -> Element<'static, Message> {
    text(label).font(fonts::MONO).size(11).color(MUTED).into()
}

fn render_viewport(state: &AppState, overlay: bool) -> Element<'_, Message> {
    let comparison_mode = state.comparison.mode();
    let pause = if state.paused { "Resume" } else { "Pause" };
    let controls = row![
        selection(pause, state.paused, Message::TogglePause),
        selection("Restart", false, Message::Restart),
    ]
    .spacing(4)
    .align_y(alignment::Vertical::Center);
    let interactions = row![
        selection(
            "Image",
            state.interaction_mode == InteractionMode::Image,
            Message::InteractionMode(InteractionMode::Image)
        ),
        selection(
            "Camera",
            state.interaction_mode == InteractionMode::Camera,
            Message::InteractionMode(InteractionMode::Camera)
        ),
        selection("Fit", false, Message::Fit),
        selection("1:1", false, Message::OneToOne),
        selection("Reset camera", false, Message::ResetCamera),
    ]
    .spacing(4)
    .wrap();
    let hint = match (comparison_mode, state.interaction_mode) {
        (ComparisonMode::Snapshot, InteractionMode::Image) => "Drag to pan. Scroll to zoom.",
        (ComparisonMode::Snapshot, InteractionMode::Camera) => {
            "Drag to orbit the live camera. Right-drag to pan. Scroll to dolly."
        }
        (_, InteractionMode::Image) => "Click to inspect B. Drag to pan. Scroll to zoom.",
        (_, InteractionMode::Camera) => {
            "Click to inspect B. Drag to orbit. Right-drag to pan. Scroll to dolly."
        }
    };
    let view_options = container(
        column![
            controls,
            row![
                text(format!("{:+.1} EV", state.settings.exposure))
                    .font(fonts::MONO)
                    .size(13)
                    .width(68),
                slider(EXPOSURE_RANGE, state.settings.exposure, Message::Exposure).step(0.1_f32),
            ]
            .spacing(8)
            .align_y(alignment::Vertical::Center),
            interactions,
            text(hint).size(12).color(MUTED),
            comparison_controls(state, overlay),
        ]
        .spacing(5),
    )
    .padding(8)
    .width(Fill)
    .style(|_| surface(CHROME));
    let canvas: Element<'_, Message> =
        if state.frame.is_some() || comparison_mode == ComparisonMode::Snapshot {
            shader(RenderCanvas {
                frame: state.frame.clone(),
                comparison: (&state.comparison).into(),
                exposure: state.settings.exposure,
                transform: state.transform,
                mode: state.interaction_mode,
                selected: state.pixel_marker(),
                glass: (overlay && comparison_mode == ComparisonMode::Live)
                    .then(|| state.glass_view(true))
                    .flatten(),
                standalone: false,
            })
            .width(Fill)
            .height(Fill)
            .into()
        } else {
            container(text(state.status()).color(MUTED).size(14))
                .center(Fill)
                .padding(16)
                .into()
        };
    container(column![view_options, canvas].height(Fill))
        .width(Fill)
        .height(Fill)
        .style(|_| surface(VIEWPORT))
        .into()
}

fn comparison_controls(state: &AppState, overlay: bool) -> Element<'_, Message> {
    let comparison = &state.comparison;
    let snapshot = comparison.snapshot();
    let modes = if snapshot.is_some() {
        &ComparisonMode::ALL[..]
    } else {
        &ComparisonMode::ALL[..1]
    };
    let controls = row![
        pick_list(modes, Some(comparison.mode()), Message::ComparisonSelected).text_size(14),
        button(
            text(if snapshot.is_some() {
                "Recapture A"
            } else {
                "Capture A"
            })
            .size(14)
        )
        .on_press_maybe(state.current_frame().map(|_| Message::CaptureSnapshot)),
        button(text("Clear A").size(14)).on_press_maybe(snapshot.map(|_| Message::ClearSnapshot)),
    ]
    .spacing(5)
    .wrap();
    let mut panel = column![controls].spacing(5);
    if let Some(snapshot) = snapshot {
        let frame = &snapshot.frame;
        let metadata = &snapshot.metadata;
        let on_off = |value| if value { "on" } else { "off" };
        panel = panel.push(
            text(format!(
                "A · {} · {}×{} · {} SPP · {:+.1} EV at capture\nMIS {} · NEE {} · Multiscatter {}",
                metadata.scene,
                frame.width,
                frame.height,
                frame.spp,
                metadata.exposure,
                on_off(metadata.mis),
                on_off(metadata.nee),
                on_off(metadata.multiscatter)
            ))
            .font(fonts::MONO)
            .size(11)
            .color(ACCENT),
        );
        if comparison.dimensions_differ(state.frame.as_deref()) {
            panel = panel.push(shortcut_hint(
                "A and B differ in size. Split and difference align by image position.",
            ));
        }
        if overlay && comparison.mode() != ComparisonMode::Live {
            panel = panel.push(shortcut_hint("Glass-Box overlay is available in Live (B)."));
        }
    } else {
        panel = panel.push(shortcut_hint(if state.current_frame().is_some() {
            "No snapshot. Capture a frame to compare."
        } else {
            "Snapshot capture will be available after the first frame."
        }));
    }
    match comparison.mode() {
        ComparisonMode::Wipe => {
            panel = panel.push(
                row![
                    shortcut_hint("A"),
                    slider(WIPE_RANGE, comparison.wipe(), Message::WipePosition).step(0.01_f32),
                    shortcut_hint("B"),
                    shortcut_hint("Drag divider"),
                    text(format!("{:.0}%", comparison.wipe() * 100.0))
                        .font(fonts::MONO)
                        .size(12)
                        .width(32),
                ]
                .spacing(6)
                .align_y(alignment::Vertical::Center),
            );
        }
        ComparisonMode::Difference => {
            panel = panel.push(
                row![
                    shortcut_hint("|A − B| gain"),
                    slider(GAIN_RANGE, comparison.gain(), Message::DifferenceGain).step(0.25_f32),
                    text(format!("{:.2}×", comparison.gain()))
                        .font(fonts::MONO)
                        .size(12)
                        .width(48),
                ]
                .spacing(6)
                .align_y(alignment::Vertical::Center),
            );
        }
        _ => {}
    }
    panel.into()
}

fn glass_viewport(state: &AppState) -> Element<'_, Message> {
    let controls = container(
        column![
            selection("Match Render Camera", false, Message::MatchRenderCamera),
            text("Drag to orbit. Right-drag to pan. Scroll to dolly.")
                .size(12)
                .color(MUTED),
        ]
        .spacing(5),
    )
    .padding(8)
    .width(Fill)
    .style(|_| surface(CHROME));
    let canvas = shader(RenderCanvas {
        frame: None,
        comparison: Default::default(),
        exposure: 0.0,
        transform: Default::default(),
        mode: InteractionMode::Camera,
        selected: None,
        glass: state.glass_view(false),
        standalone: true,
    })
    .width(Fill)
    .height(Fill);
    container(column![controls, canvas].height(Fill))
        .width(Fill)
        .height(Fill)
        .style(|_| surface(VIEWPORT))
        .into()
}

fn scene_toolbar(state: &AppState) -> Element<'_, Message> {
    let mut actions = row![
        pick_list(ScenePreset::ALL, state.preset, Message::SelectPreset)
            .placeholder("Built-in scenes")
            .text_size(14)
    ]
    .spacing(8)
    .align_y(alignment::Vertical::Center);
    for action in [
        FileAction::Open,
        FileAction::Save,
        FileAction::Exr,
        FileAction::Png,
    ] {
        actions = actions.push(
            button(text(action.label()).size(14))
                .on_press_maybe((!state.file_busy()).then_some(Message::File(action))),
        );
    }
    let mut contents = column![actions.wrap()].spacing(5);
    if let Some(status) = &state.file_status {
        contents = contents.push(text(status).size(13).color(MUTED));
    }
    container(contents)
        .padding([8, 16])
        .width(Fill)
        .style(|_| surface(CHROME))
        .into()
}

fn inspector(state: &AppState) -> Element<'_, Message> {
    let mut tabs = Row::new().spacing(2);
    for tab in InspectorTab::ALL {
        tabs = tabs.push(selection(
            tab.label(),
            tab == state.inspector_tab,
            Message::InspectorTabSelected(tab),
        ));
    }
    let panel = match state.inspector_tab {
        InspectorTab::Material => material_panel(state),
        InspectorTab::Render => settings_panel(state),
        InspectorTab::Diagnostics => column![
            toggler(state.settings.multiscatter)
                .label("Multiscatter")
                .on_toggle(Message::Multiscatter),
            diagnostics_panel(state),
            material_panel(state),
        ]
        .spacing(10)
        .into(),
        InspectorTab::PathInspector => path_inspector(state),
    };
    container(column![tabs.wrap(), scrollable(panel).height(Fill)].spacing(10))
        .padding(12)
        .width(335)
        .height(Fill)
        .style(|_| surface(CHROME))
        .into()
}

fn path_inspector(state: &AppState) -> Element<'_, Message> {
    let inspector = &state.pixel_inspector;
    let mut panel = column![
        text(inspector.pixel.map_or_else(
            || "Click a pixel in the render.".into(),
            |[x, y]| { format!("Pixel ({x}, {y})") }
        ))
        .font(fonts::UI_MEDIUM)
        .size(16),
        row![
            text(format!("Inspect SPP  {}", inspector.spp))
                .font(fonts::MONO)
                .size(13),
            slider(INSPECT_SPP, inspector.spp, Message::InspectSpp).step(1_u32),
        ]
        .spacing(8)
        .align_y(alignment::Vertical::Center),
        checkbox(inspector.all_paths)
            .label("Show all traced paths")
            .on_toggle(Message::AllPaths),
    ]
    .spacing(9);

    if let Some(status) = &inspector.status {
        panel = panel.push(text(status).size(13).color(MUTED));
    }
    let Some(trace) = &inspector.trace else {
        return panel.into();
    };
    let mut samples = column![].spacing(2);
    for sample in &trace.samples {
        let (scatters, hits) = path_event_counts(sample);
        let reason = match sample.terminate_reason {
            TerminateReason::Escaped => "Escaped",
            TerminateReason::Emitter => "Emitter",
            TerminateReason::DepthLimit => "Depth limit",
            TerminateReason::VolumeDepthLimit => "Volume depth limit",
            TerminateReason::RussianRoulette => "Russian roulette",
            TerminateReason::NoThroughput => "No throughput",
        };
        samples = samples.push(selection(
            format!(
                "Sample {} · {scatters} scatters · {hits} hits · {}\n{}",
                sample.sample_index,
                reason,
                components(sample.radiance.to_array())
            ),
            inspector.sample == sample.sample_index,
            Message::SelectSample(sample.sample_index),
        ));
    }
    panel = panel
        .push(detail("Linear RGB", components(trace.radiance.to_array())))
        .push(text("Samples").font(fonts::UI_MEDIUM).size(15))
        .push(scrollable(samples).height(150));
    if let Some(sample) = trace.samples.get(inspector.sample) {
        if !sample.opacity_pass_through.is_empty() {
            panel = panel.push(detail(
                "Opacity pass-throughs",
                sample.opacity_pass_through.len(),
            ));
        }
        if sample.hits.is_empty() {
            panel = panel.push(
                text("No surface hits for this sample.")
                    .size(13)
                    .color(MUTED),
            );
        } else {
            let mut hits = column![selection(
                "Whole path",
                inspector.bounce.is_none(),
                Message::SelectBounce(None)
            )]
            .spacing(2);
            for (index, bounce) in sample.hits.iter().enumerate() {
                let label = bounce
                    .scatter
                    .map_or("No scatter", |scatter| lobe_label(scatter.lobe));
                hits = hits.push(selection(
                    format!("Hit {} · {label}", index + 1),
                    inspector.bounce == Some(index),
                    Message::SelectBounce(Some(index)),
                ));
            }
            panel = panel
                .push(text("Surface hits").font(fonts::UI_MEDIUM).size(15))
                .push(scrollable(hits).height(120));
            if let Some(bounce) = inspector.bounce.and_then(|index| sample.hits.get(index)) {
                panel = panel.push(bounce_details(state, bounce));
            }
        }
    }
    panel.into()
}

fn components([r, g, b]: [f32; 3]) -> String {
    format!("{r:.3e}, {g:.3e}, {b:.3e}")
}

fn detail(label: &str, value: impl std::fmt::Display) -> Element<'static, Message> {
    column![
        text(label.to_owned()).size(12).color(MUTED),
        text(value.to_string()).size(13).font(fonts::MONO),
    ]
    .spacing(2)
    .into()
}

fn lobe_label(lobe: LobeKind) -> &'static str {
    match lobe {
        LobeKind::Diffuse => "Diffuse",
        LobeKind::Subsurface => "Subsurface",
        LobeKind::SpecularReflection => "Specular reflection",
        LobeKind::Metallic => "Metallic",
        LobeKind::DielectricTransmission => "Dielectric transmission",
        LobeKind::Coat => "Coat",
        LobeKind::Fuzz => "Fuzz",
    }
}

fn bounce_details(state: &AppState, bounce: &BounceTrace) -> Element<'static, Message> {
    let hit = bounce.hit;
    let instance = hit
        .instance_index
        .map_or_else(|| "Implicit".into(), |index| index.to_string());
    let mut details = column![
        detail("Hit position", components(hit.position.to_array())),
        detail(
            "Geometric normal",
            components(hit.geometric_normal.to_array())
        ),
        detail("Shading normal", components(hit.shading_normal.to_array())),
        detail(
            "Material / mesh / instance",
            format!("{} / {} / {}", hit.material_index, hit.mesh_index, instance)
        ),
        detail("Triangle", hit.primitive_index),
    ]
    .spacing(6);
    if let Some(emission) = bounce.emission {
        details = details.push(detail(
            "Mesh emission",
            components(emission.radiance.to_array()),
        ));
    }
    if let Some(scatter) = bounce.scatter {
        let [r, g, b] = lobe_color(scatter.lobe);
        details = details
            .push(
                text(lobe_label(scatter.lobe))
                    .font(fonts::UI_MEDIUM)
                    .size(15)
                    .color(Color::from_rgb(r, g, b)),
            )
            .push(detail("BSDF", components(scatter.bsdf.to_array())))
            .push(detail(
                if scatter.is_delta {
                    "Probability mass"
                } else {
                    "PDF"
                },
                format!("{:.4e}", scatter.pdf),
            ))
            .push(detail("MIS weight", format!("{:.4}", scatter.mis_weight)))
            .push(detail(
                "Throughput",
                components(scatter.throughput.to_array()),
            ));
    } else {
        details = details.push(text("No continuation was sampled.").size(13).color(MUTED));
    }
    details = details.push(
        text("Next-event estimation")
            .font(fonts::UI_MEDIUM)
            .size(15),
    );
    if let Some(nee) = bounce.nee {
        let source = match nee.source {
            LightSource::Environment => "Environment".into(),
            LightSource::Light(index) => format!("{} {index}", state.light_label(index)),
            LightSource::Mesh(mesh) => format!(
                "Mesh {} · Triangle {}",
                mesh.mesh_index, mesh.primitive_index
            ),
        };
        let visibility = if nee.visible { "Visible" } else { "Occluded" };
        details = details
            .push(detail("Light source", format!("{source} · {visibility}")))
            .push(detail(
                "Shadow direction",
                components(nee.direction.to_array()),
            ))
            .push(detail(
                "Distance",
                nee.distance
                    .map_or_else(|| "Distant".into(), |v| format!("{v:.4e}")),
            ))
            .push(detail(
                "Incident radiance",
                components(nee.radiance.to_array()),
            ))
            .push(detail("Hole MIS weight", format!("{:.4}", nee.mis_weight)))
            .push(detail(
                "Hole transmittance",
                components(nee.opacity_transmittance.to_array()),
            ))
            .push(detail(
                "Sheet transmittance",
                components(nee.sheet_transmittance.to_array()),
            ))
            .push(detail(
                "Contribution",
                components(nee.contribution.to_array()),
            ));
        if nee
            .sheet_transmittance
            .to_array()
            .iter()
            .any(|&channel| channel > 0.0)
        {
            details = details.push(detail("Sheet MIS weight", "1.0000"));
        }
    } else {
        details = details.push(
            text("No light sample at this bounce.")
                .size(13)
                .color(MUTED),
        );
    }
    details.into()
}

fn diagnostics_panel(state: &AppState) -> Element<'_, Message> {
    let options = state.polar_options;
    let filter = |curve: Curve| {
        checkbox(options.visible(curve))
            .label(curve.label())
            .text_size(12)
            .size(15)
            .style(move |theme, status| {
                let mut style = checkbox::primary(theme, status);
                style.text_color = Some(curve.color());
                style
            })
            .on_toggle(move |visible| Message::LobeVisible(curve, visible))
    };
    let mut polar = column![
        text("Polar BRDF cross-section")
            .size(16)
            .font(fonts::UI_MEDIUM),
        row![
            slider(0.0..=180.0, options.theta_degrees, Message::IncidentAngle).step(1.0_f32),
            text(format!("θᵢ {:>3.0}°", options.theta_degrees))
                .font(fonts::MONO)
                .size(12)
                .width(68),
        ]
        .spacing(8)
        .align_y(alignment::Vertical::Center),
        row![
            checkbox(options.weighted)
                .label("Cosine weighted")
                .text_size(12)
                .on_toggle(Message::CosineWeighted),
            checkbox(options.logarithmic)
                .label("Log radius")
                .text_size(12)
                .on_toggle(Message::LogRadialScale),
        ]
        .spacing(12),
        canvas(PolarPlot {
            cache: &state.polar_cache,
            options,
            data: state.polar.as_deref(),
        })
        .width(Fill)
        .height(236),
        row![
            text("→ Incident ωᵢ").size(11).color(INCIDENT),
            text(if options.weighted {
                "Luminance × |cos θₒ| · sr⁻¹"
            } else {
                "BSDF luminance · sr⁻¹"
            })
            .size(11)
            .color(MUTED),
        ]
        .spacing(12),
    ]
    .spacing(6);
    for curves in Curve::ALL.chunks(3) {
        polar =
            polar.push(row(curves.iter().copied().map(|curve| filter(curve).into())).spacing(8));
    }
    if let Some(data) = &state.polar {
        if data.slice.is_none() {
            polar = polar.push(
                text("Cross-section undefined at exact grazing.")
                    .size(12)
                    .color(MUTED),
            );
        }
        for event in visible_events(data, options) {
            let [r, g, b] = event
                .weight
                .to_array()
                .map(|weight| tick_text(f64::from(weight)));
            let curve = Curve::Lobe(event.lobe);
            polar = polar.push(
                text(format!("δ {} [{r}, {g}, {b}]", curve.label()))
                    .font(fonts::MONO)
                    .size(11)
                    .color(curve.color()),
            );
        }
    } else {
        polar = polar.push(text(state.diagnostics_status()).size(12).color(MUTED));
    }

    let mut legend = Row::new().spacing(12);
    for (label, color) in FURNACE_LEGEND {
        legend = legend.push(text(label).size(12).color(color));
    }
    let mut furnace = column![
        text("White Furnace").size(16).font(fonts::UI_MEDIUM),
        text("Directional albedo ±1σ vs incident angle θᵢ")
            .size(12)
            .color(MUTED),
        canvas(FurnacePlot {
            cache: &state.furnace_cache,
            data: state.furnace.as_deref(),
        })
        .width(Fill)
        .height(157),
        legend,
    ]
    .spacing(6);
    if let Some(data) = &state.furnace {
        let stage = match data.stage {
            Stage::Preview => format!("Preview · {PREVIEW_SPP} SPP · Refining…"),
            Stage::Refined => format!("Refined · {} SPP", physalis_bsdf::diagnostics::FURNACE_SPP),
        };
        let passed = furnace_verdict(data);
        let (verdict, color) = if passed {
            ("PASS", ACCENT)
        } else {
            ("FAIL", Color::from_rgb8(255, 143, 150))
        };
        furnace = furnace
            .push(text(stage).size(12).color(MUTED))
            .push(
                row![
                    container(text(verdict).font(fonts::MONO).size(12).color(color))
                        .padding([3, 6])
                        .style(|_| surface(CHROME)),
                    text(format!("Max excess {:.6}", data.sweep.report.max_excess))
                        .font(fonts::MONO)
                        .size(12),
                ]
                .spacing(8)
                .align_y(alignment::Vertical::Center),
            )
            .push(
                text(format!("Both sides · tolerance {TOLERANCE:.2}"))
                    .size(11)
                    .color(MUTED),
            );
    } else {
        furnace = furnace.push(text(state.diagnostics_status()).size(12).color(MUTED));
    }

    column![polar, furnace].spacing(16).width(Fill).into()
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct MaterialChoice(usize);

impl std::fmt::Display for MaterialChoice {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Material {}", self.0 + 1)
    }
}

fn material_panel(state: &AppState) -> Element<'_, Message> {
    let Some((active, params)) = state
        .active_material
        .and_then(|index| state.materials.get(index).map(|params| (index, params)))
    else {
        return text("No materials in this scene.")
            .size(14)
            .color(MUTED)
            .into();
    };

    let materials: Vec<_> = (0..state.materials.len()).map(MaterialChoice).collect();
    column![
        pick_list(materials, Some(MaterialChoice(active)), |choice| {
            Message::SelectMaterial(choice.0)
        })
        .width(Fill)
        .text_size(14),
        row![
            pick_list(
                QuickPreset::ALL,
                None::<QuickPreset>,
                Message::MaterialPreset
            )
            .placeholder("Material presets")
            .width(Fill)
            .text_size(14),
            button(text("Reset").size(14)).on_press(Message::ResetMaterial),
        ]
        .spacing(8),
        parameter("Base weight", Parameter::BaseWeight, params),
        rgb_controls("Base color · linear RGB", Parameter::BaseColor, params),
        parameter("Diffuse roughness", Parameter::DiffuseRoughness, params),
        parameter("Metalness", Parameter::Metalness, params),
        parameter("Specular weight", Parameter::SpecularWeight, params),
        rgb_controls(
            "Specular color · linear RGB",
            Parameter::SpecularColor,
            params
        ),
        parameter("Specular roughness", Parameter::SpecularRoughness, params),
        parameter("Specular IOR", Parameter::Ior, params),
        parameter("Specular anisotropy", Parameter::SpecularAnisotropy, params),
        parameter("Transmission weight", Parameter::TransmissionWeight, params),
        rgb_controls(
            "Transmission color · linear RGB",
            Parameter::TransmissionColor,
            params
        ),
    ]
    .spacing(10)
    .padding([0, 8])
    .into()
}

fn rgb_controls(
    title: &'static str,
    fields: fn(usize) -> Parameter,
    params: &OpenPbrParams,
) -> Element<'static, Message> {
    column![
        text(title).size(14),
        parameter("R", fields(0), params),
        parameter("G", fields(1), params),
        parameter("B", fields(2), params),
    ]
    .spacing(4)
    .into()
}

fn parameter(
    label: &'static str,
    field: Parameter,
    params: &OpenPbrParams,
) -> Element<'static, Message> {
    let value = field.value(params);
    let range = field.range();
    let slider_value = value.clamp(*range.start(), *range.end());
    let display = if slider_value == value {
        format!("{value:.2}")
    } else {
        format!("{value:.2e}")
    };
    row![
        text(label).size(13).width(105),
        slider(range, slider_value, move |value| Message::EditMaterial(
            field, value
        ))
        .step(0.01_f32),
        text(display).size(12).font(fonts::MONO).width(58),
    ]
    .spacing(6)
    .align_y(alignment::Vertical::Center)
    .into()
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct SamplerChoice(SamplerKind);

impl std::fmt::Display for SamplerChoice {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self.0 {
            SamplerKind::Sobol => "Sobol",
            SamplerKind::Independent => "Independent",
        })
    }
}

fn settings_panel(state: &AppState) -> Element<'_, Message> {
    let config = state.settings.config;
    let mut controls = column![
        toggler(config.enable_nee)
            .label("Next-event estimation")
            .on_toggle(Message::Nee),
        toggler(config.enable_mis)
            .label("Multiple importance sampling")
            .on_toggle(Message::Mis),
        toggler(state.settings.multiscatter)
            .label("Multiscatter")
            .on_toggle(Message::Multiscatter),
        row![
            text("Sampler").size(14).width(105),
            pick_list(
                [
                    SamplerChoice(SamplerKind::Sobol),
                    SamplerChoice(SamplerKind::Independent)
                ],
                Some(SamplerChoice(config.sampler_kind)),
                |sampler| Message::Sampler(sampler.0),
            )
            .width(Fill)
            .text_size(14),
        ]
        .align_y(alignment::Vertical::Center),
    ]
    .spacing(10)
    .padding([0, 8]);

    for number in Number::ALL {
        let value = state.numbers.value(number, config);
        controls = controls.push(
            row![
                text(number.label()).size(14).width(105),
                text_input(number.label(), &value)
                    .size(14)
                    .on_input(move |input| Message::NumberInput(number, input))
                    .on_submit(Message::ApplyNumbers),
            ]
            .align_y(alignment::Vertical::Center),
        );
    }
    controls = controls
        .push(button(text("Apply render settings").size(14)).on_press(Message::ApplyNumbers));
    if let Some(error) = &state.settings_error {
        controls = controls.push(text(error).size(13).color(MUTED));
    }
    controls.into()
}

fn selection(
    label: impl Into<String>,
    selected: bool,
    message: Message,
) -> Element<'static, Message> {
    button(text(label.into()).size(14))
        .padding([6, 8])
        .on_press(message)
        .style(move |_, status| {
            let background = match (selected, status) {
                (_, button::Status::Pressed) => Color::from_rgb8(54, 69, 78),
                (_, button::Status::Hovered) => Color::from_rgb8(43, 54, 65),
                (true, _) => Color::from_rgb8(39, 55, 61),
                (false, _) => CHROME,
            };
            button::Style {
                background: Some(background.into()),
                text_color: if selected { ACCENT } else { INK },
                border: Border {
                    radius: 4.0_f32.into(),
                    ..Border::default()
                },
                ..button::Style::default()
            }
        })
        .into()
}

fn surface(background: Color) -> container::Style {
    container::Style {
        background: Some(background.into()),
        text_color: Some(INK),
        border: Border {
            color: OUTLINE,
            width: 1.0,
            radius: 4.0_f32.into(),
        },
        ..container::Style::default()
    }
}

fn path_event_counts(sample: &physalis_render::SampleTrace) -> (usize, usize) {
    (
        sample
            .hits
            .iter()
            .filter(|bounce| bounce.scatter.is_some())
            .count(),
        sample.hits.len(),
    )
}

#[cfg(test)]
mod path_tests {
    use super::*;
    use physalis_render::{CompiledScene, RenderConfig, render_pixel_trace};
    use physalis_scene::presets::{Preset, scene};

    #[test]
    fn terminal_depth_limit_hit_does_not_count_as_a_scatter() {
        let scene = CompiledScene::new(scene(Preset::MaterialBall, 1.0).unwrap()).unwrap();
        let trace = render_pixel_trace(
            &scene,
            0,
            0,
            &RenderConfig {
                width: 1,
                height: 1,
                spp: 1,
                max_bounces: 0,
                ..RenderConfig::default()
            },
        )
        .unwrap();
        let sample = &trace.samples[0];
        assert!(matches!(
            sample.terminate_reason,
            TerminateReason::DepthLimit
        ));
        assert_eq!(path_event_counts(sample), (0, 1));
    }
}
