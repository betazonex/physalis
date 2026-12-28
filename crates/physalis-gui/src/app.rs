use iced::widget::{
    Row, button, column, container, pick_list, row, shader, slider, space, text, toggler,
};
use iced::{Border, Color, Element, Fill, Theme, alignment};

use crate::fonts;
use crate::render_canvas::{EXPOSURE_RANGE, InteractionMode, RenderCanvas};
use crate::state::{AppState, InspectorTab, Message, Resolution, ViewportMode};

const INK: Color = Color::from_rgb8(230, 234, 239);
const MUTED: Color = Color::from_rgb8(159, 171, 186);
const ACCENT: Color = Color::from_rgb8(159, 222, 199);
const CHROME: Color = Color::from_rgb8(25, 30, 38);
const VIEWPORT: Color = Color::from_rgb8(14, 18, 24);
const OUTLINE: Color = Color::from_rgb8(47, 56, 68);

pub(crate) fn run() -> iced::Result {
    let mut app = iced::application(AppState::new, AppState::update, view)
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
        row![
            render_viewport(state),
            placeholder_viewport(ViewportMode::GlassBox3D)
        ]
        .spacing(8)
        .width(Fill)
        .height(Fill)
        .into()
    } else {
        match state.viewport_mode {
            ViewportMode::Render => render_viewport(state),
            mode => placeholder_viewport(mode),
        }
    };
    let workspace = row![viewport_host, inspector(state.inspector_tab)]
        .spacing(8)
        .padding(8)
        .height(Fill);
    let status = container(
        row![
            text(state.status())
                .font(fonts::MONO)
                .size(12)
                .color(ACCENT),
            space::horizontal(),
            text(if state.split_view {
                "Split view"
            } else {
                state.viewport_mode.label()
            })
            .font(fonts::MONO)
            .size(12)
            .color(MUTED),
        ]
        .spacing(12),
    )
    .padding([7, 16])
    .width(Fill)
    .style(|_| surface(CHROME));
    column![toolbar, workspace, status].height(Fill).into()
}

fn render_viewport(state: &AppState) -> Element<'_, Message> {
    let pause = if state.paused { "Resume" } else { "Pause" };
    let controls = row![
        selection(pause, state.paused, Message::TogglePause),
        selection("Restart", false, Message::Restart),
        space::horizontal(),
        pick_list(Resolution::ALL, Some(state.resolution), Message::Resolution)
            .text_size(14)
            .padding([4, 8]),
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
        space::horizontal(),
        selection("Fit", false, Message::Fit),
        selection("1:1", false, Message::OneToOne),
        selection("Reset camera", false, Message::ResetCamera),
    ]
    .spacing(4);
    let hint = match state.interaction_mode {
        InteractionMode::Image => "Drag to pan the image. Scroll to zoom.",
        InteractionMode::Camera => "Drag to orbit. Right-drag to pan. Scroll to dolly.",
    };
    let view_options = container(
        column![
            controls,
            row![
                text(format!("{:+.1} EV", state.exposure))
                    .font(fonts::MONO)
                    .size(13)
                    .width(68),
                slider(EXPOSURE_RANGE, state.exposure, Message::Exposure).step(0.1_f32),
            ]
            .spacing(8)
            .align_y(alignment::Vertical::Center),
            interactions,
            text(hint).size(12).color(MUTED),
        ]
        .spacing(5),
    )
    .padding(8)
    .width(Fill)
    .style(|_| surface(CHROME));
    let canvas = shader(RenderCanvas {
        frame: state.frame.clone(),
        exposure: state.exposure,
        transform: state.transform,
        mode: state.interaction_mode,
    })
    .width(Fill)
    .height(Fill);
    container(column![view_options, canvas].height(Fill))
        .width(Fill)
        .height(Fill)
        .style(|_| surface(VIEWPORT))
        .into()
}

fn placeholder_viewport(mode: ViewportMode) -> Element<'static, Message> {
    container(
        column![
            text(mode.label()).font(fonts::UI_MEDIUM).size(20),
            text(mode.placeholder()).size(14).color(MUTED),
        ]
        .spacing(6)
        .align_x(alignment::Horizontal::Center),
    )
    .center(Fill)
    .style(|_| surface(VIEWPORT))
    .into()
}

fn inspector(active: InspectorTab) -> Element<'static, Message> {
    let mut tabs = Row::new().spacing(2);
    for tab in InspectorTab::ALL {
        tabs = tabs.push(selection(
            tab.label(),
            tab == active,
            Message::InspectorTabSelected(tab),
        ));
    }
    container(column![tabs, text(active.placeholder()).size(14).color(MUTED)].spacing(18))
        .padding(12)
        .width(315)
        .height(Fill)
        .style(|_| surface(CHROME))
        .into()
}

fn selection(label: &'static str, selected: bool, message: Message) -> Element<'static, Message> {
    button(text(label).size(14))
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
