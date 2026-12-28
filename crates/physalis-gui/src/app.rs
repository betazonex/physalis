use iced::widget::{Row, button, column, container, row, space, text, toggler};
use iced::{Border, Color, Element, Fill, Theme, alignment};

use crate::fonts;
use crate::state::{AppState, InspectorTab, Message, ViewportMode};

const INK: Color = Color::from_rgb8(230, 234, 239);
const MUTED: Color = Color::from_rgb8(159, 171, 186);
const ACCENT: Color = Color::from_rgb8(159, 222, 199);
const CHROME: Color = Color::from_rgb8(25, 30, 38);
const VIEWPORT: Color = Color::from_rgb8(14, 18, 24);
const OUTLINE: Color = Color::from_rgb8(47, 56, 68);

pub(crate) fn run() -> iced::Result {
    let mut app = iced::application(AppState::default, AppState::update, view)
        .title("Physalis Material Lab")
        .theme(Theme::Dark)
        .window_size((1200.0, 760.0))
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
            viewport(ViewportMode::Render),
            viewport(ViewportMode::GlassBox3D)
        ]
        .spacing(8)
        .width(Fill)
        .height(Fill)
        .into()
    } else {
        viewport(state.viewport_mode)
    };
    let workspace = row![viewport_host, inspector(state.inspector_tab)]
        .spacing(8)
        .padding(8)
        .height(Fill);
    let status = container(
        row![
            text("Ready").font(fonts::MONO).size(12).color(ACCENT),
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

fn viewport(mode: ViewportMode) -> Element<'static, Message> {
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
                    radius: 4.0.into(),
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
            radius: 4.0.into(),
        },
        ..container::Style::default()
    }
}
