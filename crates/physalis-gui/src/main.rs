//! Desktop application entry point for Physalis.

mod app;
mod fonts;
mod state;

fn main() -> iced::Result {
    app::run()
}
