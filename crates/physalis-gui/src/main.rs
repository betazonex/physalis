//! Desktop application entry point for Physalis.

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod app;
mod fonts;
mod state;

fn main() -> iced::Result {
    app::run()
}
