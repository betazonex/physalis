//! Desktop application entry point for Physalis.

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod app;
mod camera_controller;
mod comparison;
mod diagnostics_plots;
mod diagnostics_worker;
mod file_io;
mod fonts;
mod glass_geometry;
mod glass_viewport;
mod material;
mod render_canvas;
mod settings;
mod shortcuts;
mod state;
mod viewport;

fn main() -> iced::Result {
    app::run()
}
