//! Desktop application entry point for Physalis.

#![cfg_attr(
    all(target_os = "windows", not(debug_assertions)),
    windows_subsystem = "windows"
)]

use std::process::ExitCode;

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

fn main() -> ExitCode {
    #[cfg(all(target_os = "windows", not(debug_assertions)))]
    install_panic_reporter();

    let Err(error) = app::run() else {
        return ExitCode::SUCCESS;
    };

    let message = startup_error_message(&error);
    eprintln!("{message}");

    #[cfg(all(target_os = "windows", not(debug_assertions)))]
    show_error_dialog("Physalis Startup Error", &startup_dialog_message(&error));

    ExitCode::FAILURE
}

#[cfg(all(target_os = "windows", not(debug_assertions)))]
fn show_error_dialog(title: &str, message: &str) {
    rfd::MessageDialog::new()
        .set_title(title)
        .set_description(message)
        .set_level(rfd::MessageLevel::Error)
        .set_buttons(rfd::MessageButtons::Ok)
        .show();
}

#[cfg(all(target_os = "windows", not(debug_assertions)))]
fn install_panic_reporter() {
    use std::sync::atomic::{AtomicBool, Ordering};

    let main_thread = std::thread::current().id();
    let shown = AtomicBool::new(false);
    let previous_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        previous_hook(info);
        if std::thread::current().id() == main_thread && !shown.swap(true, Ordering::Relaxed) {
            show_error_dialog(
                "Physalis Fatal Error",
                &panic_dialog_message(info.payload(), info.location()),
            );
        }
    }));
}

fn startup_error_message(error: &iced::Error) -> String {
    let (details, hint) = match error {
        iced::Error::ExecutorCreationFailed(cause) => (cause.to_string(), ""),
        iced::Error::WindowCreationFailed(cause) => (cause.to_string(), ""),
        iced::Error::GraphicsCreationFailed(cause) => (
            format!("{cause:?}"),
            "\n\nUpdate your graphics driver and try again.",
        ),
    };

    format!("Physalis could not start because {error}.\n\nDetails: {details}{hint}")
}

#[cfg(any(test, all(target_os = "windows", not(debug_assertions))))]
const GRAPHICS_HINT: &str =
    "Update your graphics driver, or try launching with WGPU_BACKEND=dx12 or WGPU_BACKEND=vulkan.";

#[cfg(any(test, all(target_os = "windows", not(debug_assertions))))]
fn startup_dialog_message(error: &iced::Error) -> String {
    let (details, hint) = match error {
        iced::Error::ExecutorCreationFailed(cause) => (cause.to_string(), String::new()),
        iced::Error::WindowCreationFailed(cause) => (cause.to_string(), String::new()),
        iced::Error::GraphicsCreationFailed(cause) => {
            (graphics_dialog_cause(cause), format!("\n\n{GRAPHICS_HINT}"))
        }
    };
    let excerpt = dialog_excerpt(&details);
    format!("Physalis could not start because {error}.{hint}\n\nDetails: {excerpt}")
}

#[cfg(any(test, all(target_os = "windows", not(debug_assertions))))]
fn graphics_dialog_cause(error: &iced::advanced::graphics::Error) -> String {
    use iced::advanced::graphics::error::{Error, Reason};

    match error {
        Error::BackendError(message)
        | Error::GraphicsAdapterNotFound {
            reason: Reason::RequestFailed(message),
            ..
        } => message.clone(),
        Error::List(errors) if !errors.is_empty() => graphics_dialog_cause(&errors[0]),
        _ => error.to_string(),
    }
}

#[cfg(any(test, all(target_os = "windows", not(debug_assertions))))]
fn panic_dialog_message(
    payload: &(dyn std::any::Any + Send),
    location: Option<&std::panic::Location<'_>>,
) -> String {
    let details = if let Some(message) = payload.downcast_ref::<&str>() {
        *message
    } else if let Some(message) = payload.downcast_ref::<String>() {
        message.as_str()
    } else {
        "The panic did not include a text message."
    };
    let location = location.map_or_else(String::new, |location| {
        format!("\n\nLocation: {}", dialog_excerpt(&location.to_string()))
    });
    let excerpt = dialog_excerpt(details);
    format!(
        "Physalis encountered a fatal error.\n\n{GRAPHICS_HINT}\n\nDetails: {excerpt}{location}"
    )
}

#[cfg(any(test, all(target_os = "windows", not(debug_assertions))))]
fn dialog_excerpt(details: &str) -> String {
    const MAX_CHARS: usize = 600;
    let mut chars = details
        .split(|c: char| c.is_whitespace() || c.is_control())
        .filter(|word| !word.is_empty())
        .flat_map(|word| word.chars().chain([' ']));
    let mut excerpt: String = chars.by_ref().take(MAX_CHARS - 1).collect();
    excerpt.truncate(excerpt.trim_end().len());
    if chars.any(|c| c != ' ') {
        excerpt.push('…');
    }
    excerpt
}

#[cfg(test)]
mod startup_error_tests {
    use super::{panic_dialog_message, startup_dialog_message, startup_error_message};
    use iced::advanced::graphics::Error as GraphicsError;

    #[test]
    fn graphics_error_includes_details_and_driver_hint() {
        let error = iced::Error::GraphicsCreationFailed(GraphicsError::BackendError(
            "Device creation failed".into(),
        ));
        let message = startup_error_message(&error);

        assert!(message.starts_with("Physalis could not start"));
        assert!(message.contains("Device creation failed"));
        assert!(message.contains("Update your graphics driver"));
    }

    #[test]
    fn window_error_includes_its_cause() {
        let error = iced::Error::WindowCreationFailed(Box::new(std::io::Error::other(
            "Display server unavailable",
        )));
        let message = startup_error_message(&error);

        assert!(message.contains("the application window could not be created"));
        assert!(message.contains("Display server unavailable"));
        assert!(!message.contains("graphics driver"));
    }

    #[test]
    fn graphics_dialog_puts_hint_before_readable_bounded_details() {
        let details = format!(
            "Device\n\tcreation failed.\0 {} end marker",
            "é".repeat(800)
        );
        let error = iced::Error::GraphicsCreationFailed(GraphicsError::List(vec![
            GraphicsError::BackendError(details),
        ]));
        let dialog = startup_dialog_message(&error);
        let (intro, details) = dialog.split_once("\n\nDetails: ").unwrap();

        assert!(intro.starts_with("Physalis could not start"));
        assert!(intro.contains("WGPU_BACKEND=dx12"));
        assert!(details.starts_with("Device creation failed. "));
        assert!(details.ends_with('…'));
        assert_eq!(details.chars().count(), 600);
        assert!(!details.contains("end marker"));
        assert!(startup_error_message(&error).contains("end marker"));
    }

    #[test]
    fn panic_dialog_includes_string_payload_and_location_when_available() {
        let location = std::panic::Location::caller();
        let message = panic_dialog_message(&"Create event loop", Some(location));
        assert!(message.contains("Details: Create event loop"));
        assert!(message.contains(&format!("Location: {location}")));

        let message = panic_dialog_message(&String::from("Create surface"), None);
        assert!(message.contains("Details: Create surface"));
        assert!(!message.contains("Location:"));
    }

    #[test]
    fn panic_dialog_handles_unknown_payload() {
        let message = panic_dialog_message(&42, None);
        assert!(message.contains("The panic did not include a text message."));
        assert!(!message.contains("Location:"));
    }
}
