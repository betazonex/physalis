//! Lossless image I/O and linear image comparison.

use std::{
    fs,
    path::PathBuf,
    time::{SystemTime, UNIX_EPOCH},
};

use physalis_math::Rgb;
use physalis_render::{Framebuffer, ImageDiff, preview_srgb};

struct Scratch(PathBuf);

impl Scratch {
    fn new() -> Self {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path =
            std::env::temp_dir().join(format!("physalis-images-{}-{stamp}", std::process::id()));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn exr_round_trip_preserves_f32_pixels_and_rejects_non_finite_data() {
    let scratch = Scratch::new();
    let path = scratch.0.join("frame.exr");
    let frame = Framebuffer::new(
        2,
        2,
        vec![
            Rgb::new(-0.0, f32::from_bits(1), -0.3),
            Rgb::new(1.000_034, 15.8, 100_000.0),
            Rgb::new(3.125, -1.7, 2.0),
            Rgb::new(f32::MAX, 1.0, 0.0),
        ],
    )
    .unwrap();
    frame.write_exr(&path).unwrap();
    let decoded = Framebuffer::read_exr(&path).unwrap();
    assert_eq!((decoded.width, decoded.height), (2, 2));
    for (&input, &output) in frame.pixels.iter().zip(&decoded.pixels) {
        assert_eq!(
            input.to_array().map(f32::to_bits),
            output.to_array().map(f32::to_bits)
        );
    }
    assert_eq!(ImageDiff::compare(&frame, &decoded).unwrap().rmse, 0.0);

    let zero_path = scratch.0.join("invalid.exr");
    let invalid = Framebuffer {
        width: 1,
        height: 1,
        pixels: vec![Rgb::new(f32::NAN, 0.0, 0.0)],
    };
    assert!(invalid.write_exr(&zero_path).is_err());
    assert!(!zero_path.exists());
    exr::prelude::write_rgb_file(&zero_path, 1, 1, |_, _| (f32::INFINITY, 0.0_f32, 0.0_f32))
        .unwrap();
    assert!(
        Framebuffer::read_exr(&zero_path)
            .unwrap_err()
            .to_string()
            .contains("non-finite")
    );
}

#[test]
fn diff_reports_known_linear_errors_and_checks_dimensions() {
    let a = Framebuffer::new(2, 1, vec![Rgb::ZERO, Rgb::new(0.0, 3.0, 2.0)]).unwrap();
    let b = Framebuffer::new(2, 1, vec![Rgb::new(2.0, 0.0, 1.0), Rgb::new(0.0, 1.0, 2.0)]).unwrap();
    let diff = ImageDiff::compare(&a, &b).unwrap();
    assert!((diff.rmse - 1.5_f64.sqrt()).abs() < 1e-12);
    assert!((diff.mae - 5.0 / 6.0).abs() < 1e-12);
    assert_eq!(diff.max_abs_error, 2.0);
    assert_eq!(diff.per_channel[0].rmse, 2.0_f64.sqrt());
    assert_eq!(diff.per_channel[1].mae, 1.0);
    assert_eq!(diff.per_channel[2].max_abs_error, 1.0);

    let c = Framebuffer::new(1, 2, vec![Rgb::ZERO; 2]).unwrap();
    assert!(ImageDiff::compare(&a, &c).is_err());
    assert!(Framebuffer::new(0, 1, vec![]).is_err());
    assert!(Framebuffer::new(1, 1, vec![]).is_err());
}

#[test]
fn preview_applies_exposure_reinhard_and_srgb() {
    let [black, mid, bright] = preview_srgb(Rgb::new(-1.0, 0.5, f32::MAX), 1.0);
    assert_eq!(black, 0.0);
    assert!((mid - 0.735_357).abs() < 1e-6);
    assert_eq!(bright, 1.0);
}
