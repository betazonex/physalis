//! Paired release benchmark for static no-op path recording.

use std::{hint::black_box, mem::size_of, time::Instant};

use physalis_math::Rgb;
use physalis_render::{CompiledScene, NoOpRecorder, PathTracer, RenderConfig};
use physalis_scene::presets::{self, Preset};

const PAIRS: usize = 32;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    assert!(
        !black_box(cfg!(debug_assertions)),
        "run this example with --release"
    );
    assert_eq!(size_of::<NoOpRecorder>(), 0);
    assert_eq!(size_of::<PathTracer<NoOpRecorder>>(), 0);

    let config = RenderConfig {
        width: 36,
        height: 24,
        spp: 64,
        enable_sss_guiding: true,
        ..RenderConfig::default()
    };
    let aspect = config.width as f32 / config.height as f32;
    let compiled = CompiledScene::new(presets::scene(Preset::M3Verification, aspect)?)?;
    let mut tracer = PathTracer::default();
    let mut baseline = PathTracer::default();
    let mut recorded = vec![Rgb::ZERO; (config.width * config.height) as usize];
    let mut direct = recorded.clone();

    let mut recorded_ms = Vec::with_capacity(PAIRS);
    let mut direct_ms = Vec::with_capacity(PAIRS);
    for pair in 0..PAIRS + 4 {
        let mut run_recorded = || {
            timed(&mut recorded, &config, |x, y| {
                tracer
                    .render_pixel(black_box(&compiled), x, y, black_box(&config))
                    .unwrap()
            })
        };
        let mut run_direct = || {
            timed(&mut direct, &config, |x, y| {
                baseline
                    .render_pixel_uninstrumented(black_box(&compiled), x, y, black_box(&config))
                    .unwrap()
            })
        };
        let (a, b) = if pair % 2 == 0 {
            (run_recorded(), run_direct())
        } else {
            let b = run_direct();
            (run_recorded(), b)
        };
        for (i, (a, b)) in recorded.iter().zip(&direct).enumerate() {
            assert_eq!(
                a.to_array().map(f32::to_bits),
                b.to_array().map(f32::to_bits),
                "pixel {i}"
            );
        }
        if pair >= 4 {
            recorded_ms.push(a);
            direct_ms.push(b);
        }
    }
    let deltas: Vec<_> = recorded_ms
        .iter()
        .zip(&direct_ms)
        .map(|(a, b)| a - b)
        .collect();
    let relative: Vec<_> = deltas
        .iter()
        .zip(&direct_ms)
        .map(|(d, b)| 100.0 * d / b)
        .collect();
    println!("NoOpRecorder: 0 bytes; PathTracer<NoOpRecorder>: 0 bytes");
    println!(
        "{} bit-identical RGB pixels, {} spp, {} measured pairs, 4 warm-up pairs",
        recorded.len(),
        config.spp,
        PAIRS
    );
    println!(
        "NoOp recorder: median {:.6} ms, mean {:.6} ms",
        median(&recorded_ms),
        mean(&recorded_ms)
    );
    println!(
        "Direct loop:   median {:.6} ms, mean {:.6} ms",
        median(&direct_ms),
        mean(&direct_ms)
    );
    println!(
        "Paired delta:  median {:+.6} ms, mean {:+.6} ms, 95% CI [{:+.6}, {:+.6}] ms",
        median(&deltas),
        mean(&deltas),
        interval(&deltas)[0],
        interval(&deltas)[1]
    );
    println!(
        "Paired relative overhead: mean {:+.6}%, 95% CI [{:+.6}, {:+.6}]%",
        mean(&relative),
        interval(&relative)[0],
        interval(&relative)[1]
    );
    Ok(())
}

fn timed(
    output: &mut [Rgb],
    settings: &RenderConfig,
    mut pixel: impl FnMut(u32, u32) -> Rgb,
) -> f64 {
    let start = Instant::now();
    for y in 0..settings.height {
        for x in 0..settings.width {
            output[(y * settings.width + x) as usize] = pixel(x, y);
        }
    }
    black_box(output);
    start.elapsed().as_secs_f64() * 1000.0
}

fn mean(values: &[f64]) -> f64 {
    values.iter().sum::<f64>() / values.len() as f64
}

fn median(values: &[f64]) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    (sorted[sorted.len() / 2 - 1] + sorted[sorted.len() / 2]) / 2.0
}

fn interval(values: &[f64]) -> [f64; 2] {
    let center = mean(values);
    let n = values.len() as f64;
    let sum_squares = values.iter().map(|v| (v - center).powi(2)).sum::<f64>();
    // Two-sided Student t critical value with 31 degrees of freedom.
    let margin = 2.039_513 * (sum_squares / (n * (n - 1.0))).sqrt();
    [center - margin, center + margin]
}
