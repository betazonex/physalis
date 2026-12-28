//! Command-line entry point for Physalis.

mod presets;

use std::{
    error::Error,
    fs::{self, File},
    io::{self, BufWriter, Write},
    path::{Path, PathBuf},
    process::ExitCode,
};

use clap::{Args, Parser, Subcommand};
use physalis_bsdf::{OpenPbrBsdf, diagnostics::white_furnace};
use physalis_render::{CompiledScene, ImageDiff, RenderConfig, render, render_pixel_trace};
use physalis_scene::Scene;
use presets::Preset;
use serde::Serialize;
use serde_json::json;

type CliResult<T> = Result<T, Box<dyn Error>>;

#[derive(Parser)]
#[command(version, about = "Physalis OpenPBR material lab and CPU path tracer")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Render a native or built-in scene to linear EXR or an sRGB PNG preview.
    Render {
        #[command(flatten)]
        scene: SceneSource,
        #[command(flatten)]
        settings: RenderSettings,
        /// Output path ending in .exr or .png.
        #[arg(short, long)]
        output: PathBuf,
        /// Preview exposure in stops for PNG output.
        #[arg(long, default_value_t = 0.0, allow_negative_numbers = true)]
        exposure: f32,
    },
    /// Estimate directional albedo under a unit environment.
    Furnace {
        /// Built-in material preset.
        #[arg(
            long,
            value_enum,
            required_unless_present = "material",
            conflicts_with = "material"
        )]
        preset: Option<Preset>,
        /// Native JSON file containing one OpenPBR material.
        #[arg(long)]
        material: Option<PathBuf>,
        /// Monte Carlo trials per angle.
        #[arg(long, default_value_t = 8192, value_parser = clap::value_parser!(u32).range(2..))]
        spp: u32,
        /// Sampling seed.
        #[arg(long, default_value_t = 0)]
        seed: u64,
        /// Fail if any measured channel exceeds unit albedo by more than this amount.
        #[arg(long, value_parser = nonnegative)]
        tolerance: Option<f64>,
        /// Print structured JSON.
        #[arg(long)]
        json: bool,
    },
    /// Re-trace a pixel and write its sample paths as JSON.
    InspectPixel {
        #[command(flatten)]
        scene: SceneSource,
        #[command(flatten)]
        settings: RenderSettings,
        /// Horizontal pixel coordinate counting from the left.
        #[arg(long)]
        x: u32,
        /// Vertical pixel coordinate counting from the top.
        #[arg(long)]
        y: u32,
        /// JSON output path. Defaults to stdout.
        #[arg(short, long)]
        output: Option<PathBuf>,
    },
    /// Compare the linear RGB pixels of two OpenEXR files.
    Diff {
        first: PathBuf,
        second: PathBuf,
        /// Fail if the aggregate root mean square error exceeds this threshold.
        #[arg(long, value_parser = nonnegative)]
        max_rmse: Option<f64>,
        /// Fail if the aggregate mean absolute error exceeds this threshold.
        #[arg(long, value_parser = nonnegative)]
        max_mae: Option<f64>,
        /// Print structured JSON.
        #[arg(long)]
        json: bool,
    },
}

#[derive(Args)]
struct SceneSource {
    /// Native .physalis.json scene file.
    #[arg(required_unless_present = "builtin", conflicts_with = "builtin")]
    scene: Option<PathBuf>,
    /// Built-in scene.
    #[arg(long, value_enum)]
    builtin: Option<Preset>,
}

impl SceneSource {
    fn compile(self, config: &RenderConfig) -> CliResult<CompiledScene> {
        let scene = if let Some(preset) = self.builtin {
            presets::scene(preset, config.width as f32 / config.height as f32)?
        } else {
            let path = self
                .scene
                .ok_or("a scene file or built-in scene is required")?;
            let source = fs::read_to_string(&path)
                .map_err(|error| format!("cannot read scene {}: {error}", path.display()))?;
            Scene::from_json(&source)
                .map_err(|error| format!("invalid scene {}: {error}", path.display()))?
        };
        Ok(CompiledScene::new(scene)?)
    }
}

#[derive(Args)]
struct RenderSettings {
    /// Raster width in pixels.
    #[arg(long, default_value_t = RenderConfig::default().width, value_parser = clap::value_parser!(u32).range(1..))]
    width: u32,
    /// Raster height in pixels.
    #[arg(long, default_value_t = RenderConfig::default().height, value_parser = clap::value_parser!(u32).range(1..))]
    height: u32,
    /// Primary samples per pixel.
    #[arg(long, default_value_t = RenderConfig::default().spp, value_parser = clap::value_parser!(u32).range(1..))]
    spp: u32,
    /// Maximum number of surface scattering events.
    #[arg(long, default_value_t = RenderConfig::default().max_bounces)]
    max_bounces: u32,
    /// Sampling seed.
    #[arg(long, default_value_t = RenderConfig::default().seed)]
    seed: u64,
    /// Disable next-event estimation for area lights and the environment. Point and directional lights are still sampled.
    #[arg(long)]
    no_nee: bool,
    /// Use light-only direct estimation when next-event estimation is enabled.
    #[arg(long)]
    no_mis: bool,
}

impl From<RenderSettings> for RenderConfig {
    fn from(args: RenderSettings) -> Self {
        Self {
            width: args.width,
            height: args.height,
            spp: args.spp,
            max_bounces: args.max_bounces,
            seed: args.seed,
            enable_nee: !args.no_nee,
            enable_mis: !args.no_mis,
            ..Self::default()
        }
    }
}

fn nonnegative(value: &str) -> Result<f64, &'static str> {
    match value.parse::<f64>() {
        Ok(value) if value.is_finite() && value >= 0.0 => Ok(value),
        _ => Err("expected a finite, nonnegative number"),
    }
}

fn main() -> ExitCode {
    match run(Cli::parse().command) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("error: {error}");
            ExitCode::FAILURE
        }
    }
}

fn run(command: Command) -> CliResult<()> {
    match command {
        Command::Render {
            scene,
            settings,
            output,
            exposure,
        } => {
            let extension = output
                .extension()
                .and_then(|ext| ext.to_str())
                .unwrap_or_default();
            let png = extension.eq_ignore_ascii_case("png");
            if !png && !extension.eq_ignore_ascii_case("exr") {
                return Err("output filename must end in .exr or .png".into());
            }
            if png && !exposure.is_finite() {
                return Err("preview exposure must be finite".into());
            }
            let config = settings.into();
            let frame = render(&scene.compile(&config)?, &config)?;
            if png {
                frame.write_png(output, exposure)?;
            } else {
                frame.write_exr(output)?;
            }
        }
        Command::Furnace {
            preset,
            material,
            spp,
            seed,
            tolerance,
            json,
        } => {
            let material = if let Some(path) = material {
                serde_json::from_reader(io::BufReader::new(File::open(path)?))?
            } else {
                preset
                    .ok_or("a furnace preset or material file is required")?
                    .material()
            };
            run_furnace(&OpenPbrBsdf::new(&material)?, spp, seed, tolerance, json)?;
        }
        Command::InspectPixel {
            scene,
            settings,
            x,
            y,
            output,
        } => {
            let config = settings.into();
            let trace = render_pixel_trace(&scene.compile(&config)?, x, y, &config)?;
            write_json(output.as_deref(), &trace)?;
        }
        Command::Diff {
            first,
            second,
            max_rmse,
            max_mae,
            json,
        } => {
            let diff = ImageDiff::compare_exr(first, second)?;
            if json {
                write_json(None, &diff)?;
            } else {
                println!(
                    "RMSE {:.9}  MAE {:.9}  Max absolute error {:.9}",
                    diff.rmse, diff.mae, diff.max_abs_error
                );
            }
            if max_rmse.is_some_and(|limit| diff.rmse > limit)
                || max_mae.is_some_and(|limit| diff.mae > limit)
            {
                return Err("image difference exceeded a requested threshold".into());
            }
        }
    }
    Ok(())
}

fn run_furnace(
    bsdf: &OpenPbrBsdf,
    spp: u32,
    seed: u64,
    tolerance: Option<f64>,
    json: bool,
) -> CliResult<()> {
    let angles = [0.0_f32, 30.0, 60.0, 80.0, 100.0, 120.0, 150.0, 180.0];
    let report = white_furnace(bsdf, &angles.map(f32::to_radians), spp, seed)
        .ok_or("unable to evaluate the furnace sweep")?;
    if json {
        let samples: Vec<_> = angles
            .into_iter()
            .zip(&report.samples)
            .map(|(angle, sample)| {
                json!({
                    "angle_degrees": angle,
                    "outgoing": sample.outgoing,
                    "radiance": sample.radiance,
                    "directional_albedo": sample.directional_albedo,
                    "standard_error": sample.standard_error,
                    "sample_count": sample.sample_count,
                })
            })
            .collect();
        write_json(
            None,
            &json!({ "max_excess": report.max_excess, "samples": samples }),
        )?;
    } else {
        for (angle, sample) in angles.into_iter().zip(&report.samples) {
            let [r, g, b] = sample.directional_albedo.to_array();
            println!("{angle:>5.1} degrees  directional albedo [{r:.6}, {g:.6}, {b:.6}]");
        }
        println!("Maximum excess above unit albedo {:.6}", report.max_excess);
    }
    if tolerance.is_some_and(|limit| f64::from(report.max_excess) > limit) {
        return Err("furnace albedo excess exceeded the requested tolerance".into());
    }
    Ok(())
}

fn write_json(path: Option<&Path>, value: &impl Serialize) -> CliResult<()> {
    match path {
        Some(path) => write_json_to(BufWriter::new(File::create(path)?), value),
        None => write_json_to(io::stdout().lock(), value),
    }
}

fn write_json_to(mut writer: impl Write, value: &impl Serialize) -> CliResult<()> {
    serde_json::to_writer_pretty(&mut writer, value)?;
    writeln!(writer)?;
    writer.flush()?;
    Ok(())
}
