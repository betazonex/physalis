use std::{fs::File, io::BufReader, path::PathBuf};

use clap::Args;
use physalis_bsdf::{
    OpenPbrBsdf, OpenPbrParams,
    diagnostics::{
        FURNACE_ANGLES_DEGREES as BOTH_SIDES, FURNACE_SEED, FURNACE_SPP, FurnaceReport,
        white_furnace,
    },
};
use physalis_scene::presets::Preset;
use serde_json::{Value, json};

use crate::{CliResult, nonnegative, preset_parser, write_json};

const EXTERIOR: &[f32] = &[0.0, 30.0, 60.0, 80.0];

#[derive(Args)]
pub(crate) struct Furnace {
    /// Built-in material preset.
    #[arg(long, value_parser = preset_parser(), required_unless_present_any = ["material", "sweep"], conflicts_with_all = ["material", "sweep"])]
    preset: Option<Preset>,
    /// Native JSON file containing one OpenPBR material.
    #[arg(long, conflicts_with = "sweep")]
    material: Option<PathBuf>,
    /// Evaluate the canonical M1 material and roughness matrix.
    #[arg(long)]
    sweep: bool,
    /// Monte Carlo trials per angle.
    #[arg(long, alias = "samples", default_value_t = FURNACE_SPP, value_parser = clap::value_parser!(u32).range(2..))]
    spp: u32,
    /// Sampling seed.
    #[arg(long, default_value_t = FURNACE_SEED)]
    seed: u64,
    /// Fail if any measured channel exceeds unit albedo by more than this amount.
    #[arg(long, value_parser = nonnegative)]
    tolerance: Option<f64>,
    /// Print structured JSON.
    #[arg(long)]
    json: bool,
}

impl Furnace {
    pub(crate) fn run(self) -> CliResult<()> {
        let excess = if self.sweep {
            self.run_sweep()?
        } else {
            let material = if let Some(path) = &self.material {
                serde_json::from_reader(BufReader::new(File::open(path)?))?
            } else {
                self.preset
                    .ok_or("a furnace preset or material file is required")?
                    .material()
            };
            let report = self.evaluate(&material, &BOTH_SIDES)?;
            if self.json {
                write_json(None, &report_json(&BOTH_SIDES, &report))?;
            } else {
                for (angle, sample) in BOTH_SIDES.into_iter().zip(&report.samples) {
                    let [r, g, b] = sample.directional_albedo.to_array();
                    println!("{angle:>5.1} degrees  directional albedo [{r:.6}, {g:.6}, {b:.6}]");
                }
                println!("Maximum excess above unit albedo {:.6}", report.max_excess);
            }
            report.max_excess
        };
        if self
            .tolerance
            .is_some_and(|limit| f64::from(excess) > limit)
        {
            return Err("furnace albedo excess exceeded the requested tolerance".into());
        }
        Ok(())
    }

    fn evaluate(&self, material: &OpenPbrParams, angles: &[f32]) -> CliResult<FurnaceReport> {
        let radians: Vec<_> = angles.iter().map(|angle| angle.to_radians()).collect();
        white_furnace(&OpenPbrBsdf::new(material)?, &radians, self.spp, self.seed)
            .ok_or_else(|| "unable to evaluate the furnace angles".into())
    }

    fn run_sweep(&self) -> CliResult<f32> {
        let mut rows = Vec::new();
        let mut max_excess = 0.0_f32;
        if !self.json {
            println!(
                "Material                       Roughness  Angle  Side        Albedo R/G/B                     Std. error R/G/B"
            );
        }
        for (name, roughnesses, angles, base) in sweep_cases() {
            for &roughness in roughnesses {
                let mut material = base.clone();
                if name == "diffuse" {
                    material.base_diffuse_roughness = roughness;
                } else {
                    material.specular_roughness = roughness;
                }
                let report = self.evaluate(&material, angles)?;
                max_excess = max_excess.max(report.max_excess);
                if self.json {
                    rows.push(json!({
                        "material": name,
                        "roughness": roughness,
                        "parameters": material,
                        "report": report_json(angles, &report),
                    }));
                } else {
                    for (&angle, sample) in angles.iter().zip(&report.samples) {
                        let side = if angle < 90.0 { "entering" } else { "exiting" };
                        let [r, g, b] = sample.directional_albedo.to_array();
                        let [er, eg, eb] = sample.standard_error.to_array();
                        println!(
                            "{name:<30} {roughness:>9.2} {angle:>6.0}  {side:<8}  {r:>8.6} {g:>8.6} {b:>8.6}    {er:>8.6} {eg:>8.6} {eb:>8.6}"
                        );
                    }
                }
            }
        }
        if self.json {
            write_json(
                None,
                &json!({
                    "spp": self.spp, "seed": self.seed, "max_excess": max_excess, "cases": rows,
                }),
            )?;
        } else {
            println!("Maximum excess above unit albedo {max_excess:.6}");
        }
        Ok(max_excess)
    }
}

fn sweep_cases() -> [(&'static str, &'static [f32], &'static [f32], OpenPbrParams); 5] {
    const SPECULAR: &[f32] = &[0.01, 0.25, 0.5, 0.8];
    let white = OpenPbrParams {
        base_color: [1.0; 3],
        specular_ior: 1.5,
        ..OpenPbrParams::default()
    };
    [
        (
            "diffuse",
            &[0.0, 0.5, 1.0],
            EXTERIOR,
            OpenPbrParams {
                specular_weight: 0.0,
                ..white.clone()
            },
        ),
        (
            "conductor",
            &[0.01, 0.25, 0.5, 0.8, 1.0],
            EXTERIOR,
            OpenPbrParams {
                base_metalness: 1.0,
                ..white.clone()
            },
        ),
        (
            "dielectric_glass",
            SPECULAR,
            &BOTH_SIDES,
            OpenPbrParams {
                transmission_weight: 1.0,
                ..white.clone()
            },
        ),
        (
            "layered_diffuse_dielectric",
            SPECULAR,
            EXTERIOR,
            white.clone(),
        ),
        (
            "half_metallic",
            SPECULAR,
            EXTERIOR,
            OpenPbrParams {
                base_metalness: 0.5,
                ..white
            },
        ),
    ]
}

fn report_json(angles: &[f32], report: &FurnaceReport) -> Value {
    let samples: Vec<_> = angles
        .iter()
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
    json!({ "max_excess": report.max_excess, "samples": samples })
}
