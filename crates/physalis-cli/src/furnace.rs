use std::path::PathBuf;

use clap::Args;
use physalis_bsdf::{
    OpenPbrBsdf, OpenPbrParams,
    diagnostics::{
        FURNACE_ANGLES_DEGREES as BOTH_SIDES, FURNACE_SEED, FURNACE_SPP, FurnaceReport,
        white_furnace_at_azimuth,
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
    /// Material file (.mtlx, standalone OpenPBR JSON, or .physalis.json).
    #[arg(long, conflicts_with = "sweep")]
    material: Option<PathBuf>,
    /// Named material or shader to select when loading a multi-material .mtlx file.
    #[arg(long, requires = "material", conflicts_with_all = ["preset", "sweep"])]
    mtlx_material: Option<String>,
    /// Material index to select when loading a .physalis.json scene file.
    #[arg(long, default_value_t = 0, requires = "material", conflicts_with_all = ["preset", "sweep"])]
    material_index: usize,
    /// Physical length of one scene unit in meters when converting MaterialX distance units.
    #[arg(long, default_value_t = 1.0, value_parser = crate::mtlx::positive_finite)]
    meters_per_scene_unit: f64,
    /// Evaluate base, coat, fuzz, thin-film, and thin-walled material cases.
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
                crate::mtlx::load_material_file(
                    path,
                    self.mtlx_material.as_deref(),
                    self.material_index,
                    self.meters_per_scene_unit,
                    "--mtlx-material",
                )?
            } else {
                self.preset
                    .ok_or("a furnace preset or material file is required")?
                    .material()
            };
            let report = self.evaluate(&OpenPbrBsdf::new(&material)?, &BOTH_SIDES, 0.0)?;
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

    fn evaluate(
        &self,
        bsdf: &OpenPbrBsdf,
        angles: &[f32],
        azimuth: f32,
    ) -> CliResult<FurnaceReport> {
        let radians: Vec<_> = angles.iter().map(|angle| angle.to_radians()).collect();
        white_furnace_at_azimuth(bsdf, &radians, azimuth.to_radians(), self.spp, self.seed)
            .ok_or_else(|| "unable to evaluate the furnace angles".into())
    }

    fn run_sweep(&self) -> CliResult<f32> {
        let mut rows = Vec::new();
        let mut max_excess = 0.0_f32;
        if !self.json {
            println!(
                "Material                       Roughness  Azimuth  Angle  Side        Albedo R/G/B                     Std. error R/G/B"
            );
        }
        for (name, roughnesses, angles, set, base) in sweep_cases() {
            for &roughness in roughnesses {
                let mut material = base.clone();
                *set(&mut material) = roughness;
                let bsdf = OpenPbrBsdf::new(&material)?;
                let azimuths: &[f32] = if material.specular_roughness_anisotropy > 0.0
                    || material.coat_roughness_anisotropy > 0.0
                {
                    &[0.0, 45.0, 90.0]
                } else {
                    &[0.0]
                };
                for &azimuth in azimuths {
                    let report = self.evaluate(&bsdf, angles, azimuth)?;
                    max_excess = max_excess.max(report.max_excess);
                    if self.json {
                        rows.push(json!({
                            "material": name,
                            "roughness": roughness,
                            "azimuth_degrees": azimuth,
                            "parameters": material,
                            "report": report_json(angles, &report),
                        }));
                    } else {
                        for (&angle, sample) in angles.iter().zip(&report.samples) {
                            let side = if angle < 90.0 { "entering" } else { "exiting" };
                            let [r, g, b] = sample.directional_albedo.to_array();
                            let [er, eg, eb] = sample.standard_error.to_array();
                            println!(
                                "{name:<30} {roughness:>9.3} {azimuth:>8.0} {angle:>6.0}  {side:<8}  {r:>8.6} {g:>8.6} {b:>8.6}    {er:>8.6} {eg:>8.6} {eb:>8.6}"
                            );
                        }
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

type SweepCase = (
    &'static str,
    &'static [f32],
    &'static [f32],
    fn(&mut OpenPbrParams) -> &mut f32,
    OpenPbrParams,
);

fn sweep_cases() -> [SweepCase; 21] {
    const SPECULAR: &[f32] = &[0.01, 0.25, 0.5, 0.8];
    const SHEET: &[f32] = &[0.0, 0.005, 0.25, 0.5, 0.8];
    const FILM: &[f32] = &[0.0, 0.25, 0.5, 0.8];
    const COAT: &[f32] = &[0.0, 0.25, 0.6];
    const FUZZ: &[f32] = &[0.0, 0.5, 1.0];
    let white = OpenPbrParams {
        base_color: [1.0; 3],
        specular_ior: 1.5,
        ..OpenPbrParams::default()
    };
    let film = OpenPbrParams {
        thin_film_weight: 1.0,
        thin_film_ior: 1.35,
        thin_film_thickness: 0.38,
        ..white.clone()
    };
    let sheet = OpenPbrParams {
        geometry_thin_walled: true,
        ..white.clone()
    };
    let coat = OpenPbrParams {
        coat_weight: 0.8,
        ..white.clone()
    };
    let fuzz = OpenPbrParams {
        fuzz_weight: 0.8,
        ..white.clone()
    };
    let specular: fn(&mut OpenPbrParams) -> &mut f32 = |p| &mut p.specular_roughness;
    let coat_roughness: fn(&mut OpenPbrParams) -> &mut f32 = |p| &mut p.coat_roughness;
    let fuzz_roughness: fn(&mut OpenPbrParams) -> &mut f32 = |p| &mut p.fuzz_roughness;
    [
        (
            "diffuse",
            &[0.0, 0.5, 1.0],
            EXTERIOR,
            |p| &mut p.base_diffuse_roughness,
            OpenPbrParams {
                specular_weight: 0.0,
                ..white.clone()
            },
        ),
        (
            "conductor",
            &[0.01, 0.25, 0.5, 0.8, 1.0],
            EXTERIOR,
            specular,
            OpenPbrParams {
                base_metalness: 1.0,
                ..white.clone()
            },
        ),
        (
            "dielectric_glass",
            SPECULAR,
            &BOTH_SIDES,
            specular,
            OpenPbrParams {
                transmission_weight: 1.0,
                ..white.clone()
            },
        ),
        (
            "layered_diffuse_dielectric",
            SPECULAR,
            EXTERIOR,
            specular,
            white.clone(),
        ),
        (
            "half_metallic",
            SPECULAR,
            EXTERIOR,
            specular,
            OpenPbrParams {
                base_metalness: 0.5,
                ..white.clone()
            },
        ),
        ("coat_diffuse", COAT, EXTERIOR, coat_roughness, coat.clone()),
        (
            "coat_metal",
            COAT,
            EXTERIOR,
            coat_roughness,
            OpenPbrParams {
                base_metalness: 1.0,
                ..coat.clone()
            },
        ),
        (
            "coat_glass",
            COAT,
            &BOTH_SIDES,
            coat_roughness,
            OpenPbrParams {
                transmission_weight: 1.0,
                ..coat.clone()
            },
        ),
        (
            "anisotropic_colored_coat",
            COAT,
            EXTERIOR,
            coat_roughness,
            OpenPbrParams {
                coat_roughness_anisotropy: 0.85,
                coat_color: [0.9, 0.5, 0.2],
                ..coat.clone()
            },
        ),
        ("fuzz_diffuse", FUZZ, EXTERIOR, fuzz_roughness, fuzz.clone()),
        (
            "fuzz_metal",
            FUZZ,
            EXTERIOR,
            fuzz_roughness,
            OpenPbrParams {
                base_metalness: 1.0,
                ..fuzz
            },
        ),
        (
            "coat_fuzz_mixed",
            COAT,
            EXTERIOR,
            coat_roughness,
            OpenPbrParams {
                fuzz_weight: 0.75,
                base_metalness: 0.5,
                coat_roughness_anisotropy: 0.8,
                specular_roughness_anisotropy: 0.8,
                ..coat
            },
        ),
        ("film_dielectric", FILM, &BOTH_SIDES, specular, film.clone()),
        (
            "film_conductor",
            FILM,
            EXTERIOR,
            specular,
            OpenPbrParams {
                base_color: [0.92, 0.66, 0.28],
                base_metalness: 1.0,
                ..film.clone()
            },
        ),
        (
            "film_coat_fuzz",
            FILM,
            EXTERIOR,
            specular,
            OpenPbrParams {
                coat_weight: 0.8,
                coat_roughness: 0.25,
                fuzz_weight: 0.65,
                base_metalness: 0.45,
                specular_roughness_anisotropy: 0.75,
                ..film.clone()
            },
        ),
        (
            "film_glass",
            FILM,
            &BOTH_SIDES,
            specular,
            OpenPbrParams {
                transmission_weight: 1.0,
                ..film
            },
        ),
        (
            "thin_sheet",
            SHEET,
            &BOTH_SIDES,
            specular,
            OpenPbrParams {
                transmission_weight: 1.0,
                ..sheet.clone()
            },
        ),
        (
            "anisotropic_conductor",
            SPECULAR,
            EXTERIOR,
            specular,
            OpenPbrParams {
                base_metalness: 1.0,
                specular_roughness_anisotropy: 0.85,
                ..white.clone()
            },
        ),
        (
            "anisotropic_dielectric_glass",
            SPECULAR,
            &BOTH_SIDES,
            specular,
            OpenPbrParams {
                transmission_weight: 1.0,
                specular_roughness_anisotropy: 0.85,
                ..white
            },
        ),
        (
            "thin_subsurface_only",
            SHEET,
            &BOTH_SIDES,
            specular,
            OpenPbrParams {
                subsurface_weight: 1.0,
                subsurface_color: [1.0; 3],
                subsurface_scatter_anisotropy: 0.65,
                ..sheet.clone()
            },
        ),
        (
            "thin_subsurface",
            SHEET,
            &BOTH_SIDES,
            specular,
            OpenPbrParams {
                subsurface_weight: 0.8,
                subsurface_color: [1.0; 3],
                subsurface_scatter_anisotropy: 0.65,
                transmission_weight: 0.15,
                thin_film_weight: 0.75,
                coat_weight: 0.6,
                fuzz_weight: 0.5,
                ..sheet
            },
        ),
    ]
}

fn report_json(angles: &[f32], report: &FurnaceReport) -> Value {
    let samples: Vec<_> = angles
        .iter()
        .zip(&report.samples)
        .map(|(angle, sample)| {
            let lobes = sample.directional_albedo_lobes;
            json!({
                "directional_albedo_lobes": {
                    "diffuse": lobes.diffuse,
                    "specular": lobes.specular,
                    "metallic": lobes.metallic,
                    "transmission": lobes.transmission,
                    "coat": lobes.coat,
                    "fuzz": lobes.fuzz,
                    "subsurface": lobes.subsurface,
                },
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
