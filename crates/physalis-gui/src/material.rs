use std::fmt;
use std::ops::RangeInclusive;
use std::sync::Arc;

use physalis_bsdf::{BsdfOptions, OpenPbrParams};
use physalis_render::{CompiledScene, RenderError};
use physalis_scene::Scene;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum MaterialSection {
    Base,
    Specular,
    Transmission,
    Subsurface,
    Coat,
    Fuzz,
    ThinFilm,
    Emission,
    Geometry,
}

impl MaterialSection {
    pub(crate) const ALL: [Self; 9] = [
        Self::Base,
        Self::Specular,
        Self::Transmission,
        Self::Subsurface,
        Self::Coat,
        Self::Fuzz,
        Self::ThinFilm,
        Self::Emission,
        Self::Geometry,
    ];

    pub(crate) const fn index(self) -> usize {
        self as usize
    }

    pub(crate) const fn label(self) -> &'static str {
        match self {
            Self::Base => "Base",
            Self::Specular => "Specular + Anisotropy",
            Self::Transmission => "Transmission + Volume",
            Self::Subsurface => "Subsurface",
            Self::Coat => "Coat",
            Self::Fuzz => "Fuzz",
            Self::ThinFilm => "Thin Film",
            Self::Emission => "Emission",
            Self::Geometry => "Geometry",
        }
    }

    pub(crate) fn is_active(self, params: &OpenPbrParams) -> bool {
        match self {
            Self::Base => params.base_weight > 0.0,
            Self::Specular => params.specular_weight > 0.0,
            Self::Transmission => params.transmission_weight > 0.0,
            Self::Subsurface => params.subsurface_weight > 0.0,
            Self::Coat => params.coat_weight > 0.0,
            Self::Fuzz => params.fuzz_weight > 0.0,
            Self::ThinFilm => params.thin_film_weight > 0.0,
            Self::Emission => params.emission_luminance > 0.0,
            Self::Geometry => params.geometry_opacity < 1.0 || params.geometry_thin_walled,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct MaterialSections([bool; 9]);

impl Default for MaterialSections {
    fn default() -> Self {
        let mut expanded = [false; 9];
        expanded[MaterialSection::Base.index()] = true;
        expanded[MaterialSection::Specular.index()] = true;
        Self(expanded)
    }
}

impl MaterialSections {
    pub(crate) fn is_expanded(self, section: MaterialSection) -> bool {
        self.0[section.index()]
    }

    pub(crate) fn toggle(&mut self, section: MaterialSection) {
        let slot = &mut self.0[section.index()];
        *slot = !*slot;
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Parameter {
    BaseWeight,
    BaseColor(usize),
    DiffuseRoughness,
    Metalness,
    SpecularWeight,
    SpecularColor(usize),
    SpecularRoughness,
    SpecularAnisotropy,
    Ior,
    TransmissionWeight,
    TransmissionColor(usize),
    TransmissionDepth,
    TransmissionScatter(usize),
    TransmissionScatterAnisotropy,
    TransmissionDispersionScale,
    TransmissionDispersionAbbeNumber,
    SubsurfaceWeight,
    SubsurfaceColor(usize),
    SubsurfaceRadius,
    SubsurfaceRadiusScale(usize),
    SubsurfaceScatterAnisotropy,
    CoatWeight,
    CoatColor(usize),
    CoatRoughness,
    CoatAnisotropy,
    CoatIor,
    CoatDarkening,
    FuzzWeight,
    FuzzColor(usize),
    FuzzRoughness,
    ThinFilmWeight,
    ThinFilmThickness,
    ThinFilmIor,
    EmissionLuminance,
    EmissionColor(usize),
    GeometryOpacity,
}

impl Parameter {
    #[cfg(test)]
    pub(crate) const ALL: [Self; 54] = [
        Self::BaseWeight,
        Self::BaseColor(0),
        Self::BaseColor(1),
        Self::BaseColor(2),
        Self::DiffuseRoughness,
        Self::Metalness,
        Self::SpecularWeight,
        Self::SpecularColor(0),
        Self::SpecularColor(1),
        Self::SpecularColor(2),
        Self::SpecularRoughness,
        Self::SpecularAnisotropy,
        Self::Ior,
        Self::TransmissionWeight,
        Self::TransmissionColor(0),
        Self::TransmissionColor(1),
        Self::TransmissionColor(2),
        Self::TransmissionDepth,
        Self::TransmissionScatter(0),
        Self::TransmissionScatter(1),
        Self::TransmissionScatter(2),
        Self::TransmissionScatterAnisotropy,
        Self::TransmissionDispersionScale,
        Self::TransmissionDispersionAbbeNumber,
        Self::SubsurfaceWeight,
        Self::SubsurfaceColor(0),
        Self::SubsurfaceColor(1),
        Self::SubsurfaceColor(2),
        Self::SubsurfaceRadius,
        Self::SubsurfaceRadiusScale(0),
        Self::SubsurfaceRadiusScale(1),
        Self::SubsurfaceRadiusScale(2),
        Self::SubsurfaceScatterAnisotropy,
        Self::CoatWeight,
        Self::CoatColor(0),
        Self::CoatColor(1),
        Self::CoatColor(2),
        Self::CoatRoughness,
        Self::CoatAnisotropy,
        Self::CoatIor,
        Self::CoatDarkening,
        Self::FuzzWeight,
        Self::FuzzColor(0),
        Self::FuzzColor(1),
        Self::FuzzColor(2),
        Self::FuzzRoughness,
        Self::ThinFilmWeight,
        Self::ThinFilmThickness,
        Self::ThinFilmIor,
        Self::EmissionLuminance,
        Self::EmissionColor(0),
        Self::EmissionColor(1),
        Self::EmissionColor(2),
        Self::GeometryOpacity,
    ];

    pub(crate) fn range(self) -> RangeInclusive<f32> {
        match self {
            Self::Ior | Self::CoatIor | Self::ThinFilmIor => 0.01..=4.0,
            Self::SpecularWeight => 0.0..=2.0,
            Self::TransmissionDepth => 0.0..=10.0,
            Self::TransmissionScatterAnisotropy | Self::SubsurfaceScatterAnisotropy => -1.0..=1.0,
            Self::TransmissionDispersionAbbeNumber => 1.0..=100.0,
            Self::SubsurfaceRadius => 0.0..=5.0,
            Self::ThinFilmThickness => 0.0..=2.0,
            Self::EmissionLuminance => 0.0..=10_000.0,
            _ => 0.0..=1.0,
        }
    }

    pub(crate) fn step(self) -> f32 {
        match self {
            Self::EmissionLuminance => 10.0,
            Self::TransmissionDispersionAbbeNumber => 0.5,
            _ => 0.01,
        }
    }

    pub(crate) fn format_value(self, value: f32) -> String {
        let range = self.range();
        let in_range = range.contains(&value);
        match self {
            Self::ThinFilmThickness => {
                if in_range {
                    format!("{value:.2} µm")
                } else {
                    format!("{value:.2e} µm")
                }
            }
            Self::EmissionLuminance => {
                if in_range {
                    format!("{value:.0} nit")
                } else {
                    format!("{value:.2e} nit")
                }
            }
            Self::TransmissionDispersionAbbeNumber => {
                if in_range {
                    format!("{value:.1}")
                } else {
                    format!("{value:.2e}")
                }
            }
            _ => {
                if in_range {
                    format!("{value:.2}")
                } else {
                    format!("{value:.2e}")
                }
            }
        }
    }

    pub(crate) fn value(self, params: &OpenPbrParams) -> f32 {
        *self.field(&mut params.clone())
    }

    pub(crate) fn set(self, params: &mut OpenPbrParams, value: f32) {
        let field = self.field(params);
        if value.is_finite() {
            let range = self.range();
            *field = value.clamp(*range.start(), *range.end());
        }
    }

    fn field(self, params: &mut OpenPbrParams) -> &mut f32 {
        match self {
            Self::BaseWeight => &mut params.base_weight,
            Self::BaseColor(channel) => &mut params.base_color[channel],
            Self::DiffuseRoughness => &mut params.base_diffuse_roughness,
            Self::Metalness => &mut params.base_metalness,
            Self::SpecularWeight => &mut params.specular_weight,
            Self::SpecularColor(channel) => &mut params.specular_color[channel],
            Self::SpecularRoughness => &mut params.specular_roughness,
            Self::SpecularAnisotropy => &mut params.specular_roughness_anisotropy,
            Self::Ior => &mut params.specular_ior,
            Self::TransmissionWeight => &mut params.transmission_weight,
            Self::TransmissionColor(channel) => &mut params.transmission_color[channel],
            Self::TransmissionDepth => &mut params.transmission_depth,
            Self::TransmissionScatter(channel) => &mut params.transmission_scatter[channel],
            Self::TransmissionScatterAnisotropy => &mut params.transmission_scatter_anisotropy,
            Self::TransmissionDispersionScale => &mut params.transmission_dispersion_scale,
            Self::TransmissionDispersionAbbeNumber => {
                &mut params.transmission_dispersion_abbe_number
            }
            Self::SubsurfaceWeight => &mut params.subsurface_weight,
            Self::SubsurfaceColor(channel) => &mut params.subsurface_color[channel],
            Self::SubsurfaceRadius => &mut params.subsurface_radius,
            Self::SubsurfaceRadiusScale(channel) => &mut params.subsurface_radius_scale[channel],
            Self::SubsurfaceScatterAnisotropy => &mut params.subsurface_scatter_anisotropy,
            Self::CoatWeight => &mut params.coat_weight,
            Self::CoatColor(channel) => &mut params.coat_color[channel],
            Self::CoatRoughness => &mut params.coat_roughness,
            Self::CoatAnisotropy => &mut params.coat_roughness_anisotropy,
            Self::CoatIor => &mut params.coat_ior,
            Self::CoatDarkening => &mut params.coat_darkening,
            Self::FuzzWeight => &mut params.fuzz_weight,
            Self::FuzzColor(channel) => &mut params.fuzz_color[channel],
            Self::FuzzRoughness => &mut params.fuzz_roughness,
            Self::ThinFilmWeight => &mut params.thin_film_weight,
            Self::ThinFilmThickness => &mut params.thin_film_thickness,
            Self::ThinFilmIor => &mut params.thin_film_ior,
            Self::EmissionLuminance => &mut params.emission_luminance,
            Self::EmissionColor(channel) => &mut params.emission_color[channel],
            Self::GeometryOpacity => &mut params.geometry_opacity,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum QuickPreset {
    Matte,
    Plastic,
    Gold,
    RoughMetal,
    ClearGlass,
    FrostedGlass,
    CarPaint,
    Velvet,
    SoapBubble,
    JadeSss,
    ThinLeaf,
    EmissiveGlass,
}

impl QuickPreset {
    pub(crate) const ALL: [Self; 12] = [
        Self::Matte,
        Self::Plastic,
        Self::Gold,
        Self::RoughMetal,
        Self::ClearGlass,
        Self::FrostedGlass,
        Self::CarPaint,
        Self::Velvet,
        Self::SoapBubble,
        Self::JadeSss,
        Self::ThinLeaf,
        Self::EmissiveGlass,
    ];

    pub(crate) fn params(self) -> OpenPbrParams {
        let mut params = OpenPbrParams::default();
        match self {
            Self::Matte => {
                params.base_diffuse_roughness = 0.55;
                params.specular_weight = 0.0;
            }
            Self::Plastic => {
                params.base_color = [0.07, 0.27, 0.55];
                params.specular_roughness = 0.22;
            }
            Self::Gold => {
                params.base_color = [1.0, 0.71, 0.29];
                params.base_metalness = 1.0;
                params.specular_roughness = 0.08;
            }
            Self::RoughMetal => {
                params.base_color = [0.65, 0.68, 0.72];
                params.base_metalness = 1.0;
                params.specular_roughness = 0.48;
            }
            Self::ClearGlass | Self::FrostedGlass => {
                params.base_color = [1.0; 3];
                params.transmission_weight = 1.0;
                params.specular_roughness = if self == Self::ClearGlass { 0.0 } else { 0.35 };
            }
            Self::CarPaint => {
                params.base_color = [0.06, 0.16, 0.42];
                params.base_metalness = 0.75;
                params.specular_roughness = 0.30;
                params.coat_weight = 1.0;
                params.coat_roughness = 0.04;
                params.coat_ior = 1.55;
                params.coat_darkening = 1.0;
            }
            Self::Velvet => {
                params.base_color = [0.16, 0.03, 0.08];
                params.base_diffuse_roughness = 0.60;
                params.specular_weight = 0.15;
                params.specular_roughness = 0.60;
                params.fuzz_weight = 1.0;
                params.fuzz_color = [0.68, 0.22, 0.38];
                params.fuzz_roughness = 0.45;
            }
            Self::SoapBubble => {
                params.base_weight = 0.0;
                params.specular_weight = 1.0;
                params.specular_roughness = 0.0;
                params.specular_ior = 1.33;
                params.transmission_weight = 1.0;
                params.thin_film_weight = 1.0;
                params.thin_film_thickness = 0.38;
                params.thin_film_ior = 1.33;
                params.geometry_thin_walled = true;
            }
            Self::JadeSss => {
                params.base_color = [0.14, 0.48, 0.28];
                params.specular_roughness = 0.14;
                params.specular_ior = 1.61;
                params.subsurface_weight = 0.90;
                params.subsurface_color = [0.22, 0.72, 0.42];
                params.subsurface_radius = 0.22;
                params.subsurface_radius_scale = [0.45, 1.0, 0.55];
                params.subsurface_scatter_anisotropy = 0.30;
            }
            Self::ThinLeaf => {
                params.base_color = [0.16, 0.38, 0.10];
                params.base_diffuse_roughness = 0.35;
                params.specular_roughness = 0.28;
                params.subsurface_weight = 0.65;
                params.subsurface_color = [0.42, 0.76, 0.18];
                params.geometry_thin_walled = true;
            }
            Self::EmissiveGlass => {
                params.base_weight = 0.0;
                params.specular_roughness = 0.06;
                params.specular_ior = 1.52;
                params.transmission_weight = 1.0;
                params.transmission_color = [0.82, 0.94, 1.0];
                params.transmission_depth = 1.0;
                params.emission_luminance = 1200.0;
                params.emission_color = [1.0, 0.62, 0.24];
            }
        }
        params
    }
}

impl fmt::Display for QuickPreset {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Matte => "Matte Diffuse",
            Self::Plastic => "Dielectric Plastic",
            Self::Gold => "Polished Gold",
            Self::RoughMetal => "Rough Metal",
            Self::ClearGlass => "Clear Glass",
            Self::FrostedGlass => "Frosted Glass",
            Self::CarPaint => "Car Paint",
            Self::Velvet => "Velvet",
            Self::SoapBubble => "Soap Bubble",
            Self::JadeSss => "Jade SSS",
            Self::ThinLeaf => "Thin Leaf",
            Self::EmissiveGlass => "Emissive Glass",
        })
    }
}

#[derive(Clone)]
pub(crate) struct Prepared {
    pub(crate) scene: Arc<CompiledScene>,
    params: Vec<OpenPbrParams>,
    multiscatter: bool,
}

impl Prepared {
    pub(crate) fn compile(
        source: &Scene,
        params: Vec<OpenPbrParams>,
        multiscatter: bool,
        previous: Option<Self>,
    ) -> Result<Self, RenderError> {
        let options = BsdfOptions { multiscatter };
        let scene = if let Some(previous) = previous {
            let mut updated = (*previous.scene).clone();
            for (index, params) in params.iter().enumerate() {
                if previous.multiscatter != multiscatter || *params != previous.params[index] {
                    updated.update_material_with_options(index, params, options)?;
                }
            }
            updated
        } else {
            let mut source = source.clone();
            source.materials.clone_from(&params);
            CompiledScene::new_with_options(source, options)?
        };
        Ok(Self {
            scene: Arc::new(scene),
            params,
            multiscatter,
        })
    }
}

pub(crate) struct CompileJob {
    pub(crate) revision: u64,
    source: Arc<Scene>,
    params: Vec<OpenPbrParams>,
    multiscatter: bool,
    previous: Option<Prepared>,
}

impl CompileJob {
    pub(crate) fn run(self) -> Result<Prepared, String> {
        Prepared::compile(&self.source, self.params, self.multiscatter, self.previous)
            .map_err(|error| error.to_string())
    }
}

/// At most one edit compilation runs at a time. While it runs, edits only update
/// the desired revision. Its completion starts a job for the latest snapshot.
#[derive(Default)]
pub(crate) struct Compiler {
    revision: u64,
    running: Option<u64>,
    pub(crate) pending: bool,
    pub(crate) prepared: Option<Prepared>,
}

impl Compiler {
    pub(crate) fn invalidate(&mut self) {
        self.revision += 1;
        self.pending = true;
    }

    pub(crate) fn replace_scene(&mut self, prepared: Option<Prepared>) {
        self.invalidate();
        self.pending = prepared.is_none();
        self.prepared = prepared;
    }

    pub(crate) fn next(
        &mut self,
        source: &Arc<Scene>,
        params: &[OpenPbrParams],
        multiscatter: bool,
    ) -> Option<CompileJob> {
        if !self.pending || self.running.is_some() {
            return None;
        }
        self.running = Some(self.revision);
        Some(CompileJob {
            revision: self.revision,
            source: Arc::clone(source),
            params: params.to_vec(),
            multiscatter,
            previous: self.prepared.clone(),
        })
    }

    pub(crate) fn complete(
        &mut self,
        revision: u64,
        result: Result<Prepared, String>,
    ) -> Option<Result<(), String>> {
        if self.running != Some(revision) {
            return None;
        }
        self.running = None;
        if revision != self.revision {
            return None;
        }
        self.pending = false;
        Some(match result {
            Ok(prepared) => {
                self.prepared = Some(prepared);
                Ok(())
            }
            Err(error) => {
                self.prepared = None;
                Err(error)
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use std::hint::black_box;
    use std::time::Instant;

    use physalis_bsdf::OpenPbrBsdf;
    use physalis_scene::presets::{Preset, scene};

    use super::*;

    #[test]
    fn interactive_m3_bsdf_recompile_stays_under_30ms() {
        let base_scene = scene(Preset::MaterialBall, 1.5).unwrap();
        let mut params = base_scene.materials.clone();
        let combined = OpenPbrParams {
            base_color: [0.12, 0.24, 0.52],
            base_metalness: 0.45,
            specular_roughness: 0.28,
            specular_roughness_anisotropy: 0.4,
            specular_ior: 1.52,
            coat_weight: 0.85,
            coat_color: [0.95, 0.92, 0.88],
            coat_roughness: 0.12,
            coat_roughness_anisotropy: 0.35,
            coat_ior: 1.6,
            coat_darkening: 0.9,
            fuzz_weight: 0.65,
            fuzz_color: [0.75, 0.35, 0.55],
            fuzz_roughness: 0.5,
            thin_film_weight: 0.9,
            thin_film_thickness: 0.42,
            thin_film_ior: 1.38,
            emission_luminance: 250.0,
            emission_color: [1.0, 0.85, 0.6],
            ..OpenPbrParams::default()
        };
        params[0] = combined.clone();
        let initial = Prepared::compile(&base_scene, params.clone(), true, None).unwrap();

        // Warm up once, then measure incremental single-material edits.
        let mut current = initial;
        for step in 0..10_u32 {
            params[0].coat_roughness = 0.05 + 0.05 * step as f32;
            params[0].thin_film_thickness = 0.30 + 0.04 * step as f32;
            params[0].fuzz_roughness = 0.25 + 0.05 * step as f32;
            current = Prepared::compile(&base_scene, params.clone(), true, Some(current)).unwrap();
        }

        const ITERATIONS: usize = 20;
        let mut recompile_ms = Vec::with_capacity(ITERATIONS);
        let mut bsdf_ms = Vec::with_capacity(ITERATIONS);
        for step in 0..ITERATIONS {
            params[0].coat_roughness = 0.08 + 0.03 * (step as f32);
            params[0].thin_film_thickness = 0.32 + 0.02 * (step as f32);
            params[0].fuzz_roughness = 0.20 + 0.03 * (step as f32);

            let start = Instant::now();
            let bsdf = OpenPbrBsdf::new(black_box(&params[0])).unwrap();
            black_box(&bsdf);
            bsdf_ms.push(start.elapsed().as_secs_f64() * 1000.0);

            let start = Instant::now();
            current = Prepared::compile(&base_scene, params.clone(), true, Some(current)).unwrap();
            black_box(&current.scene);
            recompile_ms.push(start.elapsed().as_secs_f64() * 1000.0);
        }

        bsdf_ms.sort_by(f64::total_cmp);
        recompile_ms.sort_by(f64::total_cmp);
        let median_bsdf = bsdf_ms[ITERATIONS / 2];
        let max_bsdf = *bsdf_ms.last().unwrap();
        let median_recompile = recompile_ms[ITERATIONS / 2];
        let max_recompile = *recompile_ms.last().unwrap();
        println!(
            "Combined M3 (Coat+ThinFilm+Fuzz) OpenPbrBsdf::new median={median_bsdf:.3} ms max={max_bsdf:.3} ms; Prepared::compile median={median_recompile:.3} ms max={max_recompile:.3} ms"
        );
        #[cfg(not(debug_assertions))]
        {
            assert!(
                median_recompile < 30.0 && max_recompile < 30.0,
                "interactive M3 recompile exceeded 30 ms budget: median={median_recompile:.3} ms, max={max_recompile:.3} ms"
            );
        }
    }
}
