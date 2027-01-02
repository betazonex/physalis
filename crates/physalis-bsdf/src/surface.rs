use std::f32::consts::PI;
use std::fmt;

use physalis_math::{DVec3, Rgb, Sampler, SobolSampler, Vec3};

use crate::OpenPbrParams;
use crate::energy::{
    AlbedoTable, DielectricEnergy, conductor_fresnel, conductor_return, loss_shape, visible_disks,
};
use crate::layers::{Coat, DELTA_ROUGHNESS, Fuzz, average_fresnel};
use crate::microfacet::{Ggx, Interface, Refraction, cosine_sample, reflect, reflection_half};

use crate::thin::{
    CosineLookup, DirectionalTable, ThinOptics, critical_brackets, critical_brackets_f64, minimum,
    precise_abs_z, unit,
};

/// The material component selected by the sampler.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LobeKind {
    /// Energy-preserving Oren–Nayar base.
    Diffuse,
    /// Two-sided thin subsurface scattering.
    Subsurface,
    /// Dielectric reflection, including total internal reflection.
    SpecularReflection,
    /// GGX conductor reflection.
    Metallic,
    /// Dielectric refraction.
    DielectricTransmission,
    /// Dielectric coat reflection.
    Coat,
    /// Exterior sheen reflection.
    Fuzz,
}

/// Continuous BSDF values in linear RGB, in inverse steradians.
#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub struct LobeValues {
    /// Diffuse base.
    pub diffuse: Rgb,
    /// Two-sided thin subsurface scattering.
    pub subsurface: Rgb,
    /// Dielectric reflection.
    pub specular: Rgb,
    /// Metallic reflection.
    pub metallic: Rgb,
    /// Dielectric transmission.
    pub transmission: Rgb,
    /// Dielectric coat reflection.
    pub coat: Rgb,
    /// Exterior sheen reflection.
    pub fuzz: Rgb,
}

impl LobeValues {
    fn blend(self, other: Self, weight: f32) -> Self {
        let a = self.scaled(1.0 - weight);
        let b = other.scaled(weight);
        Self {
            diffuse: a.diffuse + b.diffuse,
            subsurface: a.subsurface + b.subsurface,
            specular: a.specular + b.specular,
            metallic: a.metallic + b.metallic,
            transmission: a.transmission + b.transmission,
            coat: a.coat + b.coat,
            fuzz: a.fuzz + b.fuzz,
        }
    }

    /// Returns the value for the specified lobe.
    #[must_use]
    pub fn get(self, lobe: LobeKind) -> Rgb {
        match lobe {
            LobeKind::Diffuse => self.diffuse,
            LobeKind::Subsurface => self.subsurface,
            LobeKind::SpecularReflection => self.specular,
            LobeKind::Metallic => self.metallic,
            LobeKind::DielectricTransmission => self.transmission,
            LobeKind::Coat => self.coat,
            LobeKind::Fuzz => self.fuzz,
        }
    }

    /// Sums all lobes.
    #[must_use]
    pub fn total(self) -> Rgb {
        let base = self.diffuse + self.specular + self.metallic + self.transmission;
        let base = if self.subsurface == Rgb::ZERO {
            base
        } else {
            base + self.subsurface
        };
        if self.coat == Rgb::ZERO && self.fuzz == Rgb::ZERO {
            base
        } else {
            base + self.coat + self.fuzz
        }
    }

    /// Scales every lobe by the same factor, preserving positive channels for positive factors.
    #[must_use]
    pub fn scaled(self, factor: f32) -> Self {
        Self {
            diffuse: scale_color(self.diffuse, factor),
            subsurface: scale_color(self.subsurface, factor),
            specular: scale_color(self.specular, factor),
            metallic: scale_color(self.metallic, factor),
            transmission: scale_color(self.transmission, factor),
            coat: scale_color(self.coat, factor),
            fuzz: scale_color(self.fuzz, factor),
        }
    }
}

#[derive(Default)]
struct BaseLobes {
    diffuse: Rgb,
    subsurface: Rgb,
    specular: Rgb,
    metallic: Rgb,
    transmission: Rgb,
}

impl BaseLobes {
    fn total(self) -> Rgb {
        self.diffuse + self.specular + self.metallic + self.transmission
    }
}

impl From<BaseLobes> for LobeValues {
    fn from(base: BaseLobes) -> Self {
        Self {
            diffuse: base.diffuse,
            subsurface: base.subsurface,
            specular: base.specular,
            metallic: base.metallic,
            transmission: base.transmission,
            ..Self::default()
        }
    }
}

/// A continuous BSDF evaluation, optionally resolved by lobe.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BsdfEval {
    /// Total value in inverse steradians.
    pub total: Rgb,
    /// Lobe values requested by [OpenPbrBsdf::eval_lobes].
    pub lobes: Option<LobeValues>,
}

/// A direction drawn from the BSDF mixture.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BsdfSample {
    /// Sampled direction pointing away from the surface in the local frame.
    pub wi: Vec3,
    /// Continuous BSDF value, or the integrated coefficient for a delta event.
    pub value: Rgb,
    /// Solid-angle density for continuous events, or probability mass for delta events.
    pub pdf: f32,
    /// Component that generated the direction.
    pub lobe: LobeKind,
    /// Whether the event is measured as a discrete mass.
    pub is_delta: bool,
    /// Transmitted index divided by incident index, or one for reflection.
    pub eta: f32,
}

/// Scaling convention for transport across a dielectric interface.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum TransportMode {
    /// Radiance transport, with transmission scaled by (eta_i / eta_t)².
    #[default]
    Radiance,
    /// Adjoint transport, with unit throughput for a lossless interface.
    Importance,
}

/// A runtime material could not be created from invalid parameters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InvalidMaterial(pub(crate) &'static str);

impl fmt::Display for InvalidMaterial {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.0)
    }
}

impl std::error::Error for InvalidMaterial {}

/// Controls which scattering terms are included in an OpenPBR BSDF.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BsdfOptions {
    /// Restore energy lost by the single-scatter lobes.
    pub multiscatter: bool,
}

impl Default for BsdfOptions {
    fn default() -> Self {
        Self { multiscatter: true }
    }
}

#[derive(Debug, Clone)]
struct BareMix {
    bare: Box<OpenPbrBsdf>,
    weight: f32,
}

/// Validated OpenPBR core material with precomputed GGX directional albedos.
///
/// Directions point away from the surface in a right-handed local frame with
/// +Z facing the exterior. The sign of wo.z selects the incident medium.
/// Construct once and reuse across shading queries.
///
/// Coat reflection and substrate attenuation are symmetric in the two
/// exterior reflection directions. On solid materials (`geometry_thin_walled =
/// false`), coat round-trip screening follows the M3-2 OpenPBR single-bounce
/// coat model without a solid cavity return; coated thin sheets
/// (`geometry_thin_walled = true`) additionally sum smooth interreflections
/// analytically and compensate rough cavity bounces reciprocally via
/// `CoatSheetLayer`. Fuzz uses a reciprocal symmetrization of the MaterialX
/// LTC fit with directional energy compensation, paired with symmetric
/// substrate attenuation and reciprocal energy return for diffuse,
/// thin-walled subsurface, rough metallic, and coated thin-sheet substrates
/// across bare, partial thin-film, full thin-film, and thin-walled materials.
/// The conditional sampling density integrates to one.
#[derive(Debug, Clone)]
pub struct OpenPbrBsdf {
    source: Option<Box<(OpenPbrParams, BsdfOptions)>>,
    emission: Rgb,
    opacity: f32,
    base_color: Rgb,
    diffuse_roughness: f32,
    diffuse_weight: f32,
    diffuse_return_color: Rgb,
    metal: Rgb,
    metal_weight: f32,
    specular: Rgb,
    reflection_weight: [f32; 2],
    transmission: Rgb,
    tiny_transmission: Option<(Rgb, f64)>,
    ior: [f64; 2],
    opaque_exterior_ior: f64,
    transmission_weight: f32,
    ggx: Ggx,
    smooth: bool,
    multiscatter: bool,
    conductor_energy: Option<(AlbedoTable, Rgb)>,
    metal_fuzz_layer: Option<Box<MetalFuzzLayer>>,
    dielectric_fuzz_layer: Option<Box<DielectricFuzzLayer>>,
    dielectric_energy: Option<DielectricEnergy>,
    opaque_exterior_energy: Option<(AlbedoTable, f32)>,
    mixture: [[f32; 3]; 2],
    diffuse_layer: Option<[DiffuseLayer; 2]>,
    thin_diffuse_layer: Option<[Option<ThinDiffuseLayer>; 2]>,
    coat: Option<Box<Coat>>,
    coat_sheet_layer: Option<Box<CoatSheetLayer>>,
    thin_sheet_fuzz: Option<Box<ThinSheetFuzzLayer>>,
    interior_fuzz: Option<Box<InteriorFuzzLayer>>,
    fuzz: Option<Box<Fuzz>>,
    thin: Option<Box<ThinOptics>>,
    bare_mix: Option<BareMix>,
    diffuse_branches: [f32; 3],
    layered: bool,
    defer_sheet_fuzz: bool,
}

impl OpenPbrBsdf {
    /// Builds a material after checking [OpenPbrParams::validate].
    ///
    /// Effective IORs within 1e-7 of one are evaluated as index matched.
    /// Normal reflectance is limited just below one to keep refraction finite.
    pub fn new(params: &OpenPbrParams) -> Result<Self, InvalidMaterial> {
        Self::new_with_options(params, BsdfOptions::default())
    }

    /// Builds a validated material with the selected scattering options.
    ///
    /// # Errors
    ///
    /// Returns an error if [OpenPbrParams::validate] fails.
    pub fn new_with_options(
        params: &OpenPbrParams,
        options: BsdfOptions,
    ) -> Result<Self, InvalidMaterial> {
        params.validate()?;
        let mut boundary = params.clone();
        if !params.geometry_thin_walled && params.transmission_depth > 0.0 {
            boundary.transmission_color = [1.0; 3];
        }
        let mut result = Self::build(&boundary, options);
        result.source = Some(Box::new((params.clone(), options)));
        Ok(result)
    }

    /// Returns the original inputs and options used to compile this material.
    #[must_use]
    pub fn source(&self) -> (&OpenPbrParams, BsdfOptions) {
        let (params, options) = self
            .source
            .as_deref()
            .expect("public BSDF has source inputs");
        (params, *options)
    }

    /// Returns the effective substrate index in the BSDF's exterior frame.
    #[must_use]
    pub fn substrate_ior(&self) -> f64 {
        self.ior[0]
    }

    /// Builds a slab-conditioned boundary with the exterior medium as its IOR reference.
    ///
    /// Supply the effective interior index when exiting a previously selected boundary.
    #[must_use]
    pub fn volume_boundary(
        &self,
        exterior_ior: f64,
        interior_ior: Option<f64>,
        subsurface: bool,
    ) -> Self {
        let (source, options) = self.source();
        let mut params = source.clone();
        let valid_index = |index: &f64| index.is_finite() && *index > 0.0;
        let exterior_ior = Some(exterior_ior).filter(valid_index).unwrap_or(1.0);
        let q = f64::from(params.subsurface_weight) * (1.0 - f64::from(params.transmission_weight));
        if !params.geometry_thin_walled && params.base_metalness < 1.0 {
            params.transmission_weight = if subsurface {
                1.0
            } else if q > 0.0 && q < 1.0 {
                (f64::from(source.transmission_weight) / (1.0 - q)).min(1.0) as f32
            } else {
                source.transmission_weight
            };
            if subsurface || params.transmission_depth > 0.0 {
                params.transmission_color = [1.0; 3];
            }
        }
        let relative_index = |index: f32| (f64::from(index) / exterior_ior).clamp(5e-9, 2e8) as f32;
        params.specular_ior = relative_index(params.specular_ior);
        params.coat_ior = relative_index(params.coat_ior);
        params.thin_film_ior = relative_index(params.thin_film_ior);
        // Optical phase depends on absolute film optical thickness even
        // though interface equations use IORs normalized to the exterior.
        params.thin_film_thickness =
            (f64::from(params.thin_film_thickness) * exterior_ior).min(f64::from(f32::MAX)) as f32;
        let resolved = interior_ior
            .filter(valid_index)
            .map(|index| (index / exterior_ior).clamp(5e-9, 2e8));
        let mut result = Self::build_resolved(&params, options, resolved);
        result.source = Some(Box::new((source.clone(), options)));
        result
    }

    fn build(params: &OpenPbrParams, options: BsdfOptions) -> Self {
        Self::build_resolved(params, options, None)
    }

    fn build_resolved(params: &OpenPbrParams, options: BsdfOptions, resolved: Option<f64>) -> Self {
        let ior = resolved.map_or_else(|| effective_base_ior(params), |ior| [ior; 2]);
        let build_coat = |lanes| Box::new(Coat::new(params, options.multiscatter, lanes));
        let lanes = std::thread::available_parallelism()
            .map_or(1, std::num::NonZero::get)
            .min(8);
        let fuzz = (params.fuzz_weight > 0.0).then(|| Box::new(Fuzz::new(params)));
        let fuzz_ref = fuzz.as_deref();
        let film_partial = params.thin_film_weight > 0.0
            && params.thin_film_weight < 1.0
            && params.thin_film_thickness > 0.0;
        let bare_params = film_partial.then(|| OpenPbrParams {
            thin_film_weight: 0.0,
            ..params.clone()
        });
        let rough_coat = params.coat_weight > 0.0
            && params.coat_roughness > DELTA_ROUGHNESS
            && params.coat_ior != 1.0;
        let (mut bsdf, coat, prebuilt_bare) = if params.coat_weight == 0.0 {
            if let Some(bare_p) = bare_params.as_ref().filter(|_| lanes >= 4) {
                let bare_lanes = lanes / 2;
                let base_lanes = lanes - bare_lanes;
                std::thread::scope(|scope| {
                    let bare_worker = std::thread::Builder::new()
                        .spawn_scoped(scope, || {
                            Self::build_base(bare_p, options, ior, bare_lanes, fuzz_ref)
                        })
                        .ok();
                    let bsdf = Self::build_base(params, options, ior, base_lanes, fuzz_ref);
                    let bare = bare_worker.map(|w| w.join().unwrap());
                    (bsdf, None, bare)
                })
            } else {
                (
                    Self::build_base(params, options, ior, lanes, fuzz_ref),
                    None,
                    None,
                )
            }
        } else if rough_coat && lanes >= 4 {
            // Narrow base critical cones dominate the table work. Otherwise
            // share the lanes, favoring the coat when the base is index matched.
            let film_active = params.thin_film_weight > 0.0 && params.thin_film_thickness > 0.0;
            let (coat_lanes, bare_lanes) = if bare_params.is_some() {
                let c = 1;
                let b = (lanes - c).div_ceil(2).max(1);
                (c, b)
            } else if ior == [1.0; 2] && !film_active {
                (lanes - 1, 0)
            } else if ior[0].min(ior[1].recip()) < 0.25 {
                (1, 0)
            } else {
                ((lanes * 3).div_ceil(8), 0)
            };
            let base_lanes = (lanes - coat_lanes - bare_lanes).max(1);
            std::thread::scope(|scope| {
                let coat_worker = std::thread::Builder::new()
                    .spawn_scoped(scope, || build_coat(coat_lanes))
                    .ok();
                let bare_worker = bare_params.as_ref().and_then(|bare_p| {
                    std::thread::Builder::new()
                        .spawn_scoped(scope, || {
                            Self::build_base(bare_p, options, ior, bare_lanes, fuzz_ref)
                        })
                        .ok()
                });
                let bsdf = Self::build_base(params, options, ior, base_lanes, fuzz_ref);
                let coat = coat_worker.map_or_else(|| build_coat(lanes), |w| w.join().unwrap());
                let bare = bare_worker.map(|w| w.join().unwrap());
                (bsdf, Some(coat), bare)
            })
        } else if let Some(bare_p) = bare_params.as_ref().filter(|_| lanes >= 4) {
            let bare_lanes = ((lanes * 3) / 8).max(1);
            let base_lanes = lanes - bare_lanes;
            std::thread::scope(|scope| {
                let bare_worker = std::thread::Builder::new()
                    .spawn_scoped(scope, || {
                        Self::build_base(bare_p, options, ior, bare_lanes, fuzz_ref)
                    })
                    .ok();
                let bsdf = Self::build_base(params, options, ior, base_lanes, fuzz_ref);
                let coat = build_coat(lanes);
                let bare = bare_worker.map(|w| w.join().unwrap());
                (bsdf, Some(coat), bare)
            })
        } else {
            (
                Self::build_base(params, options, ior, lanes, fuzz_ref),
                Some(build_coat(lanes)),
                None,
            )
        };
        bsdf.coat = coat.map(|mut coat| {
            coat.darkening = bsdf.coat_darkening(params, coat.eta);
            coat
        });
        bsdf.fuzz = fuzz;
        bsdf.layered = bsdf.coat.is_some() || bsdf.fuzz.is_some() || bsdf.thin.is_some();
        let has_bare_mix = bsdf
            .thin
            .as_ref()
            .is_some_and(|optics| optics.film.is_some())
            && params.thin_film_weight < 1.0;
        if has_bare_mix {
            // Weight describes coverage. Mix complete paths, including the
            // diffuse and transmitted multiple scattering of the bare region.
            let bare_params = bare_params.unwrap_or_else(|| OpenPbrParams {
                thin_film_weight: 0.0,
                ..params.clone()
            });
            let mut bare = prebuilt_bare.unwrap_or_else(|| {
                Self::build_base(&bare_params, options, ior, lanes, bsdf.fuzz.as_deref())
            });
            bare.coat = bsdf.coat.clone().map(|mut coat| {
                coat.darkening = bare.coat_darkening(&bare_params, coat.eta);
                coat
            });
            bare.fuzz = bsdf.fuzz.clone();
            bare.layered = bare.coat.is_some() || bare.fuzz.is_some() || bare.thin.is_some();
            // Build the unfuzzed coat-sheet cavity first, then measure
            // reciprocal fuzz compensation over the combined coated sheet.
            // Run covered and bare regions in parallel when threads are available.
            if lanes >= 2 {
                let bare_lanes = ((lanes * 3) / 8).max(1);
                let cov_lanes = lanes - bare_lanes;
                std::thread::scope(|scope| {
                    let bare_worker = scope.spawn(|| {
                        bare.coat_sheet_layer = bare.build_coat_sheet_layer(bare_lanes);
                        bare.thin_sheet_fuzz = bare.build_thin_sheet_fuzz_layer(bare_lanes);
                        bare.interior_fuzz = bare.build_interior_fuzz_layer(bare_lanes);
                    });
                    bsdf.coat_sheet_layer = bsdf.build_coat_sheet_layer(cov_lanes);
                    bsdf.thin_sheet_fuzz = bsdf.build_thin_sheet_fuzz_layer(cov_lanes);
                    bsdf.interior_fuzz = bsdf.build_interior_fuzz_layer(cov_lanes);
                    bare_worker.join().unwrap();
                });
            } else {
                bsdf.coat_sheet_layer = bsdf.build_coat_sheet_layer(lanes);
                bsdf.thin_sheet_fuzz = bsdf.build_thin_sheet_fuzz_layer(lanes);
                bsdf.interior_fuzz = bsdf.build_interior_fuzz_layer(lanes);
                bare.coat_sheet_layer = bare.build_coat_sheet_layer(lanes);
                bare.thin_sheet_fuzz = bare.build_thin_sheet_fuzz_layer(lanes);
                bare.interior_fuzz = bare.build_interior_fuzz_layer(lanes);
            }
            bsdf.bare_mix = Some(BareMix {
                bare: Box::new(bare),
                weight: params.thin_film_weight,
            });
        } else {
            // Build the unfuzzed coat-sheet cavity first, then measure reciprocal
            // fuzz compensation over the combined coated sheet.
            bsdf.coat_sheet_layer = bsdf.build_coat_sheet_layer(lanes);
            bsdf.thin_sheet_fuzz = bsdf.build_thin_sheet_fuzz_layer(lanes);
            bsdf.interior_fuzz = bsdf.build_interior_fuzz_layer(lanes);
        }
        bsdf
    }

    fn build_base(
        params: &OpenPbrParams,
        options: BsdfOptions,
        ior: [f64; 2],
        lanes: usize,
        fuzz: Option<&Fuzz>,
    ) -> Self {
        let OpenPbrParams {
            base_color,
            base_diffuse_roughness,
            base_metalness,
            base_weight,
            specular_color,
            specular_roughness_anisotropy,
            specular_weight,
            transmission_color,
            transmission_weight,
            ..
        } = *params;
        let base_color = Rgb::from_array(base_color);
        let specular = Rgb::from_array(specular_color);
        let dielectric = 1.0 - base_metalness;
        let roughness = coated_roughness(params);
        let opaque_ior = coated_opaque_ior(params);
        let substrate_ior = ior[0];
        let mut thin = ThinOptics::new(params, roughness, opaque_ior, substrate_ior);
        // Active thin films and thin sheets keep transport IOR on the absolute
        // substrate index, while blending opaque and transmissive reflections
        // continuously across transmission_weight.
        let ior = if thin
            .as_ref()
            .is_some_and(|optics| optics.film.is_some() || optics.thin_walled)
        {
            [substrate_ior; 2]
        } else {
            ior
        };
        let blend_opaque_exterior =
            thin.is_none() && transmission_weight < 1.0 && (opaque_ior - ior[0]).abs() > 1e-12;
        let subsurface_weight = if params.geometry_thin_walled {
            params.subsurface_weight
        } else {
            0.0
        };
        let metal = scale_color(base_color, base_weight);
        let diffuse_weight = positive_product(
            positive_product(dielectric, base_weight),
            (1.0 - transmission_weight) * (1.0 - subsurface_weight),
        );
        let metal_weight = positive_product(base_metalness, specular_weight.min(1.0));
        let transmission_tint = Rgb::from_array(transmission_color);
        let transmission = scale_color(
            transmission_tint,
            positive_product(dielectric, transmission_weight),
        );
        let tiny_transmission = (transmission_weight > 0.0
            && dielectric > 0.0
            && transmission
                .to_array()
                .into_iter()
                .zip(transmission_color)
                .any(|(value, tint)| tint > 0.0 && value < f32::MIN_POSITIVE))
        .then_some((
            transmission_tint,
            f64::from(dielectric) * f64::from(transmission_weight),
        ));
        let smooth = roughness <= DELTA_ROUGHNESS;
        let ggx = Ggx::new(roughness, specular_roughness_anisotropy);

        let reflection_weight = if let Some(optics) = &thin {
            if optics.thin_walled {
                let active = optics.film.is_some()
                    || (transmission_weight < 1.0 && optics.opaque_ior != 1.0)
                    || (transmission_weight > 0.0 && ior[0] != 1.0);
                [if active { dielectric } else { 0.0 }; 2]
            } else {
                ior.map(|n| {
                    if n == 1.0 && optics.film.is_none() {
                        0.0
                    } else {
                        dielectric
                    }
                })
            }
        } else {
            let ext_active = if blend_opaque_exterior {
                opaque_ior != 1.0 || (transmission_weight > 0.0 && ior[0] != 1.0)
            } else {
                ior[0] != 1.0
            };
            [
                if ext_active { dielectric } else { 0.0 },
                if ior[1] == 1.0 { 0.0 } else { dielectric },
            ]
        };
        let diffuse_importance = f64::from(diffuse_weight) * precise_luminance(base_color);
        let subsurface_importance = thin
            .as_ref()
            .map_or(0.0, |optics| precise_luminance(optics.subsurface));
        let diffuse_branches = if let Some(optics) = &thin
            && subsurface_importance > 0.0
        {
            let r_active = optics.subsurface_reflect > 0.0;
            let t_active = optics.subsurface_transmit > 0.0;
            if diffuse_importance > 0.0 {
                group_probabilities(
                    [
                        diffuse_importance,
                        subsurface_importance * f64::from(optics.subsurface_reflect),
                        subsurface_importance * f64::from(optics.subsurface_transmit),
                    ],
                    [true, r_active, t_active],
                )
            } else {
                const MIN_BRANCH_PROB: f32 = 2.0 * f32::EPSILON;
                let p_r = match (r_active, t_active) {
                    (true, true) => {
                        let g = f64::from(params.subsurface_scatter_anisotropy);
                        (((1.0 - g) * 0.5) as f32).clamp(MIN_BRANCH_PROB, 1.0 - MIN_BRANCH_PROB)
                    }
                    (true, false) => 1.0,
                    _ => 0.0,
                };
                [0.0, p_r, 1.0 - p_r]
            }
        } else {
            [1.0, 0.0, 0.0]
        };
        let mixture = std::array::from_fn(|index| {
            let tint = if params.geometry_thin_walled {
                specular
            } else {
                [specular, Rgb::ONE][index]
            };
            let reflection_weight = reflection_weight[index];
            group_probabilities(
                [
                    diffuse_importance + subsurface_importance,
                    f64::from(metal_weight),
                    f64::from(reflection_weight) * precise_luminance(tint)
                        + precise_luminance(transmission),
                ],
                [
                    diffuse_importance > 0.0 || subsurface_importance > 0.0,
                    metal_weight > 0.0,
                    (reflection_weight > 0.0 && tint != Rgb::ZERO) || transmission != Rgb::ZERO,
                ],
            )
        });
        let conductor = |lanes| {
            (!smooth && metal_weight > 0.0).then(|| {
                let table = AlbedoTable::base(ggx, None, lanes);
                let scale = conductor_return(metal, specular, table.average_loss) * metal_weight;
                (table, scale)
            })
        };
        let defer_sheet_fuzz =
            thin.as_ref().is_some_and(|optics| optics.thin_walled) && fuzz.is_some();
        let (conductor_energy, dielectric_energy, opaque_exterior_energy) = if let Some(optics) =
            &mut thin
        {
            let build_sheet_pair =
                |table_lanes| -> (Option<DirectionalTable>, Option<DirectionalTable>) {
                    if reflection_weight[0] == 0.0 || optics.reflection_continuous == 0.0 {
                        return (None, None);
                    }
                    if optics.transmission_weight == 0.0 {
                        let op = (optics.opaque_ior != 1.0 || optics.film.is_some()).then(|| {
                            DirectionalTable::new(
                                ggx,
                                optics.critical_cosines(optics.opaque_ior, false),
                                None,
                                None,
                                false,
                                false,
                                table_lanes,
                                |cos| optics.opaque_fresnel(cos, false),
                            )
                        });
                        return (op, None);
                    }
                    let need_sheet = ior[0] != 1.0 || optics.film.is_some();
                    let need_opaque = optics.transmission_weight < 1.0
                        && (optics.opaque_ior != 1.0 || optics.film.is_some());
                    match (need_sheet, need_opaque) {
                        (true, true) => {
                            let (sheet_t, op_t) = DirectionalTable::new_pair(
                                ggx,
                                optics.critical_cosines(ior[0], false),
                                optics.critical_cosines(optics.opaque_ior, false),
                                table_lanes,
                                |cos| optics.sheet_coefficients(cos, ior[0]).0,
                                |cos| optics.opaque_fresnel(cos, false),
                            );
                            (Some(sheet_t), Some(op_t))
                        }
                        (true, false) => (
                            Some(DirectionalTable::new(
                                ggx,
                                optics.critical_cosines(ior[0], false),
                                None,
                                None,
                                false,
                                false,
                                table_lanes,
                                |cos| optics.sheet_coefficients(cos, ior[0]).0,
                            )),
                            None,
                        ),
                        (false, true) => (
                            None,
                            Some(DirectionalTable::new(
                                ggx,
                                optics.critical_cosines(optics.opaque_ior, false),
                                None,
                                None,
                                false,
                                false,
                                table_lanes,
                                |cos| optics.opaque_fresnel(cos, false),
                            )),
                        ),
                        (false, false) => (None, None),
                    }
                };
            let build_solid = |index, table_lanes| {
                let side = Side(index == 1);
                let eta = side.eta(ior[side.index()]);
                (reflection_weight[side.index()] > 0.0 && optics.reflection_continuous > 0.0).then(
                    || {
                        let coupled = eta != 1.0 && options.multiscatter;
                        DirectionalTable::new(
                            ggx,
                            optics.critical_cosines(eta, side.0),
                            coupled.then_some(eta),
                            if !side.0 && options.multiscatter {
                                fuzz
                            } else {
                                None
                            },
                            false,
                            false,
                            table_lanes,
                            |cos| optics.coefficients(cos, eta, side.0).0,
                        )
                    },
                )
            };
            let build_metal = |table_lanes| {
                (!smooth && metal_weight > 0.0).then(|| {
                    DirectionalTable::new(
                        ggx,
                        optics.critical_cosines(1.0, false),
                        None,
                        if defer_sheet_fuzz { None } else { fuzz },
                        options.multiscatter,
                        false,
                        table_lanes,
                        |cos| optics.metal_fresnel(cos, metal, specular),
                    )
                })
            };
            let build_transmission = |table_lanes| {
                (optics.thin_walled
                    && transmission != Rgb::ZERO
                    && optics.transmission_continuous > 0.0)
                    .then(|| {
                        DirectionalTable::new(
                            optics.transmission_ggx,
                            optics.critical_cosines(ior[0], false),
                            None,
                            None,
                            false,
                            optics.transmission_continuous < 1.0,
                            table_lanes,
                            |cos| optics.sheet_coefficients(cos, ior[0]).1,
                        )
                    })
            };
            let has_metal = !smooth && metal_weight > 0.0;
            let has_through = optics.thin_walled
                && transmission != Rgb::ZERO
                && optics.transmission_continuous > 0.0;
            if optics.thin_walled {
                let active = 1 + usize::from(has_metal) + usize::from(has_through);
                let share = (lanes / active).max(1);
                let rem = lanes
                    .saturating_sub(share * (usize::from(has_metal) + usize::from(has_through)));
                let front_lanes = rem.max(1);
                let ((front, other_table), metal, through) = std::thread::scope(|scope| {
                    let metal =
                        (lanes > 1 && has_metal).then(|| scope.spawn(|| build_metal(share)));
                    let through = (lanes > 1 && has_through)
                        .then(|| scope.spawn(|| build_transmission(share)));
                    let pair = build_sheet_pair(front_lanes);
                    (
                        pair,
                        metal.map_or_else(|| build_metal(1), |w| w.join().unwrap()),
                        through.map_or_else(|| build_transmission(1), |w| w.join().unwrap()),
                    )
                });
                optics.dielectric = [front, None];
                optics.opaque_dielectric = other_table;
                optics.metal = metal;
                optics.sheet_transmission = through;
            } else {
                let back = (lanes / 2).max(1);
                let rem = lanes.saturating_sub(back).max(1);
                let metal_lanes = if has_metal { (rem / 2).max(1) } else { 0 };
                let front_lanes = rem.saturating_sub(metal_lanes).max(1);
                let (front, other_table, metal) = std::thread::scope(|scope| {
                    let other = (lanes > 1).then(|| scope.spawn(|| build_solid(1, back)));
                    let metal = (lanes > 2 && has_metal)
                        .then(|| scope.spawn(|| build_metal(metal_lanes.max(1))));
                    let front = build_solid(0, front_lanes);
                    let other_table =
                        other.map_or_else(|| build_solid(1, 1), |w| w.join().unwrap());
                    (
                        front,
                        other_table,
                        metal.map_or_else(|| build_metal(1), |w| w.join().unwrap()),
                    )
                });
                optics.dielectric = [front, other_table];
                optics.metal = metal;
                optics.sheet_transmission = None;
            }
            (None, None, None)
        } else if !smooth && reflection_weight.into_iter().any(|w| w > 0.0) {
            let need_opaque_ext =
                blend_opaque_exterior && opaque_ior != 1.0 && reflection_weight[0] > 0.0;
            let (conductor, dielectric, op_table) = if ior != [1.0; 2] {
                if need_opaque_ext && ggx.is_anisotropic() && lanes >= 3 {
                    std::thread::scope(|scope| {
                        let op_worker = std::thread::Builder::new()
                            .spawn_scoped(scope, || AlbedoTable::base(ggx, Some(opaque_ior), 1))
                            .ok();
                        let (c, d) = DielectricEnergy::new(
                            ggx,
                            [ior[0], ior[1].recip()],
                            conductor,
                            lanes - 1,
                        );
                        let op = op_worker.map_or_else(
                            || AlbedoTable::base(ggx, Some(opaque_ior), lanes),
                            |w| w.join().unwrap(),
                        );
                        (c, Some(d), Some(op))
                    })
                } else {
                    let (c, d) =
                        DielectricEnergy::new(ggx, [ior[0], ior[1].recip()], conductor, lanes);
                    let op =
                        need_opaque_ext.then(|| AlbedoTable::base(ggx, Some(opaque_ior), lanes));
                    (c, Some(d), op)
                }
            } else {
                (
                    conductor(lanes),
                    None,
                    need_opaque_ext.then(|| AlbedoTable::base(ggx, Some(opaque_ior), lanes)),
                )
            };
            let opaque_ext = op_table.map(|op_table| {
                let inside_loss = dielectric
                    .as_ref()
                    .map_or(0.0, |energy| energy.sides[1].average_loss);
                let budgets = [
                    op_table.average_loss,
                    (opaque_ior * opaque_ior) as f32 * inside_loss,
                ];
                let escape = (0..128)
                    .map(|i| {
                        let mu = (i as f32 + 0.5) / 128.0;
                        2.0 * mu * (1.0 - Interface::new(f64::from(mu), opaque_ior).reflectance)
                            / 128.0
                    })
                    .sum::<f32>()
                    .min(1.0);
                let exchange = budgets[0].min(budgets[1]) * escape;
                let cross = if budgets[0] > 0.0 {
                    exchange / budgets[0]
                } else {
                    0.0
                };
                (op_table, cross)
            });
            (conductor, dielectric, opaque_ext)
        } else {
            (conductor(lanes), None, None)
        };
        if let Some(optics) = &mut thin
            && !optics.thin_walled
            && optics.transmission_continuous == 1.0
            && options.multiscatter
            && let [Some(front), Some(back)] = &optics.dielectric
        {
            let optical_measure = (ior[0] * ior[0]) as f32;
            let budget = [front.mean_loss, back.mean_loss * optical_measure];
            let mut exchange = minimum(budget[0], budget[1]);
            let escape = (0..32).fold(Rgb::ZERO, |sum, i| {
                let mu = (i as f32 + 0.5) / 32.0;
                sum + optics.coefficients(f64::from(mu), ior[0], false).1 * (mu / 16.0)
            });
            exchange *= escape;
            optics.cross_scatter = budget.map(|b| unit(divide_color(exchange, b)));
        }
        if let Some(optics) = &mut thin
            && !optics.thin_walled
            && options.multiscatter
            && let Some(fuzz) = fuzz
            && let Some(front) = optics.dielectric[0].as_mut()
        {
            front.add_multiscatter_fuzz_deficit(fuzz, Rgb::ONE - optics.cross_scatter[0]);
        }
        let metal_fuzz_layer = if thin.is_none()
            && let Some(fuzz) = fuzz
            && let Some((table, factor)) = &conductor_energy
        {
            Some(Box::new(MetalFuzzLayer::new(
                ggx,
                table,
                metal,
                specular,
                metal_weight,
                *factor,
                fuzz,
                options.multiscatter,
            )))
        } else {
            None
        };
        let dielectric_fuzz_layer = if thin.is_none()
            && !smooth
            && options.multiscatter
            && let Some(fuzz) = fuzz
            && reflection_weight[0] > 0.0
            && ((ior[0] != 1.0 && dielectric_energy.is_some())
                || (blend_opaque_exterior && opaque_exterior_energy.is_some()))
        {
            Some(Box::new(DielectricFuzzLayer::new(
                ggx,
                ior[0],
                opaque_ior,
                blend_opaque_exterior,
                transmission_weight,
                dielectric_energy.as_ref(),
                opaque_exterior_energy.as_ref(),
                fuzz,
            )))
        } else {
            None
        };
        let mut bsdf = Self {
            source: None,
            emission: Rgb::from_array(params.emission_color.map(|channel| {
                let radiance = f64::from(channel) * (f64::from(params.emission_luminance) / 683.0);
                radiance.min(f64::from(f32::MAX)) as f32
            })),
            opacity: params.geometry_opacity,
            base_color,
            diffuse_roughness: base_diffuse_roughness,
            diffuse_weight,
            diffuse_return_color: base_color * base_color * base_weight,
            metal,
            metal_weight,
            specular,
            reflection_weight,
            transmission,
            tiny_transmission,
            ior,
            opaque_exterior_ior: opaque_ior,
            transmission_weight,
            ggx,
            smooth,
            multiscatter: options.multiscatter,
            conductor_energy,
            metal_fuzz_layer,
            dielectric_fuzz_layer,
            dielectric_energy,
            opaque_exterior_energy,
            mixture,
            diffuse_layer: None,
            thin_diffuse_layer: None,
            coat: None,
            coat_sheet_layer: None,
            thin_sheet_fuzz: None,
            interior_fuzz: None,
            fuzz: None,
            thin: thin.map(Box::new),
            bare_mix: None,
            diffuse_branches,
            layered: false,
            defer_sheet_fuzz,
        };
        if bsdf.multiscatter
            && let Some(mut through) = bsdf
                .thin
                .as_mut()
                .filter(|optics| optics.thin_walled)
                .and_then(|optics| optics.sheet_transmission.take())
        {
            {
                let optics = bsdf.thin.as_deref().unwrap();
                let continuous = optics.transmission_continuous;
                let eta = bsdf.thin_eta(optics, Side(false));
                through.restore_sheet_residual(
                    optics.transmission_ggx,
                    |cos| optics.sheet_coefficients(cos, eta).1,
                    continuous,
                    |mu, phi| unit(Rgb::ONE - bsdf.thin_sheet_albedo_at(optics, mu, phi)),
                    |mu| optics.sheet_survival(mu, eta),
                    optics.critical_cosines(eta, false),
                    lanes,
                );
            }
            bsdf.thin.as_mut().unwrap().sheet_transmission = Some(through);
        }
        if bsdf.thin.is_none()
            && diffuse_weight > 0.0
            && base_color != Rgb::ZERO
            && (ior != [1.0; 2] || (blend_opaque_exterior && opaque_ior != 1.0) || fuzz.is_some())
        {
            let anisotropic = bsdf.is_anisotropic();
            bsdf.diffuse_layer = Some([Side(false), Side(true)].map(|side| {
                let use_opaque_ext = !side.0 && bsdf.has_opaque_exterior_blend();
                let eta = if use_opaque_ext {
                    bsdf.opaque_exterior_ior
                } else {
                    side.eta(ior[side.index()])
                };
                let side_fuzz = if side.0 { None } else { fuzz };
                if eta == 1.0 {
                    return if let Some(fuzz) = side_fuzz {
                        DiffuseLayer::new_fuzz_only(base_diffuse_roughness, fuzz)
                    } else {
                        DiffuseLayer::lambert(0.0)
                    };
                }
                let critical = Interface::critical_cosine(eta);
                let (table, cross) = if use_opaque_ext {
                    (
                        bsdf.opaque_exterior_energy.as_ref().map(|(t, _)| t),
                        bsdf.opaque_exterior_energy
                            .as_ref()
                            .map_or(0.0, |(_, c)| *c),
                    )
                } else {
                    (
                        bsdf.dielectric_energy
                            .as_ref()
                            .map(|energy| &energy.sides[side.index()]),
                        bsdf.dielectric_energy
                            .as_ref()
                            .map_or(0.0, |energy| energy.cross_probability[side.index()]),
                    )
                };
                if anisotropic {
                    let table = table.unwrap();
                    let loss_weight = if bsdf.multiscatter { 1.0 - cross } else { 0.0 };
                    if base_diffuse_roughness == 0.0 && side_fuzz.is_none() {
                        let mean = table.average_directional_reflection()
                            + loss_weight * table.average_loss;
                        return DiffuseLayer::lambert(mean.clamp(0.0, 1.0));
                    }
                    return DiffuseLayer::directional(
                        base_diffuse_roughness,
                        table,
                        loss_weight,
                        side_fuzz,
                    );
                }
                DiffuseLayer::new(
                    base_diffuse_roughness,
                    critical,
                    table,
                    |mu| bsdf.reflected_albedo(side, Vec3::new((1.0 - mu * mu).sqrt(), 0.0, mu)),
                    side_fuzz,
                )
            }));
        } else if let Some(optics) = bsdf.thin.as_deref()
            && ((diffuse_weight > 0.0 && base_color != Rgb::ZERO) || optics.subsurface != Rgb::ZERO)
        {
            let layers = [Side(false), Side(true)].map(|side| {
                if side.0
                    && (optics.thin_walled || diffuse_weight == 0.0 || base_color == Rgb::ZERO)
                {
                    return None;
                }
                let side_fuzz = if defer_sheet_fuzz {
                    None
                } else if !side.0 || optics.thin_walled {
                    fuzz
                } else {
                    None
                };
                let has_reflection = bsdf.reflection_weight[side.index()] > 0.0
                    && (!optics.thin_walled || optics.opaque_ior != 1.0 || optics.film.is_some());
                if !has_reflection && side_fuzz.is_none() {
                    return None;
                }
                Some(ThinDiffuseLayer::build(
                    &bsdf,
                    optics,
                    side,
                    base_diffuse_roughness,
                    side_fuzz,
                ))
            });
            if layers[0].is_some() || layers[1].is_some() {
                bsdf.thin_diffuse_layer = Some(layers);
            }
        }
        bsdf
    }

    fn has_opaque_exterior_blend(&self) -> bool {
        self.thin.is_none()
            && self.transmission_weight < 1.0
            && (self.opaque_exterior_ior - self.ior[0]).abs() > 1e-12
    }

    fn exterior_smooth_reflectance(&self, side: Side, cos: f64, f_abs: f32) -> f32 {
        if !side.0 && self.has_opaque_exterior_blend() {
            let f_op = Interface::new(cos, self.opaque_exterior_ior).reflectance;
            f_op + (f_abs - f_op) * self.transmission_weight
        } else {
            f_abs
        }
    }

    fn has_smooth_coated_sheet_deltas(&self) -> bool {
        self.coat.as_ref().is_some_and(|coat| coat.smooth)
            && self.thin.as_ref().is_some_and(|optics| {
                optics.thin_walled
                    && (optics.reflection_continuous < 1.0
                        || optics.transmission_continuous < 1.0
                        || (self.smooth && self.metal_weight > 0.0))
            })
    }

    fn smooth_sheet_deltas(&self, optics: &ThinOptics, side: Side, wo: Vec3) -> (Rgb, Rgb, Rgb) {
        let mu = precise_abs_z(wo);
        let (r_spec_full, _) = self.thin_coefficients(optics, side, mu);
        let r_spec = r_spec_full * (1.0 - optics.reflection_continuous);
        let r_metal = if self.smooth && self.metal_weight > 0.0 {
            optics.metal_fresnel(mu, self.metal, self.specular) * self.metal_weight
        } else {
            Rgb::ZERO
        };
        let t_sheet = self.thin_delta_transmission(optics, side, wo, -wo);
        (r_spec, r_metal, t_sheet)
    }

    fn build_thin_sheet_fuzz_layer(&mut self, lanes: usize) -> Option<Box<ThinSheetFuzzLayer>> {
        if !self.multiscatter {
            return None;
        }
        let optics = self.thin.as_deref().filter(|o| o.thin_walled)?;
        let has_continuous_substrate = (self.reflection_weight[0] > 0.0
            && self.dielectric_tint(Side(false)) != Rgb::ZERO
            && optics.reflection_continuous > 0.0)
            || (self.transmits() && optics.transmission_continuous > 0.0)
            || self
                .coat
                .as_ref()
                .is_some_and(|c| !c.smooth && c.eta != 1.0)
            || self.coat_sheet_layer.is_some()
            || (self.defer_sheet_fuzz
                && (self.diffuse_weight > 0.0
                    || optics.subsurface != Rgb::ZERO
                    || optics.metal.is_some()));
        if !has_continuous_substrate {
            return None;
        }
        let fuzz = self.fuzz.as_ref().filter(|f| f.weight > 0.0).cloned()?;
        let anisotropic = self.is_anisotropic();
        // Keep coat and coat_sheet_layer active while removing fuzz so we
        // integrate the exact fuzz deficit over the complete coated sheet.
        let saved_fuzz = self.fuzz.take();
        let layer = ThinSheetFuzzLayer::build(self, &fuzz, anisotropic, lanes);
        self.fuzz = saved_fuzz;
        layer.map(Box::new)
    }

    fn build_interior_fuzz_layer(&self, lanes: usize) -> Option<Box<InteriorFuzzLayer>> {
        if !self.multiscatter || self.is_thin_walled() || !self.transmits() {
            return None;
        }
        let fuzz = self
            .fuzz
            .as_deref()
            .filter(|f| f.weight > 0.0 && f.color != Rgb::ZERO)?;
        InteriorFuzzLayer::build(self, fuzz, lanes).map(Box::new)
    }

    fn build_coat_sheet_layer(&mut self, lanes: usize) -> Option<Box<CoatSheetLayer>> {
        if !self.multiscatter {
            return None;
        }
        // Cavity interreflection compensation is scoped to coated thin sheets;
        // solid coated materials intentionally preserve the M3-2 single-bounce
        // coat screening model without an extra solid cavity table.
        let optics = self.thin.as_deref().filter(|o| o.thin_walled)?;
        let smooth_deltas = self.has_smooth_coated_sheet_deltas();
        let all_delta_sheet = self.coat.as_ref().is_some_and(|coat| coat.smooth)
            && optics.reflection_continuous == 0.0
            && optics.transmission_continuous == 0.0
            && (self.smooth || self.metal_weight == 0.0)
            && self.diffuse_weight == 0.0
            && optics.subsurface == Rgb::ZERO;
        if all_delta_sheet {
            return None;
        }
        let coat = self
            .coat
            .as_ref()
            .filter(|coat| coat.weight > 0.0 && coat.eta != 1.0)
            .cloned()?;
        let anisotropic = self.base_is_anisotropic() || coat.ggx.is_anisotropic();
        // Build the cavity on the unfuzzed, uncoated sheet so outer fuzz
        // screening is never miscounted as internal cavity absorption.
        let saved_coat = self.coat.take();
        let saved_fuzz = self.fuzz.take();
        let layer = CoatSheetLayer::build(self, &coat, anisotropic, smooth_deltas, lanes);
        self.coat = saved_coat;
        self.fuzz = saved_fuzz;
        layer.map(Box::new)
    }

    fn thin_opaque_table(optics: &ThinOptics) -> Option<&DirectionalTable> {
        if optics.transmission_weight == 0.0 {
            optics.dielectric[0].as_ref()
        } else {
            optics.opaque_dielectric.as_ref()
        }
    }

    /// Returns uncoated linear RGB emission after converting nits to radiance.
    #[must_use]
    pub fn emission(&self) -> Rgb {
        self.emission
    }

    /// Returns the probability that the entire surface is present at an intersection.
    #[must_use]
    pub fn opacity(&self) -> f32 {
        self.opacity
    }

    /// Evaluates emission in a local outgoing direction, through one coat and fuzz leg.
    /// Emission is two-sided and conditional on surface presence.
    #[must_use]
    pub fn coated_emission(&self, wo: Vec3) -> Rgb {
        if self.emission == Rgb::ZERO || (self.coat.is_none() && self.fuzz.is_none()) {
            return self.emission;
        }
        let Some(wo) = direction(wo) else {
            // Evaluate the limiting grazing direction as well.
            return wo
                .try_normalize()
                .map_or(Rgb::ZERO, |w| self.emission_along(w));
        };
        self.emission_along(wo)
    }

    fn emission_along(&self, wo: Vec3) -> Rgb {
        let wo = wo.with_z(wo.z.abs());
        let coat = self.coat.as_ref().map_or(Rgb::ONE, |coat| {
            Rgb::ONE * (1.0 - coat.weight) + coat.leg_transmission(wo) * coat.weight
        });
        self.emission * coat * self.fuzz_survival(Side(false), wo)
    }

    /// Returns whether a thin sheet has a straight-through delta transmission lobe.
    #[must_use]
    pub fn has_straight_transmission(&self) -> bool {
        self.thin.as_ref().is_some_and(|optics| {
            optics.thin_walled && optics.transmission_continuous < 1.0 && self.transmits()
        })
    }

    /// Evaluates the integrated straight-through delta of a present thin sheet.
    /// This includes Fresnel, film, coat and fuzz from the same model used to scatter paths.
    #[must_use]
    pub fn straight_transmission(&self, wo: Vec3) -> Rgb {
        if !self.has_straight_transmission() {
            return Rgb::ZERO;
        }
        let Some(wo) = direction(wo) else {
            return Rgb::ZERO;
        };
        let side = Side::new(wo);
        let wo = side.orient(wo);
        let evaluate = |bsdf: &Self| {
            if !bsdf.has_straight_transmission() {
                return Rgb::ZERO;
            }
            let optics = bsdf.thin.as_ref().expect("thin-walled optics");
            let fresnel =
                Interface::new(precise_abs_z(wo), bsdf.thin_eta(optics, side)).reflectance;
            bsdf.delta_values(side, wo, -wo, fresnel, 1.0).transmission
        };
        let covered = evaluate(self);
        self.bare_mix.as_ref().map_or(covered, |mix| {
            evaluate(&mix.bare) * (1.0 - mix.weight) + covered * mix.weight
        })
    }

    /// Returns whether the rough specular distribution uses the local tangent axes.
    #[must_use]
    pub fn is_anisotropic(&self) -> bool {
        self.base_is_anisotropic()
            || self
                .coat
                .as_ref()
                .is_some_and(|coat| !coat.smooth && coat.eta != 1.0 && coat.ggx.is_anisotropic())
    }

    fn base_is_anisotropic(&self) -> bool {
        !self.smooth && self.ggx.is_anisotropic()
    }

    /// Returns whether the outgoing direction has a diffuse or rough lobe.
    #[must_use]
    pub fn has_continuous_lobe(&self, wo: Vec3) -> bool {
        if self
            .bare_mix
            .as_ref()
            .is_some_and(|mix| mix.bare.has_continuous_lobe(wo))
        {
            return true;
        }
        let Some(wo) = direction(wo) else {
            return false;
        };
        let side = Side::new(wo);
        let wo = side.orient(wo);
        let [diffuse, metal, dielectric] = self.mixture[side.index()];
        let exterior = self.has_exterior_layers(side)
            && (self
                .coat
                .as_ref()
                .is_some_and(|coat| !coat.smooth && coat.eta != 1.0)
                || self
                    .fuzz
                    .as_ref()
                    .is_some_and(|fuzz| fuzz.probability(fuzz.energy(wo.z)) > 0.0)
                || self
                    .coat_sheet_layer
                    .as_ref()
                    .zip(self.coat.as_deref())
                    .is_some_and(|(layer, coat)| layer.probability(self, coat, wo) > 0.0)
                || self
                    .thin_sheet_fuzz
                    .as_ref()
                    .zip(self.fuzz.as_deref())
                    .is_some_and(|(layer, fuzz)| layer.probability(self, fuzz, wo) > 0.0));
        let interior_fuzz = side.0
            && !self.is_thin_walled()
            && self
                .interior_fuzz
                .as_ref()
                .is_some_and(|layer| layer.probability(wo) > 0.0);
        exterior
            || interior_fuzz
            || diffuse > 0.0
            || self.thin.as_ref().is_some_and(|optics| {
                (metal > 0.0 && !self.smooth)
                    || (dielectric > 0.0
                        && ((self.reflection_weight[side.index()] > 0.0
                            && optics.reflection_continuous > 0.0)
                            || (self.transmits() && optics.transmission_continuous > 0.0)))
            })
            || (metal > 0.0 && self.conductor_energy.is_some())
            || (dielectric > 0.0
                && self.dielectric_energy.is_some()
                && self.ior[side.index()] != 1.0)
            || (!side.0 && dielectric > 0.0 && self.opaque_exterior_energy.is_some())
    }

    /// Evaluates the continuous radiance BSDF. Delta events have zero density here.
    #[must_use]
    pub fn eval(&self, wo: Vec3, wi: Vec3) -> Rgb {
        self.eval_with_mode(wo, wi, TransportMode::Radiance)
    }

    /// Evaluates the continuous BSDF with the chosen transmission scaling.
    #[must_use]
    pub fn eval_with_mode(&self, wo: Vec3, wi: Vec3, mode: TransportMode) -> Rgb {
        directions(wo, wi).map_or(Rgb::ZERO, |(side, wo, wi)| {
            if self.has_layers() {
                self.evaluate_local(side, wo, wi, mode).total()
            } else {
                self.evaluate_base(side, wo, wi, mode).total()
            }
        })
    }

    /// Evaluates the continuous radiance BSDF and its lobe breakdown.
    #[must_use]
    pub fn eval_lobes(&self, wo: Vec3, wi: Vec3) -> BsdfEval {
        self.evaluate(wo, wi, TransportMode::Radiance, true)
    }

    /// Evaluates the continuous BSDF with optional lobe values.
    #[must_use]
    pub fn evaluate(
        &self,
        wo: Vec3,
        wi: Vec3,
        mode: TransportMode,
        include_lobes: bool,
    ) -> BsdfEval {
        if !include_lobes {
            return BsdfEval {
                total: self.eval_with_mode(wo, wi, mode),
                lobes: None,
            };
        }
        let lobes = directions(wo, wi).map_or_else(LobeValues::default, |(side, wo, wi)| {
            self.evaluate_local(side, wo, wi, mode)
        });
        BsdfEval {
            total: lobes.total(),
            lobes: Some(lobes),
        }
    }

    fn evaluate_local(&self, side: Side, wo: Vec3, wi: Vec3, mode: TransportMode) -> LobeValues {
        let covered = self.evaluate_region(side, wo, wi, mode);
        self.bare_mix.as_ref().map_or(covered, |mix| {
            mix.bare
                .evaluate_region(side, wo, wi, mode)
                .blend(covered, mix.weight)
        })
    }

    fn evaluate_region(&self, side: Side, wo: Vec3, wi: Vec3, mode: TransportMode) -> LobeValues {
        let mut lobes = LobeValues::from(if let Some(optics) = &self.thin {
            self.evaluate_thin(optics, side, wo, wi, mode)
        } else {
            self.evaluate_base(side, wo, wi, mode)
        });
        if let Some(coat) = &self.coat {
            let attenuation = self.coat_attenuation(coat, side, wo, wi);
            lobes.diffuse = multiply_color(lobes.diffuse, attenuation);
            lobes.subsurface = multiply_color(lobes.subsurface, attenuation);
            lobes.specular = multiply_color(lobes.specular, attenuation);
            lobes.metallic = multiply_color(lobes.metallic, attenuation);
            lobes.transmission = multiply_color(lobes.transmission, attenuation);
            if self.has_exterior_layers(side) && wi.z > 0.0 {
                lobes.coat = Rgb::from_array([coat.eval(wo, wi); 3]);
            }
        }
        // Coated thin sheets restore trapped coat/sheet interreflections via
        // coat_sheet_layer; solid materials preserve M3-2 single-bounce coat
        // screening on both reflection legs.
        if let (Some(coat), Some(layer)) = (&self.coat, &self.coat_sheet_layer) {
            let returned = layer.return_lobes(self, coat, wo, wi);
            lobes.specular += returned.specular;
            lobes.metallic += returned.metallic;
            lobes.diffuse += returned.diffuse;
            lobes.subsurface += returned.subsurface;
            lobes.transmission += returned.transmission;
        }
        if let Some(fuzz) = &self.fuzz {
            let attenuation = self.fuzz_attenuation(side, wo, wi);
            // Thin sheets defer all fuzz screening and compensation until after
            // coat attenuation and cavity return so the cavity sees an unfuzzed
            // substrate and outer fuzz acts once regardless of coat weight.
            if self.defer_sheet_fuzz {
                lobes.diffuse = scale_color(lobes.diffuse, attenuation);
                lobes.subsurface = scale_color(lobes.subsurface, attenuation);
                lobes.metallic = scale_color(lobes.metallic, attenuation);
                lobes.specular = scale_color(lobes.specular, attenuation);
            }
            lobes.transmission = scale_color(lobes.transmission, attenuation);
            lobes.coat = scale_color(lobes.coat, attenuation);
            if let Some(layer) = &self.thin_sheet_fuzz {
                let returned = layer.return_lobes(self, fuzz, wo, wi);
                lobes.coat += returned.coat;
                lobes.specular += returned.specular;
                lobes.metallic += returned.metallic;
                lobes.diffuse += returned.diffuse;
                lobes.subsurface += returned.subsurface;
                lobes.transmission += returned.transmission;
            }
            if side.0
                && wi.z > 0.0
                && let Some(layer) = &self.interior_fuzz
            {
                lobes.specular += layer.return_value(wo, wi);
            }
            if self.has_exterior_layers(side) && wi.z > 0.0 {
                lobes.fuzz = scale_color(fuzz.color, positive_float(fuzz.eval_white(wo, wi)));
            }
        }
        lobes
    }

    fn coat_attenuation(&self, coat: &Coat, side: Side, wo: Vec3, wi: Vec3) -> Rgb {
        let covered = if wi.z > 0.0 {
            multiply_color(
                multiply_color(coat.leg_transmission(wo), coat.leg_transmission(wi)),
                coat.darkening[side.index()],
            )
        } else if self.is_thin_walled() {
            multiply_color(coat.leg_transmission(wo), coat.leg_transmission(wi))
        } else {
            // Only the exterior leg of a solid transmission traverses the coat.
            coat.leg_transmission(if side.0 { wi } else { wo })
        };
        // Coverage mixes complete paths, so a reflected path traverses
        // either the entire coat twice or the uncovered substrate twice.
        // Solid materials intentionally retain this M3-2 two-leg screening
        // without a solid cavity return; thin sheets compensate cavity bounces
        // separately in CoatSheetLayer.
        Rgb::ONE * (1.0 - coat.weight) + scale_color(covered, coat.weight)
    }

    fn coat_darkening(&self, params: &OpenPbrParams, eta: f64) -> [Rgb; 2] {
        if params.coat_darkening == 0.0 || eta == 1.0 {
            return [Rgb::ONE; 2];
        }
        let ks = f64::from(Interface::new(1.0, eta).reflectance);
        let kr = 1.0 - (1.0 - average_fresnel(eta)) / (eta * eta);
        let roughness = coated_roughness(params);
        let metalness = params.base_metalness;
        [Side(false), Side(true)].map(|side| {
            let side = Side(side.0 && !self.is_thin_walled());
            let eta = side.eta(self.ior[side.index()]);
            let f =
                self.exterior_smooth_reflectance(side, 1.0, Interface::new(1.0, eta).reflectance);
            let metallic = conductor_fresnel(self.metal, self.specular, 1.0);
            let (albedo, fresnel) = if let Some(optics) = &self.thin {
                let (fresnel, opaque_fresnel) = if optics.thin_walled {
                    (
                        optics.coefficients(1.0, eta, false).0,
                        optics.opaque_fresnel(1.0, false),
                    )
                } else {
                    let f = optics.dielectric_fresnel(1.0, eta, side.0);
                    (f, f)
                };
                let substrate = if optics.thin_walled {
                    self.metal * (1.0 - params.subsurface_weight)
                        + Rgb::from_array(params.subsurface_color)
                            * (params.subsurface_weight * optics.subsurface_reflect)
                } else {
                    self.metal
                } * (1.0 - params.transmission_weight);
                let dielectric = multiply_color(fresnel, self.dielectric_tint(side))
                    + multiply_color(Rgb::ONE - opaque_fresnel, substrate);
                let metallic = optics.metal_fresnel(1.0, self.metal, self.specular);
                (
                    dielectric * (1.0 - metalness) + metallic * self.metal_weight,
                    fresnel.luminance().clamp(0.0, 1.0),
                )
            } else {
                let f_opaque = if !side.0 && self.has_opaque_exterior_blend() {
                    Interface::new(1.0, self.opaque_exterior_ior).reflectance
                } else {
                    f
                };
                let dielectric = self.dielectric_tint(side) * f;
                let substrate =
                    self.metal * ((1.0 - f_opaque) * (1.0 - params.transmission_weight));
                (
                    (dielectric + substrate) * (1.0 - metalness) + metallic * self.metal_weight,
                    f,
                )
            };
            let dielectric_roughness = 1.0 + (roughness - 1.0) * fresnel;
            let r = dielectric_roughness + (roughness - dielectric_roughness) * metalness;
            let k = (ks + (kr - ks) * f64::from(r)).clamp(0.0, 1.0 - 1e-6);
            Rgb::from_array(albedo.to_array().map(|channel| {
                let eb = f64::from(channel.clamp(0.0, 1.0));
                let darkening = ((1.0 - k) / (1.0 - eb * k)) as f32;
                1.0 + (darkening - 1.0) * params.coat_darkening
            }))
        })
    }

    /// Returns whether this material represents a thin sheet.
    #[must_use]
    pub fn is_thin_walled(&self) -> bool {
        self.thin.as_ref().is_some_and(|optics| optics.thin_walled)
    }

    fn has_exterior_layers(&self, side: Side) -> bool {
        !side.0 || self.is_thin_walled()
    }

    fn fuzz_attenuation(&self, side: Side, wo: Vec3, wi: Vec3) -> f32 {
        let outgoing = self.fuzz_survival(side, wo);
        let incoming_side = if wi.z < 0.0 { Side(!side.0) } else { side };
        outgoing.min(self.fuzz_survival(incoming_side, wi_z(wi)))
    }

    fn fuzz_survival(&self, side: Side, wo: Vec3) -> f32 {
        if !self.has_exterior_layers(side) {
            1.0
        } else {
            self.fuzz
                .as_ref()
                .map_or(1.0, |fuzz| 1.0 - fuzz.energy(wo.z))
        }
    }

    fn evaluate_base(&self, side: Side, wo: Vec3, wi: Vec3, mode: TransportMode) -> BaseLobes {
        let mut lobes = BaseLobes::default();
        let eta = side.eta(self.ior[side.index()]);
        if wi.z > 0.0 {
            if self.mixture[side.index()][0] > 0.0 {
                let fuzz_att = self.fuzz_attenuation(side, wo, wi);
                let mut base = scale_color(
                    eon(
                        self.base_color,
                        self.diffuse_roughness,
                        wo,
                        wi,
                        self.multiscatter,
                    ),
                    fuzz_att,
                );
                if let Some(layers) = &self.diffuse_layer {
                    let layer = &layers[side.index()];
                    let diffuse_eta = if !side.0 && self.has_opaque_exterior_blend() {
                        self.opaque_exterior_ior
                    } else {
                        eta
                    };
                    let survival = if diffuse_eta != 1.0 {
                        (1.0 - self.reflected_albedo(side, wo))
                            * (1.0 - self.reflected_albedo(side, wi))
                    } else {
                        1.0
                    };
                    if self.multiscatter {
                        base += scale_color(self.diffuse_return_color, layer.return_value(wo, wi));
                    }
                    base = scale_color(base, survival);
                }
                lobes.diffuse = scale_color(base, self.diffuse_weight);
            }
            if self.smooth {
                return lobes;
            }
            let Some((h, cos)) = reflection_half(wo, wi) else {
                return lobes;
            };
            let single = self.ggx.density(h) * self.ggx.geometry_over_cosines(wo, wi) * 0.25;
            if let Some((table, factor)) = &self.conductor_energy {
                let multiple = if self.multiscatter {
                    table.reflection_loss(wo, wi)
                } else {
                    0.0
                };
                let mut metallic = scale_color(
                    scale_color(
                        conductor_fresnel(self.metal, self.specular, cos as f32),
                        positive_product(single, self.metal_weight),
                    ) + scale_color(*factor, multiple),
                    self.fuzz_attenuation(side, wo, wi),
                );
                if self.multiscatter
                    && self.has_exterior_layers(side)
                    && let Some(layer) = &self.metal_fuzz_layer
                {
                    metallic += layer.return_value(wo, wi);
                }
                lobes.metallic = metallic;
            }
            if !side.0 && self.has_opaque_exterior_blend() {
                let abs_term = if eta != 1.0
                    && let Some(energy) = &self.dielectric_energy
                {
                    let table = &energy.sides[0];
                    let multiple = if self.multiscatter {
                        (1.0 - energy.cross_probability[0]) * table.reflection_loss(wo, wi)
                    } else {
                        0.0
                    };
                    let fresnel = Interface::new(cos, eta).reflectance;
                    (positive_product(single, fresnel) + multiple) * self.transmission_weight
                } else {
                    0.0
                };
                let op_term = if let Some((op_table, op_cross)) = &self.opaque_exterior_energy {
                    let multiple = if self.multiscatter {
                        (1.0 - op_cross) * op_table.reflection_loss(wo, wi)
                    } else {
                        0.0
                    };
                    let fresnel = Interface::new(cos, self.opaque_exterior_ior).reflectance;
                    (positive_product(single, fresnel) + multiple)
                        * (1.0 - self.transmission_weight)
                } else {
                    0.0
                };
                if op_term + abs_term > 0.0 {
                    let mut specular = scale_color(
                        self.dielectric_tint(side),
                        positive_product(
                            positive_product(self.reflection_weight[0], op_term + abs_term),
                            self.fuzz_attenuation(side, wo, wi),
                        ),
                    );
                    if self.multiscatter
                        && self.has_exterior_layers(side)
                        && let Some(layer) = &self.dielectric_fuzz_layer
                    {
                        specular += scale_color(
                            self.dielectric_tint(side),
                            self.reflection_weight[0] * layer.return_value(wo, wi),
                        );
                    }
                    lobes.specular = specular;
                }
            } else if eta != 1.0
                && let Some(energy) = &self.dielectric_energy
            {
                let index = side.index();
                let table = &energy.sides[index];
                let multiple = if self.multiscatter {
                    (1.0 - energy.cross_probability[index]) * table.reflection_loss(wo, wi)
                } else {
                    0.0
                };
                let fresnel = Interface::new(cos, eta).reflectance;
                let mut specular = scale_color(
                    self.dielectric_tint(side),
                    positive_product(
                        positive_product(
                            self.reflection_weight[side.index()],
                            positive_product(single, fresnel) + multiple,
                        ),
                        self.fuzz_attenuation(side, wo, wi),
                    ),
                );
                if !side.0
                    && self.multiscatter
                    && self.has_exterior_layers(side)
                    && let Some(layer) = &self.dielectric_fuzz_layer
                {
                    specular += scale_color(
                        self.dielectric_tint(side),
                        self.reflection_weight[0] * layer.return_value(wo, wi),
                    );
                }
                lobes.specular = specular;
            }
        } else if eta != 1.0
            && self.transmission != Rgb::ZERO
            && let Some(energy) = &self.dielectric_energy
        {
            let index = side.index();
            let multiple = if self.multiscatter {
                energy.cross_probability[index]
                    * energy.sides[index].at(wo).loss
                    * loss_shape(&energy.sides[1 - index], wi)
            } else {
                0.0
            };
            let single = Refraction::new(wo, wi, side.indices(self.ior[side.index()])).map_or(
                0.0,
                |event| {
                    let numerator = self.ggx.density(event.half)
                        * self.ggx.geometry_over_cosines(wo, wi)
                        * event.cos_out as f32
                        * (1.0 - event.fresnel);
                    numerator * event.jacobian
                },
            );
            lobes.transmission =
                self.transmitted_value(single + multiple, transmission_scale(mode, eta));
        }
        lobes
    }

    fn thin_side(optics: &ThinOptics, side: Side) -> Side {
        Side(side.0 && !optics.thin_walled)
    }

    fn thin_eta(&self, optics: &ThinOptics, side: Side) -> f64 {
        let side = Self::thin_side(optics, side);
        side.eta(self.ior[side.index()])
    }

    fn thin_coefficients(&self, optics: &ThinOptics, side: Side, cosine: f64) -> (Rgb, Rgb) {
        let side = Self::thin_side(optics, side);
        let (r, t) = optics.coefficients(cosine, self.thin_eta(optics, side), side.0);
        let transmission = if optics.thin_walled {
            t * (optics.dielectric_weight * optics.transmission_weight)
        } else {
            multiply_color(self.transmission, t)
        };
        (
            r * self.dielectric_tint(side) * self.reflection_weight[side.index()],
            transmission,
        )
    }

    fn thin_opaque_albedo(&self, optics: &ThinOptics, w: Vec3) -> Rgb {
        if self.reflection_weight[0] == 0.0 || (optics.opaque_ior == 1.0 && optics.film.is_none()) {
            return Rgb::ZERO;
        }
        let continuous = optics.reflection_continuous;
        let mut result = Rgb::ZERO;
        if continuous < 1.0 {
            result = optics.opaque_fresnel(precise_abs_z(w), false) * (1.0 - continuous);
        }
        if let Some(table) = Self::thin_opaque_table(optics) {
            let a = table.at(w);
            result += (a.single + if self.multiscatter { a.loss } else { Rgb::ZERO }) * continuous;
        }
        unit(result)
    }

    fn thin_sheet_albedo_at(&self, optics: &ThinOptics, mu: f64, phi: f32) -> Rgb {
        if self.reflection_weight[0] == 0.0 || (self.ior[0] == 1.0 && optics.film.is_none()) {
            return Rgb::ZERO;
        }
        let continuous = optics.reflection_continuous;
        let mut result = Rgb::ZERO;
        if continuous < 1.0 {
            result = optics.sheet_coefficients(mu, self.ior[0]).0 * (1.0 - continuous);
        }
        if optics.transmission_weight > 0.0
            && let Some(table) = optics.dielectric[0].as_ref()
        {
            let a = table.at_polar(mu, phi);
            result += (a.single + if self.multiscatter { a.loss } else { Rgb::ZERO }) * continuous;
        }
        unit(result)
    }

    fn thin_sheet_albedo(&self, optics: &ThinOptics, w: Vec3) -> Rgb {
        let phi = if optics.dielectric[0]
            .as_ref()
            .is_some_and(DirectionalTable::is_anisotropic)
        {
            w.y.abs().atan2(w.x.abs())
        } else {
            0.0
        };
        self.thin_sheet_albedo_at(optics, precise_abs_z(w), phi)
    }

    fn thin_albedo(&self, optics: &ThinOptics, side: Side, w: Vec3) -> Rgb {
        if optics.thin_walled {
            return if optics.transmission_weight == 0.0 {
                self.thin_opaque_albedo(optics, w)
            } else if optics.transmission_weight == 1.0 {
                self.thin_sheet_albedo(optics, w)
            } else {
                let opaque = self.thin_opaque_albedo(optics, w);
                opaque + (self.thin_sheet_albedo(optics, w) - opaque) * optics.transmission_weight
            };
        }
        let side = Self::thin_side(optics, side);
        if self.reflection_weight[side.index()] == 0.0 {
            return Rgb::ZERO;
        }
        let table = &optics.dielectric[side.index()];
        let continuous = optics.reflection_continuous;
        let mut result = Rgb::ZERO;
        if continuous < 1.0 {
            result = optics
                .coefficients(precise_abs_z(w), self.thin_eta(optics, side), side.0)
                .0
                * (1.0 - continuous);
        }
        if let Some(table) = table {
            let a = table.at(w);
            result += (a.single
                + if self.multiscatter {
                    a.loss * (Rgb::ONE - optics.cross_scatter[side.index()])
                } else {
                    Rgb::ZERO
                })
                * continuous;
        }
        unit(result)
    }

    fn transmission_guard_scale(&self, optics: &ThinOptics, side: Side, w: Vec3) -> Rgb {
        let reflected = if optics.thin_walled {
            self.thin_sheet_albedo(optics, w)
        } else {
            self.thin_albedo(optics, side, w)
        };
        let available = (Rgb::ONE - reflected).to_array();
        let continuous = optics.transmission_continuous;
        let mut through = optics
            .sheet_transmission
            .as_ref()
            .map_or(Rgb::ZERO, |table| table.at(w).single * continuous);
        if continuous < 1.0 {
            let mu = precise_abs_z(w);
            let smooth_t = if optics.thin_walled {
                optics.sheet_coefficients(mu, self.ior[0]).1
            } else {
                optics
                    .coefficients(mu, self.thin_eta(optics, side), side.0)
                    .1
            };
            through += smooth_t * (1.0 - continuous);
        }
        Rgb::from_array(std::array::from_fn(|c| {
            (available[c] / through.to_array()[c].max(f32::MIN_POSITIVE)).min(1.0)
        }))
    }

    fn transmission_guard(&self, optics: &ThinOptics, side: Side, wo: Vec3, wi: Vec3) -> Rgb {
        minimum(
            self.transmission_guard_scale(optics, side, wo),
            self.transmission_guard_scale(optics, Side(!side.0 && !optics.thin_walled), wi),
        )
    }

    fn thin_delta_transmission(&self, optics: &ThinOptics, side: Side, wo: Vec3, wi: Vec3) -> Rgb {
        if optics.transmission_continuous == 0.0
            && optics.reflection_continuous > 0.0
            && self.multiscatter
        {
            if !self.transmits() {
                return Rgb::ZERO;
            }
            return if optics.thin_walled {
                let available = minimum(
                    unit(Rgb::ONE - self.thin_sheet_albedo(optics, wo)),
                    unit(Rgb::ONE - self.thin_sheet_albedo(optics, wi)),
                );
                let survival = optics.sheet_survival(precise_abs_z(wo), self.ior[0]);
                scale_color(
                    multiply_color(available, survival),
                    positive_product(optics.dielectric_weight, optics.transmission_weight),
                )
            } else {
                let available = minimum(
                    unit(Rgb::ONE - self.thin_albedo(optics, side, wo)),
                    unit(Rgb::ONE - self.thin_albedo(optics, Side(!side.0), wi)),
                );
                multiply_color(self.transmission, available)
            };
        }
        let (_, t) = self.thin_coefficients(optics, side, precise_abs_z(wo));
        let mut value = t * (1.0 - optics.transmission_continuous);
        if optics.thin_walled || optics.reflection_continuous > 0.0 {
            value *= self.transmission_guard(optics, side, wo, wi);
        }
        value
    }

    fn directional_return(&self, table: Option<&DirectionalTable>, wo: Vec3, wi: Vec3) -> Rgb {
        if !self.multiscatter {
            return Rgb::ZERO;
        }
        let Some(table) = table else { return Rgb::ZERO };
        let left = table.at(wo).loss.to_array();
        let right = table.at(wi).loss.to_array();
        let mean = table.mean_loss.to_array();
        Rgb::from_array(std::array::from_fn(|c| {
            if mean[c] > 0.0 {
                left[c] * right[c] / (PI * mean[c])
            } else {
                0.0
            }
        }))
    }

    fn thin_fuzz_return(&self, table: &DirectionalTable, wo: Vec3, wi: Vec3) -> Rgb {
        if !self.multiscatter {
            return Rgb::ZERO;
        }
        let mean = table.mean_fuzz_deficit.to_array();
        let left = table.fuzz_deficit_at(wo).to_array();
        let right = table.fuzz_deficit_at(wi).to_array();
        Rgb::from_array(std::array::from_fn(|c| {
            if mean[c] > 0.0 {
                left[c] * right[c] / (PI * mean[c])
            } else {
                0.0
            }
        }))
    }

    fn evaluate_thin(
        &self,
        optics: &ThinOptics,
        side: Side,
        wo: Vec3,
        wi: Vec3,
        mode: TransportMode,
    ) -> BaseLobes {
        let orig_side = side;
        let side = Self::thin_side(optics, side);
        let eta = self.thin_eta(optics, side);
        let mut lobes = BaseLobes::default();
        let reflected = wi.z > 0.0;
        if (reflected && self.diffuse_weight > 0.0) || optics.subsurface != Rgb::ZERO {
            let incoming_side = if reflected || optics.thin_walled {
                side
            } else {
                Side(!side.0)
            };
            let survival = if optics.thin_walled {
                (Rgb::ONE - self.thin_opaque_albedo(optics, wo))
                    * (Rgb::ONE - self.thin_opaque_albedo(optics, wi))
            } else {
                (Rgb::ONE - self.thin_albedo(optics, side, wo))
                    * (Rgb::ONE - self.thin_albedo(optics, incoming_side, wi))
            };
            let fuzz_att = if self.defer_sheet_fuzz {
                1.0
            } else {
                self.fuzz_attenuation(orig_side, wo, wi)
            };
            let layer = self
                .thin_diffuse_layer
                .as_ref()
                .and_then(|layers| layers[side.index()].as_ref());
            if reflected && self.diffuse_weight > 0.0 {
                let mut base = scale_color(
                    eon(
                        self.base_color,
                        self.diffuse_roughness,
                        wo,
                        wi,
                        self.multiscatter,
                    ),
                    fuzz_att,
                );
                if self.multiscatter
                    && let Some(layer) = layer
                {
                    base += multiply_color(self.diffuse_return_color, layer.return_value(wo, wi));
                }
                lobes.diffuse = multiply_color(scale_color(base, self.diffuse_weight), survival);
            }
            if optics.subsurface != Rgb::ZERO {
                let fraction = if reflected {
                    optics.subsurface_reflect
                } else {
                    optics.subsurface_transmit
                };
                let virtual_wi = if reflected { wi } else { -wi };
                let mut sub = scale_color(
                    eon(
                        Rgb::ONE,
                        self.diffuse_roughness,
                        wo,
                        virtual_wi,
                        self.multiscatter,
                    ),
                    fuzz_att,
                );
                if self.multiscatter
                    && let Some(layer) = layer
                {
                    sub +=
                        multiply_color(optics.subsurface_color, layer.return_value(wo, virtual_wi));
                }
                lobes.subsurface = multiply_color(
                    multiply_color(scale_color(optics.subsurface, fraction), sub),
                    survival,
                );
            }
        }
        if reflected {
            if let Some((h, cos)) = reflection_half(wo, wi) {
                let single = self.ggx.density(h) * self.ggx.geometry_over_cosines(wo, wi) * 0.25;
                if optics.reflection_continuous > 0.0 && self.reflection_weight[side.index()] > 0.0
                {
                    let (r, _) = self.thin_coefficients(optics, side, cos);
                    let multiple = if optics.thin_walled
                        && optics.transmission_weight > 0.0
                        && optics.transmission_weight < 1.0
                    {
                        self.directional_return(optics.opaque_dielectric.as_ref(), wo, wi)
                            * (1.0 - optics.transmission_weight)
                            + self.directional_return(optics.dielectric[0].as_ref(), wo, wi)
                                * optics.transmission_weight
                    } else {
                        self.directional_return(optics.dielectric[side.index()].as_ref(), wo, wi)
                    };
                    let base_spec = (r * single
                        + multiple
                            * (Rgb::ONE - optics.cross_scatter[side.index()])
                            * self.dielectric_tint(side)
                            * self.reflection_weight[side.index()])
                        * optics.reflection_continuous;
                    let mut specular = if self.defer_sheet_fuzz {
                        base_spec
                    } else {
                        scale_color(base_spec, self.fuzz_attenuation(orig_side, wo, wi))
                    };
                    if !self.defer_sheet_fuzz
                        && !optics.thin_walled
                        && !side.0
                        && self.has_exterior_layers(orig_side)
                        && self.fuzz.is_some()
                        && let Some(table) = optics.dielectric[0].as_ref()
                    {
                        specular += multiply_color(
                            self.thin_fuzz_return(table, wo, wi),
                            self.dielectric_tint(side),
                        ) * (self.reflection_weight[0] * optics.reflection_continuous);
                    }
                    lobes.specular = specular;
                }
                if let Some(table) = &optics.metal {
                    let base_metal = (optics.metal_fresnel(cos, self.metal, self.specular)
                        * single
                        + self.directional_return(Some(table), wo, wi))
                        * self.metal_weight;
                    let mut metallic = if self.defer_sheet_fuzz {
                        base_metal
                    } else {
                        scale_color(base_metal, self.fuzz_attenuation(orig_side, wo, wi))
                    };
                    if !self.defer_sheet_fuzz
                        && self.has_exterior_layers(orig_side)
                        && self.fuzz.is_some()
                    {
                        metallic += self.thin_fuzz_return(table, wo, wi) * self.metal_weight;
                    }
                    lobes.metallic = metallic;
                }
            }
        } else if self.transmits() && optics.transmission_continuous > 0.0 {
            if optics.thin_walled {
                let ggx = optics.transmission_ggx;
                let virtual_wi = flip_z(wi);
                let single = reflection_half(wo, virtual_wi).map_or(Rgb::ZERO, |(h, cos)| {
                    let s = ggx.density(h) * ggx.geometry_over_cosines(wo, virtual_wi) * 0.25;
                    let (_, t) = self.thin_coefficients(optics, side, cos);
                    t * (s * optics.transmission_continuous)
                        * self.transmission_guard(optics, side, wo, wi)
                });
                let multiple = self.directional_return(optics.sheet_transmission.as_ref(), wo, wi)
                    * (optics.dielectric_weight * optics.transmission_weight);
                lobes.transmission = single + multiple;
            } else {
                let single = Refraction::new(wo, wi, side.indices(self.ior[side.index()])).map_or(
                    Rgb::ZERO,
                    |event| {
                        let single = self.ggx.density(event.half)
                            * self.ggx.geometry_over_cosines(wo, wi)
                            * event.cos_out as f32
                            * event.jacobian;
                        self.thin_coefficients(optics, side, event.cos_out).1 * single
                    },
                );
                let multiple = match &optics.dielectric {
                    [Some(front), Some(back)] if self.multiscatter => {
                        let (outgoing, incoming) =
                            if side.0 { (back, front) } else { (front, back) };
                        outgoing.at(wo).loss
                            * optics.cross_scatter[side.index()]
                            * divide_color(incoming.at(wi).loss, incoming.mean_loss * PI)
                            * self.transmission
                    }
                    _ => Rgb::ZERO,
                };
                lobes.transmission = (single + multiple) * transmission_scale(mode, eta);
            }
        }
        lobes
    }

    // Index-matched solid glass and thin sheets can have simultaneous discrete
    // and continuous components. Return exact unquantized weights and activity
    // masks so the caller can quantize them jointly with all other groups.
    fn thin_event_weights(
        &self,
        optics: &ThinOptics,
        side: Side,
        wo: Vec3,
    ) -> ([f64; 4], [bool; 4]) {
        let orig_side = side;
        let side = Self::thin_side(optics, side);
        let (r, t) = self.thin_coefficients(optics, side, precise_abs_z(wo));
        let reflection = f64::from(optics.reflection_continuous);
        let transmission = f64::from(optics.transmission_continuous);
        let can_reflect =
            self.reflection_weight[side.index()] > 0.0 && self.dielectric_tint(side) != Rgb::ZERO;
        let (td_weight, td_active) = if optics.transmission_continuous == 0.0
            && optics.reflection_continuous > 0.0
            && self.multiscatter
        {
            let t_delta = self.thin_delta_transmission(optics, orig_side, wo, -wo);
            (precise_luminance(t_delta), t_delta != Rgb::ZERO)
        } else {
            (
                precise_luminance(t) * (1.0 - transmission),
                t != Rgb::ZERO && transmission < 1.0,
            )
        };
        let residual_energy = if optics.thin_walled
            && self.multiscatter
            && self.transmits()
            && optics.transmission_continuous > 0.0
        {
            optics.sheet_transmission.as_ref().map_or(0.0, |table| {
                if table.mean_loss == Rgb::ZERO {
                    0.0
                } else {
                    precise_luminance(
                        table.at(wo).loss * (optics.dielectric_weight * optics.transmission_weight),
                    )
                }
            })
        } else {
            0.0
        };
        let weights = [
            precise_luminance(r) * (1.0 - reflection),
            td_weight,
            precise_luminance(r).max(0.02) * reflection,
            precise_luminance(t).max(0.02) * transmission + residual_energy,
        ];
        // A zero-valued impulse can still own the dielectric group (for instance
        // an anti-reflective film at one angle with no transmission lobe).
        let active = [
            can_reflect && reflection < 1.0,
            td_active,
            can_reflect && reflection > 0.0,
            self.transmits() && transmission > 0.0,
        ];
        (
            std::array::from_fn(|i| if active[i] { weights[i] } else { 0.0 }),
            active,
        )
    }

    fn thin_solid_transmission_prob(
        &self,
        optics: &ThinOptics,
        side: Side,
        cos: f64,
        bare_fresnel: f32,
    ) -> f32 {
        if !self.transmits() || bare_fresnel == 1.0 {
            return 0.0;
        }
        let (r, t) = self.thin_coefficients(optics, side, cos);
        if t == Rgb::ZERO {
            return 0.0;
        }
        if r == Rgb::ZERO {
            return 1.0;
        }
        let rw = r.to_array().into_iter().fold(0.0_f32, f32::max);
        let tw = t.to_array().into_iter().fold(0.0_f32, f32::max);
        (tw / (rw + tw).max(f32::MIN_POSITIVE)).clamp(0.02, 0.98)
    }

    fn bare_metal_fuzz_prob(&self, side: Side, wo: Vec3) -> f32 {
        if !self.multiscatter || !self.has_exterior_layers(side) {
            return 0.0;
        }
        let Some(layer) = &self.metal_fuzz_layer else {
            return 0.0;
        };
        if layer.mean == Rgb::ZERO {
            return 0.0;
        }
        let max_delta = layer.at(wo).to_array().into_iter().fold(0.0_f32, f32::max);
        if max_delta > 0.0 {
            max_delta.clamp(0.02, 0.5)
        } else {
            0.0
        }
    }

    fn bare_dielectric_fuzz_prob(&self, side: Side, wo: Vec3) -> f32 {
        if !self.multiscatter || side.0 || !self.has_exterior_layers(side) || self.fuzz.is_none() {
            return 0.0;
        }
        let Some(layer) = &self.dielectric_fuzz_layer else {
            return 0.0;
        };
        if layer.mean <= 0.0 || self.reflection_weight[0] == 0.0 {
            return 0.0;
        }
        let max_delta = (self.dielectric_tint(side) * (self.reflection_weight[0] * layer.at(wo)))
            .to_array()
            .into_iter()
            .fold(0.0_f32, f32::max);
        if max_delta > 0.0 {
            max_delta.clamp(0.02, 0.5)
        } else {
            0.0
        }
    }

    fn thin_metal_fuzz_prob(&self, optics: &ThinOptics, side: Side, wo: Vec3) -> f32 {
        if self.defer_sheet_fuzz
            || !self.multiscatter
            || !self.has_exterior_layers(side)
            || self.fuzz.is_none()
        {
            return 0.0;
        }
        let Some(table) = &optics.metal else {
            return 0.0;
        };
        if table.mean_fuzz_deficit == Rgb::ZERO {
            return 0.0;
        }
        let max_delta = (table.fuzz_deficit_at(wo) * self.metal_weight)
            .to_array()
            .into_iter()
            .fold(0.0_f32, f32::max);
        if max_delta > 0.0 {
            max_delta.clamp(0.02, 0.5)
        } else {
            0.0
        }
    }

    fn thin_dielectric_fuzz_prob(&self, optics: &ThinOptics, side: Side, wo: Vec3) -> f32 {
        if self.defer_sheet_fuzz
            || !self.multiscatter
            || optics.thin_walled
            || side.0
            || !self.has_exterior_layers(side)
            || self.fuzz.is_none()
            || self.reflection_weight[0] == 0.0
            || optics.reflection_continuous == 0.0
        {
            return 0.0;
        }
        let Some(table) = optics.dielectric[0].as_ref() else {
            return 0.0;
        };
        if table.mean_fuzz_deficit == Rgb::ZERO {
            return 0.0;
        }
        let scale =
            self.dielectric_tint(side) * (self.reflection_weight[0] * optics.reflection_continuous);
        let max_delta = multiply_color(table.fuzz_deficit_at(wo), scale)
            .to_array()
            .into_iter()
            .fold(0.0_f32, f32::max);
        if max_delta > 0.0 {
            max_delta.clamp(0.02, 0.5)
        } else {
            0.0
        }
    }

    fn thin_sheet_transmission_loss(&self, optics: &ThinOptics, wo: Vec3) -> f32 {
        if !self.multiscatter || !self.transmits() {
            return 0.0;
        }
        let Some(table) = &optics.sheet_transmission else {
            return 0.0;
        };
        if table.mean_loss == Rgb::ZERO {
            return 0.0;
        }
        let node = table.at(wo);
        let loss_e = node.loss.to_array().into_iter().fold(0.0_f32, f32::max);
        if loss_e <= 0.0 {
            return 0.0;
        }
        let single_e = (node.single * optics.transmission_continuous)
            .to_array()
            .into_iter()
            .fold(0.0_f32, f32::max);
        (loss_e / (loss_e + single_e).max(f32::MIN_POSITIVE)).clamp(0.02, 0.98)
    }

    fn thin_metal_loss(&self, optics: &ThinOptics, wo: Vec3) -> f32 {
        if !self.multiscatter {
            return 0.0;
        }
        let Some(table) = &optics.metal else {
            return 0.0;
        };
        if table.mean_loss == Rgb::ZERO {
            return 0.0;
        }
        let max_loss = table
            .at(wo)
            .loss
            .to_array()
            .into_iter()
            .fold(0.0_f32, f32::max);
        if max_loss > 0.0 {
            max_loss.clamp(0.02, 0.8)
        } else {
            0.0
        }
    }

    fn thin_reflection_loss(&self, optics: &ThinOptics, side: Side, wo: Vec3) -> (f32, f32) {
        if !self.multiscatter
            || self.reflection_weight[side.index()] == 0.0
            || self.dielectric_tint(side) == Rgb::ZERO
        {
            return (0.0, 1.0);
        }
        if optics.thin_walled
            && optics.transmission_weight > 0.0
            && optics.transmission_weight < 1.0
        {
            let opaque_loss = optics
                .opaque_dielectric
                .as_ref()
                .filter(|t| t.mean_loss != Rgb::ZERO)
                .map_or(0.0_f64, |t| {
                    f64::from(t.at(wo).loss.to_array().into_iter().fold(0.0_f32, f32::max))
                        * (1.0 - f64::from(optics.transmission_weight))
                });
            let sheet_loss = optics.dielectric[0]
                .as_ref()
                .filter(|t| t.mean_loss != Rgb::ZERO)
                .map_or(0.0_f64, |t| {
                    f64::from(t.at(wo).loss.to_array().into_iter().fold(0.0_f32, f32::max))
                        * f64::from(optics.transmission_weight)
                });
            let total = opaque_loss + sheet_loss;
            if total <= 0.0 {
                return (0.0, 1.0);
            }
            let p = (total as f32).clamp(0.02, 0.8);
            let sheet_frac = match (opaque_loss > 0.0, sheet_loss > 0.0) {
                (true, true) => ((sheet_loss / total) as f32).clamp(0.02, 0.98),
                (false, true) => 1.0,
                _ => 0.0,
            };
            return (p, sheet_frac);
        }
        let Some(table) = optics.dielectric[side.index()].as_ref() else {
            return (0.0, 1.0);
        };
        if table.mean_loss == Rgb::ZERO {
            return (0.0, 1.0);
        }
        let kept = Rgb::ONE - optics.cross_scatter[side.index()];
        let max_loss = (table.at(wo).loss * kept)
            .to_array()
            .into_iter()
            .fold(0.0_f32, f32::max);
        if max_loss > 0.0 {
            (max_loss.clamp(0.02, 0.8), 1.0)
        } else {
            (0.0, 1.0)
        }
    }

    fn thin_dielectric_loss(&self, optics: &ThinOptics, side: Side, wo: Vec3) -> (f32, f32) {
        if !self.multiscatter {
            return (0.0, 0.0);
        }
        let Some(table) = optics.dielectric[side.index()].as_ref() else {
            return (0.0, 0.0);
        };
        if table.mean_loss == Rgb::ZERO {
            return (0.0, 0.0);
        }
        let loss = table.at(wo).loss;
        let max_loss = loss.to_array().into_iter().fold(0.0_f32, f32::max);
        if max_loss == 0.0 {
            return (0.0, 0.0);
        }
        let cross = optics.cross_scatter[side.index()];
        let refl_color = scale_color(
            multiply_color(
                multiply_color(loss, Rgb::ONE - cross),
                self.dielectric_tint(side),
            ),
            self.reflection_weight[side.index()],
        );
        let trans_color = if self.transmits()
            && optics.dielectric[1 - side.index()]
                .as_ref()
                .is_some_and(|other| other.mean_loss != Rgb::ZERO)
        {
            multiply_color(multiply_color(loss, cross), self.transmission)
        } else {
            Rgb::ZERO
        };
        let refl_active = refl_color != Rgb::ZERO;
        let trans_active = trans_color != Rgb::ZERO;
        if !refl_active && !trans_active {
            return (0.0, 0.0);
        }
        let p = max_loss.clamp(0.02, 0.8);
        let t = match (refl_active, trans_active) {
            (true, true) => {
                let r = refl_color.to_array().into_iter().fold(0.0_f32, f32::max);
                let t = trans_color.to_array().into_iter().fold(0.0_f32, f32::max);
                (t / (r + t).max(f32::MIN_POSITIVE)).clamp(0.02, 0.98)
            }
            (false, true) => 1.0,
            _ => 0.0,
        };
        (p, t)
    }

    fn pdf_thin(
        &self,
        optics: &ThinOptics,
        side: Side,
        wo: Vec3,
        wi: Vec3,
        [diffuse, metal, rc, tc]: [f32; 4],
    ) -> f32 {
        let orig_side = side;
        let side = Self::thin_side(optics, side);
        let reflected = wi.z > 0.0;
        let [p_diff, p_sub_r, p_sub_t] = self.diffuse_branches;
        let sub_branch = if reflected { p_sub_r } else { p_sub_t };
        let dir_pdf = self
            .thin_diffuse_layer
            .as_ref()
            .and_then(|layers| layers[side.index()].as_ref())
            .and_then(|layer| layer.survival_cdf.as_ref())
            .map_or_else(|| wi.z.abs() / PI, |cdf| cdf.pdf(wi));
        let diff_branch = if reflected { p_diff } else { 0.0 };
        let diffuse_pdf = diffuse * (diff_branch + sub_branch) * dir_pdf;
        let glossy = |ggx: Ggx| {
            [wi, flip_z(wi)]
                .into_iter()
                .filter_map(|w| reflection_half(wo, w))
                .map(|(h, _)| ggx.reflection_pdf(wo, h))
                .sum::<f32>()
        };
        let mut pdf = diffuse_pdf;
        if reflected && !self.smooth && metal > 0.0 {
            let p_fuzz = self.thin_metal_fuzz_prob(optics, orig_side, wo);
            let p = self.thin_metal_loss(optics, wo);
            let single = glossy(self.ggx);
            let base_density = if p > 0.0 {
                p * optics.metal.as_ref().unwrap().loss_pdf(wi) + (1.0 - p) * single
            } else {
                single
            };
            pdf += metal * (p_fuzz * (wi.z / PI) + (1.0 - p_fuzz) * base_density);
        }
        if rc == 0.0 && tc == 0.0 {
            return pdf;
        }
        let eta = self.thin_eta(optics, side);
        if !optics.thin_walled && optics.transmission_continuous == 1.0 {
            let dielectric = rc;
            if dielectric == 0.0 {
                return pdf;
            }
            let p_fuzz = self.thin_dielectric_fuzz_prob(optics, orig_side, wo);
            let (p, t) = self.thin_dielectric_loss(optics, side, wo);
            let vndf: f32 = if reflected {
                [wi, flip_z(wi)]
                    .into_iter()
                    .filter_map(|w| reflection_half(wo, w))
                    .map(|(h, cos)| {
                        let bare_f = Interface::new(cos, eta).reflectance;
                        self.ggx.reflection_pdf(wo, h)
                            * (1.0 - self.thin_solid_transmission_prob(optics, side, cos, bare_f))
                    })
                    .sum()
            } else {
                [wi, flip_z(wi)]
                    .into_iter()
                    .filter_map(|w| Refraction::new(wo, w, side.indices(self.ior[side.index()])))
                    .map(|e| {
                        self.ggx.visible_pdf(wo, e.half, e.cos_out as f32)
                            * e.jacobian
                            * self.thin_solid_transmission_prob(optics, side, e.cos_out, e.fresnel)
                    })
                    .sum()
            };
            let compensation = if p > 0.0 {
                if reflected {
                    (1.0 - t)
                        * optics.dielectric[side.index()]
                            .as_ref()
                            .map_or(wi.z.abs() / PI, |table| table.loss_pdf(wi))
                } else {
                    t * optics.dielectric[1 - side.index()]
                        .as_ref()
                        .map_or(wi.z.abs() / PI, |table| table.loss_pdf(wi))
                }
            } else {
                0.0
            };
            let base_density = p * compensation + (1.0 - p) * vndf;
            let fuzz_density = if reflected { wi.z / PI } else { 0.0 };
            pdf + dielectric * (p_fuzz * fuzz_density + (1.0 - p_fuzz) * base_density)
        } else if reflected {
            if rc == 0.0 {
                return pdf;
            }
            let p_fuzz = self.thin_dielectric_fuzz_prob(optics, orig_side, wo);
            let (p, sheet_frac) = self.thin_reflection_loss(optics, side, wo);
            let single = glossy(self.ggx);
            let base_rc = if p > 0.0 {
                let loss_pdf = if optics.thin_walled
                    && optics.transmission_weight > 0.0
                    && optics.transmission_weight < 1.0
                {
                    let op_pdf = if sheet_frac < 1.0 {
                        optics.opaque_dielectric.as_ref().unwrap().loss_pdf(wi)
                    } else {
                        0.0
                    };
                    let sh_pdf = if sheet_frac > 0.0 {
                        optics.dielectric[0].as_ref().unwrap().loss_pdf(wi)
                    } else {
                        0.0
                    };
                    (1.0 - sheet_frac) * op_pdf + sheet_frac * sh_pdf
                } else {
                    optics.dielectric[side.index()]
                        .as_ref()
                        .unwrap()
                        .loss_pdf(wi)
                };
                p * loss_pdf + (1.0 - p) * single
            } else {
                single
            };
            pdf + rc * (p_fuzz * (wi.z / PI) + (1.0 - p_fuzz) * base_rc)
        } else {
            if tc == 0.0 {
                return pdf;
            }
            let p_t = self.thin_sheet_transmission_loss(optics, wo);
            let single = glossy(optics.transmission_ggx);
            pdf + tc
                * if p_t > 0.0 {
                    p_t * optics.sheet_transmission.as_ref().unwrap().loss_pdf(wi)
                        + (1.0 - p_t) * single
                } else {
                    single
                }
        }
    }

    fn propose_thin(
        &self,
        optics: &ThinOptics,
        side: Side,
        wo: Vec3,
        group: Group,
        [u, v]: [f32; 2],
    ) -> Option<(Option<Vec3>, LobeKind)> {
        let orig_side = side;
        let side = Self::thin_side(optics, side);
        let eta = self.thin_eta(optics, side);
        let event = match group {
            Group::Diffuse => {
                let [p_diff, p_sub_r, p_sub_t] = self.diffuse_branches;
                let survival_cdf = self
                    .thin_diffuse_layer
                    .as_ref()
                    .and_then(|layers| layers[side.index()].as_ref())
                    .and_then(|layer| layer.survival_cdf.as_ref());
                let sample_dir = |u_remapped: f32| {
                    if let Some(cdf) = survival_cdf {
                        cdf.sample([u_remapped, v])
                    } else {
                        cosine_sample([u_remapped, v])
                    }
                };
                if p_diff > 0.0 && u < p_diff {
                    (Some(sample_dir(remap(u, p_diff))), LobeKind::Diffuse)
                } else if p_sub_r > 0.0 && (u < p_diff + p_sub_r || p_sub_t == 0.0) {
                    (
                        Some(sample_dir(remap(u - p_diff, p_sub_r))),
                        LobeKind::Subsurface,
                    )
                } else {
                    (
                        Some(flip_z(sample_dir(remap(u - (p_diff + p_sub_r), p_sub_t)))),
                        LobeKind::Subsurface,
                    )
                }
            }
            Group::Metal(_) if self.smooth => (None, LobeKind::Metallic),
            Group::Metal(component) => {
                let p_fuzz = self.thin_metal_fuzz_prob(optics, orig_side, wo);
                let wi = if component < p_fuzz {
                    cosine_sample([u, v])
                } else {
                    let remapped = remap(component - p_fuzz, 1.0 - p_fuzz);
                    let p = self.thin_metal_loss(optics, wo);
                    if remapped < p {
                        optics.metal.as_ref()?.sample_loss([u, v])
                    } else {
                        let h = self.ggx.sample_visible(wo, [u, v]);
                        wi_z(reflect(wo, h))
                    }
                };
                (Some(wi), LobeKind::Metallic)
            }
            Group::Dielectric(component)
                if !optics.thin_walled && optics.transmission_continuous == 1.0 =>
            {
                let p_fuzz = self.thin_dielectric_fuzz_prob(optics, orig_side, wo);
                if component < p_fuzz {
                    (Some(cosine_sample([u, v])), LobeKind::SpecularReflection)
                } else {
                    let component = remap(component - p_fuzz, 1.0 - p_fuzz);
                    let (p, t) = self.thin_dielectric_loss(optics, side, wo);
                    if component < p {
                        if component < p * t {
                            (
                                Some(flip_z(
                                    optics.dielectric[1 - side.index()]
                                        .as_ref()?
                                        .sample_loss([u, v]),
                                )),
                                LobeKind::DielectricTransmission,
                            )
                        } else {
                            (
                                Some(
                                    optics.dielectric[side.index()]
                                        .as_ref()?
                                        .sample_loss([u, v]),
                                ),
                                LobeKind::SpecularReflection,
                            )
                        }
                    } else {
                        let remapped = remap(component - p, 1.0 - p);
                        let (h, cos) = self.ggx.sample_visible_with_cosine(wo, [u, v]);
                        let interface = Interface::new(cos, eta);
                        if remapped
                            < self.thin_solid_transmission_prob(
                                optics,
                                side,
                                cos,
                                interface.reflectance,
                            )
                        {
                            (
                                Some(flip_z(wi_z(interface.refract(wo, h, eta)))),
                                LobeKind::DielectricTransmission,
                            )
                        } else {
                            (Some(wi_z(reflect(wo, h))), LobeKind::SpecularReflection)
                        }
                    }
                }
            }
            Group::DielectricDeltaReflect => (None, LobeKind::SpecularReflection),
            Group::DielectricDeltaTransmit => (None, LobeKind::DielectricTransmission),
            Group::Dielectric(u_rc) => {
                let p_fuzz = self.thin_dielectric_fuzz_prob(optics, orig_side, wo);
                let wi = if u_rc < p_fuzz {
                    cosine_sample([u, v])
                } else {
                    let u_rc = remap(u_rc - p_fuzz, 1.0 - p_fuzz);
                    let (p, sheet_frac) = self.thin_reflection_loss(optics, side, wo);
                    if u_rc < p {
                        if optics.thin_walled
                            && optics.transmission_weight > 0.0
                            && optics.transmission_weight < 1.0
                            && u_rc >= p * sheet_frac
                        {
                            optics.opaque_dielectric.as_ref()?.sample_loss([u, v])
                        } else {
                            optics.dielectric[side.index()]
                                .as_ref()?
                                .sample_loss([u, v])
                        }
                    } else {
                        let h = self.ggx.sample_visible(wo, [u, v]);
                        wi_z(reflect(wo, h))
                    }
                };
                (Some(wi), LobeKind::SpecularReflection)
            }
            Group::DielectricTransmit(u_tc) => {
                let p_t = self.thin_sheet_transmission_loss(optics, wo);
                let wi = if u_tc < p_t {
                    flip_z(optics.sheet_transmission.as_ref()?.sample_loss([u, v]))
                } else {
                    let h = optics.transmission_ggx.sample_visible(wo, [u, v]);
                    flip_z(wi_z(reflect(wo, h)))
                };
                (Some(wi), LobeKind::DielectricTransmission)
            }
            Group::Coat(_)
            | Group::Fuzz(_)
            | Group::CoatSheet(_)
            | Group::SheetFuzz(_)
            | Group::InteriorFuzz => {
                unreachable!()
            }
        };
        Some(event)
    }

    fn reflected_albedo(&self, side: Side, w: Vec3) -> f32 {
        if self.reflection_weight[side.index()] == 0.0 {
            return 0.0;
        }
        if !side.0 && self.has_opaque_exterior_blend() {
            if self.opaque_exterior_ior == 1.0 {
                return 0.0;
            }
            let albedo = self.opaque_exterior_energy.as_ref().map_or_else(
                || Interface::new(precise_abs_z(w), self.opaque_exterior_ior).reflectance,
                |(table, cross)| {
                    let a = table.at(w);
                    if self.multiscatter {
                        a.reflection + (1.0 - cross) * a.loss
                    } else {
                        a.reflection
                    }
                },
            );
            return albedo.min(1.0);
        }
        let albedo = self.dielectric_energy.as_ref().map_or_else(
            || Interface::new(precise_abs_z(w), side.eta(self.ior[side.index()])).reflectance,
            |energy| {
                let i = side.index();
                let a = energy.sides[i].at(w);
                if self.multiscatter {
                    a.reflection + (1.0 - energy.cross_probability[i]) * a.loss
                } else {
                    a.reflection
                }
            },
        );
        albedo.min(1.0)
    }

    fn dielectric_tint(&self, side: Side) -> Rgb {
        if side.0 { Rgb::ONE } else { self.specular }
    }

    fn loss_probability(&self, loss: f32) -> f32 {
        if self.multiscatter {
            loss.clamp(0.02, 0.8)
        } else {
            0.0
        }
    }

    fn transmitted_value(&self, scattering: f32, transport: f32) -> Rgb {
        if let Some((tint, weight)) = self.tiny_transmission {
            // Delay rounding the weighted tint until the outgoing scale is
            // known. A narrow peak can bring a tiny tint back into range.
            let scale = weight * f64::from(scattering) * f64::from(transport);
            return Rgb::from_array(
                tint.to_array()
                    .map(|channel| positive_float(f64::from(channel) * scale)),
            );
        }
        scale_color(self.transmission, positive_product(scattering, transport))
    }

    fn transmits(&self) -> bool {
        self.transmission != Rgb::ZERO
    }

    fn transmission_probability(&self, side: Side, fresnel: f32) -> f32 {
        if !self.transmits() || fresnel == 1.0 {
            return 0.0;
        }
        let tint = self.dielectric_tint(side);
        if fresnel == 0.0 || tint == Rgb::ZERO {
            return 1.0;
        }
        let transmission = 1.0 - fresnel;
        let reflection = fresnel * tint.luminance();
        // Test tint presence before rounding the product so subnormal
        // reflection still gets an interval, even if the product is zero.
        (transmission / (transmission + reflection)).clamp(f32::EPSILON, 1.0 - f32::EPSILON)
    }

    fn dielectric_loss_transmission(&self, energy: &DielectricEnergy, side: Side) -> f32 {
        let tint = self.dielectric_tint(side);
        if self.base_is_anisotropic()
            || (tint != Rgb::ZERO && tint.luminance() < f32::EPSILON)
            || (self.transmits() && self.transmission.luminance() < f32::EPSILON)
        {
            let exchange = energy.cross_probability[side.index()];
            let reflects =
                self.reflection_weight[side.index()] > 0.0 && tint != Rgb::ZERO && exchange < 1.0;
            let transmits = self.transmits() && exchange > 0.0;
            return match (reflects, transmits) {
                (true, true) => {
                    let r = f64::from(self.reflection_weight[side.index()])
                        * f64::from(1.0 - exchange)
                        * precise_luminance(tint);
                    let t = if let Some((tint, weight)) = self.tiny_transmission {
                        f64::from(exchange) * weight * precise_luminance(tint)
                    } else {
                        f64::from(exchange) * precise_luminance(self.transmission)
                    };
                    ((t / (r + t)) as f32).clamp(f32::EPSILON, 1.0 - f32::EPSILON)
                }
                (false, true) => 1.0,
                _ => 0.0,
            };
        }
        let reflect = self.reflection_weight[side.index()] * self.dielectric_tint(side).luminance();
        let transmit = self.transmission.luminance();
        if reflect == 0.0 {
            return if transmit > 0.0 { 1.0 } else { 0.0 };
        }
        let exchange = energy.cross_probability[side.index()];
        if !self.transmits() {
            return 0.0;
        }
        let r = reflect * (1.0 - exchange);
        let t = transmit * exchange;
        (t / (r + t).max(f32::MIN_POSITIVE)).clamp(0.0, 1.0)
    }

    /// Returns the continuous solid-angle density of [Self::sample].
    ///
    /// With delta lobes, the remaining probability is carried by discrete masses.
    /// Positive continuous values have positive density. The folded proposal can
    /// also sample zero values, including events masked by a black tint.
    /// Positive color products below the representable range round up to the
    /// smallest positive float. Exact zero color or zero scattering remains zero.
    #[must_use]
    pub fn pdf(&self, wo: Vec3, wi: Vec3) -> f32 {
        directions(wo, wi).map_or(0.0, |(side, wo, wi)| self.pdf_local(side, wo, wi))
    }

    fn has_layers(&self) -> bool {
        self.layered
    }

    fn pdf_local(&self, side: Side, wo: Vec3, wi: Vec3) -> f32 {
        if let Some(mix) = &self.bare_mix {
            let (cov_p, bare_p) = self.flat_mix_probabilities(mix, side, wo);
            let cov_pdf = self.pdf_layers(side, wo, wi, cov_p);
            let bare_pdf = mix.bare.pdf_layers(side, wo, wi, bare_p);
            return positive_float(f64::from(cov_pdf) + f64::from(bare_pdf));
        }
        self.pdf_region(side, wo, wi)
    }

    fn pdf_region(&self, side: Side, wo: Vec3, wi: Vec3) -> f32 {
        if self.has_layers() {
            self.pdf_layers(side, wo, wi, self.sampling_probabilities(side, wo))
        } else {
            self.pdf_base(side, wo, wi, self.mixture[side.index()])
        }
    }

    fn pdf_layers(
        &self,
        side: Side,
        wo: Vec3,
        wi: Vec3,
        [
            diffuse,
            metal,
            _rd,
            _td,
            dielectric,
            sheet_trans,
            coat,
            fuzz,
            coat_sheet,
            sheet_fuzz,
            interior_fuzz,
        ]: [f32; 11],
    ) -> f32 {
        let mut pdf = if let Some(optics) = &self.thin {
            self.pdf_thin(
                optics,
                side,
                wo,
                wi,
                [diffuse, metal, dielectric, sheet_trans],
            )
        } else {
            self.pdf_base(side, wo, wi, [diffuse, metal, dielectric])
        };
        if coat > 0.0 {
            pdf += coat * self.coat.as_ref().unwrap().pdf(wo, wi);
        }
        if fuzz > 0.0 {
            pdf += fuzz * self.fuzz.as_ref().unwrap().pdf(wo, wi);
        }
        if coat_sheet > 0.0 {
            pdf += coat_sheet * self.coat_sheet_layer.as_ref().unwrap().pdf(wi);
        }
        if sheet_fuzz > 0.0 {
            pdf += sheet_fuzz * self.thin_sheet_fuzz.as_ref().unwrap().pdf(wi);
        }
        if interior_fuzz > 0.0 {
            pdf += interior_fuzz * self.interior_fuzz.as_ref().unwrap().pdf(wi);
        }
        pdf
    }

    fn pdf_base(
        &self,
        side: Side,
        wo: Vec3,
        wi: Vec3,
        [diffuse, metal, dielectric]: [f32; 3],
    ) -> f32 {
        let cos_pdf = wi.z.abs() / PI;
        let mut pdf = if wi.z > 0.0 { diffuse * cos_pdf } else { 0.0 };
        // Each folded VNDF direction has up to two preimages in the sphere.
        let preimages = [wi, flip_z(wi)];
        if wi.z > 0.0
            && let Some((table, _)) = &self.conductor_energy
        {
            let p_fuzz = self.bare_metal_fuzz_prob(side, wo);
            let p = self.loss_probability(table.at(wo).loss);
            let glossy: f32 = preimages
                .into_iter()
                .filter_map(|w| reflection_half(wo, w))
                .map(|(h, _)| self.ggx.reflection_pdf(wo, h))
                .sum();
            let base_metal = p * table.loss_pdf(wi) + (1.0 - p) * glossy;
            pdf += metal * (p_fuzz * cos_pdf + (1.0 - p_fuzz) * base_metal);
        }
        if !side.0
            && dielectric > 0.0
            && self.has_opaque_exterior_blend()
            && (self.transmission_weight == 0.0 || self.ior[0] == 1.0)
            && let Some((op_table, _)) = &self.opaque_exterior_energy
        {
            if wi.z > 0.0 {
                let t = if self.ior[0] == 1.0 && self.transmits() {
                    0.5
                } else {
                    0.0
                };
                let p_fuzz = self.bare_dielectric_fuzz_prob(side, wo);
                let p = self.loss_probability(op_table.at(wo).loss);
                let glossy: f32 = preimages
                    .into_iter()
                    .filter_map(|w| reflection_half(wo, w))
                    .map(|(h, _)| self.ggx.reflection_pdf(wo, h))
                    .sum();
                let base_refl = p * op_table.loss_pdf(wi) + (1.0 - p) * glossy;
                pdf += dielectric * (1.0 - t) * (p_fuzz * cos_pdf + (1.0 - p_fuzz) * base_refl);
            }
        } else if let Some(energy) = self
            .dielectric_energy
            .as_ref()
            .filter(|_| dielectric > 0.0 && self.ior[side.index()] != 1.0)
        {
            let eta = side.eta(self.ior[side.index()]);
            let p_fuzz = self.bare_dielectric_fuzz_prob(side, wo);
            let p = self.loss_probability(energy.sides[side.index()].at(wo).loss);
            let t = self.dielectric_loss_transmission(energy, side);
            let (compensation, glossy) = if wi.z > 0.0 {
                let glossy = preimages
                    .into_iter()
                    .filter_map(|w| reflection_half(wo, w))
                    .map(|(h, cos)| {
                        let f = Interface::new(cos, eta).reflectance;
                        self.ggx.reflection_pdf(wo, h)
                            * (1.0 - self.transmission_probability(side, f))
                    })
                    .sum::<f32>();
                ((1.0 - t) * energy.sides[side.index()].loss_pdf(wi), glossy)
            } else {
                let glossy = preimages
                    .into_iter()
                    .filter_map(|w| Refraction::new(wo, w, side.indices(self.ior[side.index()])))
                    .map(|event| {
                        self.ggx.visible_pdf(wo, event.half, event.cos_out as f32)
                            * self.transmission_probability(side, event.fresnel)
                            * event.jacobian
                    })
                    .sum::<f32>();
                (t * energy.sides[1 - side.index()].loss_pdf(wi), glossy)
            };
            let base_density = p * compensation + (1.0 - p) * glossy;
            let fuzz_density = if wi.z > 0.0 { cos_pdf } else { 0.0 };
            pdf += dielectric * (p_fuzz * fuzz_density + (1.0 - p_fuzz) * base_density);
        }
        pdf
    }

    /// Samples the material in radiance mode using three uniforms in [0, 1).
    #[must_use]
    pub fn sample(&self, wo: Vec3, u_lobe: f32, u_dir: [f32; 2]) -> Option<BsdfSample> {
        self.sample_with_mode(wo, u_lobe, u_dir, TransportMode::Radiance)
    }

    /// Samples the material with the chosen transmission scaling.
    ///
    /// For a continuous event use value times |wi.z| divided by pdf. For a
    /// discrete event use value divided by its probability mass. Bare ideal
    /// solid glass selects reflection or transmission with `u_dir[0]`.
    /// Film-covered ideal solid glass selects those events with `u_lobe` (so
    /// partial film coverage on ideal solid glass uses `u_lobe` on the covered
    /// branch and `u_dir[0]` on the bare branch). Smooth thin sheets always
    /// select reflection or transmission with `u_lobe` on both bare and
    /// covered regions, even when `u_dir` is held fixed.
    #[must_use]
    pub fn sample_with_mode(
        &self,
        wo: Vec3,
        u_lobe: f32,
        u_dir: [f32; 2],
        mode: TransportMode,
    ) -> Option<BsdfSample> {
        if self.has_layers() {
            self.sample_resolved(wo, u_lobe, u_dir, mode)
                .map(|(sample, _)| sample)
        } else {
            self.sample_base(wo, u_lobe, u_dir, mode)
        }
    }

    pub(crate) fn sample_resolved(
        &self,
        wo: Vec3,
        u_lobe: f32,
        u_dir: [f32; 2],
        mode: TransportMode,
    ) -> Option<(BsdfSample, LobeValues)> {
        if let Some(mix) = &self.bare_mix {
            let weight = mix.weight;
            let (side, local) = sample_input(wo, u_lobe, u_dir)?;
            let (cov_p, bare_p) = self.flat_mix_probabilities(mix, side, local);
            let (is_covered, group) = Self::select_flat(cov_p, bare_p, u_lobe)?;
            let (mut sample, _) = if is_covered {
                self.sample_group(side, local, group, u_dir, mode, cov_p)?
            } else {
                mix.bare
                    .sample_group(side, local, group, u_dir, mode, bare_p)?
            };
            let values = if sample.is_delta {
                let event = |bsdf: &Self, probs: [f32; 11]| {
                    bsdf.delta(side, local, sample.lobe, mode, probs)
                        .filter(|(candidate, _)| candidate.pdf > 0.0 && candidate.wi == sample.wi)
                        .map_or((0.0, LobeValues::default()), |(candidate, values)| {
                            (candidate.pdf, values)
                        })
                };
                let (bare_pdf, bare_values) = event(&mix.bare, bare_p);
                let (covered_pdf, covered_values) = event(self, cov_p);
                sample.pdf = positive_float(f64::from(bare_pdf) + f64::from(covered_pdf));
                bare_values.blend(covered_values, weight)
            } else {
                let wi = side.orient(direction(sample.wi)?);
                sample.pdf = self.pdf_local(side, local, wi);
                self.evaluate_local(side, local, wi, mode)
            };
            sample.value = values.total();
            return Some((sample, values));
        }
        self.sample_region(wo, u_lobe, u_dir, mode)
    }

    fn sample_region(
        &self,
        wo: Vec3,
        u_lobe: f32,
        u_dir: [f32; 2],
        mode: TransportMode,
    ) -> Option<(BsdfSample, LobeValues)> {
        let (side, wo) = sample_input(wo, u_lobe, u_dir)?;
        let probabilities = self.sampling_probabilities(side, wo);
        let group = Self::select(probabilities, u_lobe)?;
        self.sample_group(side, wo, group, u_dir, mode, probabilities)
    }

    fn sample_group(
        &self,
        side: Side,
        wo: Vec3,
        group: Group,
        u_dir: [f32; 2],
        mode: TransportMode,
        probabilities: [f32; 11],
    ) -> Option<(BsdfSample, LobeValues)> {
        let (wi, lobe) = match group {
            Group::Coat(u) => {
                let coat = self.coat.as_ref()?;
                if coat.smooth {
                    return self.delta(side, wo, LobeKind::Coat, mode, probabilities);
                }
                (coat.sample(wo, u, u_dir), LobeKind::Coat)
            }
            Group::Fuzz(u) => (self.fuzz.as_ref()?.sample(wo, u, u_dir), LobeKind::Fuzz),
            Group::CoatSheet(u) => {
                let coat = self.coat.as_deref()?;
                let layer = self.coat_sheet_layer.as_ref()?;
                layer.sample_with_lobe(self, coat, wo, u, u_dir)
            }
            Group::SheetFuzz(u) => {
                let layer = self.thin_sheet_fuzz.as_ref()?;
                let fuzz = self.fuzz.as_deref()?;
                layer.sample_with_lobe(self, fuzz, wo, u, u_dir)
            }
            Group::InteriorFuzz => {
                let layer = self.interior_fuzz.as_ref()?;
                (layer.sample(u_dir), LobeKind::SpecularReflection)
            }
            _ => {
                let (wi, lobe) = if let Some(optics) = &self.thin {
                    self.propose_thin(optics, side, wo, group, u_dir)?
                } else {
                    self.propose_base(side, wo, group, u_dir)?
                };
                let Some(wi) = wi else {
                    return self.delta(side, wo, lobe, mode, probabilities);
                };
                (wi, lobe)
            }
        };
        let normalized = direction(wi)?;
        let eta = if wi.z < 0.0 && !self.is_thin_walled() {
            side.eta(self.ior[side.index()])
        } else {
            1.0
        };
        let pdf = self.pdf_layers(side, wo, normalized, probabilities);
        if pdf <= 0.0 {
            return None;
        }
        let lobes = self.evaluate_region(side, wo, normalized, mode);
        Some((
            BsdfSample {
                wi: side.orient(wi),
                value: lobes.total(),
                pdf,
                lobe,
                is_delta: false,
                eta: eta as f32,
            },
            lobes,
        ))
    }

    #[inline(always)]
    fn sample_base(
        &self,
        wo: Vec3,
        u_lobe: f32,
        u_dir: [f32; 2],
        mode: TransportMode,
    ) -> Option<BsdfSample> {
        let (side, wo) = sample_input(wo, u_lobe, u_dir)?;
        let probabilities = self.mixture[side.index()];
        if probabilities[0] == 1.0 && self.ior[side.index()] == 1.0 {
            let wi = cosine_sample(u_dir);
            let normalized = direction(wi)?;
            return Some(BsdfSample {
                wi: side.orient(wi),
                value: scale_color(
                    eon(
                        self.base_color,
                        self.diffuse_roughness,
                        wo,
                        normalized,
                        self.multiscatter,
                    ),
                    self.diffuse_weight,
                ) + Rgb::ZERO,
                pdf: normalized.z / PI,
                lobe: LobeKind::Diffuse,
                is_delta: false,
                eta: 1.0,
            });
        }
        if self.smooth && probabilities[1] == 1.0 {
            // The mixture has only a conductor impulse. Its reflection
            // direction and unit mass do not depend on a dielectric interface.
            return Some(BsdfSample {
                wi: side.orient(direction(reflect(wo, Vec3::Z))?),
                value: conductor_fresnel(self.metal, self.specular, wo.z) * self.metal_weight,
                pdf: 1.0,
                lobe: LobeKind::Metallic,
                is_delta: true,
                eta: 1.0,
            });
        }
        let group = Self::select_base(probabilities, u_lobe)?;
        let (wi, lobe) = self.propose_base(side, wo, group, u_dir)?;
        if let Some(wi) = wi {
            let normalized = direction(wi)?;
            let pdf = self.pdf_base(side, wo, normalized, probabilities);
            if pdf <= 0.0 {
                return None;
            }
            let eta = if wi.z < 0.0 {
                side.eta(self.ior[side.index()])
            } else {
                1.0
            };
            Some(BsdfSample {
                wi: side.orient(wi),
                value: self.evaluate_base(side, wo, normalized, mode).total(),
                pdf,
                lobe,
                is_delta: false,
                eta: eta as f32,
            })
        } else {
            let [_, metal, dielectric] = probabilities;
            let (wi, pdf, eta, fresnel) =
                self.delta_geometry(side, wo, lobe, [metal, dielectric, 0.0]);
            let value = if wi.z < 0.0 {
                self.transmitted_value(1.0 - fresnel, transmission_scale(mode, eta))
            } else {
                let f_refl = self.exterior_smooth_reflectance(side, precise_abs_z(wo), fresnel);
                let [metal, specular] = self.mirror_weights(side, wo.z, f_refl);
                metal + specular
            };
            Some(BsdfSample {
                wi: side.orient(direction(wi)?),
                value,
                pdf,
                lobe,
                is_delta: true,
                eta: eta as f32,
            })
        }
    }

    #[inline(always)]
    fn propose_base(
        &self,
        side: Side,
        wo: Vec3,
        group: Group,
        u_dir: [f32; 2],
    ) -> Option<(Option<Vec3>, LobeKind)> {
        let (wi, lobe) = match group {
            Group::Diffuse => (cosine_sample(u_dir), LobeKind::Diffuse),
            Group::Metal(_) if self.smooth => return Some((None, LobeKind::Metallic)),
            Group::Metal(u) => {
                let (table, _) = self.conductor_energy.as_ref()?;
                let p_fuzz = self.bare_metal_fuzz_prob(side, wo);
                let w = if u < p_fuzz {
                    cosine_sample(u_dir)
                } else {
                    let u = remap(u - p_fuzz, 1.0 - p_fuzz);
                    let p = self.loss_probability(table.at(wo).loss);
                    if u < p {
                        table.sample_loss(u_dir)
                    } else {
                        reflect(wo, self.ggx.sample_visible(wo, u_dir))
                    }
                };
                (wi_z(w), LobeKind::Metallic)
            }
            Group::Dielectric(u)
                if !side.0
                    && self.has_opaque_exterior_blend()
                    && (self.transmission_weight == 0.0 || self.ior[0] == 1.0)
                    && self.opaque_exterior_energy.is_some() =>
            {
                let t = if self.ior[0] == 1.0 && self.transmits() {
                    0.5
                } else {
                    0.0
                };
                if u < t {
                    return Some((None, LobeKind::DielectricTransmission));
                }
                let (op_table, _) = self.opaque_exterior_energy.as_ref()?;
                let u_refl = remap(u - t, 1.0 - t);
                let p_fuzz = self.bare_dielectric_fuzz_prob(side, wo);
                let w = if u_refl < p_fuzz {
                    cosine_sample(u_dir)
                } else {
                    let u_refl = remap(u_refl - p_fuzz, 1.0 - p_fuzz);
                    let p = self.loss_probability(op_table.at(wo).loss);
                    if u_refl < p {
                        op_table.sample_loss(u_dir)
                    } else {
                        reflect(wo, self.ggx.sample_visible(wo, u_dir))
                    }
                };
                (wi_z(w), LobeKind::SpecularReflection)
            }
            Group::Dielectric(_) if self.smooth || self.ior[side.index()] == 1.0 => {
                let mu = precise_abs_z(wo);
                let f_abs = Interface::new(mu, side.eta(self.ior[side.index()])).reflectance;
                let f = if f_abs == 1.0 {
                    1.0
                } else {
                    self.exterior_smooth_reflectance(side, mu, f_abs)
                };
                let lobe = if u_dir[0] < self.transmission_probability(side, f) {
                    LobeKind::DielectricTransmission
                } else {
                    LobeKind::SpecularReflection
                };
                return Some((None, lobe));
            }
            Group::Dielectric(u) => self.sample_dielectric(side, wo, u, u_dir)?,
            Group::DielectricDeltaReflect
            | Group::DielectricDeltaTransmit
            | Group::DielectricTransmit(_)
            | Group::Coat(_)
            | Group::Fuzz(_)
            | Group::CoatSheet(_)
            | Group::SheetFuzz(_)
            | Group::InteriorFuzz => {
                unreachable!()
            }
        };
        Some((Some(wi), lobe))
    }

    fn select_base([diffuse, metal, dielectric]: [f32; 3], u: f32) -> Option<Group> {
        if u < diffuse {
            Some(Group::Diffuse)
        } else if metal > 0.0 && (u < diffuse + metal || dielectric == 0.0) {
            Some(Group::Metal(remap(u - diffuse, metal)))
        } else if dielectric > 0.0 {
            Some(Group::Dielectric(remap(u - (diffuse + metal), dielectric)))
        } else {
            None
        }
    }

    fn uses_thin_event_slots(&self) -> bool {
        self.thin
            .as_ref()
            .is_some_and(|o| o.thin_walled || o.transmission_continuous < 1.0)
    }

    fn slot_min_bins(&self, side: Side, slot: usize) -> u32 {
        match slot {
            0 | 2 | 3 | 7 | 10 => 1,
            1 if self.smooth => 1,
            1 => 4,
            4 if self.uses_thin_event_slots() => 4,
            4 if self.thin.is_none() && (self.smooth || self.ior[side.index()] == 1.0) => 1,
            4 => 16,
            5 => 2,
            6 if self.coat.as_ref().is_some_and(|c| c.smooth) => 1,
            6 => 2,
            8 | 9 => 64,
            _ => 1,
        }
    }

    fn region_weights(&self, side: Side, wo: Vec3) -> ([f64; 11], [bool; 11]) {
        let [mut diffuse, metal, mut dielectric] = self.mixture[side.index()];
        let mut dielectric_scale = 1.0_f64;
        if let Some(optics) = &self.thin
            && diffuse > 0.0
            && dielectric > 0.0
        {
            let r = self
                .thin_albedo(optics, side, wo)
                .to_array()
                .into_iter()
                .fold(0.0_f32, f32::max)
                .clamp(0.0, 1.0);
            diffuse *= (1.0 - r).max(0.01);
            if !self.transmits() {
                dielectric *= r.max(0.05);
            }
        } else if !side.0
            && dielectric > 0.0
            && self.has_opaque_exterior_blend()
            && self.opaque_exterior_ior == 1.0
            && !self.transmits()
        {
            dielectric_scale = f64::from(self.transmission_weight);
        }
        let exterior = self.has_exterior_layers(side) && self.has_layers();
        let coat = if exterior {
            self.coat.as_ref().map_or(0.0, |coat| coat.probability(wo))
        } else {
            0.0
        };
        let fuzz = if exterior {
            self.fuzz
                .as_ref()
                .map_or(0.0, |fuzz| fuzz.probability(fuzz.energy(wo.z)))
        } else {
            0.0
        };
        let coat_sheet = if exterior {
            self.coat_sheet_layer
                .as_ref()
                .zip(self.coat.as_deref())
                .map_or(0.0, |(layer, coat)| layer.probability(self, coat, wo))
        } else {
            0.0
        };
        let sheet_fuzz = if exterior {
            self.thin_sheet_fuzz
                .as_ref()
                .zip(self.fuzz.as_deref())
                .map_or(0.0, |(layer, fuzz)| layer.probability(self, fuzz, wo))
        } else {
            0.0
        };
        let interior_fuzz = if side.0 && !self.is_thin_walled() {
            self.interior_fuzz
                .as_ref()
                .map_or(0.0, |layer| layer.probability(wo))
        } else {
            0.0
        };
        let under_fuzz = 1.0 - f64::from(fuzz);
        let non_sheet_fuzz = under_fuzz * (1.0 - f64::from(sheet_fuzz));
        let non_coat = non_sheet_fuzz * (1.0 - f64::from(coat));
        let non_interior_fuzz = 1.0 - f64::from(interior_fuzz);
        let base = non_coat * (1.0 - f64::from(coat_sheet)) * non_interior_fuzz;
        let w_diff = f64::from(diffuse) * base;
        let w_metal = f64::from(metal) * base;
        let w_diel = f64::from(dielectric) * dielectric_scale * base;
        let w_coat = f64::from(coat) * non_sheet_fuzz;
        let w_fuzz = f64::from(fuzz);
        let w_cs = f64::from(coat_sheet) * non_coat;
        let w_sf = f64::from(sheet_fuzz) * under_fuzz;
        let w_if = f64::from(interior_fuzz);

        let mut weights = [
            w_diff, w_metal, 0.0, 0.0, 0.0, 0.0, w_coat, w_fuzz, w_cs, w_sf, w_if,
        ];
        let mut active = [
            w_diff > 0.0,
            w_metal > 0.0,
            false,
            false,
            false,
            false,
            w_coat > 0.0,
            w_fuzz > 0.0,
            w_cs > 0.0,
            w_sf > 0.0,
            w_if > 0.0,
        ];
        if w_diel > 0.0 {
            if let Some(optics) = &self.thin
                && (optics.thin_walled || optics.transmission_continuous < 1.0)
            {
                let (ev_w, ev_active) = self.thin_event_weights(optics, side, wo);
                let ev_sum: f64 = ev_w.iter().sum();
                let ev_count = ev_active.into_iter().filter(|&a| a).count();
                for k in 0..4 {
                    if ev_active[k] {
                        active[2 + k] = true;
                        weights[2 + k] = if ev_sum > 0.0 {
                            w_diel * (ev_w[k] / ev_sum)
                        } else if ev_count > 0 {
                            w_diel / ev_count as f64
                        } else {
                            0.0
                        };
                    }
                }
            } else {
                active[4] = true;
                weights[4] = w_diel;
            }
        }
        (weights, active)
    }

    fn sampling_probabilities(&self, side: Side, wo: Vec3) -> [f32; 11] {
        let (weights, active) = self.region_weights(side, wo);
        let min_bins = std::array::from_fn(|i| {
            if active[i] {
                self.slot_min_bins(side, i)
            } else {
                0
            }
        });
        quantize_probabilities(weights, min_bins, 1 << 23)
    }

    fn flat_mix_probabilities(
        &self,
        mix: &BareMix,
        side: Side,
        wo: Vec3,
    ) -> ([f32; 11], [f32; 11]) {
        let cov = self.sampling_probabilities(side, wo);
        let bare = mix.bare.sampling_probabilities(side, wo);
        let w_cov = f64::from(mix.weight);
        let w_bare = 1.0 - w_cov;
        let mut weights = [0.0_f64; 22];
        let mut min_bins = [0_u32; 22];
        for i in 0..11 {
            if cov[i] > 0.0 {
                weights[i] = w_cov * f64::from(cov[i]);
                min_bins[i] = self.slot_min_bins(side, i);
            }
            if bare[i] > 0.0 {
                weights[11 + i] = w_bare * f64::from(bare[i]);
                min_bins[11 + i] = mix.bare.slot_min_bins(side, i);
            }
        }
        let flat = quantize_probabilities(weights, min_bins, 1 << 24);
        (
            std::array::from_fn(|i| flat[i]),
            std::array::from_fn(|i| flat[11 + i]),
        )
    }

    fn group_for_slot(slot: usize, u_remapped: f32) -> Group {
        match slot {
            0 => Group::Diffuse,
            1 => Group::Metal(u_remapped),
            2 => Group::DielectricDeltaReflect,
            3 => Group::DielectricDeltaTransmit,
            4 => Group::Dielectric(u_remapped),
            5 => Group::DielectricTransmit(u_remapped),
            6 => Group::Coat(u_remapped),
            7 => Group::Fuzz(u_remapped),
            8 => Group::CoatSheet(u_remapped),
            9 => Group::SheetFuzz(u_remapped),
            _ => Group::InteriorFuzz,
        }
    }

    fn select_flat(cov_p: [f32; 11], bare_p: [f32; 11], u: f32) -> Option<(bool, Group)> {
        let mut edge = 0.0_f32;
        let mut last_active = None;
        for k in 0..22 {
            let p = if k < 11 { cov_p[k] } else { bare_p[k - 11] };
            if p <= 0.0 {
                continue;
            }
            let next = edge + p;
            last_active = Some((k, edge, p));
            if u < next {
                return Some((k < 11, Self::group_for_slot(k % 11, remap(u - edge, p))));
            }
            edge = next;
        }
        let (k, edge, p) = last_active?;
        Some((k < 11, Self::group_for_slot(k % 11, remap(u - edge, p))))
    }

    fn select(probs: [f32; 11], u: f32) -> Option<Group> {
        let mut edge = 0.0_f32;
        let mut last_active = None;
        for (k, p) in probs.into_iter().enumerate() {
            if p <= 0.0 {
                continue;
            }
            let next = edge + p;
            last_active = Some((k, edge, p));
            if u < next {
                return Some(Self::group_for_slot(k, remap(u - edge, p)));
            }
            edge = next;
        }
        let (k, edge, p) = last_active?;
        Some(Self::group_for_slot(k, remap(u - edge, p)))
    }

    fn sample_dielectric(
        &self,
        side: Side,
        wo: Vec3,
        u: f32,
        u_dir: [f32; 2],
    ) -> Option<(Vec3, LobeKind)> {
        let energy = self.dielectric_energy.as_ref()?;
        let p_fuzz = self.bare_dielectric_fuzz_prob(side, wo);
        if u < p_fuzz {
            return Some((cosine_sample(u_dir), LobeKind::SpecularReflection));
        }
        let u = remap(u - p_fuzz, 1.0 - p_fuzz);
        let p = self.loss_probability(energy.sides[side.index()].at(wo).loss);
        if u < p {
            return Some(if u < p * self.dielectric_loss_transmission(energy, side) {
                (
                    -energy.sides[1 - side.index()].sample_loss(u_dir),
                    LobeKind::DielectricTransmission,
                )
            } else {
                (
                    energy.sides[side.index()].sample_loss(u_dir),
                    LobeKind::SpecularReflection,
                )
            });
        }
        let (h, cos) = self.ggx.sample_visible_with_cosine(wo, u_dir);
        let eta = side.eta(self.ior[side.index()]);
        let interface = Interface::new(cos, eta);
        if remap(u - p, 1.0 - p) < self.transmission_probability(side, interface.reflectance) {
            let wi = interface.refract(wo, h, eta);
            Some((flip_z(wi_z(wi)), LobeKind::DielectricTransmission))
        } else {
            Some((wi_z(reflect(wo, h)), LobeKind::SpecularReflection))
        }
    }

    fn mirror_weights(&self, side: Side, cosine: f32, reflectance: f32) -> [Rgb; 2] {
        [
            conductor_fresnel(self.metal, self.specular, cosine) * self.metal_weight,
            scale_color(
                self.dielectric_tint(side),
                positive_product(self.reflection_weight[side.index()], reflectance),
            ),
        ]
    }

    pub(crate) fn polar_specular_directions(
        &self,
        incident: Vec3,
        axis: Vec3,
        mut visit: impl FnMut(Vec3),
    ) {
        let side = Side::new(incident);
        let incident = side.orient(incident).as_dvec3().normalize();
        let eta = side.eta(self.ior[side.index()]);
        let dielectric = !self.smooth && eta != 1.0 && self.dielectric_energy.is_some();
        let reflection = self.conductor_energy.is_some()
            || dielectric
            || (!side.0 && self.opaque_exterior_energy.is_some())
            || self
                .thin
                .as_ref()
                .is_some_and(|o| o.reflection_continuous > 0.0 || o.metal.is_some());
        let transmission = self.transmits()
            && (dielectric
                || self
                    .thin
                    .as_ref()
                    .is_some_and(|o| o.transmission_continuous > 0.0));
        let sheet = self.thin.as_ref().filter(|o| o.thin_walled);
        let coat = self
            .coat
            .as_ref()
            .filter(|coat| self.has_exterior_layers(side) && !coat.smooth && coat.eta != 1.0);
        if !reflection && !transmission && coat.is_none() {
            return;
        }
        // A GGX peak has width proportional to alpha in half-vector space.
        // Mapping these tilts through Snell's law adapts the outgoing spacing
        // to the IOR and to the changing width near the critical angle.
        let offsets = [
            0.125, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 8.0, 16.0, 32.0, 64.0,
        ];
        let alpha = f64::from(self.ggx.plane_alpha(axis));
        for offset in std::iter::once(0.0).chain(offsets.into_iter().flat_map(|x| [x, -x])) {
            if let Some(coat) = coat {
                let half = DVec3::new(offset * f64::from(coat.ggx.plane_alpha(axis)), 0.0, 1.0)
                    .normalize();
                let reflected = 2.0 * incident.dot(half) * half - incident;
                if incident.dot(half) > 0.0 && reflected.z >= 1e-7 {
                    visit(side.orient(reflected.as_vec3()));
                }
            }
            let half = DVec3::new(offset * alpha, 0.0, 1.0).normalize();
            let cosine = incident.dot(half).clamp(0.0, 1.0);
            if cosine <= 0.0 {
                continue;
            }
            let reflected = 2.0 * cosine * half - incident;
            if reflection && reflected.z >= 1e-7 {
                visit(side.orient(reflected.as_vec3()));
            }
            if transmission {
                if let Some(sheet) = sheet {
                    let h = DVec3::new(
                        offset * f64::from(sheet.transmission_ggx.plane_alpha(axis)),
                        0.0,
                        1.0,
                    )
                    .normalize();
                    let reflected = 2.0 * incident.dot(h) * h - incident;
                    if reflected.z >= 1e-7 {
                        visit(side.orient(flip_z(reflected.as_vec3())));
                    }
                    continue;
                }
                // Project onto the in-plane tangent directly. Recovering sine
                // from 1 - cosine² loses small tilts that low IORs amplify.
                let tangent = DVec3::new(half.z, 0.0, -half.x);
                let sin_t = -incident.dot(tangent) / eta;
                let sin_t_squared = sin_t * sin_t;
                if sin_t_squared < 1.0 {
                    let cos_t = (1.0 - sin_t_squared).sqrt();
                    let refracted = sin_t * tangent - cos_t * half;
                    if refracted.z <= -1e-7 {
                        visit(side.orient(refracted.as_vec3()));
                    }
                }
            }
        }
    }

    fn delta_values(&self, side: Side, wo: Vec3, wi: Vec3, f: f32, scale: f32) -> LobeValues {
        let mut values = self.delta_values_unfuzzed(side, wo, wi, f, scale);
        if self.fuzz.is_some() {
            values = values.scaled(self.fuzz_attenuation(side, wo, wi));
        }
        values
    }

    fn delta_values_unfuzzed(
        &self,
        side: Side,
        wo: Vec3,
        wi: Vec3,
        f: f32,
        scale: f32,
    ) -> LobeValues {
        let mut values = LobeValues::default();
        if self.has_smooth_coated_sheet_deltas()
            && let (Some(optics), Some(coat)) = (&self.thin, &self.coat)
        {
            let (r_spec, r_metal, t_sheet) = self.smooth_sheet_deltas(optics, side, wo);
            let r_s = unit(r_spec + r_metal).to_array();
            let t_s = unit(t_sheet).to_array();
            let f_coat = Interface::new(precise_abs_z(wo), coat.eta).reflectance;
            let t_leg = coat.leg_transmission(wo);
            let t_two = multiply_color(t_leg, t_leg).to_array();
            let a_leg = coat.leg_absorption(wo);
            let a_two = multiply_color(a_leg, a_leg).to_array();
            let (r_cov, t_cov) = if f_coat >= 1.0 {
                (Rgb::ZERO, Rgb::ZERO)
            } else {
                let mut rc = [0.0_f32; 3];
                let mut tc = [0.0_f32; 3];
                for ch in 0..3 {
                    let rs = f64::from(r_s[ch]);
                    let ts = f64::from(t_s[ch]);
                    let c = f64::from(f_coat) * f64::from(a_two[ch]);
                    let ep = (rs + ts).clamp(0.0, 1.0);
                    let em = (rs - ts).clamp(-1.0, 1.0);
                    let term_plus = ep / (1.0 - c * ep).max(1e-12);
                    let term_minus = em / (1.0 - c * em).max(1e-12);
                    let tt = f64::from(t_two[ch]);
                    rc[ch] = positive_float(0.5 * tt * (term_plus + term_minus));
                    tc[ch] = positive_float(0.5 * tt * (term_plus - term_minus));
                }
                (Rgb::from_array(rc), Rgb::from_array(tc))
            };
            if wi.z > 0.0 {
                values.coat = Rgb::from_array([coat.mirror(wo); 3]);
                values.specular = scale_color(r_spec, 1.0 - coat.weight);
                values.metallic = scale_color(r_metal, 1.0 - coat.weight);
                let r_cov_w = scale_color(multiply_color(r_cov, coat.darkening[0]), coat.weight);
                let spec_arr = r_spec.to_array();
                let met_arr = r_metal.to_array();
                let cov_arr = r_cov_w.to_array();
                let mut add_spec = [0.0_f32; 3];
                let mut add_met = [0.0_f32; 3];
                let mut add_coat = [0.0_f32; 3];
                for ch in 0..3 {
                    let denom = spec_arr[ch] + met_arr[ch];
                    if denom > 0.0 {
                        add_spec[ch] = cov_arr[ch] * (spec_arr[ch] / denom);
                        add_met[ch] = cov_arr[ch] * (met_arr[ch] / denom);
                    } else {
                        add_coat[ch] = cov_arr[ch];
                    }
                }
                values.specular += Rgb::from_array(add_spec);
                values.metallic += Rgb::from_array(add_met);
                values.coat += Rgb::from_array(add_coat);
            } else {
                values.transmission =
                    scale_color(t_sheet, 1.0 - coat.weight) + scale_color(t_cov, coat.weight);
            }
            return values;
        }
        if wi.z > 0.0 {
            if self.thin.is_none() && self.smooth {
                let f_refl = self.exterior_smooth_reflectance(side, precise_abs_z(wo), f);
                [values.metallic, values.specular] = self.mirror_weights(side, wo.z, f_refl);
                if self.has_layers() && self.metal_weight > 0.0 {
                    let support = conductor_fresnel(self.metal, self.specular, wo.z);
                    values.metallic = preserve_positive_channels(values.metallic, support);
                }
            }
            if self.has_exterior_layers(side)
                && let Some(coat) = self.coat.as_ref().filter(|coat| coat.smooth)
            {
                values.coat = Rgb::from_array([coat.mirror(wo); 3]);
            }
        } else if self.thin.is_none() {
            values.transmission = self.transmitted_value(1.0 - f, scale);
        }
        if let Some(optics) = &self.thin {
            let mu = precise_abs_z(wo);
            let (r, _) = self.thin_coefficients(optics, side, mu);
            if wi.z > 0.0 {
                values.specular = r * (1.0 - optics.reflection_continuous);
                if self.smooth && self.metal_weight > 0.0 {
                    values.metallic =
                        optics.metal_fresnel(mu, self.metal, self.specular) * self.metal_weight;
                }
            } else {
                values.transmission =
                    scale_color(self.thin_delta_transmission(optics, side, wo, wi), scale);
            }
        }
        if let Some(coat) = &self.coat {
            let attenuation = self.coat_attenuation(coat, side, wo, wi);
            values.metallic = multiply_color(values.metallic, attenuation);
            values.specular = multiply_color(values.specular, attenuation);
            values.transmission = multiply_color(values.transmission, attenuation);
        }
        values
    }

    pub(crate) fn ideal_events(&self, wo: Vec3) -> Vec<crate::diagnostics::DeltaEvent> {
        let mut covered = self.ideal_region(wo);
        if let Some(mix) = &self.bare_mix {
            for event in &mut covered {
                event.weight = scale_color(event.weight, mix.weight);
            }
            for mut event in mix.bare.ideal_region(wo) {
                event.weight = scale_color(event.weight, 1.0 - mix.weight);
                if let Some(existing) = covered.iter_mut().find(|existing| {
                    existing.direction == event.direction && existing.lobe == event.lobe
                }) {
                    existing.weight += event.weight;
                } else {
                    covered.push(event);
                }
            }
        }
        covered
    }

    fn ideal_region(&self, wo: Vec3) -> Vec<crate::diagnostics::DeltaEvent> {
        use crate::diagnostics::DeltaEvent;

        let mut events = Vec::new();
        let Some(wo) = direction(wo) else {
            return events;
        };
        let side = Side::new(wo);
        let wo = side.orient(wo);
        let eta = side.eta(self.ior[side.index()]);
        let interface = Interface::new(precise_abs_z(wo), eta);
        if self.smooth
            || self
                .thin
                .as_ref()
                .is_some_and(|o| o.reflection_continuous < 1.0)
            || (self.has_exterior_layers(side)
                && self.coat.as_ref().is_some_and(|coat| coat.smooth))
        {
            let reflected = reflect(wo, Vec3::Z);
            let values = self.delta_values(side, wo, reflected, interface.reflectance, 1.0);
            if let Some(reflected) = direction(reflected) {
                for lobe in [
                    LobeKind::Metallic,
                    LobeKind::SpecularReflection,
                    LobeKind::Coat,
                ] {
                    let weight = values.get(lobe);
                    if weight != Rgb::ZERO {
                        events.push(DeltaEvent {
                            direction: side.orient(reflected),
                            lobe,
                            weight,
                        });
                    }
                }
            }
        }
        let delta_transmission = self.thin.as_ref().map_or(self.smooth || eta == 1.0, |o| {
            o.transmission_continuous < 1.0
        });
        if delta_transmission
            && self.transmits()
            && (self.is_thin_walled() || interface.reflectance < 1.0)
        {
            let refracted = if self.is_thin_walled() {
                -wo
            } else {
                interface.refract(wo, Vec3::Z, eta)
            };
            let weight = self
                .delta_values(side, wo, refracted, interface.reflectance, 1.0)
                .transmission;
            if weight != Rgb::ZERO
                && let Some(refracted) = direction(refracted)
            {
                events.push(DeltaEvent {
                    direction: side.orient(refracted),
                    lobe: LobeKind::DielectricTransmission,
                    weight,
                });
            }
        }
        events
    }

    #[inline]
    fn delta_geometry(
        &self,
        side: Side,
        wo: Vec3,
        lobe: LobeKind,
        [metal, dielectric, coat]: [f32; 3],
    ) -> (Vec3, f32, f64, f32) {
        let eta = side.eta(self.ior[side.index()]);
        let mu = precise_abs_z(wo);
        let interface = Interface::new(mu, eta);
        let t = if !side.0 && self.ior[0] == 1.0 && self.opaque_exterior_energy.is_some() {
            if self.transmits() { 0.5 } else { 0.0 }
        } else {
            let f_sel = if interface.reflectance == 1.0 {
                1.0
            } else {
                self.exterior_smooth_reflectance(side, mu, interface.reflectance)
            };
            self.transmission_probability(side, f_sel)
        };
        let (wi, pdf, eta) = if lobe == LobeKind::DielectricTransmission {
            (interface.refract(wo, Vec3::Z, eta), dielectric * t, eta)
        } else {
            // All smooth reflections use the same normal and direction.
            let base_mass = if self.smooth {
                metal + dielectric * (1.0 - t)
            } else {
                0.0
            };
            (reflect(wo, Vec3::Z), base_mass + coat, 1.0)
        };
        (wi, pdf, eta, interface.reflectance)
    }

    fn delta(
        &self,
        side: Side,
        wo: Vec3,
        lobe: LobeKind,
        mode: TransportMode,
        [_, metal, rd, td, diel_base, _, coat, _, _, _, _]: [f32; 11],
    ) -> Option<(BsdfSample, LobeValues)> {
        let coat = if self.coat.as_ref().is_some_and(|coat| coat.smooth) {
            coat
        } else {
            0.0
        };
        let (wi, pdf, eta, fresnel) = if let Some(optics) = &self.thin {
            let eta = self.thin_eta(optics, side);
            let interface = Interface::new(precise_abs_z(wo), eta);
            if lobe == LobeKind::DielectricTransmission {
                let (wi, eta) = if optics.thin_walled {
                    (-wo, 1.0)
                } else {
                    (interface.refract(wo, Vec3::Z, eta), eta)
                };
                (wi, td, eta, interface.reflectance)
            } else {
                (
                    reflect(wo, Vec3::Z),
                    if self.smooth { metal } else { 0.0 } + rd + coat,
                    1.0,
                    interface.reflectance,
                )
            }
        } else {
            self.delta_geometry(side, wo, lobe, [metal, diel_base, coat])
        };
        let values = self.delta_values(side, wo, wi, fresnel, transmission_scale(mode, eta));
        Some((
            BsdfSample {
                wi: side.orient(direction(wi)?),
                value: values.total(),
                pdf,
                lobe,
                is_delta: true,
                eta: eta as f32,
            },
            values,
        ))
    }
}

impl TryFrom<OpenPbrParams> for OpenPbrBsdf {
    type Error = InvalidMaterial;

    fn try_from(params: OpenPbrParams) -> Result<Self, Self::Error> {
        Self::new(&params)
    }
}

enum Group {
    Diffuse,
    Metal(f32),
    DielectricDeltaReflect,
    DielectricDeltaTransmit,
    Dielectric(f32),
    DielectricTransmit(f32),
    Coat(f32),
    Fuzz(f32),
    CoatSheet(f32),
    SheetFuzz(f32),
    InteriorFuzz,
}

#[derive(Clone, Copy)]
struct Side(bool);

impl Side {
    fn new(wo: Vec3) -> Self {
        Self(wo.z < 0.0)
    }

    fn index(self) -> usize {
        usize::from(self.0)
    }

    fn orient(self, w: Vec3) -> Vec3 {
        if self.0 { -w } else { w }
    }

    fn indices(self, interior: f64) -> [f64; 2] {
        if self.0 {
            [interior, 1.0]
        } else {
            [1.0, interior]
        }
    }

    fn eta(self, interior: f64) -> f64 {
        let [incident, transmitted] = self.indices(interior);
        transmitted / incident
    }
}

fn modulated_ior(nominal: f64, specular_weight: f32) -> f64 {
    if specular_weight == 1.0 {
        let clamped = nominal.clamp(5e-9, 2e8);
        return if (clamped - 1.0).abs() <= 1e-7 {
            1.0
        } else {
            clamped
        };
    }
    // The signed square root of F0 preserves the order of the indices.
    let root = ((nominal - 1.0) / (nominal + 1.0) * f64::from(specular_weight).sqrt())
        .clamp(-1.0 + 1e-8, 1.0 - 1e-8);
    let effective = (1.0 + root) / (1.0 - root);
    if (effective - 1.0).abs() <= 1e-7 {
        1.0
    } else {
        effective
    }
}

fn absolute_substrate_ior(params: &OpenPbrParams) -> f64 {
    modulated_ior(f64::from(params.specular_ior), params.specular_weight)
}

fn coated_opaque_ior(params: &OpenPbrParams) -> f64 {
    let nominal = f64::from(params.specular_ior);
    if params.coat_weight > 0.0 {
        let ratio = nominal / f64::from(params.coat_ior);
        let covered = ratio.max(ratio.recip());
        modulated_ior(
            nominal + f64::from(params.coat_weight) * (covered - nominal),
            params.specular_weight,
        )
    } else {
        absolute_substrate_ior(params)
    }
}

fn effective_base_ior(params: &OpenPbrParams) -> [f64; 2] {
    [absolute_substrate_ior(params); 2]
}

fn coated_roughness(params: &OpenPbrParams) -> f32 {
    let base = params.specular_roughness;
    if params.coat_weight == 0.0 {
        return base;
    }
    let broad = (base.powi(4) + 2.0 * params.coat_roughness.powi(4))
        .min(1.0)
        .sqrt()
        .sqrt();
    base + (broad - base) * params.coat_weight
}

fn wi_z(w: Vec3) -> Vec3 {
    Vec3::new(w.x, w.y, w.z.abs())
}

fn flip_z(w: Vec3) -> Vec3 {
    Vec3::new(w.x, w.y, -w.z)
}

#[derive(Debug, Clone)]
struct ElevationCdf {
    edges: Box<[f64]>,
    cdf: Box<[f64]>,
    pdf_scale: Box<[f64]>,
}

impl ElevationCdf {
    fn cone(mu_min: f64) -> Self {
        let mu_min = mu_min.clamp(0.0, 1.0_f64.next_down());
        let sin2 = (1.0 - mu_min) * (1.0 + mu_min);
        Self {
            edges: Box::new([mu_min, 1.0]),
            cdf: Box::new([0.0, 1.0]),
            pdf_scale: Box::new([(std::f64::consts::PI * sin2).recip()]),
        }
    }

    fn from_knots(
        raw_knots: &[f64],
        mu_lo: f64,
        defensive_fraction: f64,
        eval_weight: impl Fn(f64) -> f64,
    ) -> Option<Self> {
        let mu_lo = mu_lo.clamp(0.0, 1.0_f64.next_down());
        let mut edges = Vec::with_capacity(raw_knots.len() + 2);
        edges.push(mu_lo);
        for &mu in raw_knots {
            if mu > mu_lo && mu < 1.0 {
                edges.push(mu);
            }
        }
        edges.push(1.0);
        edges.sort_unstable_by(f64::total_cmp);
        edges.dedup_by(|a, b| (*b - *a).abs() <= 1e-15);
        if *edges.last()? < 1.0 {
            edges.push(1.0);
        }
        let num_bins = edges.len().checked_sub(1)?;
        if num_bins == 0 {
            return None;
        }
        let mut signals = Vec::with_capacity(num_bins);
        let mut d_mu2s = Vec::with_capacity(num_bins);
        let mut total_signal = 0.0_f64;
        let mut total_d_mu2 = 0.0_f64;
        for pair in edges.windows(2) {
            let [a, b] = [pair[0], pair[1]];
            let s2_a = (1.0 - a) * (1.0 + a);
            let s2_b = (1.0 - b) * (1.0 + b);
            let d_mu2 = (s2_a - s2_b).max(0.0);
            let mut avg = 0.0_f64;
            for frac in [0.25_f64, 0.75] {
                let sin2 = (s2_a - frac * d_mu2).clamp(0.0, 1.0);
                let mu = (1.0 - sin2).max(0.0).sqrt().clamp(1e-7, 1.0);
                avg += 0.5 * eval_weight(mu).max(0.0);
            }
            let sig = d_mu2 * avg;
            signals.push(sig);
            d_mu2s.push(d_mu2);
            total_signal += sig;
            total_d_mu2 += d_mu2;
        }
        if total_d_mu2 <= 0.0 {
            return None;
        }
        let def = defensive_fraction.clamp(0.0, 1.0);
        let mut cdf = Vec::with_capacity(num_bins + 1);
        let mut pdf_scale = Vec::with_capacity(num_bins);
        cdf.push(0.0);
        let mut accum = 0.0_f64;
        for (sig, d_mu2) in signals.into_iter().zip(d_mu2s) {
            let prob = if total_signal > 0.0 {
                (1.0 - def) * (sig / total_signal) + def * (d_mu2 / total_d_mu2)
            } else {
                d_mu2 / total_d_mu2
            };
            accum += prob;
            cdf.push(accum);
            let scale = if d_mu2 > 0.0 {
                prob / (std::f64::consts::PI * d_mu2)
            } else {
                0.0
            };
            pdf_scale.push(scale);
        }
        if let Some(last) = cdf.last_mut() {
            *last = 1.0;
        }
        Some(Self {
            edges: edges.into_boxed_slice(),
            cdf: cdf.into_boxed_slice(),
            pdf_scale: pdf_scale.into_boxed_slice(),
        })
    }

    fn sample_with_weight(&self, [u, v]: [f32; 2]) -> (Vec3, f64) {
        let target = f64::from(u);
        let upper = self
            .cdf
            .partition_point(|&c| c <= target)
            .clamp(1, self.pdf_scale.len());
        let idx = upper - 1;
        let lo_cdf = self.cdf[idx];
        let span = (self.cdf[upper] - lo_cdf).max(f64::MIN_POSITIVE);
        let t = ((target - lo_cdf) / span).clamp(0.0, 1.0);
        let a = self.edges[idx];
        let b = self.edges[upper];
        let s2_a = (1.0 - a) * (1.0 + a);
        let s2_b = (1.0 - b) * (1.0 + b);
        let sin2 = (s2_a - t * (s2_a - s2_b)).clamp(0.0, 1.0);
        let (mu, radius) = if sin2 > 1.0 - 1e-12 {
            let mu = (1.0 - sin2).max(0.0).sqrt().max(1e-6);
            (mu, (1.0 - mu * mu).sqrt())
        } else {
            ((1.0 - sin2).max(0.0).sqrt(), sin2.sqrt())
        };
        let (sin_phi, cos_phi) = (std::f64::consts::TAU * f64::from(v)).sin_cos();
        let mut wi = DVec3::new(radius * cos_phi, radius * sin_phi, mu).as_vec3();
        if self.edges[0] > 0.0 {
            let ok = |w: Vec3| direction(w).is_some_and(|n| precise_abs_z(n) > self.edges[0]);
            if !ok(wi) {
                let mut cand = wi;
                for _ in 0..8 {
                    cand = if cand.z < 1.0 {
                        let next_z = cand.z.next_up().min(1.0);
                        let r_xy = cand.x.hypot(cand.y);
                        let next_r = ((1.0 - f64::from(next_z)) * (1.0 + f64::from(next_z)))
                            .max(0.0)
                            .sqrt() as f32;
                        if r_xy > 0.0 && next_r > 0.0 {
                            let scale = next_r / r_xy;
                            Vec3::new(cand.x * scale, cand.y * scale, next_z)
                        } else {
                            Vec3::Z
                        }
                    } else {
                        let shrink = 1.0 - 4.0 * f32::EPSILON;
                        Vec3::new(cand.x * shrink, cand.y * shrink, cand.z)
                    };
                    if ok(cand) {
                        break;
                    }
                }
                wi = if ok(cand) { cand } else { Vec3::Z };
            }
        }
        let weight = if self.pdf_scale[idx] > 0.0 {
            (std::f64::consts::PI * self.pdf_scale[idx]).recip()
        } else {
            0.0
        };
        (wi, weight)
    }

    fn sample(&self, u_dir: [f32; 2]) -> Vec3 {
        self.sample_with_weight(u_dir).0
    }

    fn pdf(&self, wi: Vec3) -> f32 {
        let mu = precise_abs_z(wi);
        if self.edges[0] > 0.0 && mu <= self.edges[0] {
            return 0.0;
        }
        let idx = self
            .edges
            .partition_point(|&e| e < mu)
            .saturating_sub(1)
            .min(self.pdf_scale.len() - 1);
        (mu * self.pdf_scale[idx]) as f32
    }
}

// The sampler supplies a 24-bit uniform. Store interval widths on an exact
// power-of-two grid so branch boundaries and reported probabilities agree,
// while preserving exact proportionality when slots exceed their floor.
fn quantize_probabilities<const N: usize>(
    weights: [f64; N],
    min_bins: [u32; N],
    total_bins: u32,
) -> [f32; N] {
    let sum = weights.iter().sum::<f64>();
    let active_count = min_bins.into_iter().filter(|&b| b > 0).count();
    let mut bins = [0_u32; N];
    if active_count == 0 {
        return [0.0; N];
    }
    let scale = f64::from(total_bins);
    for i in 0..N {
        if min_bins[i] == 0 {
            continue;
        }
        let target = if sum > 0.0 {
            (scale * (weights[i] / sum)).round() as u32
        } else {
            total_bins / active_count as u32
        };
        bins[i] = target.max(min_bins[i]);
    }
    let mut current: i64 = bins.iter().map(|&b| i64::from(b)).sum();
    let goal = i64::from(total_bins);
    while current > goal {
        let excess_amt = (current - goal) as u32;
        let best = (0..N)
            .filter(|&i| bins[i] > min_bins[i])
            .max_by_key(|&i| bins[i] - min_bins[i]);
        let Some(idx) = best else {
            break;
        };
        let take = excess_amt.min(bins[idx] - min_bins[idx]);
        bins[idx] -= take;
        current -= i64::from(take);
    }
    while current < goal {
        let need = (goal - current) as u32;
        let best = (0..N).filter(|&i| min_bins[i] > 0).max_by_key(|&i| bins[i]);
        let Some(idx) = best else {
            break;
        };
        bins[idx] += need;
        current += i64::from(need);
    }
    bins.map(|b| b as f32 / total_bins as f32)
}

fn group_probabilities<const N: usize>(weights: [f64; N], active: [bool; N]) -> [f32; N] {
    quantize_probabilities(weights, active.map(u32::from), 1 << 24)
}

const MAX_REMAPPED_UNIFORM: f32 = 1.0_f32.next_down();

fn remap(offset: f32, width: f32) -> f32 {
    (offset / width).clamp(0.0, MAX_REMAPPED_UNIFORM)
}

fn direction(w: Vec3) -> Option<Vec3> {
    let length = w.length_squared();
    if (length - 1.0).abs() <= 1e-4 && w.z.abs() >= 1e-7 {
        Some(w / length.sqrt())
    } else {
        None
    }
}

#[inline]
fn sample_input(wo: Vec3, u_lobe: f32, u_dir: [f32; 2]) -> Option<(Side, Vec3)> {
    let wo = direction(wo)?;
    if ![u_lobe, u_dir[0], u_dir[1]]
        .into_iter()
        .all(|u| (0.0..1.0).contains(&u))
    {
        return None;
    }
    let side = Side::new(wo);
    Some((side, side.orient(wo)))
}

fn directions(wo: Vec3, wi: Vec3) -> Option<(Side, Vec3, Vec3)> {
    let wo = direction(wo)?;
    let side = Side::new(wo);
    Some((side, side.orient(wo), side.orient(direction(wi)?)))
}

fn precise_luminance(color: Rgb) -> f64 {
    let [r, g, b] = color.to_array().map(f64::from);
    0.2126 * r + 0.7152 * g + 0.0722 * b
}

pub(crate) fn positive_float(value: f64) -> f32 {
    if value > 0.0 {
        (value as f32).max(f32::from_bits(1))
    } else {
        0.0
    }
}

// Preserve a positive support bit when rounding a product to the public
// f32 format would otherwise erase it. Ordinary products use f32 unchanged.
pub(crate) fn positive_product(a: f32, b: f32) -> f32 {
    let value = a * b;
    if value == 0.0 && a > 0.0 && b > 0.0 {
        f32::from_bits(1)
    } else {
        value
    }
}

fn multiply_color(color: Rgb, attenuation: Rgb) -> Rgb {
    let [r, g, b] = color.to_array();
    let [ar, ag, ab] = attenuation.to_array();
    Rgb::from_array([
        positive_product(r, ar),
        positive_product(g, ag),
        positive_product(b, ab),
    ])
}

pub(crate) fn scale_color(color: Rgb, scale: f32) -> Rgb {
    let value = color * scale;
    if scale > 0.0 && value.to_array().contains(&0.0) {
        preserve_positive_channels(value, color)
    } else {
        value
    }
}

fn preserve_positive_channels(value: Rgb, support: Rgb) -> Rgb {
    let mut channels = value.to_array();
    for (channel, source) in channels.iter_mut().zip(support.to_array()) {
        if *channel == 0.0 && source > 0.0 {
            *channel = f32::from_bits(1);
        }
    }
    Rgb::from_array(channels)
}

fn divide_color(numerator: Rgb, denominator: Rgb) -> Rgb {
    let numerator = numerator.to_array();
    Rgb::from_array(std::array::from_fn(|c| {
        let d = denominator.to_array()[c];
        if d > 0.0 { numerator[c] / d } else { 0.0 }
    }))
}

fn transmission_scale(mode: TransportMode, eta: f64) -> f32 {
    match mode {
        TransportMode::Radiance => (eta * eta).recip() as f32,
        TransportMode::Importance => 1.0,
    }
}

#[derive(Debug, Clone)]
struct MetalFuzzLayer {
    cosines: Box<[f32]>,
    azimuths: Box<[f32]>,
    deficit: Box<[Rgb]>,
    mean: Rgb,
}

impl MetalFuzzLayer {
    #[allow(clippy::too_many_arguments)]
    fn new(
        ggx: Ggx,
        table: &AlbedoTable,
        metal: Rgb,
        specular: Rgb,
        metal_weight: f32,
        return_factor: Rgb,
        fuzz: &Fuzz,
        multiscatter: bool,
    ) -> Self {
        let anisotropic = ggx.is_anisotropic();
        let quadrant = std::f32::consts::FRAC_PI_2;
        let elev_count = if anisotropic { 16 } else { 32 };
        let cosines: Box<[f32]> = (0..=elev_count)
            .map(|i| (i as f32 / elev_count as f32).powi(2).max(1e-7))
            .collect();
        let azimuths: Box<[f32]> = if anisotropic {
            (0..=4).map(|i| quadrant * i as f32 / 4.0).collect()
        } else {
            vec![0.0].into_boxed_slice()
        };
        let columns = azimuths.len();
        let axes: Vec<(f32, f32)> = azimuths.iter().map(|phi| phi.sin_cos()).collect();
        let disk_count = if anisotropic { 128 } else { 256 };
        let disks = &visible_disks()[..disk_count];
        let survivals: Vec<f32> = cosines.iter().map(|&mu| 1.0 - fuzz.energy(mu)).collect();
        let survival_lut = std::array::from_fn::<f32, 257, _>(|i| {
            let t = i as f32 / 256.0;
            1.0 - fuzz.energy(t * t)
        });

        let mut single_deficit = Vec::with_capacity(cosines.len() * columns);
        let mut row_loss = Vec::with_capacity(cosines.len());
        for (i, &mu) in cosines.iter().enumerate() {
            let radius = (1.0 - mu * mu).sqrt();
            let s_o = survivals[i];
            let mut loss_acc = 0.0_f32;
            for (j, &(sin, cos)) in axes.iter().enumerate() {
                let wo = Vec3::new(radius * cos, radius * sin, mu);
                let sampler = ggx.visible_sampler(wo);
                let masking = ggx.outgoing_masking(wo);
                let mut sum = Rgb::ZERO;
                for disk in disks {
                    let half = sampler.sample_disk(disk);
                    let dot = wo.dot(half);
                    let wi = 2.0 * dot * half - wo;
                    if wi.z <= 0.0 {
                        continue;
                    }
                    let x = wi.z.min(1.0).sqrt() * 256.0;
                    let idx = (x as usize).min(255);
                    let s_i = survival_lut[idx]
                        + (survival_lut[idx + 1] - survival_lut[idx]) * (x - idx as f32);
                    if s_i < s_o {
                        let g = masking.ratio(wi);
                        let f = conductor_fresnel(metal, specular, dot.clamp(0.0, 1.0));
                        sum += f * (g * (s_o - s_i));
                    }
                }
                single_deficit.push(sum * (metal_weight / disk_count as f32));
                let az_weight = if columns == 1 {
                    1.0
                } else {
                    (azimuths[(j + 1).min(columns - 1)] - azimuths[j.saturating_sub(1)])
                        / (2.0 * quadrant)
                };
                loss_acc += table.at(wo).loss * az_weight;
            }
            row_loss.push(loss_acc);
        }
        let mean_loss: f64 = cosines
            .windows(2)
            .enumerate()
            .map(|(k, pair)| {
                let [a, b] = [f64::from(pair[0]), f64::from(pair[1])];
                let [l, r] = [f64::from(row_loss[k]), f64::from(row_loss[k + 1])];
                (b - a) * ((2.0 * a + b) * l + (a + 2.0 * b) * r) / 3.0
            })
            .sum();

        let mut deficit = Vec::with_capacity(cosines.len() * columns);
        for (i, &mu) in cosines.iter().enumerate() {
            let s_o = survivals[i];
            let ms_factor = if multiscatter && mean_loss > 0.0 {
                let num: f64 = cosines
                    .windows(2)
                    .enumerate()
                    .map(|(k, pair)| {
                        let [a, b] = [f64::from(pair[0]), f64::from(pair[1])];
                        let dl = f64::from((s_o - s_o.min(survivals[k])).max(0.0) * row_loss[k]);
                        let dr =
                            f64::from((s_o - s_o.min(survivals[k + 1])).max(0.0) * row_loss[k + 1]);
                        (b - a) * ((2.0 * a + b) * dl + (a + 2.0 * b) * dr) / 3.0
                    })
                    .sum();
                (num / mean_loss).clamp(0.0, 1.0) as f32
            } else {
                0.0
            };
            let radius = (1.0 - mu * mu).sqrt();
            let offset = i * columns;
            for (j, &(sin, cos)) in axes.iter().enumerate() {
                let wo = Vec3::new(radius * cos, radius * sin, mu);
                let ms = return_factor * (table.at(wo).loss * ms_factor);
                deficit.push((single_deficit[offset + j] + ms).clamped_non_negative());
            }
        }
        let mut mean = Rgb::ZERO;
        for (i, pair) in cosines.windows(2).enumerate() {
            let [a, b] = [pair[0], pair[1]];
            for j in 0..columns {
                let az_weight = if columns == 1 {
                    1.0
                } else {
                    (azimuths[(j + 1).min(columns - 1)] - azimuths[j.saturating_sub(1)])
                        / (2.0 * quadrant)
                };
                mean += (deficit[i * columns + j] * (2.0 * a + b)
                    + deficit[(i + 1) * columns + j] * (a + 2.0 * b))
                    * ((b - a) * az_weight / 3.0);
            }
        }
        Self {
            cosines,
            azimuths,
            deficit: deficit.into_boxed_slice(),
            mean,
        }
    }

    fn at(&self, w: Vec3) -> Rgb {
        let mu = w.z.abs();
        let upper = self
            .cosines
            .partition_point(|&x| x < mu)
            .clamp(1, self.cosines.len() - 1);
        let lower = upper - 1;
        let t = ((mu - self.cosines[lower]) / (self.cosines[upper] - self.cosines[lower]))
            .clamp(0.0, 1.0);
        let columns = self.azimuths.len();
        if columns == 1 {
            return self.deficit[lower] + (self.deficit[upper] - self.deficit[lower]) * t;
        }
        let phi = w.y.abs().atan2(w.x.abs());
        let j = self
            .azimuths
            .partition_point(|&x| x < phi)
            .clamp(1, columns - 1)
            - 1;
        let fraction =
            ((phi - self.azimuths[j]) / (self.azimuths[j + 1] - self.azimuths[j])).clamp(0.0, 1.0);
        let row = |i: usize| {
            let offset = i * columns + j;
            self.deficit[offset] + (self.deficit[offset + 1] - self.deficit[offset]) * fraction
        };
        let a = row(lower);
        let b = row(upper);
        a + (b - a) * t
    }

    fn return_value(&self, wo: Vec3, wi: Vec3) -> Rgb {
        let left = self.at(wo).to_array();
        let right = self.at(wi).to_array();
        let mean = self.mean.to_array();
        Rgb::from_array(std::array::from_fn(|c| {
            if mean[c] > 0.0 {
                left[c] * right[c] / (PI * mean[c])
            } else {
                0.0
            }
        }))
    }
}

#[derive(Debug, Clone)]
struct DielectricFuzzLayer {
    cosines: Box<[f32]>,
    azimuths: Box<[f32]>,
    deficit: Box<[f32]>,
    mean: f32,
}

impl DielectricFuzzLayer {
    #[allow(clippy::too_many_arguments)]
    fn new(
        ggx: Ggx,
        eta: f64,
        opaque_ior: f64,
        blend_opaque_exterior: bool,
        transmission_weight: f32,
        dielectric_energy: Option<&DielectricEnergy>,
        opaque_exterior_energy: Option<&(AlbedoTable, f32)>,
        fuzz: &Fuzz,
    ) -> Self {
        let anisotropic = ggx.is_anisotropic();
        let quadrant = std::f32::consts::FRAC_PI_2;
        let elev_count = if anisotropic { 16 } else { 32 };
        let mut cosines: Vec<f32> = (0..=elev_count)
            .map(|i| (i as f32 / elev_count as f32).powi(2).max(1e-7))
            .collect();
        let w_abs = if blend_opaque_exterior {
            transmission_weight
        } else {
            1.0
        };
        let w_op = if blend_opaque_exterior {
            1.0 - transmission_weight
        } else {
            0.0
        };
        let mut critical = Vec::new();
        if w_abs > 0.0 && eta != 1.0 {
            critical.extend(Interface::critical_cosine(eta));
        }
        if w_op > 0.0 && opaque_ior != 1.0 {
            critical.extend(Interface::critical_cosine(opaque_ior));
        }
        for &(_, lo, hi) in &critical_brackets(critical) {
            cosines.push(lo);
            cosines.push(hi);
            for offset in [1e-3_f32, 5e-3, 2e-2] {
                cosines.push((lo - offset).max(1e-7));
                cosines.push((hi + offset).min(1.0));
            }
        }
        cosines.sort_unstable_by(f32::total_cmp);
        cosines.dedup();
        let cosines = cosines.into_boxed_slice();
        let azimuths: Box<[f32]> = if anisotropic {
            (0..=4).map(|i| quadrant * i as f32 / 4.0).collect()
        } else {
            vec![0.0].into_boxed_slice()
        };
        let columns = azimuths.len();
        let axes: Vec<(f32, f32)> = azimuths.iter().map(|phi| phi.sin_cos()).collect();
        let disk_count = if anisotropic { 128 } else { 256 };
        let disks = &visible_disks()[..disk_count];
        let survivals: Vec<f32> = cosines.iter().map(|&mu| 1.0 - fuzz.energy(mu)).collect();
        let survival_lut = std::array::from_fn::<f32, 257, _>(|i| {
            let t = i as f32 / 256.0;
            1.0 - fuzz.energy(t * t)
        });

        let use_abs = w_abs > 0.0 && eta != 1.0 && dielectric_energy.is_some();
        let use_op = w_op > 0.0 && opaque_ior != 1.0 && opaque_exterior_energy.is_some();
        let mut single_deficit = Vec::with_capacity(cosines.len() * columns);
        let mut row_loss_abs = Vec::with_capacity(cosines.len());
        let mut row_loss_op = Vec::with_capacity(cosines.len());
        for (i, &mu) in cosines.iter().enumerate() {
            let radius = (1.0 - mu * mu).sqrt();
            let s_o = survivals[i];
            let mut loss_abs_acc = 0.0_f32;
            let mut loss_op_acc = 0.0_f32;
            for (j, &(sin, cos)) in axes.iter().enumerate() {
                let wo = Vec3::new(radius * cos, radius * sin, mu);
                let sampler = ggx.visible_sampler(wo);
                let masking = ggx.outgoing_masking(wo);
                let mut sum = 0.0_f32;
                for disk in disks {
                    let half = sampler.sample_disk(disk);
                    let dot = wo.dot(half);
                    let wi = 2.0 * dot * half - wo;
                    if wi.z <= 0.0 {
                        continue;
                    }
                    let x = wi.z.min(1.0).sqrt() * 256.0;
                    let idx = (x as usize).min(255);
                    let s_i = survival_lut[idx]
                        + (survival_lut[idx + 1] - survival_lut[idx]) * (x - idx as f32);
                    if s_i < s_o {
                        let g = masking.ratio(wi);
                        let cos_h = f64::from(dot.clamp(0.0, 1.0));
                        let mut f = 0.0_f32;
                        if use_abs {
                            f += w_abs * Interface::new(cos_h, eta).reflectance;
                        }
                        if use_op {
                            f += w_op * Interface::new(cos_h, opaque_ior).reflectance;
                        }
                        sum += f * g * (s_o - s_i);
                    }
                }
                single_deficit.push(sum / disk_count as f32);
                let az_weight = if columns == 1 {
                    1.0
                } else {
                    (azimuths[(j + 1).min(columns - 1)] - azimuths[j.saturating_sub(1)])
                        / (2.0 * quadrant)
                };
                if let Some(energy) = dielectric_energy.filter(|_| use_abs) {
                    loss_abs_acc += energy.sides[0].at(wo).loss * az_weight;
                }
                if let Some((op_table, _)) = opaque_exterior_energy.filter(|_| use_op) {
                    loss_op_acc += op_table.at(wo).loss * az_weight;
                }
            }
            row_loss_abs.push(loss_abs_acc);
            row_loss_op.push(loss_op_acc);
        }
        let integrate_row = |row_loss: &[f32]| -> f64 {
            cosines
                .windows(2)
                .enumerate()
                .map(|(k, pair)| {
                    let [a, b] = [f64::from(pair[0]), f64::from(pair[1])];
                    let [l, r] = [f64::from(row_loss[k]), f64::from(row_loss[k + 1])];
                    (b - a) * ((2.0 * a + b) * l + (a + 2.0 * b) * r) / 3.0
                })
                .sum()
        };
        let mean_loss_abs = if use_abs {
            integrate_row(&row_loss_abs)
        } else {
            0.0
        };
        let mean_loss_op = if use_op {
            integrate_row(&row_loss_op)
        } else {
            0.0
        };
        let ms_factor_for = |s_o: f32, row_loss: &[f32], mean_loss: f64| -> f32 {
            if mean_loss <= 0.0 {
                return 0.0;
            }
            let num: f64 = cosines
                .windows(2)
                .enumerate()
                .map(|(k, pair)| {
                    let [a, b] = [f64::from(pair[0]), f64::from(pair[1])];
                    let dl = f64::from((s_o - s_o.min(survivals[k])).max(0.0) * row_loss[k]);
                    let dr =
                        f64::from((s_o - s_o.min(survivals[k + 1])).max(0.0) * row_loss[k + 1]);
                    (b - a) * ((2.0 * a + b) * dl + (a + 2.0 * b) * dr) / 3.0
                })
                .sum();
            (num / mean_loss).clamp(0.0, 1.0) as f32
        };

        let mut deficit = Vec::with_capacity(cosines.len() * columns);
        for (i, &mu) in cosines.iter().enumerate() {
            let s_o = survivals[i];
            let factor_abs = ms_factor_for(s_o, &row_loss_abs, mean_loss_abs);
            let factor_op = ms_factor_for(s_o, &row_loss_op, mean_loss_op);
            let radius = (1.0 - mu * mu).sqrt();
            let offset = i * columns;
            for (j, &(sin, cos)) in axes.iter().enumerate() {
                let wo = Vec3::new(radius * cos, radius * sin, mu);
                let mut ms = 0.0_f32;
                if let Some(energy) = dielectric_energy.filter(|_| use_abs) {
                    ms += w_abs
                        * (1.0 - energy.cross_probability[0])
                        * energy.sides[0].at(wo).loss
                        * factor_abs;
                }
                if let Some((op_table, op_cross)) = opaque_exterior_energy.filter(|_| use_op) {
                    ms += w_op * (1.0 - op_cross) * op_table.at(wo).loss * factor_op;
                }
                deficit.push((single_deficit[offset + j] + ms).max(0.0));
            }
        }
        let mut mean = 0.0_f32;
        for (i, pair) in cosines.windows(2).enumerate() {
            let [a, b] = [pair[0], pair[1]];
            for j in 0..columns {
                let az_weight = if columns == 1 {
                    1.0
                } else {
                    (azimuths[(j + 1).min(columns - 1)] - azimuths[j.saturating_sub(1)])
                        / (2.0 * quadrant)
                };
                mean += (deficit[i * columns + j] * (2.0 * a + b)
                    + deficit[(i + 1) * columns + j] * (a + 2.0 * b))
                    * ((b - a) * az_weight / 3.0);
            }
        }
        Self {
            cosines,
            azimuths,
            deficit: deficit.into_boxed_slice(),
            mean,
        }
    }

    fn at(&self, w: Vec3) -> f32 {
        let mu = w.z.abs();
        let upper = self
            .cosines
            .partition_point(|&x| x < mu)
            .clamp(1, self.cosines.len() - 1);
        let lower = upper - 1;
        let t = ((mu - self.cosines[lower]) / (self.cosines[upper] - self.cosines[lower]))
            .clamp(0.0, 1.0);
        let columns = self.azimuths.len();
        if columns == 1 {
            return self.deficit[lower] + (self.deficit[upper] - self.deficit[lower]) * t;
        }
        let phi = w.y.abs().atan2(w.x.abs());
        let j = self
            .azimuths
            .partition_point(|&x| x < phi)
            .clamp(1, columns - 1)
            - 1;
        let fraction =
            ((phi - self.azimuths[j]) / (self.azimuths[j + 1] - self.azimuths[j])).clamp(0.0, 1.0);
        let row = |i: usize| {
            let offset = i * columns + j;
            self.deficit[offset] + (self.deficit[offset + 1] - self.deficit[offset]) * fraction
        };
        let a = row(lower);
        let b = row(upper);
        a + (b - a) * t
    }

    fn return_value(&self, wo: Vec3, wi: Vec3) -> f32 {
        if self.mean > 0.0 {
            self.at(wo) * self.at(wi) / (PI * self.mean)
        } else {
            0.0
        }
    }
}

/// Reciprocal interior reflection return for the optical power removed when
/// rays leaving a solid transmissive material are screened by exterior fuzz.
#[derive(Debug, Clone)]
struct InteriorFuzzLayer {
    cosines: Box<[f64]>,
    azimuths: Box<[f32]>,
    deficit: Box<[Rgb]>,
    mean: Rgb,
    color: Rgb,
    mu_min: f64,
    elevation_cdf: Option<ElevationCdf>,
}

impl InteriorFuzzLayer {
    fn build(bsdf: &OpenPbrBsdf, fuzz: &Fuzz, lanes: usize) -> Option<Self> {
        let eta_int = Side(true).eta(bsdf.ior[1]);
        let is_delta_only = if let Some(optics) = bsdf.thin.as_deref() {
            optics.transmission_continuous == 0.0
        } else {
            bsdf.smooth || bsdf.ior[1] == 1.0
        };
        let anisotropic = !is_delta_only && bsdf.base_is_anisotropic();
        let quadrant = std::f32::consts::FRAC_PI_2;
        let elev_count = if is_delta_only {
            96
        } else if anisotropic {
            16
        } else {
            32
        };
        let mut cosines: Vec<f64> = (0..=elev_count)
            .map(|i| (i as f64 / elev_count as f64).powi(2).max(1e-7))
            .collect();
        let mut critical: Vec<f64> = Interface::critical_cosine(eta_int).into_iter().collect();
        if let Some(optics) = bsdf.thin.as_deref() {
            critical.extend(optics.critical_cosines(eta_int, true));
        }
        if let Some(coat) = bsdf.coat.as_deref()
            && coat.weight > 0.0
            && coat.eta != 1.0
        {
            critical.extend(Interface::critical_cosine(coat.eta * eta_int));
        }
        let brackets = critical_brackets_f64(critical.clone());
        for &(mu_c, lo, hi) in &brackets {
            cosines.push(lo);
            cosines.push(hi);
            let cap = (1.0 - mu_c).max(0.0);
            if is_delta_only {
                if cap < 1e-2 {
                    for offset in [cap, 4.0 * cap, 16.0 * cap, 1e-3, 1e-2] {
                        cosines.push((lo - offset).max(1e-7));
                    }
                    for k in 1..24 {
                        let t = k as f64 / 24.0;
                        let knot = hi + cap * t * t;
                        if knot > 1e-7 && knot < 1.0 {
                            cosines.push(knot);
                        }
                    }
                } else {
                    for offset in [1e-4_f64, 5e-4, 2e-3, 1e-2, 3e-2] {
                        cosines.push((lo - offset).max(1e-7));
                        cosines.push((hi + offset).min(1.0));
                    }
                    for k in 1..24 {
                        let t = k as f64 / 24.0;
                        let knot = mu_c + cap * t * t;
                        if knot > 1e-7 && knot < 1.0 {
                            cosines.push(knot);
                        }
                    }
                }
            } else {
                let width = f64::from(bsdf.ggx.narrow_alpha()) * (1.0 - lo * lo).max(0.0).sqrt();
                let min_step = if cap < 1e-2 {
                    (0.125 * cap).max(1e-12)
                } else {
                    1e-5
                };
                let mut offset = (width * 0.2).clamp(min_step, 2e-3);
                while offset < 0.06 {
                    cosines.push((lo - offset).max(1e-7));
                    cosines.push((hi + offset).min(1.0));
                    offset *= 1.5;
                }
            }
        }
        cosines.sort_unstable_by(f64::total_cmp);
        cosines.dedup();
        let azimuths: Box<[f32]> = if anisotropic {
            (0..=4).map(|i| quadrant * i as f32 / 4.0).collect()
        } else {
            vec![0.0].into_boxed_slice()
        };
        let columns = azimuths.len();
        let axes: Vec<(f32, f32)> = azimuths.iter().map(|phi| phi.sin_cos()).collect();
        let mu_min = if is_delta_only {
            let mut cut = Interface::critical_cosine(eta_int).unwrap_or(0.0);
            if let Some(optics) = bsdf.thin.as_deref() {
                cut = cut.max(optics.survival_cone_min(eta_int, true));
            }
            if let Some(coat) = bsdf
                .coat
                .as_deref()
                .filter(|c| c.smooth && c.weight >= 1.0 && c.eta != 1.0)
            {
                cut = cut.max(Interface::critical_cosine(coat.eta * eta_int).unwrap_or(0.0));
            }
            if cut > 0.0 { cut } else { 0.0 }
        } else {
            0.0
        };
        let coat = bsdf.coat.as_deref();
        let coat_ext_att = |w_ext: Vec3| -> Rgb {
            let Some(coat) = coat else {
                return Rgb::ONE;
            };
            Rgb::ONE * (1.0 - coat.weight) + scale_color(coat.leg_transmission(w_ext), coat.weight)
        };
        let energy_lut = std::array::from_fn::<f32, 257, _>(|i| {
            let t = i as f32 / 256.0;
            fuzz.energy(t * t)
        });
        let fuzz_energy_at = |mu: f32| -> f32 {
            let x = mu.clamp(0.0, 1.0).sqrt() * 256.0;
            let idx = (x as usize).min(255);
            energy_lut[idx] + (energy_lut[idx + 1] - energy_lut[idx]) * (x - idx as f32)
        };

        let trans_lut = (!is_delta_only)
            .then(|| {
                bsdf.thin.as_deref().map(|optics| {
                    CosineLookup::build(optics.critical_cosines(eta_int, true), 256, |cos| {
                        bsdf.thin_coefficients(optics, Side(true), cos).1
                    })
                })
            })
            .flatten();

        // Precompute exterior multi-scatter cross-transmission fuzz factor.
        let ms_quad = if !is_delta_only {
            let ext_crit = coat
                .filter(|c| c.weight > 0.0 && c.eta != 1.0)
                .and_then(|c| Interface::critical_cosine(c.eta))
                .into_iter()
                .collect::<Vec<_>>();
            sheet_quadrature_nodes(&ext_crit, anisotropic, 96)
        } else {
            Vec::new()
        };
        let thin_ms_factor = if !is_delta_only
            && let Some(optics) = bsdf.thin.as_deref()
            && let [Some(front), Some(_)] = &optics.dielectric
            && front.mean_loss != Rgb::ZERO
            && optics.cross_scatter[1] != Rgb::ZERO
        {
            let mut num = [0.0_f64; 3];
            for &(w, weight) in &ms_quad {
                let term = multiply_color(front.at(w).loss, coat_ext_att(w)) * fuzz.energy(w.z);
                let arr = term.to_array();
                for c in 0..3 {
                    num[c] += f64::from(arr[c]) * weight;
                }
            }
            let mean_f = front.mean_loss.to_array();
            let factor = Rgb::from_array(std::array::from_fn(|c| {
                if mean_f[c] > 0.0 {
                    (num[c] / f64::from(mean_f[c])).clamp(0.0, 1.0) as f32
                } else {
                    0.0
                }
            }));
            Some(multiply_color(
                multiply_color(optics.cross_scatter[1], bsdf.transmission),
                factor,
            ))
        } else {
            None
        };
        let bare_ms_factor = if !is_delta_only
            && bsdf.thin.is_none()
            && let Some(energy) = &bsdf.dielectric_energy
            && energy.cross_probability[1] > 0.0
            && energy.sides[0].average_loss > 0.0
        {
            let mut num = [0.0_f64; 3];
            for &(w, weight) in &ms_quad {
                let term = coat_ext_att(w) * (energy.sides[0].at(w).loss * fuzz.energy(w.z));
                let arr = term.to_array();
                for c in 0..3 {
                    num[c] += f64::from(arr[c]) * weight;
                }
            }
            let inv = f64::from(energy.sides[0].average_loss).recip();
            let factor = Rgb::from_array(std::array::from_fn(|c| {
                (num[c] * inv).clamp(0.0, 1.0) as f32
            }));
            Some(scale_color(
                multiply_color(bsdf.transmission, factor),
                energy.cross_probability[1],
            ))
        } else {
            None
        };

        let disk_count = if anisotropic {
            128
        } else if !brackets.is_empty() {
            512
        } else {
            256
        };
        let disks = &visible_disks()[..disk_count];
        let inv_disks = (disk_count as f32).recip();
        let eval_row = |mu: f64| -> Vec<Rgb> {
            let radius = (1.0 - mu * mu).max(0.0).sqrt();
            let mut row = Vec::with_capacity(columns);
            for &(sin, cos) in &axes {
                let wo_d =
                    DVec3::new(radius * f64::from(cos), radius * f64::from(sin), mu).normalize();
                let wo = wo_d.as_vec3();
                let mut total = Rgb::ZERO;
                if is_delta_only {
                    if mu_min == 0.0 || mu > mu_min {
                        let interface = Interface::new(mu, eta_int);
                        if interface.transmitted_cosine > 0.0 {
                            let wi = interface.refract(wo, Vec3::Z, eta_int);
                            let t_delta = bsdf
                                .delta_values_unfuzzed(
                                    Side(true),
                                    wo,
                                    wi,
                                    interface.reflectance,
                                    1.0,
                                )
                                .transmission;
                            total += t_delta * fuzz.energy(interface.transmitted_cosine as f32);
                        }
                    }
                } else {
                    let sampler = bsdf.ggx.visible_sampler(wo);
                    let masking = bsdf.ggx.outgoing_masking(wo);
                    let mut single = Rgb::ZERO;
                    for disk in disks {
                        let (half, cos_h) = sampler.sample_disk_with_cosine(disk, wo_d);
                        let interface = Interface::new(cos_h, eta_int);
                        if interface.transmitted_cosine <= 0.0 {
                            continue;
                        }
                        let wi = interface.refract(wo, half, eta_int);
                        if wi.z >= 0.0 {
                            continue;
                        }
                        let g = masking.ratio(wi);
                        if g <= 0.0 {
                            continue;
                        }
                        let t = if let Some(lut) = &trans_lut {
                            lut.eval(cos_h)
                        } else {
                            bsdf.transmitted_value(1.0 - interface.reflectance, 1.0)
                        };
                        let w_ext = wi_z(wi);
                        let att = coat_ext_att(w_ext);
                        single += multiply_color(t, att) * (g * fuzz_energy_at(w_ext.z));
                    }
                    total += single * inv_disks;
                    if let Some(factor) = thin_ms_factor
                        && let Some(optics) = bsdf.thin.as_deref()
                        && let Some(back) = optics.dielectric[1].as_ref()
                    {
                        total += multiply_color(back.at(wo).loss, factor);
                    }
                    if let Some(factor) = bare_ms_factor
                        && let Some(energy) = &bsdf.dielectric_energy
                    {
                        total += factor * energy.sides[1].at(wo).loss;
                    }
                }
                row.push(total.clamped_non_negative());
            }
            row
        };
        let eval_many = |mus: &[f64]| -> Vec<Vec<Rgb>> {
            if !is_delta_only && lanes > 1 && mus.len() >= 8 {
                let chunk = mus.len().div_ceil(lanes);
                let eval_ref = &eval_row;
                std::thread::scope(|scope| {
                    let handles: Vec<_> = mus
                        .chunks(chunk)
                        .map(|slice| {
                            scope.spawn(move || {
                                slice.iter().map(|&mu| eval_ref(mu)).collect::<Vec<_>>()
                            })
                        })
                        .collect();
                    handles
                        .into_iter()
                        .flat_map(|h| h.join().unwrap())
                        .collect()
                })
            } else {
                mus.iter().map(|&mu| eval_row(mu)).collect()
            }
        };
        let mut rows = eval_many(&cosines);
        // Adaptively bisect sharp critical-angle transitions on rough glass.
        if !is_delta_only && !brackets.is_empty() {
            let mut added_total = 0usize;
            for _ in 0..2 {
                if added_total >= 16 {
                    break;
                }
                let mut candidates: Vec<(usize, f64)> = Vec::new();
                for i in 0..cosines.len() - 1 {
                    let lo = cosines[i];
                    let hi = cosines[i + 1];
                    let min_span = if 1.0 - hi < 1e-3 { 1e-12 } else { 1e-5 };
                    if hi - lo <= min_span {
                        continue;
                    }
                    let steep = (0..columns).any(|j| {
                        let a = rows[i][j].to_array();
                        let b = rows[i + 1][j].to_array();
                        (0..3).any(|c| (a[c] - b[c]).abs() > 0.015)
                    });
                    if steep {
                        let mid = 0.5 * (lo + hi);
                        if mid > lo && mid < hi {
                            candidates.push((i, mid));
                        }
                    }
                }
                if candidates.is_empty() {
                    break;
                }
                let mid_mus: Vec<f64> = candidates.iter().map(|&(_, m)| m).collect();
                let mid_rows = eval_many(&mid_mus);
                let mut to_insert = Vec::new();
                for ((idx, mid), mid_row) in candidates.into_iter().zip(mid_rows) {
                    let needs_split = (0..columns).any(|j| {
                        let a = rows[idx][j].to_array();
                        let b = rows[idx + 1][j].to_array();
                        let m = mid_row[j].to_array();
                        (0..3).any(|c| (0.5 * (a[c] + b[c]) - m[c]).abs() > 0.002)
                    });
                    if needs_split {
                        to_insert.push((idx, mid, mid_row));
                        added_total += 1;
                        if added_total >= 16 {
                            break;
                        }
                    }
                }
                if to_insert.is_empty() {
                    break;
                }
                let mut new_cosines = Vec::with_capacity(cosines.len() + to_insert.len());
                let mut new_rows = Vec::with_capacity(rows.len() + to_insert.len());
                let mut ins = to_insert.into_iter().peekable();
                for (i, (mu, row)) in cosines.into_iter().zip(rows).enumerate() {
                    new_cosines.push(mu);
                    new_rows.push(row);
                    if let Some(&(target, _, _)) = ins.peek()
                        && target == i
                    {
                        let (_, mid, mid_row) = ins.next().unwrap();
                        new_cosines.push(mid);
                        new_rows.push(mid_row);
                    }
                }
                cosines = new_cosines;
                rows = new_rows;
            }
        }
        let cosines = cosines.into_boxed_slice();
        let mut deficit = Vec::with_capacity(cosines.len() * columns);
        for row in rows {
            deficit.extend(row);
        }

        let mut mean_acc = [0.0_f64; 3];
        for (i, pair) in cosines.windows(2).enumerate() {
            let [a, b] = [pair[0], pair[1]];
            if mu_min > 0.0 && b <= mu_min {
                continue;
            }
            for j in 0..columns {
                let az_weight = if columns == 1 {
                    1.0
                } else {
                    f64::from(azimuths[(j + 1).min(columns - 1)] - azimuths[j.saturating_sub(1)])
                        / (2.0 * f64::from(quadrant))
                };
                let scale = (b - a) * az_weight / 3.0;
                let w_lo = (2.0 * a + b) * scale;
                let w_hi = (a + 2.0 * b) * scale;
                let dl = deficit[i * columns + j].to_array();
                let dh = deficit[(i + 1) * columns + j].to_array();
                for c in 0..3 {
                    mean_acc[c] += f64::from(dl[c]) * w_lo + f64::from(dh[c]) * w_hi;
                }
            }
        }
        let mean = Rgb::from_array(mean_acc.map(|v| v as f32));
        if mean == Rgb::ZERO {
            return None;
        }

        let mut layer = Self {
            cosines,
            azimuths,
            deficit: deficit.into_boxed_slice(),
            mean,
            color: fuzz.color,
            mu_min,
            elevation_cdf: None,
        };
        let elevation_cdf = ElevationCdf::from_knots(&layer.cosines, mu_min, 0.01, |mu| {
            let rad = (1.0 - mu * mu).max(0.0).sqrt();
            let mut row_max = 0.0_f64;
            for &(sin, cos) in &axes {
                let w = DVec3::new(rad * f64::from(cos), rad * f64::from(sin), mu).as_vec3();
                let d = multiply_color(layer.color, layer.at(w))
                    .to_array()
                    .into_iter()
                    .fold(0.0_f32, f32::max);
                row_max = row_max.max(f64::from(d));
            }
            row_max
        });
        layer.elevation_cdf = elevation_cdf;
        Some(layer)
    }

    fn at(&self, w: Vec3) -> Rgb {
        let mu = precise_abs_z(w);
        if self.mu_min > 0.0 && mu <= self.mu_min {
            return Rgb::ZERO;
        }
        let upper = self
            .cosines
            .partition_point(|&x| x < mu)
            .clamp(1, self.cosines.len() - 1);
        let lower = upper - 1;
        let t = ((mu - self.cosines[lower]) / (self.cosines[upper] - self.cosines[lower]))
            .clamp(0.0, 1.0) as f32;
        let columns = self.azimuths.len();
        if columns == 1 {
            return self.deficit[lower] + (self.deficit[upper] - self.deficit[lower]) * t;
        }
        let phi = w.y.abs().atan2(w.x.abs());
        let j = self
            .azimuths
            .partition_point(|&x| x < phi)
            .clamp(1, columns - 1)
            - 1;
        let fraction =
            ((phi - self.azimuths[j]) / (self.azimuths[j + 1] - self.azimuths[j])).clamp(0.0, 1.0);
        let row = |i: usize| {
            let offset = i * columns + j;
            self.deficit[offset] + (self.deficit[offset + 1] - self.deficit[offset]) * fraction
        };
        let a = row(lower);
        let b = row(upper);
        a + (b - a) * t
    }

    fn probability(&self, wo: Vec3) -> f32 {
        let energy = multiply_color(self.color, self.at(wo))
            .to_array()
            .into_iter()
            .fold(0.0_f32, f32::max);
        if energy > 0.0 {
            energy.clamp(0.02, 0.75)
        } else {
            0.0
        }
    }

    fn pdf(&self, wi: Vec3) -> f32 {
        if wi.z <= 0.0 {
            return 0.0;
        }
        if let Some(cdf) = &self.elevation_cdf {
            return cdf.pdf(wi);
        }
        let mu = precise_abs_z(wi);
        if self.mu_min > 0.0 && mu <= self.mu_min {
            return 0.0;
        }
        (mu / std::f64::consts::PI) as f32
    }

    fn sample(&self, u_dir: [f32; 2]) -> Vec3 {
        if let Some(cdf) = &self.elevation_cdf {
            cdf.sample(u_dir)
        } else if self.mu_min > 0.0 {
            ElevationCdf::cone(self.mu_min).sample(u_dir)
        } else {
            cosine_sample(u_dir)
        }
    }

    fn return_value(&self, wo: Vec3, wi: Vec3) -> Rgb {
        if wi.z <= 0.0 {
            return Rgb::ZERO;
        }
        let left = self.at(wo).to_array();
        let right = self.at(wi).to_array();
        let mean = self.mean.to_array();
        let color = self.color.to_array();
        Rgb::from_array(std::array::from_fn(|c| {
            if mean[c] > 0.0 && color[c] > 0.0 {
                color[c] * left[c] * right[c] / (PI * mean[c])
            } else {
                0.0
            }
        }))
    }
}

// Projected hemispherical quadrature for the diffuse-interface return.
const DIFFUSE_NODES: usize = 128;
const DIFFUSE_QUADRATURE: usize = 1024;
const DIFFUSE_HARMONICS: usize = 5;

#[derive(Debug, Clone)]
struct DiffuseLayer {
    blocked: Box<[f32]>,
    harmonics: Option<Box<[[f32; DIFFUSE_HARMONICS - 1]]>>,
    average_deficit: f32,
}

impl DiffuseLayer {
    fn lambert(mean: f32) -> Self {
        Self {
            blocked: vec![mean; DIFFUSE_NODES + 1].into_boxed_slice(),
            harmonics: None,
            average_deficit: mean * (1.0 - mean),
        }
    }

    fn new_fuzz_only(roughness: f32, fuzz: &Fuzz) -> Self {
        const QUADRATURE: usize = 256;
        let step = 1.0 / QUADRATURE as f64;
        let quadrature: Vec<_> = (0..QUADRATURE)
            .map(|i| {
                let t = (i as f64 + 0.5) * step;
                let mu = (t * t) as f32;
                let weight = 2.0 * f64::from(mu) * (2.0 * t) * step;
                let survival = 1.0 - fuzz.energy(mu);
                (mu, weight, eon_loss(mu), survival)
            })
            .collect();
        let (a, b) = eon_coefficients(roughness);
        let blocked = (0..=DIFFUSE_NODES)
            .map(|i| {
                let mu = i as f32 / DIFFUSE_NODES as f32;
                let sine = (1.0 - mu * mu).sqrt();
                let loss = eon_loss(mu);
                let s_mu = 1.0 - fuzz.energy(mu);
                quadrature
                    .iter()
                    .map(|&(v, weight, other_loss, s_v)| {
                        let deficit = (s_mu - s_mu.min(s_v)).max(0.0);
                        let white = if roughness == 0.0 {
                            1.0
                        } else {
                            let shape =
                                sine * (1.0 - v * v).sqrt() * (mu.max(v).recip() - 1.0) / PI;
                            a + b * (shape + loss * other_loss / EON_LOSS_MEAN)
                        };
                        f64::from(white * deficit) * weight
                    })
                    .sum::<f64>() as f32
            })
            .collect();
        let mut layer = Self {
            blocked,
            harmonics: None,
            average_deficit: 0.0,
        };
        layer.average_deficit = quadrature
            .iter()
            .map(|&(mu, weight, _, _)| f64::from(layer.blocked_at(mu)) * weight)
            .sum::<f64>() as f32;
        layer
    }

    fn new(
        roughness: f32,
        critical: Option<f64>,
        table: Option<&AlbedoTable>,
        reflection: impl Fn(f32) -> f32,
        fuzz: Option<&Fuzz>,
    ) -> Self {
        let quadrature = Self::quadrature(critical, table)
            .into_iter()
            .map(|(mu, weight)| {
                let s_v = fuzz.map_or(1.0, |f| 1.0 - f.energy(mu));
                (mu, reflection(mu), weight, eon_loss(mu), s_v)
            })
            .collect::<Vec<_>>();
        let (a, b) = eon_coefficients(roughness);
        let blocked = (0..=DIFFUSE_NODES)
            .map(|i| {
                let mu = i as f32 / DIFFUSE_NODES as f32;
                let sine = (1.0 - mu * mu).sqrt();
                let loss = eon_loss(mu);
                let s_mu = fuzz.map_or(1.0, |f| 1.0 - f.energy(mu));
                quadrature
                    .iter()
                    .map(|&(v, r, weight, other_loss, s_v)| {
                        let m = s_mu.min(s_v);
                        let effective_r = (s_mu - m * (1.0 - r)).max(0.0);
                        // The positive and negative azimuth halves contribute
                        // opposite means, with a grazing boost on the positive half.
                        let shape = sine * (1.0 - v * v).sqrt() * (mu.max(v).recip() - 1.0) / PI;
                        let white = a + b * (shape + loss * other_loss / EON_LOSS_MEAN);
                        f64::from(white * effective_r) * weight
                    })
                    .sum::<f64>() as f32
            })
            .collect();
        let mut layer = Self {
            blocked,
            harmonics: None,
            average_deficit: 0.0,
        };
        layer.average_deficit = quadrature
            .iter()
            .map(|&(mu, r, weight, _, _)| f64::from(layer.blocked_at(mu) * (1.0 - r)) * weight)
            .sum::<f64>() as f32;
        layer
    }

    fn directional(
        roughness: f32,
        table: &AlbedoTable,
        loss_weight: f32,
        fuzz: Option<&Fuzz>,
    ) -> Self {
        // Azimuth integration is linear, so the Fourier moments interpolate
        // with the same elevation weights as the directional albedo.
        let rows = table.directional_reflection_moments::<DIFFUSE_HARMONICS>(loss_weight);
        let quadrature: Vec<_> = Self::quadrature(None, Some(table))
            .into_iter()
            .map(|(mu, weight)| {
                let upper = rows
                    .partition_point(|&(cosine, _)| cosine < mu)
                    .clamp(1, rows.len() - 1);
                let (a, left) = rows[upper - 1];
                let (b, right) = rows[upper];
                let t = ((mu - a) / (b - a)).clamp(0.0, 1.0);
                let moments: [f32; DIFFUSE_HARMONICS] =
                    std::array::from_fn(|n| left[n] + t * (right[n] - left[n]));
                let s_v = fuzz.map_or(1.0, |f| 1.0 - f.energy(mu));
                (
                    mu,
                    (1.0 - mu * mu).sqrt(),
                    weight,
                    eon_loss(mu),
                    s_v,
                    moments,
                )
            })
            .collect();
        let (a, b) = eon_coefficients(roughness);
        let mut blocked = Vec::with_capacity(DIFFUSE_NODES + 1);
        let mut harmonics = (roughness > 0.0).then(|| Vec::with_capacity(DIFFUSE_NODES + 1));
        for i in 0..=DIFFUSE_NODES {
            let mu = i as f32 / DIFFUSE_NODES as f32;
            let sine = (1.0 - mu * mu).sqrt();
            let loss = eon_loss(mu);
            let s_mu = fuzz.map_or(1.0, |f| 1.0 - f.energy(mu));
            let mut coefficients = [0.0_f64; DIFFUSE_HARMONICS];
            for &(v, other_sine, weight, other_loss, s_v, moments) in &quadrature {
                let m = s_mu.min(s_v);
                let m0 = (s_mu - m * (1.0 - moments[0])).max(0.0);
                if roughness == 0.0 {
                    coefficients[0] += weight * f64::from(m0);
                    continue;
                }
                let shape = b * sine * other_sine * (mu.max(v).recip() - 1.0) / PI;
                let mean = a + shape + b * loss * other_loss / EON_LOSS_MEAN;
                coefficients[0] += weight * f64::from(mean * m0);
                // Averaging opposite azimuths leaves a kernel proportional
                // to |cos(phi_o - phi_i)|. Convolve its even Fourier terms
                // with the matching cosine moments of interface reflection.
                for n in 1..DIFFUSE_HARMONICS {
                    let sign = if n % 2 == 0 { -1.0 } else { 1.0 };
                    let harmonic = 2.0 * sign / (4 * n * n - 1) as f32;
                    coefficients[n] += weight * f64::from(shape * harmonic * (m * moments[n]));
                }
            }
            blocked.push(coefficients[0] as f32);
            if let Some(harmonics) = &mut harmonics {
                harmonics.push(std::array::from_fn(|n| coefficients[n + 1] as f32));
            }
        }
        let mut layer = Self {
            blocked: blocked.into_boxed_slice(),
            harmonics: harmonics.map(Vec::into_boxed_slice),
            average_deficit: 0.0,
        };
        layer.average_deficit = quadrature
            .iter()
            .map(|&(mu, _, weight, _, _, moments)| {
                let mean = layer.blocked_at(mu) * (1.0 - moments[0]);
                let directional = layer
                    .harmonics_at(mu)
                    .into_iter()
                    .zip(&moments[1..])
                    .map(|(coefficient, reflection)| coefficient * reflection)
                    .sum::<f32>();
                f64::from(mean - directional) * weight
            })
            .sum::<f64>() as f32;
        layer
    }

    fn quadrature(critical: Option<f64>, table: Option<&AlbedoTable>) -> Vec<(f32, f64)> {
        if let Some(table) = table {
            // Split at both interpolants' knots. Two-point Gauss–Legendre
            // integrates their product times the projected cosine exactly.
            let mut knots: Vec<_> = table.cosines().collect();
            knots.extend((0..=DIFFUSE_NODES).map(|i| i as f32 / DIFFUSE_NODES as f32));
            knots.sort_unstable_by(f32::total_cmp);
            knots.dedup();
            let offset = 3.0_f64.sqrt().recip();
            return knots
                .windows(2)
                .flat_map(|interval| {
                    let lo = f64::from(interval[0]);
                    let hi = f64::from(interval[1]);
                    let center = (lo + hi) * 0.5;
                    let radius = (hi - lo) * 0.5;
                    [-offset, offset].map(|t| {
                        let mu = center + radius * t;
                        (mu as f32, 2.0 * mu * radius)
                    })
                })
                .collect();
        }

        let critical = critical.unwrap_or(0.0);
        let intervals = [(0.0, critical), (critical, 1.0)];
        let step = 1.0 / DIFFUSE_QUADRATURE as f64;
        intervals
            .into_iter()
            .filter(|(start, end)| end > start)
            .flat_map(|(start, end)| {
                (0..DIFFUSE_QUADRATURE).map(move |i| {
                    let t = (i as f64 + 0.5) * step;
                    let span = end - start;
                    // On the transmitting side, mu = mu_c + span * t²
                    // resolves the square-root onset of transmission.
                    let (mu, jacobian) = if start > 0.0 {
                        (start + span * t * t, 2.0 * span * t)
                    } else {
                        (start + span * t, span)
                    };
                    (mu as f32, 2.0 * mu * jacobian * step)
                })
            })
            .collect()
    }

    fn blocked_at(&self, mu: f32) -> f32 {
        let x = mu.min(1.0) * DIFFUSE_NODES as f32;
        let i = (x as usize).min(DIFFUSE_NODES - 1);
        let a = self.blocked[i];
        a + (self.blocked[i + 1] - a) * (x - i as f32)
    }

    fn harmonics_at(&self, mu: f32) -> [f32; DIFFUSE_HARMONICS - 1] {
        let Some(harmonics) = &self.harmonics else {
            return [0.0; DIFFUSE_HARMONICS - 1];
        };
        let x = mu.min(1.0) * DIFFUSE_NODES as f32;
        let i = (x as usize).min(DIFFUSE_NODES - 1);
        std::array::from_fn(|n| {
            let a = harmonics[i][n];
            a + (harmonics[i + 1][n] - a) * (x - i as f32)
        })
    }

    fn blocked_direction(&self, w: Vec3) -> f32 {
        let mean = self.blocked_at(w.z);
        if self.harmonics.is_none() {
            return mean;
        }
        let phi = w.y.abs().atan2(w.x.abs());
        let correction = self
            .harmonics_at(w.z)
            .into_iter()
            .enumerate()
            .map(|(i, coefficient)| coefficient * (2.0 * (i + 1) as f32 * phi).cos())
            .sum::<f32>();
        (mean + correction).max(0.0)
    }

    fn return_value(&self, wo: Vec3, wi: Vec3) -> f32 {
        // Diffuse return redistributes the screened lobe's missing energy.
        // The two deficits enter symmetrically to maintain reciprocity.
        if self.average_deficit > 0.0 {
            self.blocked_direction(wo) * self.blocked_direction(wi) / (PI * self.average_deficit)
        } else {
            0.0
        }
    }
}

const THIN_DIFFUSE_NODES: usize = 64;

#[derive(Debug, Clone)]
struct ThinDiffuseLayer {
    blocked: Box<[Rgb]>,
    harmonics: Option<Box<[[Rgb; DIFFUSE_HARMONICS - 1]]>>,
    average_deficit: Rgb,
    survival_cdf: Option<ElevationCdf>,
}

struct ThinMomentSample {
    mu: f32,
    sine: f32,
    weight: f64,
    eon_loss: f32,
    survival: f32,
    moments: [Rgb; DIFFUSE_HARMONICS],
}

impl ThinDiffuseLayer {
    fn lambert_exact(
        mean_albedo: [f64; 3],
        mean_survival: [f64; 3],
        survival_cdf: Option<ElevationCdf>,
    ) -> Self {
        let blocked_val = Rgb::from_array(mean_albedo.map(|v| v.clamp(0.0, 1.0) as f32));
        let deficit = Rgb::from_array(std::array::from_fn(|c| {
            (mean_albedo[c].clamp(0.0, 1.0) * mean_survival[c].clamp(0.0, 1.0)) as f32
        }));
        Self {
            blocked: vec![blocked_val; THIN_DIFFUSE_NODES + 1].into_boxed_slice(),
            harmonics: None,
            average_deficit: deficit,
            survival_cdf,
        }
    }

    fn build_survival_cdf(
        bsdf: &OpenPbrBsdf,
        optics: &ThinOptics,
        side: Side,
        table: Option<&DirectionalTable>,
    ) -> Option<ElevationCdf> {
        let eta = if optics.thin_walled {
            optics.opaque_ior
        } else {
            bsdf.thin_eta(optics, side)
        };
        let cone_min = optics.survival_cone_min(eta, side.0);
        if cone_min <= 0.0 {
            return None;
        }
        if optics.reflection_continuous == 0.0 {
            return Some(ElevationCdf::cone(cone_min));
        }
        let mut knots = Vec::with_capacity(table.map_or(0, |t| t.cosines().len()) + 8);
        if let Some(table) = table {
            knots.extend_from_slice(table.cosines());
        }
        let lo = cone_min.next_down().max(1e-7);
        let hi = cone_min.next_up().min(1.0);
        knots.push(lo);
        knots.push(hi);
        let cap = (1.0 - cone_min).max(0.0);
        if cap < 1e-2 {
            for t in [0.25_f64, 0.5, 0.75] {
                knots.push(hi + cap * t * t);
            }
        }
        ElevationCdf::from_knots(&knots, 0.0, 0.05, |mu| {
            let sin = (1.0 - mu * mu).max(0.0).sqrt();
            let w = DVec3::new(sin, 0.0, mu).as_vec3();
            let r = if optics.thin_walled {
                bsdf.thin_opaque_albedo(optics, w)
            } else {
                bsdf.thin_albedo(optics, side, w)
            };
            (Rgb::ONE - r)
                .to_array()
                .into_iter()
                .fold(0.0_f64, |acc, c| acc.max(f64::from(c)))
        })
    }

    fn build(
        bsdf: &OpenPbrBsdf,
        optics: &ThinOptics,
        side: Side,
        roughness: f32,
        fuzz: Option<&Fuzz>,
    ) -> Self {
        let side = OpenPbrBsdf::thin_side(optics, side);
        let has_reflection = bsdf.reflection_weight[side.index()] > 0.0
            && (!optics.thin_walled || optics.opaque_ior != 1.0 || optics.film.is_some());
        if !has_reflection {
            // Pure fuzz screening over an index-matched thin-walled substrate.
            let scalar = DiffuseLayer::new_fuzz_only(roughness, fuzz.unwrap());
            let blocked = (0..=THIN_DIFFUSE_NODES)
                .map(|i| {
                    let mu = i as f32 / THIN_DIFFUSE_NODES as f32;
                    Rgb::from_array([scalar.blocked_at(mu); 3])
                })
                .collect();
            return Self {
                blocked,
                harmonics: None,
                average_deficit: Rgb::from_array([scalar.average_deficit; 3]),
                survival_cdf: None,
            };
        }
        let table = if optics.thin_walled {
            OpenPbrBsdf::thin_opaque_table(optics)
        } else {
            optics.dielectric[side.index()].as_ref()
        };
        let survival_cdf = Self::build_survival_cdf(bsdf, optics, side, table);
        if let Some(table) = table
            && optics.reflection_continuous == 1.0
        {
            let cross = if optics.thin_walled {
                Rgb::ZERO
            } else {
                optics.cross_scatter[side.index()]
            };
            let rows = table.reflection_moments::<DIFFUSE_HARMONICS>(cross, bsdf.multiscatter);
            if roughness == 0.0 && fuzz.is_none() {
                let mut mean_albedo = [0.0_f64; 3];
                let mut mean_survival = [0.0_f64; 3];
                for pair in rows.windows(2) {
                    let [(a, left), (b, right)] = [pair[0], pair[1]];
                    let scale = (b - a) / 3.0;
                    let wa = (2.0 * a + b) * scale;
                    let wb = (a + 2.0 * b) * scale;
                    let l = left[0].to_array();
                    let r = right[0].to_array();
                    for c in 0..3 {
                        let la = f64::from(l[c]).clamp(0.0, 1.0);
                        let ra = f64::from(r[c]).clamp(0.0, 1.0);
                        mean_albedo[c] += la * wa + ra * wb;
                        mean_survival[c] += (1.0 - la) * wa + (1.0 - ra) * wb;
                    }
                }
                return Self::lambert_exact(mean_albedo, mean_survival, survival_cdf);
            }
            let quadrature = Self::table_quadrature(table.cosines())
                .into_iter()
                .map(|(mu, weight)| {
                    let upper = rows
                        .partition_point(|&(cosine, _)| cosine < mu)
                        .clamp(1, rows.len() - 1);
                    let (a, left) = rows[upper - 1];
                    let (b, right) = rows[upper];
                    let t = ((mu - a) / (b - a)).clamp(0.0, 1.0) as f32;
                    let moments: [Rgb; DIFFUSE_HARMONICS] =
                        std::array::from_fn(|n| left[n] + (right[n] - left[n]) * t);
                    let mu32 = mu as f32;
                    let survival = fuzz.map_or(1.0, |f| 1.0 - f.energy(mu32));
                    ThinMomentSample {
                        mu: mu32,
                        sine: (1.0 - mu * mu).max(0.0).sqrt() as f32,
                        weight,
                        eon_loss: eon_loss(mu32),
                        survival,
                        moments,
                    }
                })
                .collect::<Vec<_>>();
            let mut layer =
                Self::from_moments(roughness, table.is_anisotropic(), &quadrature, fuzz);
            layer.survival_cdf = survival_cdf;
            return layer;
        }

        let eta = if optics.thin_walled {
            optics.opaque_ior
        } else {
            bsdf.thin_eta(optics, side)
        };
        let extra_knots = table.map(DirectionalTable::cosines);
        let quadrature = Self::smooth_quadrature(optics.critical_cosines(eta, side.0), extra_knots)
            .into_iter()
            .map(|(mu, weight)| {
                let sin = (1.0 - mu * mu).max(0.0).sqrt();
                let w = DVec3::new(sin, 0.0, mu).as_vec3();
                let r = if optics.thin_walled {
                    bsdf.thin_opaque_albedo(optics, w)
                } else {
                    bsdf.thin_albedo(optics, side, w)
                };
                let mu32 = mu as f32;
                let s_v = fuzz.map_or(1.0, |f| 1.0 - f.energy(mu32));
                (mu32, sin as f32, r, weight, eon_loss(mu32), s_v)
            })
            .collect::<Vec<_>>();
        if roughness == 0.0 && fuzz.is_none() {
            let mut mean_albedo = [0.0_f64; 3];
            let mut mean_survival = [0.0_f64; 3];
            for &(_, _, r, weight, _, _) in &quadrature {
                let channels = r.to_array();
                for c in 0..3 {
                    let a = f64::from(channels[c]).clamp(0.0, 1.0);
                    mean_albedo[c] += a * weight;
                    mean_survival[c] += (1.0 - a) * weight;
                }
            }
            return Self::lambert_exact(mean_albedo, mean_survival, survival_cdf);
        }
        let (a, b) = eon_coefficients(roughness);
        let blocked: Box<[Rgb]> = (0..=THIN_DIFFUSE_NODES)
            .map(|i| {
                let mu = i as f32 / THIN_DIFFUSE_NODES as f32;
                let sine = (1.0 - mu * mu).sqrt();
                let loss = eon_loss(mu);
                let s_mu = fuzz.map_or(1.0, |f| 1.0 - f.energy(mu));
                let mut sum = [0.0_f64; 3];
                for &(v, sin_v, r, weight, other_loss, s_v) in &quadrature {
                    let m = s_mu.min(s_v);
                    let white = if roughness == 0.0 {
                        1.0
                    } else {
                        let shape = sine * sin_v * (mu.max(v).recip() - 1.0) / PI;
                        a + b * (shape + loss * other_loss / EON_LOSS_MEAN)
                    };
                    let channels = r.to_array();
                    for c in 0..3 {
                        let eff = (s_mu - m * (1.0 - channels[c])).max(0.0);
                        sum[c] += f64::from(white * eff) * weight;
                    }
                }
                Rgb::from_array(sum.map(|v| v as f32))
            })
            .collect();
        let mut layer = Self {
            blocked,
            harmonics: None,
            average_deficit: Rgb::ZERO,
            survival_cdf,
        };
        let mut deficit = [0.0_f64; 3];
        for &(mu, _, r, weight, _, _) in &quadrature {
            let b_mu = layer.blocked_at(mu).to_array();
            let r_mu = r.to_array();
            for c in 0..3 {
                deficit[c] += f64::from(b_mu[c]) * (1.0 - f64::from(r_mu[c])).max(0.0) * weight;
            }
        }
        layer.average_deficit = Rgb::from_array(deficit.map(|v| v as f32));
        layer
    }

    fn from_moments(
        roughness: f32,
        anisotropic: bool,
        quadrature: &[ThinMomentSample],
        fuzz: Option<&Fuzz>,
    ) -> Self {
        let (a, b) = eon_coefficients(roughness);
        let use_harmonics = anisotropic && roughness > 0.0;
        let mut blocked = Vec::with_capacity(THIN_DIFFUSE_NODES + 1);
        let mut harmonics = use_harmonics.then(|| Vec::with_capacity(THIN_DIFFUSE_NODES + 1));
        for i in 0..=THIN_DIFFUSE_NODES {
            let mu = i as f32 / THIN_DIFFUSE_NODES as f32;
            let sine = (1.0 - mu * mu).sqrt();
            let loss = eon_loss(mu);
            let s_mu = fuzz.map_or(1.0, |f| 1.0 - f.energy(mu));
            let mut coeffs = [[0.0_f64; 3]; DIFFUSE_HARMONICS];
            for sample in quadrature {
                let v = sample.mu;
                let m = s_mu.min(sample.survival);
                let m0 = sample.moments[0].to_array();
                if roughness == 0.0 {
                    for c in 0..3 {
                        coeffs[0][c] +=
                            sample.weight * f64::from((s_mu - m * (1.0 - m0[c])).max(0.0));
                    }
                    continue;
                }
                let shape = b * sine * sample.sine * (mu.max(v).recip() - 1.0) / PI;
                let mean = a + shape + b * loss * sample.eon_loss / EON_LOSS_MEAN;
                for c in 0..3 {
                    let eff = (s_mu - m * (1.0 - m0[c])).max(0.0);
                    coeffs[0][c] += sample.weight * f64::from(mean * eff);
                }
                if use_harmonics {
                    for (n, coeff) in coeffs.iter_mut().enumerate().skip(1) {
                        let sign = if n % 2 == 0 { -1.0 } else { 1.0 };
                        let harmonic = 2.0 * sign / (4 * n * n - 1) as f32;
                        let mn = sample.moments[n].to_array();
                        for (slot, channel) in coeff.iter_mut().zip(mn) {
                            *slot += sample.weight * f64::from(shape * harmonic * (m * channel));
                        }
                    }
                }
            }
            blocked.push(Rgb::from_array(coeffs[0].map(|v| v as f32)));
            if let Some(harmonics) = &mut harmonics {
                harmonics.push(std::array::from_fn(|n| {
                    Rgb::from_array(coeffs[n + 1].map(|v| v as f32))
                }));
            }
        }
        let mut layer = Self {
            blocked: blocked.into_boxed_slice(),
            harmonics: harmonics.map(Vec::into_boxed_slice),
            average_deficit: Rgb::ZERO,
            survival_cdf: None,
        };
        let mut deficit = [0.0_f64; 3];
        for sample in quadrature {
            let b_mu = layer.blocked_at(sample.mu).to_array();
            let m0 = sample.moments[0].to_array();
            let h_mu = layer.harmonics_at(sample.mu);
            for c in 0..3 {
                let mut value = b_mu[c] * (1.0 - m0[c]);
                if use_harmonics {
                    for (harmonic, moment) in h_mu.iter().zip(&sample.moments[1..]) {
                        value -= harmonic.to_array()[c] * moment.to_array()[c];
                    }
                }
                deficit[c] += f64::from(value) * sample.weight;
            }
        }
        layer.average_deficit = Rgb::from_array(deficit.map(|v| v.max(0.0) as f32));
        layer
    }

    fn table_quadrature(cosines: &[f64]) -> Vec<(f64, f64)> {
        let mut knots = Vec::with_capacity(cosines.len() + THIN_DIFFUSE_NODES + 1);
        knots.extend_from_slice(cosines);
        knots.extend((0..=THIN_DIFFUSE_NODES).map(|i| i as f64 / THIN_DIFFUSE_NODES as f64));
        knots.sort_unstable_by(f64::total_cmp);
        knots.dedup();
        let offset = 3.0_f64.sqrt().recip();
        knots
            .windows(2)
            .flat_map(|interval| {
                let lo = interval[0];
                let hi = interval[1];
                let center = (lo + hi) * 0.5;
                let radius = (hi - lo) * 0.5;
                [-offset, offset].map(|t| {
                    let mu = center + radius * t;
                    (mu, 2.0 * mu * radius)
                })
            })
            .collect()
    }

    fn smooth_quadrature(mut critical: Vec<f64>, extra_knots: Option<&[f64]>) -> Vec<(f64, f64)> {
        critical.retain(|&mu| mu > 1e-7 && mu < 1.0);
        let mut cuts = Vec::with_capacity(critical.len() + extra_knots.map_or(0, <[f64]>::len) + 2);
        cuts.push(0.0);
        cuts.extend(critical);
        if let Some(extra) = extra_knots {
            cuts.extend(extra.iter().copied().filter(|&mu| mu > 0.0 && mu < 1.0));
        }
        cuts.push(1.0);
        cuts.sort_unstable_by(f64::total_cmp);
        cuts.dedup_by(|a, b| (*b - *a).abs() <= 1e-15);
        let mut points = Vec::new();
        let offset = 3.0_f64.sqrt().recip();
        for pair in cuts.windows(2) {
            let [start, end] = [pair[0], pair[1]];
            let span = end - start;
            if span <= 0.0 {
                continue;
            }
            if extra_knots.is_some() && span < 0.05 {
                let center = 0.5 * (start + end);
                let radius = 0.5 * span;
                for t in [-offset, offset] {
                    let mu = center + radius * t;
                    points.push((mu, 2.0 * mu * radius));
                }
            } else {
                let count = ((span * 192.0).ceil() as usize).max(32);
                let step = 1.0 / count as f64;
                for i in 0..count {
                    let t = (i as f64 + 0.5) * step;
                    let (mu, jacobian) = (start + span * t * t, 2.0 * span * t);
                    points.push((mu, 2.0 * mu * jacobian * step));
                }
            }
        }
        points
    }

    fn blocked_at(&self, mu: f32) -> Rgb {
        let x = mu.clamp(0.0, 1.0) * THIN_DIFFUSE_NODES as f32;
        let i = (x as usize).min(THIN_DIFFUSE_NODES - 1);
        let a = self.blocked[i];
        a + (self.blocked[i + 1] - a) * (x - i as f32)
    }

    fn harmonics_at(&self, mu: f32) -> [Rgb; DIFFUSE_HARMONICS - 1] {
        let Some(harmonics) = &self.harmonics else {
            return [Rgb::ZERO; DIFFUSE_HARMONICS - 1];
        };
        let x = mu.clamp(0.0, 1.0) * THIN_DIFFUSE_NODES as f32;
        let i = (x as usize).min(THIN_DIFFUSE_NODES - 1);
        std::array::from_fn(|n| {
            let a = harmonics[i][n];
            a + (harmonics[i + 1][n] - a) * (x - i as f32)
        })
    }

    fn blocked_direction(&self, w: Vec3) -> Rgb {
        let mean = self.blocked_at(w.z.abs());
        if self.harmonics.is_none() {
            return mean;
        }
        let phi = w.y.abs().atan2(w.x.abs());
        let mut correction = Rgb::ZERO;
        for (i, coefficient) in self.harmonics_at(w.z.abs()).into_iter().enumerate() {
            correction += coefficient * (2.0 * (i + 1) as f32 * phi).cos();
        }
        (mean + correction).clamped_non_negative()
    }

    fn return_value(&self, wo: Vec3, wi: Vec3) -> Rgb {
        let bo = self.blocked_direction(wo).to_array();
        let bi = self.blocked_direction(wi).to_array();
        let denom = self.average_deficit.to_array();
        Rgb::from_array(std::array::from_fn(|c| {
            if denom[c] > 0.0 {
                bo[c] * bi[c] / (PI * denom[c])
            } else {
                0.0
            }
        }))
    }
}

// Portsmouth et al., Energy-preserving Oren–Nayar. The directional loss
// is integrated analytically in azimuth and elevation for the Fujii term.
const EON_C1: f32 = 0.5 - 2.0 / (3.0 * PI);
const EON_C2: f32 = 2.0 / 3.0 - 28.0 / (15.0 * PI);
const EON_LOSS_MEAN: f32 = EON_C1 - EON_C2;

fn eon_coefficients(roughness: f32) -> (f32, f32) {
    let a = (1.0 + EON_C1 * roughness).recip();
    (a, roughness * a)
}

fn eon_loss(mu: f32) -> f32 {
    let mu = mu.min(1.0);
    let sin = (1.0 - mu * mu).sqrt();
    let g = 2.0 * sin / PI
        * (mu * (1.0 + sin + sin * sin) / (3.0 * (1.0 + sin)) + (mu.acos() - mu * sin) * 0.5
            - 1.0 / 3.0);
    (EON_C1 - g).max(0.0)
}

fn eon(color: Rgb, roughness: f32, wo: Vec3, wi: Vec3, multiscatter: bool) -> Rgb {
    if roughness == 0.0 {
        let value = color / PI;
        return preserve_positive_channels(value, color);
    }
    let (a, b) = eon_coefficients(roughness);
    let s = wo.x * wi.x + wo.y * wi.y;
    let shape = if s > 0.0 { s / wo.z.max(wi.z) } else { s };
    if !multiscatter {
        let factor = a + b * shape;
        let value = color * factor / PI;
        return if factor > 0.0 {
            preserve_positive_channels(value, color)
        } else {
            value
        };
    }
    let average_loss = b * EON_LOSS_MEAN;
    let multiple = b * eon_loss(wo.z) * eon_loss(wi.z) / EON_LOSS_MEAN;
    let color_return = color * (1.0 - average_loss) / (Rgb::ONE - color * average_loss);
    let factor = Rgb::ONE * (a + b * shape) + color_return * multiple;
    let value = color * factor / PI;
    if factor.to_array().into_iter().all(|channel| channel > 0.0) {
        preserve_positive_channels(value, color)
    } else {
        value
    }
}

fn sheet_critical_cosines(
    bsdf: &OpenPbrBsdf,
    optics: &ThinOptics,
    coat: Option<&Coat>,
) -> Vec<f64> {
    let mut critical = optics.critical_cosines(bsdf.ior[0], false);
    critical.extend(optics.critical_cosines(optics.opaque_ior, false));
    if let Some(coat) = coat {
        critical.extend(Interface::critical_cosine(coat.eta));
    }
    critical
}

fn sheet_quadrature_nodes(
    critical: &[f64],
    anisotropic: bool,
    elev_quad: usize,
) -> Vec<(Vec3, f64)> {
    let quadrant = std::f32::consts::FRAC_PI_2;
    let azimuths: Vec<f32> = if anisotropic {
        (0..=6).map(|i| quadrant * i as f32 / 6.0).collect()
    } else {
        vec![0.0]
    };
    let columns = azimuths.len();
    let axes: Vec<(f32, f32)> = azimuths.iter().map(|phi| phi.sin_cos()).collect();
    let az_weights: Vec<f64> = (0..columns)
        .map(|j| {
            if columns == 1 {
                1.0
            } else {
                f64::from(azimuths[(j + 1).min(columns - 1)] - azimuths[j.saturating_sub(1)])
                    / (2.0 * f64::from(quadrant))
            }
        })
        .collect();
    let mut cuts: Vec<f64> = critical
        .iter()
        .copied()
        .filter(|&mu| mu > 1e-7 && mu < 1.0)
        .collect();
    cuts.sort_unstable_by(f64::total_cmp);
    cuts.dedup_by(|a, b| (*b - *a).abs() <= 1e-15);
    let mut bounds = Vec::with_capacity(cuts.len() + 2);
    bounds.push(0.0);
    bounds.extend(cuts);
    bounds.push(1.0);
    let mut nodes = Vec::with_capacity((elev_quad + bounds.len() * 16) * columns);
    for pair in bounds.windows(2) {
        let [start, end] = [pair[0], pair[1]];
        if end <= start {
            continue;
        }
        let span = end - start;
        let count = ((span * elev_quad as f64).ceil() as usize).max(16);
        let step = 1.0 / count as f64;
        for i in 0..count {
            let t = (i as f64 + 0.5) * step;
            let (mu, jac) = if start > 0.0 {
                (start + span * t * t, 2.0 * span * t)
            } else {
                (start + span * t, span)
            };
            let w_mu = 2.0 * mu * jac * step;
            let mu = mu.clamp(1e-7, 1.0);
            let radius = (1.0 - mu * mu).max(0.0).sqrt();
            for (j, &(sin, cos)) in axes.iter().enumerate() {
                nodes.push((
                    DVec3::new(radius * f64::from(cos), radius * f64::from(sin), mu).as_vec3(),
                    w_mu * az_weights[j],
                ));
            }
        }
    }
    nodes
}

fn coat_table_factors(
    table: &DirectionalTable,
    coat: &Coat,
    reflected: bool,
    quad: &[(Vec3, f64)],
) -> (Rgb, Rgb) {
    if table.mean_loss == Rgb::ZERO {
        return (Rgb::ZERO, Rgb::ZERO);
    }
    let d_factor = if reflected {
        coat.darkening[0]
    } else {
        Rgb::ONE
    };
    let mut trapped = [0.0_f64; 3];
    let mut escaped = [0.0_f64; 3];
    for &(w, weight) in quad {
        let loss = table.at(w).loss;
        if loss == Rgb::ZERO {
            continue;
        }
        let r_c = coat.reflectance(w);
        let a_leg = coat.leg_absorption(w);
        let arr = multiply_color(loss, multiply_color(a_leg, d_factor)).to_array();
        for c in 0..3 {
            let val = f64::from(arr[c]) * weight;
            trapped[c] += val * f64::from(r_c);
            escaped[c] += val * f64::from(1.0 - r_c);
        }
    }
    let mean = table.mean_loss.to_array();
    (
        Rgb::from_array(std::array::from_fn(|c| {
            if mean[c] > 0.0 {
                (trapped[c] / f64::from(mean[c])).max(0.0) as f32
            } else {
                0.0
            }
        })),
        Rgb::from_array(std::array::from_fn(|c| {
            if mean[c] > 0.0 {
                (escaped[c] / f64::from(mean[c])).max(0.0) as f32
            } else {
                0.0
            }
        })),
    )
}

#[derive(Debug, Clone)]
struct SheetFuzzContributor {
    lobe: LobeKind,
    reflected: bool,
    deficit: Box<[Rgb]>,
    mean: Rgb,
}

#[derive(Debug, Clone)]
struct ThinSheetFuzzLayer {
    cosines: Box<[f64]>,
    azimuths: Box<[f32]>,
    contributors: Box<[SheetFuzzContributor]>,
    sample_trans_prob: f32,
    has_delta: bool,
    delta_cap_lut: Option<CosineLookup>,
}

impl ThinSheetFuzzLayer {
    fn build(bsdf: &OpenPbrBsdf, fuzz: &Fuzz, anisotropic: bool, lanes: usize) -> Option<Self> {
        let optics = bsdf.thin.as_deref()?;
        let quadrant = std::f32::consts::FRAC_PI_2;
        let elev_count = if anisotropic { 16 } else { 20 };
        let coat = bsdf.coat.as_deref();
        let coat_sheet = bsdf.coat_sheet_layer.as_deref();
        let all_critical = sheet_critical_cosines(bsdf, optics, coat);
        let brackets = critical_brackets_f64(all_critical.clone());
        let mut cosines: Vec<f64> = (0..=elev_count)
            .map(|i| (i as f64 / elev_count as f64).powi(2).max(1e-7))
            .collect();
        for &(mu_c, lo, hi) in &brackets {
            cosines.push(lo);
            cosines.push(hi);
            let cap = (1.0 - mu_c).max(0.0);
            if cap < 1e-2 {
                for t in [0.25_f64, 0.5, 0.75] {
                    cosines.push((hi + cap * t * t).min(1.0));
                }
                for offset in [cap, 4.0 * cap, 16.0 * cap, 1e-3, 1e-2] {
                    cosines.push((lo - offset).max(1e-7));
                }
            } else {
                for offset in [1e-4_f64, 5e-4, 2e-3, 8e-3, 3e-2] {
                    cosines.push((lo - offset).max(1e-7));
                    cosines.push((hi + offset).min(1.0));
                }
            }
        }
        cosines.sort_unstable_by(f64::total_cmp);
        cosines.dedup();
        let cosines = cosines.into_boxed_slice();
        let azimuths: Box<[f32]> = if anisotropic {
            (0..=6).map(|i| quadrant * i as f32 / 6.0).collect()
        } else {
            vec![0.0].into_boxed_slice()
        };
        let columns = azimuths.len();
        let axes: Vec<(f32, f32)> = azimuths.iter().map(|phi| phi.sin_cos()).collect();
        let survival_lut = std::array::from_fn::<f32, 257, _>(|i| {
            let t = i as f32 / 256.0;
            1.0 - fuzz.energy(t * t)
        });
        let survival_at = |mu: f32| -> f32 {
            let x = mu.clamp(0.0, 1.0).sqrt() * 256.0;
            let idx = (x as usize).min(255);
            survival_lut[idx] + (survival_lut[idx + 1] - survival_lut[idx]) * (x - idx as f32)
        };
        let row_survivals: Vec<f32> = cosines
            .iter()
            .map(|&mu| 1.0 - fuzz.energy(mu as f32))
            .collect();

        let quad = sheet_quadrature_nodes(&all_critical, anisotropic, 96);
        let quad_survivals: Vec<f32> = quad.iter().map(|&(w, _)| survival_at(w.z)).collect();
        let quad_coat_leg: Vec<Rgb> = if let Some(coat) = coat {
            quad.iter()
                .map(|&(w, _)| coat.leg_transmission(w))
                .collect()
        } else {
            Vec::new()
        };

        // Precompute separable multi-scatter fuzz integrals per elevation row.
        type RowMoments = Vec<(Rgb, Rgb, Rgb, Rgb)>;
        let table_fuzz_rows = |table: &DirectionalTable| -> RowMoments {
            let mean = table.mean_loss.to_array();
            if table.mean_loss == Rgb::ZERO {
                return vec![(Rgb::ZERO, Rgb::ZERO, Rgb::ZERO, Rgb::ZERO); cosines.len()];
            }
            let losses: Vec<Rgb> = quad.iter().map(|&(w, _)| table.at(w).loss).collect();
            row_survivals
                .iter()
                .map(|&s_o| {
                    let mut iu = [0.0_f64; 3];
                    let mut ic = [0.0_f64; 3];
                    let mut mu_s = [0.0_f64; 3];
                    let mut mc = [0.0_f64; 3];
                    for (k, &(_, weight)) in quad.iter().enumerate() {
                        let s_i = quad_survivals[k];
                        let diff = f64::from((s_o - s_i).max(0.0)) * weight;
                        let mins = f64::from(s_o.min(s_i)) * weight;
                        let l = losses[k].to_array();
                        if !quad_coat_leg.is_empty() {
                            let tc = quad_coat_leg[k].to_array();
                            for c in 0..3 {
                                let lv = f64::from(l[c]);
                                let ltc = lv * f64::from(tc[c]);
                                iu[c] += lv * diff;
                                ic[c] += ltc * diff;
                                mu_s[c] += lv * mins;
                                mc[c] += ltc * mins;
                            }
                        } else {
                            for c in 0..3 {
                                let lv = f64::from(l[c]);
                                iu[c] += lv * diff;
                                mu_s[c] += lv * mins;
                            }
                        }
                    }
                    let norm = |arr: [f64; 3]| {
                        Rgb::from_array(std::array::from_fn(|c| {
                            if mean[c] > 0.0 {
                                (arr[c] / f64::from(mean[c])).max(0.0) as f32
                            } else {
                                0.0
                            }
                        }))
                    };
                    (norm(iu), norm(ic), norm(mu_s), norm(mc))
                })
                .collect()
        };

        let has_spec = optics.reflection_continuous > 0.0
            && bsdf.reflection_weight[0] > 0.0
            && bsdf.dielectric_tint(Side(false)) != Rgb::ZERO;
        let has_trans = bsdf.transmits() && optics.transmission_continuous > 0.0;
        let has_metal = optics.metal.is_some();
        let has_rough_coat = coat.is_some_and(|c| !c.smooth && c.eta != 1.0);
        let has_diff_or_sub = bsdf.diffuse_weight > 0.0 || optics.subsurface != Rgb::ZERO;

        let mut crit_r = optics.critical_cosines(bsdf.ior[0], false);
        crit_r.extend(optics.critical_cosines(optics.opaque_ior, false));
        let refl_lut = has_spec.then(|| {
            CosineLookup::build(crit_r.clone(), 256, |cos| {
                bsdf.thin_coefficients(optics, Side(false), cos).0
            })
        });
        let metal_lut = has_metal.then(|| {
            CosineLookup::build(optics.critical_cosines(1.0, false), 256, |cos| {
                optics.metal_fresnel(cos, bsdf.metal, bsdf.specular) * bsdf.metal_weight
            })
        });
        let trans_lut = has_trans.then(|| {
            CosineLookup::build(optics.critical_cosines(bsdf.ior[0], false), 256, |cos| {
                bsdf.thin_coefficients(optics, Side(false), cos).1
            })
        });

        let sheet_ms_r = if has_spec {
            optics.dielectric[0].as_ref().map(table_fuzz_rows)
        } else {
            None
        };
        let op_ms_r =
            if has_spec && optics.transmission_weight > 0.0 && optics.transmission_weight < 1.0 {
                optics.opaque_dielectric.as_ref().map(table_fuzz_rows)
            } else {
                None
            };
        let sheet_ms_t = if has_trans {
            optics.sheet_transmission.as_ref().map(table_fuzz_rows)
        } else {
            None
        };
        let metal_ms_r = optics.metal.as_ref().map(table_fuzz_rows);

        // Separable fuzz integrals for CoatSheetLayer (if active).
        let cs_rows: Option<Vec<(Rgb, Rgb)>> = coat.zip(coat_sheet).map(|(coat, cs)| {
            let mean = cs.mean_delta.to_array();
            let deltas: Vec<Rgb> = quad
                .iter()
                .enumerate()
                .map(|(k, &(w, _))| multiply_color(quad_coat_leg[k], cs.effective_q(bsdf, coat, w)))
                .collect();
            row_survivals
                .iter()
                .map(|&s_o| {
                    let mut id = [0.0_f64; 3];
                    let mut im = [0.0_f64; 3];
                    for (k, &(_, weight)) in quad.iter().enumerate() {
                        let s_i = quad_survivals[k];
                        let diff = f64::from((s_o - s_i).max(0.0)) * weight;
                        let mins = f64::from(s_o.min(s_i)) * weight;
                        let d = deltas[k].to_array();
                        for c in 0..3 {
                            let dv = f64::from(d[c]);
                            id[c] += dv * diff;
                            im[c] += dv * mins;
                        }
                    }
                    let _ = coat;
                    (
                        Rgb::from_array(std::array::from_fn(|c| {
                            if mean[c] > 0.0 {
                                (id[c] / f64::from(mean[c])).max(0.0) as f32
                            } else {
                                0.0
                            }
                        })),
                        Rgb::from_array(std::array::from_fn(|c| {
                            if mean[c] > 0.0 {
                                (im[c] / f64::from(mean[c])).max(0.0) as f32
                            } else {
                                0.0
                            }
                        })),
                    )
                })
                .collect()
        });

        // Separable fuzz integrals for rough coat multi-scatter loss.
        let coat_ms_rows: Option<Vec<(f32, f32)>> = coat
            .filter(|c| !c.smooth && c.return_factor() > 0.0)
            .and_then(|c| c.energy_table())
            .filter(|t| t.average_loss > 0.0)
            .map(|table| {
                let losses: Vec<f32> = quad.iter().map(|&(w, _)| table.at(w).loss).collect();
                row_survivals
                    .iter()
                    .map(|&s_o| {
                        let mut id = 0.0_f64;
                        let mut im = 0.0_f64;
                        for (k, &(_, weight)) in quad.iter().enumerate() {
                            let s_i = quad_survivals[k];
                            let lv = f64::from(losses[k]) * weight;
                            id += lv * f64::from((s_o - s_i).max(0.0));
                            im += lv * f64::from(s_o.min(s_i));
                        }
                        let inv = f64::from(table.average_loss).recip();
                        ((id * inv).max(0.0) as f32, (im * inv).max(0.0) as f32)
                    })
                    .collect()
            });

        // Precompute cosine-hemisphere samples for diffuse + subsurface budget.
        let diff_layer = bsdf
            .thin_diffuse_layer
            .as_ref()
            .and_then(|layers| layers[0].as_ref());
        let diff_count = if bsdf.defer_sheet_fuzz {
            128_u32
        } else {
            64_u32
        };
        let diff_cdf = diff_layer.and_then(|l| l.survival_cdf.as_ref());
        let inv_diff_count = (diff_count as f64).recip();
        let diff_samples: Vec<(Vec3, f32, Rgb, Rgb, Rgb, f32)> = if has_diff_or_sub {
            (0..diff_count)
                .map(|k| {
                    let u_dir = SobolSampler::new([0, 0], k, 0x3b17).next_2d();
                    let (wi, q_weight) = if let Some(cdf) = diff_cdf {
                        cdf.sample_with_weight(u_dir)
                    } else {
                        (cosine_sample(u_dir), 1.0)
                    };
                    let w_sample = (q_weight * inv_diff_count) as f32;
                    let s_op = Rgb::ONE - bsdf.thin_opaque_albedo(optics, wi);
                    let tc = coat.map_or(Rgb::ONE, |c| c.leg_transmission(wi));
                    let b = diff_layer.map_or(Rgb::ZERO, |l| l.blocked_direction(wi));
                    let s_i = survival_at(wi.z);
                    (wi, w_sample, s_op, tc, b, s_i)
                })
                .collect()
        } else {
            Vec::new()
        };

        let disks = &visible_disks()[..128];
        let inv_disks = (disks.len() as f32).recip();
        let has_any_delta = coat.is_some_and(|c| c.smooth)
            || optics.reflection_continuous < 1.0
            || (bsdf.transmits() && optics.transmission_continuous < 1.0)
            || (bsdf.smooth && bsdf.metal_weight > 0.0);
        let spec_ms_scale = self_spec_ms_scale(bsdf, optics);

        let eval_row = |i: usize, mu: f64| -> Vec<[Rgb; 7]> {
            let radius = (1.0 - mu * mu).max(0.0).sqrt();
            let s_o = row_survivals[i];
            let mut row = Vec::with_capacity(columns);
            for &(sin, cos) in &axes {
                let wo_d =
                    DVec3::new(radius * f64::from(cos), radius * f64::from(sin), mu).normalize();
                let wo = wo_d.as_vec3();
                // Per-contributor fuzz deficits:
                // 0=Coat(r), 1=Spec(r), 2=Metal(r), 3=Diffuse(r),
                // 4=Subsurface(r), 5=Transmission(t), 6=Subsurface(t).
                let mut d = [Rgb::ZERO; 7];
                let mut fuzzed_all = Rgb::ZERO;
                let mut other_total = Rgb::ZERO;
                let tc_wo = coat.map_or(Rgb::ONE, |c| c.leg_transmission(wo));
                let coat_att = |wi: Vec3, reflected: bool| -> Rgb {
                    let Some(coat) = coat else {
                        return Rgb::ONE;
                    };
                    let cov = if reflected {
                        multiply_color(
                            multiply_color(tc_wo, coat.leg_transmission(wi)),
                            coat.darkening[0],
                        )
                    } else {
                        multiply_color(tc_wo, coat.leg_transmission(wi))
                    };
                    Rgb::ONE * (1.0 - coat.weight) + scale_color(cov, coat.weight)
                };

                // 1. Single-scatter specular + metal via shared GGX VNDF disks.
                if refl_lut.is_some() || metal_lut.is_some() {
                    let sampler = bsdf.ggx.visible_sampler(wo);
                    let masking = bsdf.ggx.outgoing_masking(wo);
                    let mut s_spec = Rgb::ZERO;
                    let mut s_metal = Rgb::ZERO;
                    let mut s_fz = Rgb::ZERO;
                    let mut s_ot = Rgb::ZERO;
                    for disk in disks {
                        let (half, cos_h) = sampler.sample_disk_with_cosine(disk, wo_d);
                        let dot = wo.dot(half);
                        let wi = 2.0 * dot * half - wo;
                        if wi.z <= 0.0 {
                            continue;
                        }
                        let g = masking.ratio(wi);
                        if g <= 0.0 {
                            continue;
                        }
                        let att = coat_att(wi, true);
                        let s_i = survival_at(wi.z);
                        if let Some(lut) = &refl_lut {
                            let w = multiply_color(
                                lut.eval(cos_h) * (g * optics.reflection_continuous),
                                att,
                            );
                            s_fz += w * s_o.min(s_i);
                            if s_i < s_o {
                                s_spec += w * (s_o - s_i);
                            }
                        }
                        if let Some(lut) = &metal_lut {
                            let w = multiply_color(lut.eval(cos_h) * g, att);
                            if bsdf.defer_sheet_fuzz {
                                s_fz += w * s_o.min(s_i);
                                if s_i < s_o {
                                    s_metal += w * (s_o - s_i);
                                }
                            } else {
                                s_ot += w;
                            }
                        }
                    }
                    d[1] += s_spec * inv_disks;
                    d[2] += s_metal * inv_disks;
                    fuzzed_all += s_fz * inv_disks;
                    other_total += s_ot * inv_disks;
                }

                // 2. Single-scatter sheet transmission via transmission_ggx VNDF disks.
                if let Some(lut) = &trans_lut {
                    let t_ggx = optics.transmission_ggx;
                    let sampler = t_ggx.visible_sampler(wo);
                    let masking = t_ggx.outgoing_masking(wo);
                    let scale_wo = bsdf.transmission_guard_scale(optics, Side(false), wo);
                    let mut s_dt = Rgb::ZERO;
                    let mut s_fz = Rgb::ZERO;
                    for disk in disks {
                        let (half, cos_h) = sampler.sample_disk_with_cosine(disk, wo_d);
                        let dot = wo.dot(half);
                        let v_wi = 2.0 * dot * half - wo;
                        if v_wi.z <= 0.0 {
                            continue;
                        }
                        let g = masking.ratio(v_wi);
                        if g <= 0.0 {
                            continue;
                        }
                        let guard = minimum(
                            scale_wo,
                            bsdf.transmission_guard_scale(optics, Side(false), v_wi),
                        );
                        let att = coat_att(v_wi, false);
                        let w = multiply_color(
                            lut.eval(cos_h) * (g * optics.transmission_continuous) * guard,
                            att,
                        );
                        let s_i = survival_at(v_wi.z);
                        s_fz += w * s_o.min(s_i);
                        if s_i < s_o {
                            s_dt += w * (s_o - s_i);
                        }
                    }
                    d[5] += s_dt * inv_disks;
                    fuzzed_all += s_fz * inv_disks;
                }

                // 3. Rough coat single-scatter + multi-scatter.
                if has_rough_coat && let Some(coat) = coat {
                    let sampler = coat.ggx.visible_sampler(wo);
                    let mut c_dr = 0.0_f32;
                    let mut c_fz = 0.0_f32;
                    for disk in disks {
                        let half = sampler.sample_disk(disk);
                        let dot = wo.dot(half);
                        let wi = 2.0 * dot * half - wo;
                        if wi.z <= 0.0 {
                            continue;
                        }
                        let g = coat.ggx.masking(wi);
                        if g <= 0.0 {
                            continue;
                        }
                        let f =
                            Interface::new(f64::from(dot.clamp(0.0, 1.0)), coat.eta).reflectance;
                        let w = coat.weight * g * f;
                        let s_i = survival_at(wi.z);
                        c_fz += w * s_o.min(s_i);
                        if s_i < s_o {
                            c_dr += w * (s_o - s_i);
                        }
                    }
                    d[0] += Rgb::from_array([c_dr * inv_disks; 3]);
                    fuzzed_all += Rgb::from_array([c_fz * inv_disks; 3]);
                    if let (Some(rows), Some(table)) = (&coat_ms_rows, coat.energy_table()) {
                        let (id, im) = rows[i];
                        let ms = coat.weight * coat.return_factor() * table.at(wo).loss;
                        d[0] += Rgb::from_array([ms * id; 3]);
                        fuzzed_all += Rgb::from_array([ms * im; 3]);
                    }
                }

                // 4. Exact separable multi-scatter tables.
                let apply_ms = |loss: Rgb,
                                scale: Rgb,
                                (iu, ic, mu_s, mc): (Rgb, Rgb, Rgb, Rgb),
                                refl: bool|
                 -> (Rgb, Rgb) {
                    let base = multiply_color(loss, scale);
                    if let Some(coat) = coat {
                        let d_c = if refl { coat.darkening[0] } else { Rgb::ONE };
                        let cov_wo = multiply_color(tc_wo, d_c) * coat.weight;
                        let def = multiply_color(
                            base,
                            iu * (1.0 - coat.weight) + multiply_color(cov_wo, ic),
                        );
                        let fz = multiply_color(
                            base,
                            mu_s * (1.0 - coat.weight) + multiply_color(cov_wo, mc),
                        );
                        (def, fz)
                    } else {
                        (multiply_color(base, iu), multiply_color(base, mu_s))
                    }
                };
                if let Some(rows) = &sheet_ms_r
                    && let Some(table) = optics.dielectric[0].as_ref()
                {
                    let share =
                        if optics.transmission_weight > 0.0 && optics.transmission_weight < 1.0 {
                            optics.transmission_weight
                        } else {
                            1.0
                        };
                    let (def, fz) =
                        apply_ms(table.at(wo).loss, spec_ms_scale * share, rows[i], true);
                    d[1] += def;
                    fuzzed_all += fz;
                }
                if let Some(rows) = &op_ms_r
                    && let Some(table) = optics.opaque_dielectric.as_ref()
                {
                    let share = 1.0 - optics.transmission_weight;
                    let (def, fz) =
                        apply_ms(table.at(wo).loss, spec_ms_scale * share, rows[i], true);
                    d[1] += def;
                    fuzzed_all += fz;
                }
                if let Some(rows) = &sheet_ms_t
                    && let Some(table) = optics.sheet_transmission.as_ref()
                {
                    let t_scale =
                        Rgb::ONE * (optics.dielectric_weight * optics.transmission_weight);
                    let (def, fz) = apply_ms(table.at(wo).loss, t_scale, rows[i], false);
                    d[5] += def;
                    fuzzed_all += fz;
                }
                if let Some(rows) = &metal_ms_r
                    && let Some(table) = optics.metal.as_ref()
                {
                    let m_scale = Rgb::ONE * bsdf.metal_weight;
                    let (def, fz) = apply_ms(table.at(wo).loss, m_scale, rows[i], true);
                    if bsdf.defer_sheet_fuzz {
                        d[2] += def;
                        fuzzed_all += fz;
                    } else if s_o > 0.0 {
                        other_total += (def + fz) * s_o.recip();
                    }
                }

                // 5. Exact separable CoatSheetLayer contribution.
                if let (Some(rows), Some(coat), Some(cs)) = (&cs_rows, coat, coat_sheet) {
                    let (id, im) = rows[i];
                    let base = multiply_color(
                        cs.scale,
                        multiply_color(tc_wo, cs.effective_q(bsdf, coat, wo)),
                    );
                    let def = multiply_color(base, id);
                    for k in 0..6 {
                        d[k + 1] += multiply_color(def, cs.shares[k]);
                    }
                    fuzzed_all += multiply_color(base, im);
                }

                // 6. Exact delta contribution (zero variance).
                if has_any_delta {
                    let f_wo = Interface::new(mu, bsdf.ior[0]).reflectance;
                    let v_r = bsdf.delta_values(Side(false), wo, reflect(wo, Vec3::Z), f_wo, 1.0);
                    fuzzed_all += (v_r.specular + v_r.coat) * s_o;
                    if bsdf.defer_sheet_fuzz {
                        fuzzed_all += v_r.metallic * s_o;
                    } else {
                        other_total += v_r.metallic;
                    }
                    if bsdf.transmits() && optics.transmission_continuous < 1.0 {
                        let v_t = bsdf.delta_values(Side(false), wo, -wo, f_wo, 1.0);
                        fuzzed_all += v_t.transmission * s_o;
                    }
                }

                // 7. Diffuse + subsurface contribution.
                if !diff_samples.is_empty() {
                    let s_op_wo = Rgb::ONE - bsdf.thin_opaque_albedo(optics, wo);
                    let b_wo = diff_layer.map_or(Rgb::ZERO, |l| l.blocked_direction(wo));
                    let avg_def = diff_layer.map_or(Rgb::ZERO, |l| l.average_deficit);
                    let mut sum_diff = Rgb::ZERO;
                    let mut sum_sub_r = Rgb::ZERO;
                    let mut sum_sub_t = Rgb::ZERO;
                    let mut sum_fz = Rgb::ZERO;
                    let mut sum_other = Rgb::ZERO;
                    for &(wi, w_sample, s_op_wi, tc_wi, b_wi, s_i) in &diff_samples {
                        let surv = multiply_color(s_op_wo, s_op_wi);
                        let layer_ret = if bsdf.multiscatter && avg_def != Rgb::ZERO {
                            let bo = b_wo.to_array();
                            let bi = b_wi.to_array();
                            let dn = avg_def.to_array();
                            Rgb::from_array(std::array::from_fn(|c| {
                                if dn[c] > 0.0 {
                                    bo[c] * bi[c] / dn[c]
                                } else {
                                    0.0
                                }
                            }))
                        } else {
                            Rgb::ZERO
                        };
                        let att_r = if let Some(coat) = coat {
                            Rgb::ONE * (1.0 - coat.weight)
                                + scale_color(
                                    multiply_color(multiply_color(tc_wo, tc_wi), coat.darkening[0]),
                                    coat.weight,
                                )
                        } else {
                            Rgb::ONE
                        };
                        if bsdf.diffuse_weight > 0.0 {
                            let mut base = eon(
                                bsdf.base_color,
                                bsdf.diffuse_roughness,
                                wo,
                                wi,
                                bsdf.multiscatter,
                            ) * PI;
                            base += multiply_color(bsdf.diffuse_return_color, layer_ret);
                            let w_diff = multiply_color(
                                multiply_color(scale_color(base, bsdf.diffuse_weight), surv),
                                att_r,
                            ) * w_sample;
                            if bsdf.defer_sheet_fuzz {
                                sum_fz += w_diff * s_o.min(s_i);
                                if s_i < s_o {
                                    sum_diff += w_diff * (s_o - s_i);
                                }
                            } else {
                                sum_other += w_diff;
                            }
                        }
                        if optics.subsurface != Rgb::ZERO {
                            let mut sub =
                                eon(Rgb::ONE, bsdf.diffuse_roughness, wo, wi, bsdf.multiscatter)
                                    * PI;
                            sub += multiply_color(optics.subsurface_color, layer_ret);
                            let sub_base =
                                multiply_color(multiply_color(optics.subsurface, sub), surv)
                                    * w_sample;
                            let att_t = if let Some(coat) = coat {
                                Rgb::ONE * (1.0 - coat.weight)
                                    + scale_color(multiply_color(tc_wo, tc_wi), coat.weight)
                            } else {
                                Rgb::ONE
                            };
                            let w_r = multiply_color(
                                scale_color(sub_base, optics.subsurface_reflect),
                                att_r,
                            );
                            let w_t = multiply_color(
                                scale_color(sub_base, optics.subsurface_transmit),
                                att_t,
                            );
                            if bsdf.defer_sheet_fuzz {
                                sum_fz += (w_r + w_t) * s_o.min(s_i);
                                if s_i < s_o {
                                    let diff = s_o - s_i;
                                    sum_sub_r += w_r * diff;
                                    sum_sub_t += w_t * diff;
                                }
                            } else {
                                sum_other += w_r + w_t;
                            }
                        }
                    }
                    d[3] += sum_diff;
                    d[4] += sum_sub_r;
                    d[6] += sum_sub_t;
                    fuzzed_all += sum_fz;
                    other_total += sum_other;
                }

                let avail = (Rgb::ONE * s_o - fuzzed_all - minimum(other_total, Rgb::ONE) * s_o)
                    .clamped_non_negative()
                    .to_array();
                let mut sum_all = [0.0_f32; 3];
                for slot in &mut d {
                    *slot = slot.clamped_non_negative();
                    let a = slot.to_array();
                    for c in 0..3 {
                        sum_all[c] += a[c];
                    }
                }
                let ratio: [f32; 3] = std::array::from_fn(|c| {
                    if sum_all[c] > avail[c] && sum_all[c] > 0.0 {
                        avail[c] / sum_all[c]
                    } else {
                        1.0
                    }
                });
                for slot in &mut d {
                    let a = slot.to_array();
                    *slot = Rgb::from_array(std::array::from_fn(|c| a[c] * ratio[c]));
                }
                row.push(d);
            }
            row
        };

        let rows: Vec<Vec<[Rgb; 7]>> = if lanes > 1 && cosines.len() >= 8 {
            let chunk = cosines.len().div_ceil(lanes);
            std::thread::scope(|scope| {
                let handles: Vec<_> = cosines
                    .chunks(chunk)
                    .enumerate()
                    .map(|(block, slice)| {
                        let start = block * chunk;
                        scope.spawn(move || {
                            slice
                                .iter()
                                .enumerate()
                                .map(|(offset, &mu)| eval_row(start + offset, mu))
                                .collect::<Vec<_>>()
                        })
                    })
                    .collect();
                handles
                    .into_iter()
                    .flat_map(|h| h.join().unwrap())
                    .collect()
            })
        } else {
            cosines
                .iter()
                .enumerate()
                .map(|(i, &mu)| eval_row(i, mu))
                .collect()
        };

        const SLOT_META: [(LobeKind, bool); 7] = [
            (LobeKind::Coat, true),
            (LobeKind::SpecularReflection, true),
            (LobeKind::Metallic, true),
            (LobeKind::Diffuse, true),
            (LobeKind::Subsurface, true),
            (LobeKind::DielectricTransmission, false),
            (LobeKind::Subsurface, false),
        ];
        let mut active_mask = [false; 7];
        for row in &rows {
            for cell in row {
                for (k, &v) in cell.iter().enumerate() {
                    if v != Rgb::ZERO {
                        active_mask[k] = true;
                    }
                }
            }
        }
        let mut contributors = Vec::new();
        for (k, &(lobe, reflected)) in SLOT_META.iter().enumerate() {
            if !active_mask[k] {
                continue;
            }
            let mut grid = Vec::with_capacity(cosines.len() * columns);
            for row in &rows {
                for cell in row {
                    grid.push(cell[k]);
                }
            }
            contributors.push(SheetFuzzContributor {
                lobe,
                reflected,
                deficit: grid.into_boxed_slice(),
                mean: Rgb::ZERO,
            });
        }
        if contributors.is_empty() {
            return None;
        }
        let delta_cap_lut = (has_any_delta
            && (!bsdf.base_is_anisotropic()
                || (optics.reflection_continuous == 0.0 && optics.transmission_continuous == 0.0)))
            .then(|| {
                CosineLookup::build(all_critical.clone(), 256, |cos| {
                    let mu = cos.clamp(1e-7, 1.0);
                    let s_o = (1.0 - fuzz.energy(mu as f32)).max(0.0);
                    if s_o <= 0.0 {
                        return Rgb::ZERO;
                    }
                    let sin = (1.0 - mu * mu).max(0.0).sqrt();
                    let w_up = DVec3::new(sin, 0.0, mu).as_vec3();
                    let f_w = Interface::new(mu, bsdf.ior[0]).reflectance;
                    let v_r = bsdf.delta_values_unfuzzed(
                        Side(false),
                        w_up,
                        reflect(w_up, Vec3::Z),
                        f_w,
                        1.0,
                    );
                    let v_t = if bsdf.transmits() && optics.transmission_continuous < 1.0 {
                        bsdf.delta_values_unfuzzed(Side(false), w_up, -w_up, f_w, 1.0)
                            .transmission
                    } else {
                        Rgb::ZERO
                    };
                    let delta_sum = v_r.coat + v_r.specular + v_r.metallic + v_t;
                    (Rgb::ONE - delta_sum).clamped_non_negative() * s_o
                })
            });
        let mut layer = Self {
            cosines,
            azimuths,
            contributors: contributors.into_boxed_slice(),
            sample_trans_prob: 0.0,
            has_delta: has_any_delta,
            delta_cap_lut,
        };
        let n_contrib = layer.contributors.len();
        let mut means = vec![Rgb::ZERO; n_contrib];
        if has_any_delta && !brackets.is_empty() {
            let mut acc = vec![[0.0_f64; 3]; n_contrib];
            for &(w, weight) in &quad {
                let (raw, scale) = layer.effective_terms(bsdf, fuzz, w);
                for k in 0..n_contrib {
                    let a = raw[k].to_array();
                    for c in 0..3 {
                        acc[k][c] += f64::from(a[c] * scale[c]) * weight;
                    }
                }
            }
            for k in 0..n_contrib {
                means[k] = Rgb::from_array(acc[k].map(|v| v as f32));
            }
        } else {
            for (k, contrib) in layer.contributors.iter().enumerate() {
                let mut m = [0.0_f64; 3];
                for (i, pair) in layer.cosines.windows(2).enumerate() {
                    let [a, b] = [pair[0], pair[1]];
                    for j in 0..columns {
                        let az_weight = if columns == 1 {
                            1.0
                        } else {
                            f64::from(
                                layer.azimuths[(j + 1).min(columns - 1)]
                                    - layer.azimuths[j.saturating_sub(1)],
                            ) / (2.0 * f64::from(quadrant))
                        };
                        let scale = (b - a) * az_weight / 3.0;
                        let lo = i * columns + j;
                        let hi = (i + 1) * columns + j;
                        let w_lo = (2.0 * a + b) * scale;
                        let w_hi = (a + 2.0 * b) * scale;
                        let dl = contrib.deficit[lo].to_array();
                        let dh = contrib.deficit[hi].to_array();
                        for c in 0..3 {
                            m[c] += f64::from(dl[c]) * w_lo + f64::from(dh[c]) * w_hi;
                        }
                    }
                }
                means[k] = Rgb::from_array(m.map(|v| v as f32));
            }
        }
        let mut kept = Vec::with_capacity(n_contrib);
        let mut mean_r = Rgb::ZERO;
        let mut mean_t = Rgb::ZERO;
        for (mut contrib, mean) in layer.contributors.into_vec().into_iter().zip(means) {
            if mean == Rgb::ZERO {
                continue;
            }
            contrib.mean = mean;
            if contrib.reflected {
                mean_r += mean;
            } else {
                mean_t += mean;
            }
            kept.push(contrib);
        }
        if kept.is_empty() {
            return None;
        }
        let max_r = mean_r.to_array().into_iter().fold(0.0_f32, f32::max);
        let max_t = mean_t.to_array().into_iter().fold(0.0_f32, f32::max);
        layer.sample_trans_prob = match (max_r > 0.0, max_t > 0.0) {
            (true, true) => (max_t / (max_r + max_t)).clamp(0.02, 0.98),
            (false, true) => 1.0,
            _ => 0.0,
        };
        layer.contributors = kept.into_boxed_slice();
        Some(layer)
    }

    fn lookup_grid(&self, grid: &[Rgb], w: Vec3) -> Rgb {
        let mu = precise_abs_z(w);
        let upper = self
            .cosines
            .partition_point(|&x| x < mu)
            .clamp(1, self.cosines.len() - 1);
        let lower = upper - 1;
        let t = ((mu - self.cosines[lower]) / (self.cosines[upper] - self.cosines[lower]))
            .clamp(0.0, 1.0) as f32;
        let columns = self.azimuths.len();
        if columns == 1 {
            return grid[lower] + (grid[upper] - grid[lower]) * t;
        }
        let phi = w.y.abs().atan2(w.x.abs());
        let j = self
            .azimuths
            .partition_point(|&x| x < phi)
            .clamp(1, columns - 1)
            - 1;
        let fraction =
            ((phi - self.azimuths[j]) / (self.azimuths[j + 1] - self.azimuths[j])).clamp(0.0, 1.0);
        let row = |i: usize| {
            let offset = i * columns + j;
            grid[offset] + (grid[offset + 1] - grid[offset]) * fraction
        };
        let a = row(lower);
        let b = row(upper);
        a + (b - a) * t
    }

    fn effective_terms(&self, bsdf: &OpenPbrBsdf, fuzz: &Fuzz, w: Vec3) -> ([Rgb; 7], [f32; 3]) {
        let mut raw = [Rgb::ZERO; 7];
        let mut total = [0.0_f32; 3];
        for (k, contrib) in self.contributors.iter().enumerate() {
            let v = self.lookup_grid(&contrib.deficit, w);
            raw[k] = v;
            let a = v.to_array();
            for c in 0..3 {
                total[c] += a[c];
            }
        }
        if !self.has_delta {
            return (raw, [1.0; 3]);
        }
        let mu = precise_abs_z(w).max(1e-7);
        let cap = if let Some(lut) = &self.delta_cap_lut {
            lut.eval(mu)
        } else {
            let Some(optics) = bsdf.thin.as_deref() else {
                return (raw, [1.0; 3]);
            };
            let s_o = (1.0 - fuzz.energy(mu as f32)).max(0.0);
            if s_o <= 0.0 {
                return (raw, [0.0; 3]);
            }
            let w_up = Vec3::new(w.x, w.y, w.z.abs().max(1e-7));
            let f_w = Interface::new(mu, bsdf.ior[0]).reflectance;
            let v_r =
                bsdf.delta_values_unfuzzed(Side(false), w_up, reflect(w_up, Vec3::Z), f_w, 1.0);
            let v_t = if bsdf.transmits() && optics.transmission_continuous < 1.0 {
                bsdf.delta_values_unfuzzed(Side(false), w_up, -w_up, f_w, 1.0)
                    .transmission
            } else {
                Rgb::ZERO
            };
            let delta_sum = v_r.coat + v_r.specular + v_r.metallic + v_t;
            (Rgb::ONE - delta_sum).clamped_non_negative() * s_o
        };
        let capa = cap.to_array();
        let scale = std::array::from_fn(|c| {
            if total[c] > capa[c] && total[c] > 0.0 {
                capa[c] / total[c]
            } else {
                1.0
            }
        });
        (raw, scale)
    }

    fn probability(&self, bsdf: &OpenPbrBsdf, fuzz: &Fuzz, wo: Vec3) -> f32 {
        let (raw, scale) = self.effective_terms(bsdf, fuzz, wo);
        let mut sr = [0.0_f32; 3];
        let mut st = [0.0_f32; 3];
        for (k, contrib) in self.contributors.iter().enumerate() {
            let a = raw[k].to_array();
            let dst = if contrib.reflected { &mut sr } else { &mut st };
            for c in 0..3 {
                dst[c] += a[c] * scale[c];
            }
        }
        let max_d = sr.into_iter().chain(st).fold(0.0_f32, f32::max);
        if max_d > 0.0 {
            max_d.clamp(0.02, 0.5)
        } else {
            0.0
        }
    }

    fn pdf(&self, wi: Vec3) -> f32 {
        let hemi = if wi.z > 0.0 {
            1.0 - self.sample_trans_prob
        } else {
            self.sample_trans_prob
        };
        hemi * wi.z.abs() / PI
    }

    fn sample_with_lobe(
        &self,
        bsdf: &OpenPbrBsdf,
        fuzz: &Fuzz,
        wo: Vec3,
        u: f32,
        u_dir: [f32; 2],
    ) -> (Vec3, LobeKind) {
        let transmitted = self.sample_trans_prob > 0.0 && u < self.sample_trans_prob;
        let wi = cosine_sample(u_dir);
        let wi = if transmitted { flip_z(wi) } else { wi };
        let u_hemi = if transmitted {
            remap(u, self.sample_trans_prob)
        } else {
            remap(u - self.sample_trans_prob, 1.0 - self.sample_trans_prob)
        };
        let reflected = !transmitted;
        let lobes = self.return_lobes(bsdf, fuzz, wo, wi);
        let candidates: [(LobeKind, Rgb); 5] = if reflected {
            [
                (LobeKind::Coat, lobes.coat),
                (LobeKind::SpecularReflection, lobes.specular),
                (LobeKind::Metallic, lobes.metallic),
                (LobeKind::Diffuse, lobes.diffuse),
                (LobeKind::Subsurface, lobes.subsurface),
            ]
        } else {
            [
                (LobeKind::DielectricTransmission, lobes.transmission),
                (LobeKind::Subsurface, lobes.subsurface),
                (LobeKind::Coat, Rgb::ZERO),
                (LobeKind::Coat, Rgb::ZERO),
                (LobeKind::Coat, Rgb::ZERO),
            ]
        };
        let count = if reflected { 5 } else { 2 };
        let mut total = 0.0_f32;
        let mut weights = [0.0_f32; 5];
        for i in 0..count {
            let w = candidates[i]
                .1
                .to_array()
                .into_iter()
                .fold(0.0_f32, f32::max);
            weights[i] = w;
            total += w;
        }
        let mut lobe = LobeKind::Subsurface;
        if total > 0.0 {
            let target = u_hemi * total;
            let mut accum = 0.0_f32;
            for i in 0..count {
                if weights[i] <= 0.0 {
                    continue;
                }
                accum += weights[i];
                lobe = candidates[i].0;
                if target < accum {
                    break;
                }
            }
        } else {
            let mut fb_total = 0.0_f32;
            let mut fb_weights = [0.0_f32; 7];
            for (k, contrib) in self.contributors.iter().enumerate() {
                if contrib.reflected != reflected {
                    continue;
                }
                lobe = contrib.lobe;
                let w = contrib.mean.to_array().into_iter().fold(0.0_f32, f32::max);
                fb_weights[k] = w;
                fb_total += w;
            }
            if fb_total > 0.0 {
                let target = u_hemi * fb_total;
                let mut accum = 0.0_f32;
                for (k, contrib) in self.contributors.iter().enumerate() {
                    if contrib.reflected != reflected || fb_weights[k] <= 0.0 {
                        continue;
                    }
                    accum += fb_weights[k];
                    lobe = contrib.lobe;
                    if target < accum {
                        break;
                    }
                }
            }
        }
        (wi, lobe)
    }

    fn return_lobes(&self, bsdf: &OpenPbrBsdf, fuzz: &Fuzz, wo: Vec3, wi: Vec3) -> LobeValues {
        let reflected = wi.z > 0.0;
        let (raw_o, scale_o) = self.effective_terms(bsdf, fuzz, wo);
        let (raw_i, scale_i) = self.effective_terms(bsdf, fuzz, wi);
        let mut lobes = LobeValues::default();
        for (k, contrib) in self.contributors.iter().enumerate() {
            if contrib.reflected != reflected {
                continue;
            }
            let lo = raw_o[k].to_array();
            let ri = raw_i[k].to_array();
            let mean = contrib.mean.to_array();
            let val = Rgb::from_array(std::array::from_fn(|c| {
                if mean[c] > 0.0 {
                    (lo[c] * scale_o[c]) * (ri[c] * scale_i[c]) / (PI * mean[c])
                } else {
                    0.0
                }
            }));
            match contrib.lobe {
                LobeKind::Coat => lobes.coat += val,
                LobeKind::SpecularReflection => lobes.specular += val,
                LobeKind::Metallic => lobes.metallic += val,
                LobeKind::Diffuse => lobes.diffuse += val,
                LobeKind::Subsurface => lobes.subsurface += val,
                LobeKind::DielectricTransmission => lobes.transmission += val,
                LobeKind::Fuzz => lobes.fuzz += val,
            }
        }
        lobes
    }
}

fn self_spec_ms_scale(bsdf: &OpenPbrBsdf, optics: &ThinOptics) -> Rgb {
    (Rgb::ONE - optics.cross_scatter[0])
        * bsdf.dielectric_tint(Side(false))
        * bsdf.reflection_weight[0]
        * optics.reflection_continuous
}

#[derive(Debug, Clone)]
struct CoatSheetLayer {
    cosines: Box<[f64]>,
    azimuths: Box<[f32]>,
    trapped: Box<[Rgb]>,
    mean_delta: Rgb,
    scale: Rgb,
    // Per-lobe cavity return shares in slot order:
    // [SpecularReflection, Metallic, Diffuse, Subsurface(r), DielectricTransmission, Subsurface(t)].
    shares: [Rgb; 6],
    sample_trans_prob: f32,
    mu_min: f64,
    critical_mu: f64,
    smooth_deltas: bool,
    delta_cap_lut: Option<CosineLookup>,
    elevation_cdf: Option<ElevationCdf>,
}

impl CoatSheetLayer {
    fn build(
        bsdf: &OpenPbrBsdf,
        coat: &Coat,
        anisotropic: bool,
        smooth_deltas: bool,
        lanes: usize,
    ) -> Option<Self> {
        let optics = bsdf.thin.as_deref()?;
        let quadrant = std::f32::consts::FRAC_PI_2;
        let elev_count = if anisotropic { 16 } else { 24 };
        let mut cosines: Vec<f64> = (0..=elev_count)
            .map(|i| (i as f64 / elev_count as f64).powi(2).max(1e-7))
            .collect();
        let critical = Interface::critical_cosine(coat.eta);
        let critical_mu = if coat.smooth {
            critical.map_or(0.0, |m| m.clamp(1e-7, 1.0))
        } else {
            0.0
        };
        let all_critical = sheet_critical_cosines(bsdf, optics, Some(coat));
        let brackets = critical_brackets_f64(all_critical.clone());
        for &(mu_c, lo, hi) in &brackets {
            cosines.push(lo);
            cosines.push(hi);
            let is_coat_crit = critical.is_some_and(|c| (c - mu_c).abs() < 1e-6);
            if is_coat_crit {
                let span = (1.0 - mu_c).max(0.0);
                if coat.smooth {
                    let width = (2.0
                        * f64::from(bsdf.ggx.wide_alpha())
                            .max(f64::from(optics.transmission_ggx.wide_alpha()))
                        * coat.eta)
                        .clamp(1e-5, 0.25);
                    for factor in [0.25_f64, 0.5, 1.0, 2.0, 4.0, 8.0] {
                        let knot = mu_c + width * factor;
                        if knot > 1e-7 && knot < 1.0 {
                            cosines.push(knot);
                        }
                    }
                    for t in [
                        0.01_f64, 0.025, 0.045, 0.07, 0.10, 0.14, 0.19, 0.25, 0.33, 0.43, 0.55,
                        0.70, 0.85,
                    ] {
                        let knot = mu_c + span * t * t;
                        if knot > 1e-7 && knot < 1.0 {
                            cosines.push(knot);
                        }
                    }
                } else {
                    for t in [0.05_f64, 0.15, 0.3, 0.5] {
                        let knot = mu_c + span * t * t;
                        if knot > 1e-7 && knot < 1.0 {
                            cosines.push(knot);
                        }
                    }
                }
            } else {
                let cap = (1.0 - mu_c).max(0.0);
                if cap < 1e-2 {
                    for t in [0.25_f64, 0.5, 0.75] {
                        cosines.push((hi + cap * t * t).min(1.0));
                    }
                    for offset in [cap, 4.0 * cap, 16.0 * cap, 1e-3, 1e-2] {
                        cosines.push((lo - offset).max(1e-7));
                    }
                } else {
                    for offset in [1e-4_f64, 4e-4, 1.5e-3, 5e-3, 1.5e-2, 4e-2] {
                        cosines.push((lo - offset).max(1e-7));
                        cosines.push((hi + offset).min(1.0));
                    }
                }
            }
        }
        cosines.sort_unstable_by(f64::total_cmp);
        cosines.dedup();
        let azimuths: Box<[f32]> = if anisotropic {
            (0..=6).map(|i| quadrant * i as f32 / 6.0).collect()
        } else {
            vec![0.0].into_boxed_slice()
        };
        let columns = azimuths.len();
        let axes: Vec<(f32, f32)> = azimuths.iter().map(|phi| phi.sin_cos()).collect();

        // Precompute direct evaluators for each thin-sheet component.
        let has_spec = optics.reflection_continuous > 0.0
            && bsdf.reflection_weight[0] > 0.0
            && bsdf.dielectric_tint(Side(false)) != Rgb::ZERO;
        let has_metal = optics.metal.is_some();
        let has_trans = bsdf.transmits() && optics.transmission_continuous > 0.0;
        let has_diff_or_sub = bsdf.diffuse_weight > 0.0 || optics.subsurface != Rgb::ZERO;
        let has_sheet_delta = optics.reflection_continuous < 1.0
            || (bsdf.transmits() && optics.transmission_continuous < 1.0)
            || (bsdf.smooth && bsdf.metal_weight > 0.0);

        let mut crit_r = optics.critical_cosines(bsdf.ior[0], false);
        crit_r.extend(optics.critical_cosines(optics.opaque_ior, false));
        let refl_lut = has_spec.then(|| {
            CosineLookup::build(crit_r.clone(), 256, |cos| {
                bsdf.thin_coefficients(optics, Side(false), cos).0
            })
        });
        let metal_lut = has_metal.then(|| {
            CosineLookup::build(optics.critical_cosines(1.0, false), 256, |cos| {
                optics.metal_fresnel(cos, bsdf.metal, bsdf.specular) * bsdf.metal_weight
            })
        });
        let trans_lut = has_trans.then(|| {
            CosineLookup::build(optics.critical_cosines(bsdf.ior[0], false), 256, |cos| {
                bsdf.thin_coefficients(optics, Side(false), cos).1
            })
        });

        let ms_quad = sheet_quadrature_nodes(&all_critical, anisotropic, 96);
        let sheet_ms_r = if has_spec {
            optics.dielectric[0]
                .as_ref()
                .map(|t| coat_table_factors(t, coat, true, &ms_quad))
        } else {
            None
        };
        let op_ms_r =
            if has_spec && optics.transmission_weight > 0.0 && optics.transmission_weight < 1.0 {
                optics
                    .opaque_dielectric
                    .as_ref()
                    .map(|t| coat_table_factors(t, coat, true, &ms_quad))
            } else {
                None
            };
        let metal_ms_r = optics
            .metal
            .as_ref()
            .map(|t| coat_table_factors(t, coat, true, &ms_quad));
        let sheet_ms_t = if has_trans {
            optics
                .sheet_transmission
                .as_ref()
                .map(|t| coat_table_factors(t, coat, false, &ms_quad))
        } else {
            None
        };
        let spec_ms_scale = self_spec_ms_scale(bsdf, optics);

        let diff_layer = bsdf
            .thin_diffuse_layer
            .as_ref()
            .and_then(|layers| layers[0].as_ref());
        let diff_cdf = diff_layer.and_then(|l| l.survival_cdf.as_ref());
        let diff_samples: Vec<(Vec3, f32, Rgb, Rgb, f32, Rgb)> = if has_diff_or_sub {
            (0..128_u32)
                .map(|k| {
                    let u_dir = SobolSampler::new([0, 0], k, 0x3b17).next_2d();
                    let (wi, q_weight) = if let Some(cdf) = diff_cdf {
                        cdf.sample_with_weight(u_dir)
                    } else {
                        (cosine_sample(u_dir), 1.0)
                    };
                    let w_sample = (q_weight / 128.0) as f32;
                    let s_op = Rgb::ONE - bsdf.thin_opaque_albedo(optics, wi);
                    let a_leg = coat.leg_absorption(wi);
                    let r_c = coat.reflectance(wi);
                    let b = diff_layer.map_or(Rgb::ZERO, |l| l.blocked_direction(wi));
                    (wi, w_sample, s_op, a_leg, r_c, b)
                })
                .collect()
        } else {
            Vec::new()
        };

        let disks = &visible_disks()[..256];
        let inv_disks = (disks.len() as f32).recip();

        let eval_row = |mu: f64| -> Vec<(Rgb, [Rgb; 6], Rgb)> {
            let radius = (1.0 - mu * mu).max(0.0).sqrt();
            let mut row = Vec::with_capacity(columns);
            for &(sin, cos) in &axes {
                let wo_d =
                    DVec3::new(radius * f64::from(cos), radius * f64::from(sin), mu).normalize();
                let wo = wo_d.as_vec3();
                let mut trapped = Rgb::ZERO;
                let mut escaped = Rgb::ZERO;
                // Per-lobe substrate albedos:
                // 0: SpecularReflection, 1: Metallic, 2: Diffuse, 3: Subsurface (r),
                // 4: DielectricTransmission, 5: Subsurface (t).
                let mut a_slots = [Rgb::ZERO; 6];

                // 1. Diffuse + subsurface via precomputed Sobol directions.
                if !diff_samples.is_empty() {
                    let s_op_wo = Rgb::ONE - bsdf.thin_opaque_albedo(optics, wo);
                    let b_wo = diff_layer.map_or(Rgb::ZERO, |l| l.blocked_direction(wo));
                    let avg_def = diff_layer.map_or(Rgb::ZERO, |l| l.average_deficit);
                    let mut d_trp = Rgb::ZERO;
                    let mut d_esc = Rgb::ZERO;
                    let mut d_diff = Rgb::ZERO;
                    let mut d_sub_r = Rgb::ZERO;
                    let mut d_sub_t = Rgb::ZERO;
                    for &(wi, w_sample, s_op_wi, a_leg, r_c, b_wi) in &diff_samples {
                        let surv = multiply_color(s_op_wo, s_op_wi);
                        let layer_ret = if bsdf.multiscatter && avg_def != Rgb::ZERO {
                            let bo = b_wo.to_array();
                            let bi = b_wi.to_array();
                            let dn = avg_def.to_array();
                            Rgb::from_array(std::array::from_fn(|c| {
                                if dn[c] > 0.0 {
                                    bo[c] * bi[c] / dn[c]
                                } else {
                                    0.0
                                }
                            }))
                        } else {
                            Rgb::ZERO
                        };
                        let ad_r = multiply_color(a_leg, coat.darkening[0]);
                        if bsdf.diffuse_weight > 0.0 {
                            let mut base = eon(
                                bsdf.base_color,
                                bsdf.diffuse_roughness,
                                wo,
                                wi,
                                bsdf.multiscatter,
                            ) * PI;
                            base += multiply_color(bsdf.diffuse_return_color, layer_ret);
                            let w = multiply_color(scale_color(base, bsdf.diffuse_weight), surv)
                                * w_sample;
                            let arr = multiply_color(w, ad_r);
                            d_trp += arr * r_c;
                            d_esc += arr * (1.0 - r_c);
                            d_diff += w;
                        }
                        if optics.subsurface != Rgb::ZERO {
                            let mut sub =
                                eon(Rgb::ONE, bsdf.diffuse_roughness, wo, wi, bsdf.multiscatter)
                                    * PI;
                            sub += multiply_color(optics.subsurface_color, layer_ret);
                            let sub_base =
                                multiply_color(multiply_color(optics.subsurface, sub), surv)
                                    * w_sample;
                            let w_r = scale_color(sub_base, optics.subsurface_reflect);
                            let w_t = scale_color(sub_base, optics.subsurface_transmit);
                            let arr = multiply_color(w_r, ad_r) + multiply_color(w_t, a_leg);
                            d_trp += arr * r_c;
                            d_esc += arr * (1.0 - r_c);
                            d_sub_r += w_r;
                            d_sub_t += w_t;
                        }
                    }
                    trapped += d_trp;
                    escaped += d_esc;
                    a_slots[2] += d_diff;
                    a_slots[3] += d_sub_r;
                    a_slots[5] += d_sub_t;
                }

                // 2. Single-scatter specular + metal via shared GGX VNDF disks.
                if refl_lut.is_some() || metal_lut.is_some() {
                    let sampler = bsdf.ggx.visible_sampler(wo);
                    let masking = bsdf.ggx.outgoing_masking(wo);
                    let mut s_trp = Rgb::ZERO;
                    let mut s_esc = Rgb::ZERO;
                    let mut s_spec = Rgb::ZERO;
                    let mut s_metal = Rgb::ZERO;
                    for disk in disks {
                        let (half, cos_h) = sampler.sample_disk_with_cosine(disk, wo_d);
                        let dot = wo.dot(half);
                        let wi = 2.0 * dot * half - wo;
                        if wi.z <= 0.0 {
                            continue;
                        }
                        let g = masking.ratio(wi);
                        if g <= 0.0 {
                            continue;
                        }
                        let w_spec = refl_lut.as_ref().map_or(Rgb::ZERO, |lut| {
                            lut.eval(cos_h) * (optics.reflection_continuous * g)
                        });
                        let w_metal = metal_lut
                            .as_ref()
                            .map_or(Rgb::ZERO, |lut| lut.eval(cos_h) * g);
                        let w = w_spec + w_metal;
                        let arr = multiply_color(
                            w,
                            multiply_color(coat.leg_absorption(wi), coat.darkening[0]),
                        );
                        let r_c = coat.reflectance(wi);
                        s_trp += arr * r_c;
                        s_esc += arr * (1.0 - r_c);
                        s_spec += w_spec;
                        s_metal += w_metal;
                    }
                    trapped += s_trp * inv_disks;
                    escaped += s_esc * inv_disks;
                    a_slots[0] += s_spec * inv_disks;
                    a_slots[1] += s_metal * inv_disks;
                }

                // 3. Single-scatter sheet transmission via transmission_ggx VNDF disks.
                if let Some(lut) = &trans_lut {
                    let t_ggx = optics.transmission_ggx;
                    let sampler = t_ggx.visible_sampler(wo);
                    let masking = t_ggx.outgoing_masking(wo);
                    let scale_wo = bsdf.transmission_guard_scale(optics, Side(false), wo);
                    let mut s_trp = Rgb::ZERO;
                    let mut s_esc = Rgb::ZERO;
                    let mut s_trans = Rgb::ZERO;
                    for disk in disks {
                        let (half, cos_h) = sampler.sample_disk_with_cosine(disk, wo_d);
                        let dot = wo.dot(half);
                        let v_wi = 2.0 * dot * half - wo;
                        if v_wi.z <= 0.0 {
                            continue;
                        }
                        let g = masking.ratio(v_wi);
                        if g <= 0.0 {
                            continue;
                        }
                        let guard = minimum(
                            scale_wo,
                            bsdf.transmission_guard_scale(optics, Side(false), v_wi),
                        );
                        let w = lut.eval(cos_h) * (g * optics.transmission_continuous) * guard;
                        let arr = multiply_color(w, coat.leg_absorption(v_wi));
                        let r_c = coat.reflectance(v_wi);
                        s_trp += arr * r_c;
                        s_esc += arr * (1.0 - r_c);
                        s_trans += w;
                    }
                    trapped += s_trp * inv_disks;
                    escaped += s_esc * inv_disks;
                    a_slots[4] += s_trans * inv_disks;
                }

                // 4. Exact separable multi-scatter returns.
                if let Some((tf, ef)) = sheet_ms_r
                    && let Some(table) = optics.dielectric[0].as_ref()
                {
                    let share =
                        if optics.transmission_weight > 0.0 && optics.transmission_weight < 1.0 {
                            optics.transmission_weight
                        } else {
                            1.0
                        };
                    let l = multiply_color(table.at(wo).loss, spec_ms_scale * share);
                    trapped += multiply_color(l, tf);
                    escaped += multiply_color(l, ef);
                    a_slots[0] += l;
                }
                if let Some((tf, ef)) = op_ms_r
                    && let Some(table) = optics.opaque_dielectric.as_ref()
                {
                    let share = 1.0 - optics.transmission_weight;
                    let l = multiply_color(table.at(wo).loss, spec_ms_scale * share);
                    trapped += multiply_color(l, tf);
                    escaped += multiply_color(l, ef);
                    a_slots[0] += l;
                }
                if let Some((tf, ef)) = metal_ms_r
                    && let Some(table) = optics.metal.as_ref()
                {
                    let l = table.at(wo).loss * bsdf.metal_weight;
                    trapped += multiply_color(l, tf);
                    escaped += multiply_color(l, ef);
                    a_slots[1] += l;
                }
                if let Some((tf, ef)) = sheet_ms_t
                    && let Some(table) = optics.sheet_transmission.as_ref()
                {
                    let l =
                        table.at(wo).loss * (optics.dielectric_weight * optics.transmission_weight);
                    trapped += multiply_color(l, tf);
                    escaped += multiply_color(l, ef);
                    a_slots[4] += l;
                }

                // 5. Analytic delta masses (exact pointwise).
                let (r_spec_d, r_metal_d, t_sheet_d) = if has_sheet_delta {
                    bsdf.smooth_sheet_deltas(optics, Side(false), wo)
                } else {
                    (Rgb::ZERO, Rgb::ZERO, Rgb::ZERO)
                };
                let (smooth_rs, smooth_ts) = (unit(r_spec_d + r_metal_d), unit(t_sheet_d));
                if !smooth_deltas && (smooth_rs != Rgb::ZERO || smooth_ts != Rgb::ZERO) {
                    let r_c = coat.reflectance(wo);
                    let a_leg = coat.leg_absorption(wo);
                    let arr_r = multiply_color(smooth_rs, multiply_color(a_leg, coat.darkening[0]));
                    let arr_t = multiply_color(smooth_ts, a_leg);
                    trapped += (arr_r + arr_t) * r_c;
                    escaped += (arr_r + arr_t) * (1.0 - r_c);
                    let rs_raw = (r_spec_d + r_metal_d).to_array();
                    let rs_clamped = smooth_rs.to_array();
                    let rs_scale: [f32; 3] = std::array::from_fn(|c| {
                        if rs_raw[c] > 0.0 {
                            rs_clamped[c] / rs_raw[c]
                        } else {
                            0.0
                        }
                    });
                    let sp_d = r_spec_d.to_array();
                    let mt_d = r_metal_d.to_array();
                    a_slots[0] += Rgb::from_array(std::array::from_fn(|c| sp_d[c] * rs_scale[c]));
                    a_slots[1] += Rgb::from_array(std::array::from_fn(|c| mt_d[c] * rs_scale[c]));
                    a_slots[4] += smooth_ts;
                }

                let escaped_avg = escaped.clamped_non_negative();
                let trapped_avg = trapped.clamped_non_negative();
                for slot in &mut a_slots {
                    *slot = slot.clamped_non_negative();
                }
                let ar_raw = (a_slots[0] + a_slots[1] + a_slots[2] + a_slots[3]).to_array();
                let at_raw = (a_slots[4] + a_slots[5]).to_array();
                let ar_scale: [f32; 3] = std::array::from_fn(|c| {
                    if ar_raw[c] > 1.0 {
                        ar_raw[c].recip()
                    } else {
                        1.0
                    }
                });
                let at_scale: [f32; 3] = std::array::from_fn(|c| {
                    if at_raw[c] > 1.0 {
                        at_raw[c].recip()
                    } else {
                        1.0
                    }
                });
                for slot in &mut a_slots[..4] {
                    let a = slot.to_array();
                    *slot = Rgb::from_array(std::array::from_fn(|c| a[c] * ar_scale[c]));
                }
                for slot in &mut a_slots[4..] {
                    let a = slot.to_array();
                    *slot = Rgb::from_array(std::array::from_fn(|c| a[c] * at_scale[c]));
                }
                let ar_avg = unit(a_slots[0] + a_slots[1] + a_slots[2] + a_slots[3]);
                let at_avg = unit(a_slots[4] + a_slots[5]);
                let (q, rho_node) = if smooth_deltas {
                    // All-delta cavity paths are summed analytically in delta_values.
                    // Restore only the continuous and delta-to-continuous remainder.
                    let f_coat = Interface::new(mu, coat.eta).reflectance;
                    let a_leg_wo = coat.leg_absorption(wo);
                    let a_two_wo = multiply_color(a_leg_wo, a_leg_wo).to_array();
                    let s_d = unit(smooth_rs + smooth_ts).to_array();
                    let esc = escaped_avg.to_array();
                    let trp = trapped_avg.to_array();
                    let q_arr = std::array::from_fn(|c| {
                        let sd = f64::from(s_d[c]);
                        let a2 = f64::from(a_two_wo[c]);
                        let c_wo = f64::from(f_coat) * a2;
                        let denom = (1.0 - c_wo * sd).max(1e-6);
                        let cont_arr = f64::from(esc[c]) + f64::from(trp[c]);
                        let q_raw = f64::from(trp[c]) + c_wo * sd * cont_arr / denom;
                        let delta_budget = f64::from(1.0 - f_coat) * a2 * sd / denom;
                        let q_cap = (1.0 - f64::from(esc[c]) - delta_budget).max(0.0);
                        q_raw.min(q_cap).max(0.0) as f32
                    });
                    (
                        Rgb::from_array(q_arr),
                        unit(ar_avg + at_avg + smooth_rs + smooth_ts),
                    )
                } else {
                    (
                        minimum(trapped_avg, (Rgb::ONE - escaped_avg).clamped_non_negative()),
                        unit(ar_avg + at_avg),
                    )
                };
                row.push((q, a_slots, rho_node));
            }
            row
        };

        let eval_many = |mus: &[f64]| -> Vec<Vec<(Rgb, [Rgb; 6], Rgb)>> {
            if lanes > 1 && mus.len() >= 4 {
                let chunk = mus.len().div_ceil(lanes);
                let eval_ref = &eval_row;
                std::thread::scope(|scope| {
                    let handles: Vec<_> = mus
                        .chunks(chunk)
                        .map(|slice| {
                            scope.spawn(move || {
                                slice.iter().map(|&mu| eval_ref(mu)).collect::<Vec<_>>()
                            })
                        })
                        .collect();
                    handles
                        .into_iter()
                        .flat_map(|h| h.join().unwrap())
                        .collect()
                })
            } else {
                mus.iter().map(|&mu| eval_row(mu)).collect()
            }
        };

        let mut rows = eval_many(&cosines);

        // Adaptively bisect intervals where the interpolant overshoots the
        // midpoint (e.g. narrow sheets crossing a smooth coat critical angle).
        let mut added_total = 0usize;
        for _ in 0..3 {
            if added_total >= 24 {
                break;
            }
            let mut candidates: Vec<(usize, f64)> = Vec::new();
            for i in 0..cosines.len() - 1 {
                let lo = cosines[i];
                let hi = cosines[i + 1];
                let min_span = if 1.0 - hi < 1e-3 { 1e-12 } else { 1e-5 };
                if hi - lo <= min_span {
                    continue;
                }
                let steep = (0..columns).any(|j| {
                    let a = rows[i][j].0.to_array();
                    let b = rows[i + 1][j].0.to_array();
                    (0..3).any(|c| (a[c] - b[c]).abs() > 0.015)
                });
                if !steep {
                    continue;
                }
                let mid = if critical_mu > 0.0 && lo >= critical_mu {
                    let u_lo = (lo - critical_mu).max(0.0).sqrt();
                    let u_hi = (hi - critical_mu).max(0.0).sqrt();
                    let u_m = 0.5 * (u_lo + u_hi);
                    critical_mu + u_m * u_m
                } else {
                    0.5 * (lo + hi)
                };
                if mid > lo && mid < hi {
                    candidates.push((i, mid));
                }
            }
            if candidates.is_empty() {
                break;
            }
            let mid_mus: Vec<f64> = candidates.iter().map(|&(_, m)| m).collect();
            let mid_rows = eval_many(&mid_mus);
            let mut to_insert = Vec::new();
            for ((idx, mid), mid_row) in candidates.into_iter().zip(mid_rows) {
                let needs_split = (0..columns).any(|j| {
                    let a = rows[idx][j].0.to_array();
                    let b = rows[idx + 1][j].0.to_array();
                    let m = mid_row[j].0.to_array();
                    (0..3).any(|c| {
                        let chord = 0.5 * (a[c] + b[c]);
                        chord - m[c] > 0.002 || (chord - m[c]).abs() > 0.005
                    })
                });
                if needs_split {
                    to_insert.push((idx, mid, mid_row));
                    added_total += 1;
                    if added_total >= 24 {
                        break;
                    }
                }
            }
            if to_insert.is_empty() {
                break;
            }
            let mut new_cosines = Vec::with_capacity(cosines.len() + to_insert.len());
            let mut new_rows = Vec::with_capacity(rows.len() + to_insert.len());
            let mut ins = to_insert.into_iter().peekable();
            for (i, (mu, row)) in cosines.into_iter().zip(rows).enumerate() {
                new_cosines.push(mu);
                new_rows.push(row);
                if let Some(&(target, _, _)) = ins.peek()
                    && target == i
                {
                    let (_, mid, mid_row) = ins.next().unwrap();
                    new_cosines.push(mid);
                    new_rows.push(mid_row);
                }
            }
            cosines = new_cosines;
            rows = new_rows;
        }
        let cosines = cosines.into_boxed_slice();

        let mut trapped_grid = Vec::with_capacity(cosines.len() * columns);
        let mut slot_grid = Vec::with_capacity(cosines.len() * columns);
        let mut rho_grid = Vec::with_capacity(cosines.len() * columns);
        for row in rows {
            for (q, a_slots, rho) in row {
                trapped_grid.push(q);
                slot_grid.push(a_slots);
                rho_grid.push(rho);
            }
        }

        let mut a_avg = [[0.0_f64; 3]; 6];
        let mut rho_avg = [0.0_f64; 3];
        for (i, pair) in cosines.windows(2).enumerate() {
            let [a, b] = [pair[0], pair[1]];
            for j in 0..columns {
                let az_weight = if columns == 1 {
                    1.0
                } else {
                    f64::from(azimuths[(j + 1).min(columns - 1)] - azimuths[j.saturating_sub(1)])
                        / (2.0 * f64::from(quadrant))
                };
                let scale = (b - a) * az_weight / 3.0;
                let lo = i * columns + j;
                let hi = (i + 1) * columns + j;
                let w_lo = (2.0 * a + b) * scale;
                let w_hi = (a + 2.0 * b) * scale;
                for k in 0..6 {
                    let sl = slot_grid[lo][k].to_array();
                    let sh = slot_grid[hi][k].to_array();
                    for c in 0..3 {
                        a_avg[k][c] += f64::from(sl[c]) * w_lo + f64::from(sh[c]) * w_hi;
                    }
                }
                let rl = rho_grid[lo].to_array();
                let rh = rho_grid[hi].to_array();
                for c in 0..3 {
                    rho_avg[c] += f64::from(rl[c]) * w_lo + f64::from(rh[c]) * w_hi;
                }
            }
        }
        let a_avg: [Rgb; 6] = std::array::from_fn(|k| Rgb::from_array(a_avg[k].map(|v| v as f32)));
        let rho_avg = Rgb::from_array(rho_avg.map(|v| v as f32));

        let mu_min = if coat.smooth {
            critical.map_or(0.0, |m| m.next_down().max(0.0))
        } else {
            0.0
        };
        let delta_cap_lut = (smooth_deltas
            && (!bsdf.base_is_anisotropic()
                || (optics.reflection_continuous == 0.0 && optics.transmission_continuous == 0.0)))
            .then(|| {
                CosineLookup::build(all_critical.clone(), 256, |cos| {
                    let mu = cos.clamp(1e-7, 1.0);
                    let sin = (1.0 - mu * mu).max(0.0).sqrt();
                    let w_up = DVec3::new(sin, 0.0, mu).as_vec3();
                    let (r_spec_d, r_metal_d, t_sheet_d) =
                        bsdf.smooth_sheet_deltas(optics, Side(false), w_up);
                    let f_coat = Interface::new(mu, coat.eta).reflectance;
                    let a_leg = coat.leg_absorption(w_up);
                    let a_two = multiply_color(a_leg, a_leg).to_array();
                    let s_d = unit(r_spec_d + r_metal_d + t_sheet_d).to_array();
                    Rgb::from_array(std::array::from_fn(|c| {
                        let sd = f64::from(s_d[c]);
                        let a2 = f64::from(a_two[c]);
                        let c_w = f64::from(f_coat) * a2;
                        let denom = (1.0 - c_w * sd).max(1e-6);
                        let delta_budget = f64::from(1.0 - f_coat) * a2 * sd / denom;
                        (1.0 - delta_budget).max(0.0) as f32
                    }))
                })
            });
        let mut layer = Self {
            cosines,
            azimuths,
            trapped: trapped_grid.into_boxed_slice(),
            mean_delta: Rgb::ZERO,
            scale: Rgb::ZERO,
            shares: [Rgb::ZERO; 6],
            sample_trans_prob: 0.0,
            mu_min,
            critical_mu,
            smooth_deltas,
            delta_cap_lut,
            elevation_cdf: None,
        };

        // Integrate mean_delta, coat reflectance, and round-trip coat absorption
        // directly against exact coat.leg_transmission and effective_q, splitting
        // at all coat, thin-film, and substrate critical cosines.
        let quad_nodes = sheet_quadrature_nodes(&all_critical, anisotropic, 256);
        let mut mean_delta = [0.0_f64; 3];
        let mut a_two_avg = [0.0_f64; 3];
        let mut r_coat_avg = 0.0_f64;
        for &(w, weight) in &quad_nodes {
            r_coat_avg += f64::from(coat.reflectance(w)) * weight;
            let a_leg = coat.leg_absorption(w);
            let a_two = multiply_color(a_leg, a_leg).to_array();
            let t_c = coat.leg_transmission(w);
            let d = multiply_color(t_c, layer.effective_q(bsdf, coat, w)).to_array();
            for c in 0..3 {
                a_two_avg[c] += f64::from(a_two[c]) * weight;
                mean_delta[c] += f64::from(d[c]) * weight;
            }
        }
        let mean_delta = Rgb::from_array(mean_delta.map(|v| v as f32));
        if mean_delta == Rgb::ZERO {
            return None;
        }
        let rho_sheet = unit(rho_avg);
        let rc = r_coat_avg.clamp(0.0, 1.0 - 1e-6);
        let scale = Rgb::from_array(std::array::from_fn(|c| {
            let rho = f64::from(rho_sheet.to_array()[c]);
            let a2 = a_two_avg[c].clamp(0.0, 1.0);
            let k = (rho * a2 * (1.0 - rc) / (1.0 - rho * a2 * rc).max(1e-6)).clamp(0.0, 1.0);
            (f64::from(coat.weight) * k) as f32
        }));
        if scale == Rgb::ZERO {
            return None;
        }
        let total_a = (a_avg[0] + a_avg[1] + a_avg[2] + a_avg[3] + a_avg[4] + a_avg[5]).to_array();
        let shares: [Rgb; 6] = std::array::from_fn(|k| {
            let ak = a_avg[k].to_array();
            Rgb::from_array(std::array::from_fn(|c| {
                if ak[c] > 0.0 && total_a[c] > 0.0 {
                    (ak[c] / total_a[c]).clamp(0.0, 1.0)
                } else {
                    0.0
                }
            }))
        });
        let trans_share = shares[4] + shares[5];
        let refl_share = shares[0] + shares[1] + shares[2] + shares[3];
        let max_t = trans_share.to_array().into_iter().fold(0.0_f32, f32::max);
        let max_r = refl_share.to_array().into_iter().fold(0.0_f32, f32::max);
        let sample_trans_prob = match (max_r > 0.0, max_t > 0.0) {
            (true, true) => max_t.clamp(0.02, 0.98),
            (false, true) => 1.0,
            _ => 0.0,
        };
        // Build an exact piecewise-constant elevation CDF in mu^2 over the
        // escape cone [mu_min, 1] matching coat.leg_transmission(w) * effective_q(w),
        // with a relative defensive floor so narrow critical cones retain full
        // sampling density and low variance.
        let elevation_cdf = ElevationCdf::from_knots(&layer.cosines, mu_min, 0.01, |mu| {
            let rad = (1.0 - mu * mu).max(0.0).sqrt();
            let mut row_max = 0.0_f64;
            for &(sin, cos) in &axes {
                let w = DVec3::new(rad * f64::from(cos), rad * f64::from(sin), mu).as_vec3();
                let d = multiply_color(coat.leg_transmission(w), layer.effective_q(bsdf, coat, w))
                    .to_array()
                    .into_iter()
                    .fold(0.0_f32, f32::max);
                row_max = row_max.max(f64::from(d));
            }
            row_max
        });

        layer.mean_delta = mean_delta;
        layer.scale = scale;
        layer.shares = shares;
        layer.sample_trans_prob = sample_trans_prob;
        layer.elevation_cdf = elevation_cdf;
        Some(layer)
    }

    fn at(&self, w: Vec3) -> Rgb {
        let mu = precise_abs_z(w);
        let upper = self
            .cosines
            .partition_point(|&x| x < mu)
            .clamp(1, self.cosines.len() - 1);
        let lower = upper - 1;
        let t = if self.critical_mu > 0.0
            && mu >= self.critical_mu
            && self.cosines[lower] >= self.critical_mu
        {
            let u_lo = (self.cosines[lower] - self.critical_mu).max(0.0).sqrt();
            let u_hi = (self.cosines[upper] - self.critical_mu).max(0.0).sqrt();
            let u = (mu - self.critical_mu).max(0.0).sqrt();
            ((u - u_lo) / (u_hi - u_lo).max(f64::MIN_POSITIVE)).clamp(0.0, 1.0) as f32
        } else {
            ((mu - self.cosines[lower]) / (self.cosines[upper] - self.cosines[lower]))
                .clamp(0.0, 1.0) as f32
        };
        let columns = self.azimuths.len();
        if columns == 1 {
            return self.trapped[lower] + (self.trapped[upper] - self.trapped[lower]) * t;
        }
        let phi = w.y.abs().atan2(w.x.abs());
        let j = self
            .azimuths
            .partition_point(|&x| x < phi)
            .clamp(1, columns - 1)
            - 1;
        let fraction =
            ((phi - self.azimuths[j]) / (self.azimuths[j + 1] - self.azimuths[j])).clamp(0.0, 1.0);
        let row = |i: usize| {
            let offset = i * columns + j;
            self.trapped[offset] + (self.trapped[offset + 1] - self.trapped[offset]) * fraction
        };
        let a = row(lower);
        let b = row(upper);
        a + (b - a) * t
    }

    fn effective_q(&self, bsdf: &OpenPbrBsdf, coat: &Coat, w: Vec3) -> Rgb {
        let q = self.at(w);
        if !self.smooth_deltas {
            return q;
        }
        let mu = precise_abs_z(w).max(1e-7);
        if let Some(lut) = &self.delta_cap_lut {
            return minimum(q, lut.eval(mu));
        }
        let Some(optics) = bsdf.thin.as_deref() else {
            return q;
        };
        let w_up = Vec3::new(w.x, w.y, w.z.abs().max(1e-7));
        let (r_spec_d, r_metal_d, t_sheet_d) = bsdf.smooth_sheet_deltas(optics, Side(false), w_up);
        let f_coat = Interface::new(mu, coat.eta).reflectance;
        let a_leg = coat.leg_absorption(w_up);
        let a_two = multiply_color(a_leg, a_leg).to_array();
        let s_d = unit(r_spec_d + r_metal_d + t_sheet_d).to_array();
        let q_arr = q.to_array();
        Rgb::from_array(std::array::from_fn(|c| {
            let sd = f64::from(s_d[c]);
            let a2 = f64::from(a_two[c]);
            let c_w = f64::from(f_coat) * a2;
            let denom = (1.0 - c_w * sd).max(1e-6);
            let delta_budget = f64::from(1.0 - f_coat) * a2 * sd / denom;
            let cap = (1.0 - delta_budget).max(0.0) as f32;
            q_arr[c].min(cap)
        }))
    }

    fn probability(&self, bsdf: &OpenPbrBsdf, coat: &Coat, wo: Vec3) -> f32 {
        let delta = multiply_color(coat.leg_transmission(wo), self.effective_q(bsdf, coat, wo));
        let energy = multiply_color(delta, self.scale)
            .to_array()
            .into_iter()
            .fold(0.0_f32, f32::max);
        if energy > 0.0 {
            energy.clamp(0.02, 0.5)
        } else {
            0.0
        }
    }

    fn pdf(&self, wi: Vec3) -> f32 {
        let hemi = if wi.z > 0.0 {
            1.0 - self.sample_trans_prob
        } else {
            self.sample_trans_prob
        };
        if let Some(cdf) = &self.elevation_cdf {
            return hemi * cdf.pdf(wi);
        }
        let mu = precise_abs_z(wi);
        if self.mu_min > 0.0 && mu <= self.mu_min {
            return 0.0;
        }
        let norm = if self.mu_min > 0.0 {
            std::f64::consts::PI * (1.0 - self.mu_min) * (1.0 + self.mu_min)
        } else {
            std::f64::consts::PI
        };
        hemi * (mu / norm) as f32
    }

    fn sample_with_lobe(
        &self,
        bsdf: &OpenPbrBsdf,
        coat: &Coat,
        wo: Vec3,
        u: f32,
        u_dir: [f32; 2],
    ) -> (Vec3, LobeKind) {
        let wi = if let Some(cdf) = &self.elevation_cdf {
            cdf.sample(u_dir)
        } else if self.mu_min > 0.0 {
            ElevationCdf::cone(self.mu_min).sample(u_dir)
        } else {
            cosine_sample(u_dir)
        };
        let transmitted = self.sample_trans_prob > 0.0 && u < self.sample_trans_prob;
        let wi = if transmitted { flip_z(wi) } else { wi };
        let u_hemi = if transmitted {
            remap(u, self.sample_trans_prob)
        } else {
            remap(u - self.sample_trans_prob, 1.0 - self.sample_trans_prob)
        };
        let lobes = self.return_lobes(bsdf, coat, wo, wi);
        let candidates: [(LobeKind, Rgb); 4] = if !transmitted {
            [
                (LobeKind::SpecularReflection, lobes.specular),
                (LobeKind::Metallic, lobes.metallic),
                (LobeKind::Diffuse, lobes.diffuse),
                (LobeKind::Subsurface, lobes.subsurface),
            ]
        } else {
            [
                (LobeKind::DielectricTransmission, lobes.transmission),
                (LobeKind::Subsurface, lobes.subsurface),
                (LobeKind::Subsurface, Rgb::ZERO),
                (LobeKind::Subsurface, Rgb::ZERO),
            ]
        };
        let count = if !transmitted { 4 } else { 2 };
        let mut total = 0.0_f32;
        let mut weights = [0.0_f32; 4];
        for i in 0..count {
            let w = candidates[i]
                .1
                .to_array()
                .into_iter()
                .fold(0.0_f32, f32::max);
            weights[i] = w;
            total += w;
        }
        let mut lobe = LobeKind::Subsurface;
        if total > 0.0 {
            let target = u_hemi * total;
            let mut accum = 0.0_f32;
            for i in 0..count {
                if weights[i] <= 0.0 {
                    continue;
                }
                accum += weights[i];
                lobe = candidates[i].0;
                if target < accum {
                    break;
                }
            }
        } else {
            let share_indices = if !transmitted { 0..4 } else { 4..6 };
            let share_kinds = [
                LobeKind::SpecularReflection,
                LobeKind::Metallic,
                LobeKind::Diffuse,
                LobeKind::Subsurface,
                LobeKind::DielectricTransmission,
                LobeKind::Subsurface,
            ];
            let mut fb_total = 0.0_f32;
            let mut fb_weights = [0.0_f32; 6];
            for k in share_indices.clone() {
                let w = self.shares[k]
                    .to_array()
                    .into_iter()
                    .fold(0.0_f32, f32::max);
                if w > 0.0 {
                    lobe = share_kinds[k];
                    fb_weights[k] = w;
                    fb_total += w;
                }
            }
            if fb_total > 0.0 {
                let target = u_hemi * fb_total;
                let mut accum = 0.0_f32;
                for k in share_indices {
                    if fb_weights[k] <= 0.0 {
                        continue;
                    }
                    accum += fb_weights[k];
                    lobe = share_kinds[k];
                    if target < accum {
                        break;
                    }
                }
            }
        }
        (wi, lobe)
    }

    fn return_lobes(&self, bsdf: &OpenPbrBsdf, coat: &Coat, wo: Vec3, wi: Vec3) -> LobeValues {
        let left =
            multiply_color(coat.leg_transmission(wo), self.effective_q(bsdf, coat, wo)).to_array();
        let right =
            multiply_color(coat.leg_transmission(wi), self.effective_q(bsdf, coat, wi)).to_array();
        let mean = self.mean_delta.to_array();
        let scale = self.scale.to_array();
        let base = Rgb::from_array(std::array::from_fn(|c| {
            if mean[c] > 0.0 && scale[c] > 0.0 {
                scale[c] * left[c] * right[c] / (PI * mean[c])
            } else {
                0.0
            }
        }));
        let mut lobes = LobeValues::default();
        if wi.z > 0.0 {
            lobes.specular = multiply_color(base, self.shares[0]);
            lobes.metallic = multiply_color(base, self.shares[1]);
            lobes.diffuse = multiply_color(base, self.shares[2]);
            lobes.subsurface = multiply_color(base, self.shares[3]);
        } else {
            lobes.transmission = multiply_color(base, self.shares[4]);
            lobes.subsurface = multiply_color(base, self.shares[5]);
        }
        lobes
    }
}
