use std::f32::consts::PI;
use std::fmt;

use physalis_math::{DVec3, Rgb, Sampler, SobolSampler, Vec3};

use crate::OpenPbrParams;
use crate::energy::{
    AlbedoTable, DielectricEnergy, conductor_fresnel, conductor_return, loss_shape, visible_disks,
};
use crate::layers::{Coat, DELTA_ROUGHNESS, Fuzz, average_fresnel};
use crate::microfacet::{Ggx, Interface, Refraction, cosine_sample, reflect, reflection_half};

use crate::thin::{DirectionalTable, ThinOptics, minimum, unit};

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

/// Validated OpenPBR core material with precomputed GGX directional albedos.
///
/// Directions point away from the surface in a right-handed local frame with
/// +Z facing the exterior. The sign of wo.z selects the incident medium.
/// Construct once and reuse across shading queries.
///
/// Coat reflection and substrate attenuation are symmetric in the two
/// exterior reflection directions. Fuzz uses a reciprocal symmetrization of
/// the MaterialX LTC fit with directional energy compensation, paired with
/// symmetric substrate attenuation and reciprocal energy return for diffuse,
/// thin-walled subsurface, and rough metallic substrates across bare, partial
/// thin-film, full thin-film, and thin-walled materials. The conditional
/// sampling density integrates to one.
#[derive(Debug, Clone)]
pub struct OpenPbrBsdf {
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
    dielectric_energy: Option<DielectricEnergy>,
    opaque_exterior_energy: Option<(AlbedoTable, f32)>,
    mixture: [[f32; 3]; 2],
    diffuse_layer: Option<[DiffuseLayer; 2]>,
    thin_diffuse_layer: Option<[Option<ThinDiffuseLayer>; 2]>,
    coat: Option<Box<Coat>>,
    coat_sheet_layer: Option<Box<CoatSheetLayer>>,
    thin_sheet_fuzz: Option<Box<ThinSheetFuzzLayer>>,
    fuzz: Option<Box<Fuzz>>,
    thin: Option<Box<ThinOptics>>,
    bare_mix: Option<(Box<Self>, f32)>,
    diffuse_fraction: f32,
    layered: bool,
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
        let ior = effective_base_ior(params);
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
            let bare_lanes = lanes / 2;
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
        // Build the unfuzzed coat-sheet cavity first, then measure reciprocal
        // fuzz compensation over the combined coated sheet.
        bsdf.coat_sheet_layer = bsdf.build_coat_sheet_layer(lanes);
        bsdf.thin_sheet_fuzz = bsdf.build_thin_sheet_fuzz_layer(lanes);
        if bsdf
            .thin
            .as_ref()
            .is_some_and(|optics| optics.film.is_some())
            && params.thin_film_weight < 1.0
        {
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
            bare.coat_sheet_layer = bare.build_coat_sheet_layer(lanes);
            bare.thin_sheet_fuzz = bare.build_thin_sheet_fuzz_layer(lanes);
            bsdf.bare_mix = Some((Box::new(bare), params.thin_film_weight));
        }
        Ok(bsdf)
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
        let substrate_ior = absolute_substrate_ior(params);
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
        let diffuse_fraction = if subsurface_importance > 0.0 {
            group_probabilities(
                [diffuse_importance, subsurface_importance],
                [diffuse_importance > 0.0, true],
            )[0]
        } else {
            1.0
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
        let (conductor_energy, dielectric_energy, opaque_exterior_energy) = if let Some(optics) =
            &mut thin
        {
            let build = |index, table_lanes| {
                if optics.thin_walled {
                    if index == 1 {
                        return (optics.transmission_weight > 0.0
                            && optics.transmission_weight < 1.0
                            && reflection_weight[0] > 0.0
                            && optics.reflection_continuous > 0.0
                            && (optics.opaque_ior != 1.0 || optics.film.is_some()))
                        .then(|| {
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
                    }
                    if reflection_weight[0] == 0.0 || optics.reflection_continuous == 0.0 {
                        return None;
                    }
                    return if optics.transmission_weight == 0.0 {
                        (optics.opaque_ior != 1.0 || optics.film.is_some()).then(|| {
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
                        })
                    } else {
                        (ior[0] != 1.0 || optics.film.is_some()).then(|| {
                            DirectionalTable::new(
                                ggx,
                                optics.critical_cosines(ior[0], false),
                                None,
                                None,
                                false,
                                false,
                                table_lanes,
                                |cos| optics.sheet_coefficients(cos, ior[0]).0,
                            )
                        })
                    };
                }
                let side = Side(index == 1);
                let eta = side.eta(ior[side.index()]);
                (reflection_weight[side.index()] > 0.0 && optics.reflection_continuous > 0.0).then(
                    || {
                        let coupled = eta != 1.0 && options.multiscatter;
                        DirectionalTable::new(
                            ggx,
                            optics.critical_cosines(eta, side.0),
                            coupled.then_some(eta),
                            None,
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
                        fuzz,
                        options.multiscatter,
                        false,
                        table_lanes,
                        |cos| optics.metal_fresnel(cos as f32, metal, specular),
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
            let need_other = !optics.thin_walled
                || (optics.transmission_weight > 0.0 && optics.transmission_weight < 1.0);
            let has_metal = !smooth && metal_weight > 0.0;
            let has_through = optics.thin_walled
                && transmission != Rgb::ZERO
                && optics.transmission_continuous > 0.0;
            let (front_lanes, other_lanes, metal_lanes, through_lanes) = if !optics.thin_walled {
                let back = if need_other { (lanes / 2).max(1) } else { 0 };
                let rem = lanes.saturating_sub(back).max(1);
                let m = if has_metal { (rem / 2).max(1) } else { 0 };
                let f = rem.saturating_sub(m).max(1);
                (f, back.max(1), m.max(1), 1)
            } else {
                let active =
                    1 + usize::from(need_other) + usize::from(has_metal) + usize::from(has_through);
                let share = (lanes / active).max(1);
                (share, share, share, share)
            };
            let (front, other_table, metal, through) = std::thread::scope(|scope| {
                let other =
                    (lanes > 1 && need_other).then(|| scope.spawn(|| build(1, other_lanes)));
                let metal =
                    (lanes > 2 && has_metal).then(|| scope.spawn(|| build_metal(metal_lanes)));
                let through = (lanes > 1 && has_through)
                    .then(|| scope.spawn(|| build_transmission(through_lanes)));
                let front = build(0, front_lanes);
                let other_table = if need_other {
                    other.map_or_else(|| build(1, 1), |w| w.join().unwrap())
                } else {
                    None
                };
                (
                    front,
                    other_table,
                    metal.map_or_else(|| build_metal(1), |w| w.join().unwrap()),
                    through.map_or_else(|| build_transmission(1), |w| w.join().unwrap()),
                )
            });
            if optics.thin_walled {
                optics.dielectric = [front, None];
                optics.opaque_dielectric = other_table;
            } else {
                optics.dielectric = [front, other_table];
            }
            optics.metal = metal;
            optics.sheet_transmission = through;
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
        let mut bsdf = Self {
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
            dielectric_energy,
            opaque_exterior_energy,
            mixture,
            diffuse_layer: None,
            thin_diffuse_layer: None,
            coat: None,
            coat_sheet_layer: None,
            thin_sheet_fuzz: None,
            fuzz: None,
            thin: thin.map(Box::new),
            bare_mix: None,
            diffuse_fraction,
            layered: false,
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
                    |w| unit(Rgb::ONE - bsdf.thin_sheet_albedo(optics, w)),
                    |w| optics.sheet_survival(f64::from(w.z.abs()), eta),
                    optics.critical_cosines(eta, false),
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
                let side_fuzz = if !side.0 || optics.thin_walled {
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
                    && optics.reflection_continuous == 0.0
                    && optics.transmission_continuous == 0.0
            })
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
            || self.coat_sheet_layer.is_some();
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

    fn build_coat_sheet_layer(&mut self, lanes: usize) -> Option<Box<CoatSheetLayer>> {
        if !self.multiscatter {
            return None;
        }
        let optics = self.thin.as_deref().filter(|o| o.thin_walled)?;
        let smooth_deltas = self.has_smooth_coated_sheet_deltas();
        if smooth_deltas && self.diffuse_weight == 0.0 && optics.subsurface == Rgb::ZERO {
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
            .is_some_and(|(bare, _)| bare.has_continuous_lobe(wo))
        {
            return true;
        }
        let Some(wo) = direction(wo) else {
            return false;
        };
        let side = Side::new(wo);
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
                    .is_some_and(|(layer, coat)| layer.probability(coat, wo) > 0.0)
                || self
                    .thin_sheet_fuzz
                    .as_ref()
                    .is_some_and(|layer| layer.probability(wo) > 0.0));
        exterior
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
        self.bare_mix.as_ref().map_or(covered, |(bare, weight)| {
            bare.evaluate_region(side, wo, wi, mode)
                .blend(covered, *weight)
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
        let mut coat_sheet_subsurface = Rgb::ZERO;
        if let (Some(coat), Some(layer)) = (&self.coat, &self.coat_sheet_layer) {
            let returned = layer.return_value(coat, wo, wi);
            if wi.z > 0.0 {
                lobes.coat += returned;
            } else if self.transmits() {
                lobes.transmission += returned;
            } else {
                coat_sheet_subsurface = returned;
            }
        }
        if let Some(fuzz) = &self.fuzz {
            let attenuation = self.fuzz_attenuation(side, wo, wi);
            // Diffuse, thin-walled subsurface, and rough metallic lobes apply
            // fuzz attenuation and add their compensated return inside
            // evaluate_base / evaluate_thin so coat attenuation applies cleanly.
            lobes.specular = scale_color(lobes.specular, attenuation);
            lobes.transmission = scale_color(lobes.transmission, attenuation);
            lobes.coat = scale_color(lobes.coat, attenuation);
            if coat_sheet_subsurface != Rgb::ZERO {
                lobes.subsurface += scale_color(coat_sheet_subsurface, attenuation);
            }
            if let Some(layer) = &self.thin_sheet_fuzz {
                let returned = layer.return_value(wo, wi, wi.z > 0.0);
                if wi.z > 0.0 {
                    if self.coat.is_some() && lobes.specular == Rgb::ZERO {
                        lobes.coat += returned;
                    } else {
                        lobes.specular += returned;
                    }
                } else if self.transmits() {
                    lobes.transmission += returned;
                } else {
                    lobes.subsurface += returned;
                }
            }
            if self.has_exterior_layers(side) && wi.z > 0.0 {
                lobes.fuzz = scale_color(fuzz.color, positive_float(fuzz.eval_white(wo, wi)));
            }
        } else if coat_sheet_subsurface != Rgb::ZERO {
            lobes.subsurface += coat_sheet_subsurface;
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
                            * (params.subsurface_weight * (1.0 - optics.forward))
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

    fn is_thin_walled(&self) -> bool {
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
                    lobes.specular = scale_color(
                        self.dielectric_tint(side),
                        positive_product(self.reflection_weight[0], op_term + abs_term),
                    );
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
                lobes.specular = scale_color(
                    self.dielectric_tint(side),
                    positive_product(
                        self.reflection_weight[side.index()],
                        positive_product(single, fresnel) + multiple,
                    ),
                );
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
                        * event.cos_out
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
            result = optics.opaque_fresnel(f64::from(w.z.abs()), false) * (1.0 - continuous);
        }
        if let Some(table) = Self::thin_opaque_table(optics) {
            let a = table.at(w);
            result += (a.single + if self.multiscatter { a.loss } else { Rgb::ZERO }) * continuous;
        }
        unit(result)
    }

    fn thin_sheet_albedo(&self, optics: &ThinOptics, w: Vec3) -> Rgb {
        if self.reflection_weight[0] == 0.0 || (self.ior[0] == 1.0 && optics.film.is_none()) {
            return Rgb::ZERO;
        }
        let continuous = optics.reflection_continuous;
        let mut result = Rgb::ZERO;
        if continuous < 1.0 {
            result = optics
                .sheet_coefficients(f64::from(w.z.abs()), self.ior[0])
                .0
                * (1.0 - continuous);
        }
        if optics.transmission_weight > 0.0
            && let Some(table) = optics.dielectric[0].as_ref()
        {
            let a = table.at(w);
            result += (a.single + if self.multiscatter { a.loss } else { Rgb::ZERO }) * continuous;
        }
        unit(result)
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
                .coefficients(f64::from(w.z.abs()), self.thin_eta(optics, side), side.0)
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

    fn transmission_guard(&self, optics: &ThinOptics, side: Side, wo: Vec3, wi: Vec3) -> Rgb {
        let scale = |side, w: Vec3| {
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
                let smooth_t = if optics.thin_walled {
                    optics
                        .sheet_coefficients(f64::from(w.z.abs()), self.ior[0])
                        .1
                } else {
                    optics
                        .coefficients(f64::from(w.z.abs()), self.thin_eta(optics, side), side.0)
                        .1
                };
                through += smooth_t * (1.0 - continuous);
            }
            Rgb::from_array(std::array::from_fn(|c| {
                (available[c] / through.to_array()[c].max(f32::MIN_POSITIVE)).min(1.0)
            }))
        };
        minimum(
            scale(side, wo),
            scale(Side(!side.0 && !optics.thin_walled), wi),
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
                let survival = optics.sheet_survival(f64::from(wo.z), self.ior[0]);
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
        let (_, t) = self.thin_coefficients(optics, side, f64::from(wo.z));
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

    fn thin_metal_fuzz_return(&self, table: &DirectionalTable, wo: Vec3, wi: Vec3) -> Rgb {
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
            let fuzz_att = self.fuzz_attenuation(orig_side, wo, wi);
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
                    1.0 - optics.forward
                } else {
                    optics.forward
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
                    lobes.specular = (r * single
                        + multiple
                            * (Rgb::ONE - optics.cross_scatter[side.index()])
                            * self.dielectric_tint(side)
                            * self.reflection_weight[side.index()])
                        * optics.reflection_continuous;
                }
                if let Some(table) = &optics.metal {
                    let base_metal = (optics.metal_fresnel(cos as f32, self.metal, self.specular)
                        * single
                        + self.directional_return(Some(table), wo, wi))
                        * self.metal_weight;
                    let mut metallic =
                        scale_color(base_metal, self.fuzz_attenuation(orig_side, wo, wi));
                    if self.has_exterior_layers(orig_side) && self.fuzz.is_some() {
                        metallic += self.thin_metal_fuzz_return(table, wo, wi) * self.metal_weight;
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
                            * event.cos_out
                            * event.jacobian;
                        self.thin_coefficients(optics, side, f64::from(event.cos_out))
                            .1
                            * single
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
    // and continuous components. Reserve support even at an angular zero.
    fn thin_events(&self, optics: &ThinOptics, side: Side, wo: Vec3) -> [f32; 4] {
        let orig_side = side;
        let side = Self::thin_side(optics, side);
        if !optics.thin_walled
            && optics.reflection_continuous == 1.0
            && optics.transmission_continuous == 1.0
        {
            return [0.0, 0.0, 1.0, 0.0];
        }
        let (r, t) = self.thin_coefficients(optics, side, f64::from(wo.z));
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
        group_probabilities(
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

    fn thin_metal_fuzz_prob(&self, optics: &ThinOptics, side: Side, wo: Vec3) -> f32 {
        if !self.multiscatter || !self.has_exterior_layers(side) || self.fuzz.is_none() {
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
                .map_or(0.0, |t| {
                    t.at(wo).loss.to_array().into_iter().fold(0.0_f32, f32::max)
                        * (1.0 - optics.transmission_weight)
                });
            let sheet_loss = optics.dielectric[0]
                .as_ref()
                .filter(|t| t.mean_loss != Rgb::ZERO)
                .map_or(0.0, |t| {
                    t.at(wo).loss.to_array().into_iter().fold(0.0_f32, f32::max)
                        * optics.transmission_weight
                });
            let total = opaque_loss + sheet_loss;
            if total <= 0.0 {
                return (0.0, 1.0);
            }
            let p = total.clamp(0.02, 0.8);
            let sheet_frac = match (opaque_loss > 0.0, sheet_loss > 0.0) {
                (true, true) => (sheet_loss / total).clamp(0.02, 0.98),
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
        let refl_color = loss
            * (Rgb::ONE - cross)
            * self.dielectric_tint(side)
            * self.reflection_weight[side.index()];
        let trans_color = if self.transmits()
            && optics.dielectric[1 - side.index()]
                .as_ref()
                .is_some_and(|other| other.mean_loss != Rgb::ZERO)
        {
            loss * cross * self.transmission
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

    fn thin_diffuse_cone(&self, optics: &ThinOptics, side: Side) -> f32 {
        if self.smooth && !optics.thin_walled && self.reflection_weight[side.index()] > 0.0 {
            let eta = self.thin_eta(optics, side);
            Interface::critical_cosine(eta).map_or(0.0, |mu| (mu as f32).next_down().max(0.0))
        } else {
            0.0
        }
    }

    fn pdf_thin(
        &self,
        optics: &ThinOptics,
        side: Side,
        wo: Vec3,
        wi: Vec3,
        [diffuse, metal, dielectric]: [f32; 3],
    ) -> f32 {
        let orig_side = side;
        let side = Self::thin_side(optics, side);
        let reflected = wi.z > 0.0;
        let subsurface_fraction = if reflected {
            1.0 - optics.forward
        } else {
            optics.forward
        };
        let mu_min = self.thin_diffuse_cone(optics, side);
        let reflected_diffuse_pdf = if reflected {
            if mu_min > 0.0 {
                if wi.z > mu_min {
                    wi.z / (PI * (1.0 - mu_min * mu_min))
                } else {
                    0.0
                }
            } else {
                wi.z / PI
            }
        } else {
            0.0
        };
        let diffuse_pdf = diffuse
            * (self.diffuse_fraction * reflected_diffuse_pdf
                + (1.0 - self.diffuse_fraction) * subsurface_fraction * wi.z.abs() / PI);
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
        if dielectric == 0.0 {
            return pdf;
        }
        let eta = self.thin_eta(optics, side);
        if !optics.thin_walled && optics.transmission_continuous == 1.0 {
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
                        self.ggx.visible_pdf(wo, e.half, e.cos_out)
                            * e.jacobian
                            * self.thin_solid_transmission_prob(
                                optics,
                                side,
                                f64::from(e.cos_out),
                                e.fresnel,
                            )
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
            pdf + dielectric * (p * compensation + (1.0 - p) * vndf)
        } else {
            let [_, _, r, t] = self.thin_events(optics, orig_side, wo);
            pdf + dielectric
                * if reflected {
                    let (p, sheet_frac) = self.thin_reflection_loss(optics, side, wo);
                    let single = glossy(self.ggx);
                    r * if p > 0.0 {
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
                    }
                } else {
                    let p_t = self.thin_sheet_transmission_loss(optics, wo);
                    let single = glossy(optics.transmission_ggx);
                    t * if p_t > 0.0 {
                        p_t * optics.sheet_transmission.as_ref().unwrap().loss_pdf(wi)
                            + (1.0 - p_t) * single
                    } else {
                        single
                    }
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
            Group::Diffuse if u < self.diffuse_fraction => {
                let u = remap(u, self.diffuse_fraction);
                let mu_min = self.thin_diffuse_cone(optics, side);
                let wi = if mu_min > 0.0 {
                    cosine_cone_sample(mu_min, [u, v])
                } else {
                    cosine_sample([u, v])
                };
                (Some(wi), LobeKind::Diffuse)
            }
            Group::Diffuse => {
                let u = remap(u - self.diffuse_fraction, 1.0 - self.diffuse_fraction);
                let reflect = 1.0 - optics.forward;
                let wi = if u < reflect {
                    cosine_sample([remap(u, reflect), v])
                } else {
                    flip_z(cosine_sample([remap(u - reflect, optics.forward), v]))
                };
                (Some(wi), LobeKind::Subsurface)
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
                    let h = self.ggx.sample_visible(wo, [u, v]);
                    let cos = f64::from(wo.dot(h));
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
            Group::Dielectric(component) => {
                let [rd, td, rc, tc] = self.thin_events(optics, orig_side, wo);
                if rd > 0.0 && component < rd {
                    (None, LobeKind::SpecularReflection)
                } else if td > 0.0 && (component < rd + td || rc + tc == 0.0) {
                    (None, LobeKind::DielectricTransmission)
                } else if rc > 0.0 && (component < rd + td + rc || tc == 0.0) {
                    let (p, sheet_frac) = self.thin_reflection_loss(optics, side, wo);
                    let u_rc = remap(component - (rd + td), rc);
                    let wi = if u_rc < p {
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
                    };
                    (Some(wi), LobeKind::SpecularReflection)
                } else if tc > 0.0 {
                    let p_t = self.thin_sheet_transmission_loss(optics, wo);
                    let u_tc = remap(component - (rd + td + rc), tc);
                    let wi = if u_tc < p_t {
                        flip_z(optics.sheet_transmission.as_ref()?.sample_loss([u, v]))
                    } else {
                        let h = optics.transmission_ggx.sample_visible(wo, [u, v]);
                        flip_z(wi_z(reflect(wo, h)))
                    };
                    (Some(wi), LobeKind::DielectricTransmission)
                } else {
                    return None;
                }
            }
            Group::Coat(_) | Group::Fuzz(_) | Group::CoatSheet(_) | Group::SheetFuzz(_) => {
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
                || Interface::new(f64::from(w.z), self.opaque_exterior_ior).reflectance,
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
            || Interface::new(f64::from(w.z), side.eta(self.ior[side.index()])).reflectance,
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
        (transmission / (transmission + reflection)).clamp(f32::EPSILON, MAX_REMAPPED_UNIFORM)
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
                    ((t / (r + t)) as f32).clamp(f32::EPSILON, MAX_REMAPPED_UNIFORM)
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
        let covered = self.pdf_region(side, wo, wi);
        self.bare_mix.as_ref().map_or(covered, |(bare, weight)| {
            (1.0 - weight) * bare.pdf_region(side, wo, wi) + weight * covered
        })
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
            dielectric,
            coat,
            fuzz,
            coat_sheet,
            sheet_fuzz,
        ]: [f32; 7],
    ) -> f32 {
        let base = [diffuse, metal, dielectric];
        let mut pdf = if let Some(optics) = &self.thin {
            self.pdf_thin(optics, side, wo, wi, base)
        } else {
            self.pdf_base(side, wo, wi, base)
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
                let p = self.loss_probability(op_table.at(wo).loss);
                let glossy: f32 = preimages
                    .into_iter()
                    .filter_map(|w| reflection_half(wo, w))
                    .map(|(h, _)| self.ggx.reflection_pdf(wo, h))
                    .sum();
                pdf += dielectric * (1.0 - t) * (p * op_table.loss_pdf(wi) + (1.0 - p) * glossy);
            }
        } else if let Some(energy) = self
            .dielectric_energy
            .as_ref()
            .filter(|_| dielectric > 0.0 && self.ior[side.index()] != 1.0)
        {
            let eta = side.eta(self.ior[side.index()]);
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
                        self.ggx.visible_pdf(wo, event.half, event.cos_out)
                            * self.transmission_probability(side, event.fresnel)
                            * event.jacobian
                    })
                    .sum::<f32>();
                (t * energy.sides[1 - side.index()].loss_pdf(wi), glossy)
            };
            pdf += dielectric * (p * compensation + (1.0 - p) * glossy);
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
        if let Some((bare, weight)) = &self.bare_mix {
            let weight = *weight;
            let (side, local) = sample_input(wo, u_lobe, u_dir)?;
            let (mut sample, _) = if u_lobe < weight {
                self.sample_region(wo, remap(u_lobe, weight), u_dir, mode)?
            } else {
                bare.sample_region(wo, remap(u_lobe - weight, 1.0 - weight), u_dir, mode)?
            };
            let values = if sample.is_delta {
                let event = |bsdf: &Self| {
                    bsdf.delta(
                        side,
                        local,
                        sample.lobe,
                        mode,
                        bsdf.sampling_probabilities(side, local),
                    )
                    .filter(|(candidate, _)| candidate.pdf > 0.0 && candidate.wi == sample.wi)
                    .map_or((0.0, LobeValues::default()), |(candidate, values)| {
                        (candidate.pdf, values)
                    })
                };
                let (bare_pdf, bare_values) = event(bare);
                let (covered_pdf, covered_values) = event(self);
                sample.pdf = (1.0 - weight) * bare_pdf + weight * covered_pdf;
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
                let layer = self.coat_sheet_layer.as_ref()?;
                let wi = layer.sample(u, u_dir);
                let lobe = if wi.z > 0.0 {
                    LobeKind::Coat
                } else if self.transmits() {
                    LobeKind::DielectricTransmission
                } else {
                    LobeKind::Subsurface
                };
                (wi, lobe)
            }
            Group::SheetFuzz(u) => {
                let layer = self.thin_sheet_fuzz.as_ref()?;
                let wi = layer.sample(u, u_dir);
                let lobe = if wi.z > 0.0 {
                    if self.coat.is_some() {
                        LobeKind::Coat
                    } else {
                        LobeKind::SpecularReflection
                    }
                } else if self.transmits() {
                    LobeKind::DielectricTransmission
                } else {
                    LobeKind::Subsurface
                };
                (wi, lobe)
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
                let [metal, specular] = self.mirror_weights(side, wo.z, fresnel);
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
                let p = self.loss_probability(op_table.at(wo).loss);
                let w = if u_refl < p {
                    op_table.sample_loss(u_dir)
                } else {
                    reflect(wo, self.ggx.sample_visible(wo, u_dir))
                };
                (wi_z(w), LobeKind::SpecularReflection)
            }
            Group::Dielectric(_) if self.smooth || self.ior[side.index()] == 1.0 => {
                let f_abs =
                    Interface::new(f64::from(wo.z), side.eta(self.ior[side.index()])).reflectance;
                let f = if f_abs == 1.0 {
                    1.0
                } else {
                    self.exterior_smooth_reflectance(side, f64::from(wo.z), f_abs)
                };
                let lobe = if u_dir[0] < self.transmission_probability(side, f) {
                    LobeKind::DielectricTransmission
                } else {
                    LobeKind::SpecularReflection
                };
                return Some((None, lobe));
            }
            Group::Dielectric(u) => self.sample_dielectric(side, wo, u, u_dir)?,
            Group::Coat(_) | Group::Fuzz(_) | Group::CoatSheet(_) | Group::SheetFuzz(_) => {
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

    fn sampling_probabilities(&self, side: Side, wo: Vec3) -> [f32; 7] {
        let [mut diffuse, metal, mut dielectric] = self.mixture[side.index()];
        let thin_weighted = if let Some(optics) = &self.thin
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
            true
        } else if !side.0
            && dielectric > 0.0
            && self.has_opaque_exterior_blend()
            && self.opaque_exterior_ior == 1.0
            && !self.transmits()
        {
            dielectric *= self.transmission_weight;
            true
        } else {
            false
        };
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
                .map_or(0.0, |(layer, coat)| layer.probability(coat, wo))
        } else {
            0.0
        };
        let sheet_fuzz = if exterior {
            self.thin_sheet_fuzz
                .as_ref()
                .map_or(0.0, |layer| layer.probability(wo))
        } else {
            0.0
        };
        if coat == 0.0 && fuzz == 0.0 && coat_sheet == 0.0 && sheet_fuzz == 0.0 && !thin_weighted {
            return [diffuse, metal, dielectric, 0.0, 0.0, 0.0, 0.0];
        }
        // Reserve bins across the whole mixture. Nested remapping could make
        // a one-bin substrate branch unreachable after reserving layer bins.
        let under_fuzz = 1.0 - f64::from(fuzz);
        let non_sheet_fuzz = under_fuzz * (1.0 - f64::from(sheet_fuzz));
        let non_coat = non_sheet_fuzz * (1.0 - f64::from(coat));
        let base = non_coat * (1.0 - f64::from(coat_sheet));
        let weights = [
            f64::from(diffuse) * base,
            f64::from(metal) * base,
            f64::from(dielectric) * base,
            f64::from(coat) * non_sheet_fuzz,
            f64::from(fuzz),
            f64::from(coat_sheet) * non_coat,
            f64::from(sheet_fuzz) * under_fuzz,
        ];
        group_probabilities(weights, weights.map(|weight| weight > 0.0))
    }

    fn select(
        [
            diffuse,
            metal,
            dielectric,
            coat,
            fuzz,
            coat_sheet,
            sheet_fuzz,
        ]: [f32; 7],
        u: f32,
    ) -> Option<Group> {
        if coat == 0.0 && fuzz == 0.0 && coat_sheet == 0.0 && sheet_fuzz == 0.0 {
            return Self::select_base([diffuse, metal, dielectric], u);
        }
        let metal_end = diffuse + metal;
        let base_end = metal_end + dielectric;
        let coat_end = base_end + coat;
        let fuzz_end = coat_end + fuzz;
        let coat_sheet_end = fuzz_end + coat_sheet;
        if u < diffuse {
            Some(Group::Diffuse)
        } else if metal > 0.0
            && (u < metal_end || dielectric + coat + fuzz + coat_sheet + sheet_fuzz == 0.0)
        {
            Some(Group::Metal(remap(u - diffuse, metal)))
        } else if dielectric > 0.0 && (u < base_end || coat + fuzz + coat_sheet + sheet_fuzz == 0.0)
        {
            Some(Group::Dielectric(remap(u - metal_end, dielectric)))
        } else if coat > 0.0 && (u < coat_end || fuzz + coat_sheet + sheet_fuzz == 0.0) {
            Some(Group::Coat(remap(u - base_end, coat)))
        } else if fuzz > 0.0 && (u < fuzz_end || coat_sheet + sheet_fuzz == 0.0) {
            Some(Group::Fuzz(remap(u - coat_end, fuzz)))
        } else if coat_sheet > 0.0 && (u < coat_sheet_end || sheet_fuzz == 0.0) {
            Some(Group::CoatSheet(remap(u - fuzz_end, coat_sheet)))
        } else if sheet_fuzz > 0.0 {
            Some(Group::SheetFuzz(remap(u - coat_sheet_end, sheet_fuzz)))
        } else {
            None
        }
    }

    fn sample_dielectric(
        &self,
        side: Side,
        wo: Vec3,
        u: f32,
        u_dir: [f32; 2],
    ) -> Option<(Vec3, LobeKind)> {
        let energy = self.dielectric_energy.as_ref()?;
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
        let h = self.ggx.sample_visible(wo, u_dir);
        let eta = side.eta(self.ior[side.index()]);
        let interface = Interface::new(f64::from(wo.dot(h)), eta);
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
        let mut values = LobeValues::default();
        if self.has_smooth_coated_sheet_deltas()
            && let (Some(optics), Some(coat)) = (&self.thin, &self.coat)
        {
            let (r_spec, t_sheet) = self.thin_coefficients(optics, side, f64::from(wo.z));
            let r_metal = if self.metal_weight > 0.0 {
                optics.metal_fresnel(wo.z, self.metal, self.specular) * self.metal_weight
            } else {
                Rgb::ZERO
            };
            let r_s = unit(r_spec + r_metal).to_array();
            let t_s = unit(t_sheet).to_array();
            let f_coat = Interface::new(f64::from(wo.z), coat.eta).reflectance;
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
            if self.fuzz.is_some() {
                values = values.scaled(self.fuzz_attenuation(side, wo, wi));
            }
            return values;
        }
        if wi.z > 0.0 {
            if self.thin.is_none() && self.smooth {
                let f_refl = self.exterior_smooth_reflectance(side, f64::from(wo.z), f);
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
            let (r, _) = self.thin_coefficients(optics, side, f64::from(wo.z));
            if wi.z > 0.0 {
                values.specular = r * (1.0 - optics.reflection_continuous);
                if self.smooth && self.metal_weight > 0.0 {
                    values.metallic =
                        optics.metal_fresnel(wo.z, self.metal, self.specular) * self.metal_weight;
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
        if self.fuzz.is_some() {
            values = values.scaled(self.fuzz_attenuation(side, wo, wi));
        }
        values
    }

    pub(crate) fn ideal_events(&self, wo: Vec3) -> Vec<crate::diagnostics::DeltaEvent> {
        let mut covered = self.ideal_region(wo);
        if let Some((bare, weight)) = &self.bare_mix {
            for event in &mut covered {
                event.weight = scale_color(event.weight, *weight);
            }
            for mut event in bare.ideal_region(wo) {
                event.weight = scale_color(event.weight, 1.0 - weight);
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
        let interface = Interface::new(f64::from(wo.z), eta);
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
        let interface = Interface::new(f64::from(wo.z), eta);
        let t = if !side.0 && self.ior[0] == 1.0 && self.opaque_exterior_energy.is_some() {
            if self.transmits() { 0.5 } else { 0.0 }
        } else {
            let f_sel = if interface.reflectance == 1.0 {
                1.0
            } else {
                self.exterior_smooth_reflectance(side, f64::from(wo.z), interface.reflectance)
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
        [_, metal, dielectric, coat, _, _, _]: [f32; 7],
    ) -> Option<(BsdfSample, LobeValues)> {
        let coat = if self.coat.as_ref().is_some_and(|coat| coat.smooth) {
            coat
        } else {
            0.0
        };
        let (wi, pdf, eta, fresnel) = if let Some(optics) = &self.thin {
            let eta = self.thin_eta(optics, side);
            let interface = Interface::new(f64::from(wo.z), eta);
            let [r, t, ..] = self.thin_events(optics, side, wo);
            if lobe == LobeKind::DielectricTransmission {
                let (wi, eta) = if optics.thin_walled {
                    (-wo, 1.0)
                } else {
                    (interface.refract(wo, Vec3::Z, eta), eta)
                };
                (wi, dielectric * t, eta, interface.reflectance)
            } else {
                (
                    reflect(wo, Vec3::Z),
                    if self.smooth { metal } else { 0.0 } + dielectric * r + coat,
                    1.0,
                    interface.reflectance,
                )
            }
        } else {
            self.delta_geometry(side, wo, lobe, [metal, dielectric, coat])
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
    Dielectric(f32),
    Coat(f32),
    Fuzz(f32),
    CoatSheet(f32),
    SheetFuzz(f32),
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

fn cosine_cone_sample(mu_min: f32, [u, v]: [f32; 2]) -> Vec3 {
    let m2 = mu_min * mu_min;
    let z_sq = (m2 + (1.0 - m2) * u).min(1.0);
    let z = z_sq.sqrt();
    let radius = (1.0 - z_sq).max(0.0).sqrt();
    let (sin, cos) = (std::f32::consts::TAU * v).sin_cos();
    Vec3::new(radius * cos, radius * sin, z)
}

// The sampler supplies a 24-bit uniform. Store interval widths on that
// same grid so that the branch boundaries and reported probabilities agree.
fn group_probabilities<const N: usize>(weights: [f64; N], active: [bool; N]) -> [f32; N] {
    const BINS: u32 = 1 << 24;
    let count = active.into_iter().filter(|&value| value).count() as u32;
    let sum = weights.iter().sum::<f64>();
    let remaining = f64::from(BINS - count);
    let last = active.iter().rposition(|&value| value);
    let mut cumulative = 0.0;
    let mut edge = 0;
    let mut reserved = 0;
    std::array::from_fn(|i| {
        if !active[i] {
            return 0.0;
        }
        reserved += 1;
        cumulative += weights[i];
        let next = if Some(i) == last {
            BINS
        } else if sum > 0.0 {
            (remaining * (cumulative / sum)).round() as u32 + reserved
        } else {
            reserved
        };
        let bins = next - edge;
        edge = next;
        bins as f32 / BINS as f32
    })
}

const MAX_REMAPPED_UNIFORM: f32 = 1.0 - f32::EPSILON;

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
    fn lambert(mean: Rgb) -> Self {
        let mean = unit(mean);
        Self {
            blocked: vec![mean; THIN_DIFFUSE_NODES + 1].into_boxed_slice(),
            harmonics: None,
            average_deficit: mean * (Rgb::ONE - mean),
        }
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
            };
        }
        let table = if optics.thin_walled {
            OpenPbrBsdf::thin_opaque_table(optics)
        } else {
            optics.dielectric[side.index()].as_ref()
        };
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
                let mut mean = Rgb::ZERO;
                for pair in rows.windows(2) {
                    let [(a, left), (b, right)] = [pair[0], pair[1]];
                    mean += (left[0] * (2.0 * a + b) + right[0] * (a + 2.0 * b)) * ((b - a) / 3.0);
                }
                return Self::lambert(mean);
            }
            let quadrature = Self::table_quadrature(table.cosines())
                .into_iter()
                .map(|(mu, weight)| {
                    let upper = rows
                        .partition_point(|&(cosine, _)| cosine < mu)
                        .clamp(1, rows.len() - 1);
                    let (a, left) = rows[upper - 1];
                    let (b, right) = rows[upper];
                    let t = ((mu - a) / (b - a)).clamp(0.0, 1.0);
                    let moments: [Rgb; DIFFUSE_HARMONICS] =
                        std::array::from_fn(|n| left[n] + (right[n] - left[n]) * t);
                    let survival = fuzz.map_or(1.0, |f| 1.0 - f.energy(mu));
                    ThinMomentSample {
                        mu,
                        sine: (1.0 - mu * mu).sqrt(),
                        weight,
                        eon_loss: eon_loss(mu),
                        survival,
                        moments,
                    }
                })
                .collect::<Vec<_>>();
            return Self::from_moments(roughness, table.is_anisotropic(), &quadrature, fuzz);
        }

        let eta = if optics.thin_walled {
            optics.opaque_ior
        } else {
            bsdf.thin_eta(optics, side)
        };
        let quadrature = Self::smooth_quadrature(optics.critical_cosines(eta, side.0))
            .into_iter()
            .map(|(mu, weight)| {
                let w = Vec3::new((1.0 - mu * mu).sqrt(), 0.0, mu);
                let r = if optics.thin_walled {
                    bsdf.thin_opaque_albedo(optics, w)
                } else {
                    bsdf.thin_albedo(optics, side, w)
                };
                let s_v = fuzz.map_or(1.0, |f| 1.0 - f.energy(mu));
                (mu, r, weight, eon_loss(mu), s_v)
            })
            .collect::<Vec<_>>();
        if roughness == 0.0 && fuzz.is_none() {
            let mut mean = [0.0_f64; 3];
            for &(_, r, weight, _, _) in &quadrature {
                let channels = r.to_array();
                for c in 0..3 {
                    mean[c] += f64::from(channels[c]) * weight;
                }
            }
            return Self::lambert(Rgb::from_array(mean.map(|v| v as f32)));
        }
        let (a, b) = eon_coefficients(roughness);
        let blocked: Box<[Rgb]> = (0..=THIN_DIFFUSE_NODES)
            .map(|i| {
                let mu = i as f32 / THIN_DIFFUSE_NODES as f32;
                let sine = (1.0 - mu * mu).sqrt();
                let loss = eon_loss(mu);
                let s_mu = fuzz.map_or(1.0, |f| 1.0 - f.energy(mu));
                let mut sum = [0.0_f64; 3];
                for &(v, r, weight, other_loss, s_v) in &quadrature {
                    let m = s_mu.min(s_v);
                    let white = if roughness == 0.0 {
                        1.0
                    } else {
                        let shape = sine * (1.0 - v * v).sqrt() * (mu.max(v).recip() - 1.0) / PI;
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
        };
        let mut deficit = [0.0_f64; 3];
        for &(mu, r, weight, _, _) in &quadrature {
            let b_mu = layer.blocked_at(mu).to_array();
            let r_mu = r.to_array();
            for c in 0..3 {
                deficit[c] += f64::from(b_mu[c] * (1.0 - r_mu[c])) * weight;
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

    fn table_quadrature(cosines: &[f32]) -> Vec<(f32, f64)> {
        let mut knots = Vec::with_capacity(cosines.len() + THIN_DIFFUSE_NODES + 1);
        knots.extend_from_slice(cosines);
        knots.extend((0..=THIN_DIFFUSE_NODES).map(|i| i as f32 / THIN_DIFFUSE_NODES as f32));
        knots.sort_unstable_by(f32::total_cmp);
        knots.dedup();
        let offset = 3.0_f64.sqrt().recip();
        knots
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
            .collect()
    }

    fn smooth_quadrature(mut critical: Vec<f64>) -> Vec<(f32, f64)> {
        critical.retain(|&mu| mu > 1e-7 && mu < 1.0 - 1e-7);
        critical.sort_unstable_by(f64::total_cmp);
        critical.dedup_by(|a, b| (*a - *b).abs() < 1e-6);
        let mut cuts = Vec::with_capacity(critical.len() + 2);
        cuts.push(0.0);
        cuts.extend(critical);
        cuts.push(1.0);
        let mut points = Vec::new();
        for pair in cuts.windows(2) {
            let [start, end] = [pair[0], pair[1]];
            let span = end - start;
            let count = ((span * 192.0).ceil() as usize).max(32);
            let step = 1.0 / count as f64;
            for i in 0..count {
                let t = (i as f64 + 0.5) * step;
                let (mu, jacobian) = (start + span * t * t, 2.0 * span * t);
                points.push((mu as f32, 2.0 * mu * jacobian * step));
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

#[derive(Debug, Clone)]
struct ThinSheetFuzzLayer {
    cosines: Box<[f32]>,
    azimuths: Box<[f32]>,
    deficit_r: Box<[Rgb]>,
    deficit_t: Box<[Rgb]>,
    mean_r: Rgb,
    mean_t: Rgb,
    sample_trans_prob: f32,
}

impl ThinSheetFuzzLayer {
    fn build(bsdf: &OpenPbrBsdf, fuzz: &Fuzz, anisotropic: bool, lanes: usize) -> Option<Self> {
        let quadrant = std::f32::consts::FRAC_PI_2;
        let elev_count = if anisotropic { 20 } else { 24 };
        let cosines: Box<[f32]> = (0..=elev_count)
            .map(|i| (i as f32 / elev_count as f32).powi(2).max(1e-7))
            .collect();
        let azimuths: Box<[f32]> = if anisotropic {
            (0..=6).map(|i| quadrant * i as f32 / 6.0).collect()
        } else {
            vec![0.0].into_boxed_slice()
        };
        let columns = azimuths.len();
        let axes: Vec<(f32, f32)> = azimuths.iter().map(|phi| phi.sin_cos()).collect();
        let sample_count = 512_u32;
        let inv_n = (sample_count as f32).recip();
        let survival_lut = std::array::from_fn::<f32, 257, _>(|i| {
            let t = i as f32 / 256.0;
            1.0 - fuzz.energy(t * t)
        });
        let survival_at = |mu: f32| -> f32 {
            let x = mu.clamp(0.0, 1.0).sqrt() * 256.0;
            let idx = (x as usize).min(255);
            survival_lut[idx] + (survival_lut[idx + 1] - survival_lut[idx]) * (x - idx as f32)
        };
        let coat_subsurface =
            !bsdf.transmits() && bsdf.coat.is_some() && bsdf.coat_sheet_layer.is_some();

        let eval_row = |i: usize, mu: f32| -> Vec<(Rgb, Rgb)> {
            let radius = (1.0 - mu * mu).sqrt();
            let s_o = 1.0 - fuzz.energy(mu);
            let mut row = Vec::with_capacity(columns);
            for (j, &(sin, cos)) in axes.iter().enumerate() {
                let wo = Vec3::new(radius * cos, radius * sin, mu);
                let mut dr = Rgb::ZERO;
                let mut dt = Rgb::ZERO;
                let mut fuzzed_all = Rgb::ZERO;
                let mut other_total = Rgb::ZERO;
                for k in 0..sample_count {
                    let mut rng = SobolSampler::new([i as u32, j as u32], k, 0x5c91);
                    let u_lobe = rng.next_1d();
                    let u_dir = rng.next_2d();
                    let Some((sample, values)) =
                        bsdf.sample_region(wo, u_lobe, u_dir, TransportMode::Importance)
                    else {
                        continue;
                    };
                    if sample.pdf <= 0.0 {
                        continue;
                    }
                    let factor = if sample.is_delta {
                        1.0 / sample.pdf
                    } else {
                        sample.wi.z.abs() / sample.pdf
                    };
                    let cs_sub = if coat_subsurface && !sample.is_delta && sample.wi.z < 0.0 {
                        bsdf.coat_sheet_layer.as_ref().unwrap().return_value(
                            bsdf.coat.as_deref().unwrap(),
                            wo,
                            sample.wi,
                        )
                    } else {
                        Rgb::ZERO
                    };
                    let refl = values.specular + values.coat;
                    let trans = values.transmission + cs_sub;
                    let other = (values.diffuse + values.subsurface + values.metallic - cs_sub)
                        .clamped_non_negative();
                    other_total += other * factor;
                    if refl == Rgb::ZERO && trans == Rgb::ZERO {
                        continue;
                    }
                    let s_i = survival_at(sample.wi.z.abs());
                    let m = s_o.min(s_i);
                    fuzzed_all += (refl + trans) * (m * factor);
                    if !sample.is_delta && s_i < s_o {
                        let diff = (s_o - s_i) * factor;
                        if sample.wi.z > 0.0 {
                            dr += refl * diff;
                        } else {
                            dt += trans * diff;
                        }
                    }
                }
                let mut dr = (dr * inv_n).clamped_non_negative();
                let mut dt = (dt * inv_n).clamped_non_negative();
                let avail = (Rgb::ONE * s_o
                    - fuzzed_all * inv_n
                    - minimum(other_total * inv_n, Rgb::ONE) * s_o)
                    .clamped_non_negative();
                let dr_a = dr.to_array();
                let dt_a = dt.to_array();
                let av_a = avail.to_array();
                let mut cdr = dr_a;
                let mut cdt = dt_a;
                for c in 0..3 {
                    let sum = dr_a[c] + dt_a[c];
                    if sum > av_a[c] && sum > 0.0 {
                        let ratio = av_a[c] / sum;
                        cdr[c] = dr_a[c] * ratio;
                        cdt[c] = dt_a[c] * ratio;
                    }
                }
                dr = Rgb::from_array(cdr);
                dt = Rgb::from_array(cdt);
                row.push((dr, dt));
            }
            row
        };

        let rows: Vec<Vec<(Rgb, Rgb)>> = if anisotropic && lanes > 1 {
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

        let mut deficit_r = Vec::with_capacity(cosines.len() * columns);
        let mut deficit_t = Vec::with_capacity(cosines.len() * columns);
        for row in rows {
            for (dr, dt) in row {
                deficit_r.push(dr);
                deficit_t.push(dt);
            }
        }
        let mut mean_r = Rgb::ZERO;
        let mut mean_t = Rgb::ZERO;
        for (i, pair) in cosines.windows(2).enumerate() {
            let [a, b] = [pair[0], pair[1]];
            for j in 0..columns {
                let az_weight = if columns == 1 {
                    1.0
                } else {
                    (azimuths[(j + 1).min(columns - 1)] - azimuths[j.saturating_sub(1)])
                        / (2.0 * quadrant)
                };
                let scale = (b - a) * az_weight / 3.0;
                let lo = i * columns + j;
                let hi = (i + 1) * columns + j;
                let w_lo = 2.0 * a + b;
                let w_hi = a + 2.0 * b;
                mean_r += (deficit_r[lo] * w_lo + deficit_r[hi] * w_hi) * scale;
                mean_t += (deficit_t[lo] * w_lo + deficit_t[hi] * w_hi) * scale;
            }
        }
        if mean_r == Rgb::ZERO && mean_t == Rgb::ZERO {
            return None;
        }
        let max_r = mean_r.to_array().into_iter().fold(0.0_f32, f32::max);
        let max_t = mean_t.to_array().into_iter().fold(0.0_f32, f32::max);
        let sample_trans_prob = match (max_r > 0.0, max_t > 0.0) {
            (true, true) => (max_t / (max_r + max_t)).clamp(0.02, 0.98),
            (false, true) => 1.0,
            _ => 0.0,
        };
        Some(Self {
            cosines,
            azimuths,
            deficit_r: deficit_r.into_boxed_slice(),
            deficit_t: deficit_t.into_boxed_slice(),
            mean_r,
            mean_t,
            sample_trans_prob,
        })
    }

    fn at(&self, w: Vec3, reflected: bool) -> Rgb {
        let grid = if reflected {
            &self.deficit_r
        } else {
            &self.deficit_t
        };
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

    fn probability(&self, wo: Vec3) -> f32 {
        let dr = if self.mean_r != Rgb::ZERO {
            self.at(wo, true)
                .to_array()
                .into_iter()
                .fold(0.0_f32, f32::max)
        } else {
            0.0
        };
        let dt = if self.mean_t != Rgb::ZERO {
            self.at(wo, false)
                .to_array()
                .into_iter()
                .fold(0.0_f32, f32::max)
        } else {
            0.0
        };
        let max_d = dr.max(dt);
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

    fn sample(&self, u: f32, u_dir: [f32; 2]) -> Vec3 {
        let wi = cosine_sample(u_dir);
        if self.sample_trans_prob > 0.0 && u < self.sample_trans_prob {
            flip_z(wi)
        } else {
            wi
        }
    }

    fn return_value(&self, wo: Vec3, wi: Vec3, reflected: bool) -> Rgb {
        let mean = if reflected { self.mean_r } else { self.mean_t }.to_array();
        let left = self.at(wo, reflected).to_array();
        let right = self.at(wi, reflected).to_array();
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
struct CoatSheetLayer {
    cosines: Box<[f32]>,
    azimuths: Box<[f32]>,
    trapped: Box<[Rgb]>,
    mean_delta: Rgb,
    scale: Rgb,
    trans_share: Rgb,
    sample_trans_prob: f32,
    mu_min: f32,
}

impl CoatSheetLayer {
    fn build(
        bsdf: &OpenPbrBsdf,
        coat: &Coat,
        anisotropic: bool,
        smooth_deltas: bool,
        lanes: usize,
    ) -> Option<Self> {
        let quadrant = std::f32::consts::FRAC_PI_2;
        let elev_count = if anisotropic { 20 } else { 32 };
        let mut cosines: Vec<f32> = (0..=elev_count)
            .map(|i| (i as f32 / elev_count as f32).powi(2).max(1e-7))
            .collect();
        let critical = Interface::critical_cosine(coat.eta);
        if let Some(mu_c) = critical {
            let mu_c_f32 = (mu_c as f32).clamp(1e-7, 1.0);
            cosines.push(mu_c_f32);
            let span = (1.0 - mu_c).max(0.0);
            for t in [0.02_f64, 0.05, 0.1, 0.2, 0.35, 0.5] {
                let knot = (mu_c + span * t * t) as f32;
                if knot > 1e-7 && knot < 1.0 {
                    cosines.push(knot);
                }
            }
        }
        cosines.sort_unstable_by(f32::total_cmp);
        cosines.dedup();
        let cosines = cosines.into_boxed_slice();
        let azimuths: Box<[f32]> = if anisotropic {
            (0..=6).map(|i| quadrant * i as f32 / 6.0).collect()
        } else {
            vec![0.0].into_boxed_slice()
        };
        let columns = azimuths.len();
        let axes: Vec<(f32, f32)> = azimuths.iter().map(|phi| phi.sin_cos()).collect();
        let sample_count = 512_u32;
        let inv_n = (sample_count as f32).recip();

        let eval_row = |i: usize, mu: f32| -> Vec<(Rgb, Rgb, Rgb, Rgb)> {
            let radius = (1.0 - mu * mu).sqrt();
            let mut row = Vec::with_capacity(columns);
            let (smooth_rs, smooth_ts) = if smooth_deltas && let Some(optics) = bsdf.thin.as_deref()
            {
                let (r_spec, t_sheet) = bsdf.thin_coefficients(optics, Side(false), f64::from(mu));
                let r_metal = if bsdf.metal_weight > 0.0 {
                    optics.metal_fresnel(mu, bsdf.metal, bsdf.specular) * bsdf.metal_weight
                } else {
                    Rgb::ZERO
                };
                (unit(r_spec + r_metal), unit(t_sheet))
            } else {
                (Rgb::ZERO, Rgb::ZERO)
            };
            for (j, &(sin, cos)) in axes.iter().enumerate() {
                let wo = Vec3::new(radius * cos, radius * sin, mu);
                let mut trapped = Rgb::ZERO;
                let mut escaped = Rgb::ZERO;
                let mut ar = Rgb::ZERO;
                let mut at = Rgb::ZERO;
                for k in 0..sample_count {
                    let mut rng = SobolSampler::new([i as u32, j as u32], k, 0x7a3d);
                    let u_lobe = rng.next_1d();
                    let u_dir = rng.next_2d();
                    let Some((sample, values)) =
                        bsdf.sample_region(wo, u_lobe, u_dir, TransportMode::Importance)
                    else {
                        continue;
                    };
                    if sample.pdf <= 0.0 {
                        continue;
                    }
                    if smooth_deltas && sample.is_delta {
                        continue;
                    }
                    let sub = values.diffuse
                        + values.subsurface
                        + values.specular
                        + values.metallic
                        + values.transmission;
                    if sub == Rgb::ZERO {
                        continue;
                    }
                    let factor = if sample.is_delta {
                        1.0 / sample.pdf
                    } else {
                        sample.wi.z.abs() / sample.pdf
                    };
                    let weight = sub * factor;
                    let wi = sample.wi;
                    let r_c = coat.reflectance(wi);
                    let a_leg = coat.leg_absorption(wi);
                    let d_factor = if wi.z > 0.0 {
                        coat.darkening[0]
                    } else {
                        Rgb::ONE
                    };
                    let arriving = multiply_color(weight, multiply_color(a_leg, d_factor));
                    trapped += arriving * r_c;
                    escaped += arriving * (1.0 - r_c);
                    if wi.z > 0.0 {
                        ar += weight;
                    } else {
                        at += weight;
                    }
                }
                let escaped_avg = (escaped * inv_n).clamped_non_negative();
                let trapped_avg = (trapped * inv_n).clamped_non_negative();
                let ar_avg = unit(ar * inv_n);
                let at_avg = unit(at * inv_n);
                let (q, rho_node) = if smooth_deltas {
                    // All-delta cavity paths are summed analytically in delta_values.
                    // Restore only the continuous and delta-to-continuous remainder.
                    let f_coat = Interface::new(f64::from(mu), coat.eta).reflectance;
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
                row.push((q, ar_avg, at_avg, rho_node));
            }
            row
        };

        let rows: Vec<Vec<(Rgb, Rgb, Rgb, Rgb)>> = if anisotropic && lanes > 1 {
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

        let mut trapped_grid = Vec::with_capacity(cosines.len() * columns);
        let mut ar_grid = Vec::with_capacity(cosines.len() * columns);
        let mut at_grid = Vec::with_capacity(cosines.len() * columns);
        let mut rho_grid = Vec::with_capacity(cosines.len() * columns);
        for row in rows {
            for (q, ar, at, rho) in row {
                trapped_grid.push(q);
                ar_grid.push(ar);
                at_grid.push(at);
                rho_grid.push(rho);
            }
        }

        let mut a_r_avg = Rgb::ZERO;
        let mut a_t_avg = Rgb::ZERO;
        let mut rho_avg = Rgb::ZERO;
        for (i, pair) in cosines.windows(2).enumerate() {
            let [a, b] = [pair[0], pair[1]];
            for j in 0..columns {
                let az_weight = if columns == 1 {
                    1.0
                } else {
                    (azimuths[(j + 1).min(columns - 1)] - azimuths[j.saturating_sub(1)])
                        / (2.0 * quadrant)
                };
                let scale = (b - a) * az_weight / 3.0;
                let lo = i * columns + j;
                let hi = (i + 1) * columns + j;
                let w_lo = 2.0 * a + b;
                let w_hi = a + 2.0 * b;
                a_r_avg += (ar_grid[lo] * w_lo + ar_grid[hi] * w_hi) * scale;
                a_t_avg += (at_grid[lo] * w_lo + at_grid[hi] * w_hi) * scale;
                rho_avg += (rho_grid[lo] * w_lo + rho_grid[hi] * w_hi) * scale;
            }
        }

        let mu_min = critical.map_or(0.0, |m| (m as f32).next_down().max(0.0));
        let mut layer = Self {
            cosines,
            azimuths,
            trapped: trapped_grid.into_boxed_slice(),
            mean_delta: Rgb::ZERO,
            scale: Rgb::ZERO,
            trans_share: Rgb::ZERO,
            sample_trans_prob: 0.0,
            mu_min,
        };

        // Integrate mean_delta, coat reflectance, and round-trip coat absorption
        // directly against exact coat.leg_transmission, splitting at the coat TIR
        // critical cosine so the square-root onset is resolved accurately.
        let mu_c = critical.unwrap_or(0.0);
        const QUAD: usize = 256;
        let mut mean_delta = [0.0_f64; 3];
        let mut a_two_avg = [0.0_f64; 3];
        let mut r_coat_avg = 0.0_f64;
        let az_weights: Vec<f64> = (0..columns)
            .map(|j| {
                if columns == 1 {
                    1.0
                } else {
                    f64::from(
                        layer.azimuths[(j + 1).min(columns - 1)]
                            - layer.azimuths[j.saturating_sub(1)],
                    ) / (2.0 * f64::from(quadrant))
                }
            })
            .collect();
        let intervals = [(0.0_f64, mu_c), (mu_c, 1.0_f64)];
        for (start, end) in intervals {
            if end <= start {
                continue;
            }
            let span = end - start;
            let step = 1.0 / QUAD as f64;
            for i in 0..QUAD {
                let t = (i as f64 + 0.5) * step;
                let (mu, jac) = if start > 0.0 {
                    (start + span * t * t, 2.0 * span * t)
                } else {
                    (start + span * t, span)
                };
                let w_mu = 2.0 * mu * jac * step;
                let mu_f = (mu as f32).clamp(1e-7, 1.0);
                let radius = (1.0 - mu_f * mu_f).sqrt();
                for (j, &(sin, cos)) in axes.iter().enumerate() {
                    let w = Vec3::new(radius * cos, radius * sin, mu_f);
                    let weight = w_mu * az_weights[j];
                    r_coat_avg += f64::from(coat.reflectance(w)) * weight;
                    let a_leg = coat.leg_absorption(w);
                    let a_two = multiply_color(a_leg, a_leg).to_array();
                    let t_c = coat.leg_transmission(w);
                    let d = multiply_color(t_c, layer.at(w)).to_array();
                    for c in 0..3 {
                        a_two_avg[c] += f64::from(a_two[c]) * weight;
                        mean_delta[c] += f64::from(d[c]) * weight;
                    }
                }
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
        let trans_share = Rgb::from_array(std::array::from_fn(|c| {
            let r = a_r_avg.to_array()[c];
            let t = a_t_avg.to_array()[c];
            if t > 0.0 && r + t > 0.0 {
                (t / (r + t)).clamp(0.0, 1.0)
            } else {
                0.0
            }
        }));
        let max_t = trans_share.to_array().into_iter().fold(0.0_f32, f32::max);
        let max_r = (Rgb::ONE - trans_share)
            .to_array()
            .into_iter()
            .fold(0.0_f32, f32::max);
        let sample_trans_prob = match (max_r > 0.0, max_t > 0.0) {
            (true, true) => max_t.clamp(0.02, 0.98),
            (false, true) => 1.0,
            _ => 0.0,
        };
        layer.mean_delta = mean_delta;
        layer.scale = scale;
        layer.trans_share = trans_share;
        layer.sample_trans_prob = sample_trans_prob;
        Some(layer)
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

    fn probability(&self, coat: &Coat, wo: Vec3) -> f32 {
        let delta = multiply_color(coat.leg_transmission(wo), self.at(wo));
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
        let mu = wi.z.abs();
        if self.mu_min > 0.0 && mu <= self.mu_min {
            return 0.0;
        }
        let hemi = if wi.z > 0.0 {
            1.0 - self.sample_trans_prob
        } else {
            self.sample_trans_prob
        };
        let norm = if self.mu_min > 0.0 {
            PI * (1.0 - self.mu_min * self.mu_min)
        } else {
            PI
        };
        hemi * mu / norm
    }

    fn sample(&self, u: f32, u_dir: [f32; 2]) -> Vec3 {
        let wi = if self.mu_min > 0.0 {
            cosine_cone_sample(self.mu_min, u_dir)
        } else {
            cosine_sample(u_dir)
        };
        if self.sample_trans_prob > 0.0 && u < self.sample_trans_prob {
            flip_z(wi)
        } else {
            wi
        }
    }

    fn return_value(&self, coat: &Coat, wo: Vec3, wi: Vec3) -> Rgb {
        let left = multiply_color(coat.leg_transmission(wo), self.at(wo)).to_array();
        let right = multiply_color(coat.leg_transmission(wi), self.at(wi)).to_array();
        let mean = self.mean_delta.to_array();
        let scale = self.scale.to_array();
        let share = if wi.z > 0.0 {
            (Rgb::ONE - self.trans_share).to_array()
        } else {
            self.trans_share.to_array()
        };
        Rgb::from_array(std::array::from_fn(|c| {
            if mean[c] > 0.0 && scale[c] > 0.0 && share[c] > 0.0 {
                scale[c] * share[c] * left[c] * right[c] / (PI * mean[c])
            } else {
                0.0
            }
        }))
    }
}
