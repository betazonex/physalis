use std::f32::consts::PI;
use std::fmt;

use physalis_math::{DVec3, Rgb, Vec3};

use crate::OpenPbrParams;
use crate::energy::{
    AlbedoTable, DielectricEnergy, conductor_fresnel, conductor_return, loss_shape,
};
use crate::microfacet::{Ggx, Interface, Refraction, cosine_sample, reflect, reflection_half};

/// The material component selected by the sampler.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LobeKind {
    /// Energy-preserving Oren–Nayar base.
    Diffuse,
    /// Dielectric reflection, including total internal reflection.
    SpecularReflection,
    /// GGX conductor reflection.
    Metallic,
    /// Dielectric refraction.
    DielectricTransmission,
}

/// Continuous BSDF values in linear RGB, in inverse steradians.
#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub struct LobeValues {
    /// Diffuse base.
    pub diffuse: Rgb,
    /// Dielectric reflection.
    pub specular: Rgb,
    /// Metallic reflection.
    pub metallic: Rgb,
    /// Dielectric transmission.
    pub transmission: Rgb,
}

impl LobeValues {
    /// Returns the value for the specified lobe.
    #[must_use]
    pub fn get(self, lobe: LobeKind) -> Rgb {
        match lobe {
            LobeKind::Diffuse => self.diffuse,
            LobeKind::SpecularReflection => self.specular,
            LobeKind::Metallic => self.metallic,
            LobeKind::DielectricTransmission => self.transmission,
        }
    }

    /// Sums all four lobes.
    #[must_use]
    pub fn total(self) -> Rgb {
        self.diffuse + self.specular + self.metallic + self.transmission
    }

    /// Scales every lobe by the same factor.
    #[must_use]
    pub fn scaled(self, factor: f32) -> Self {
        Self {
            diffuse: self.diffuse * factor,
            specular: self.specular * factor,
            metallic: self.metallic * factor,
            transmission: self.transmission * factor,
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
#[derive(Debug, Clone)]
pub struct OpenPbrBsdf {
    base_color: Rgb,
    diffuse_roughness: f32,
    diffuse_weight: f32,
    diffuse_return_color: Rgb,
    metal: Rgb,
    metal_weight: f32,
    specular: Rgb,
    reflection_weight: f32,
    transmission: Rgb,
    tiny_transmission: Option<(Rgb, f64)>,
    ior: f64,
    ggx: Ggx,
    smooth: bool,
    multiscatter: bool,
    conductor_energy: Option<(AlbedoTable, Rgb)>,
    dielectric_energy: Option<DielectricEnergy>,
    mixture: [[f32; 3]; 2],
    diffuse_layer: Option<[DiffuseLayer; 2]>,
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
        let OpenPbrParams {
            base_color,
            base_diffuse_roughness,
            base_metalness,
            base_weight,
            specular_color,
            specular_ior,
            specular_roughness,
            specular_roughness_anisotropy,
            specular_weight,
            transmission_color,
            transmission_weight,
            ..
        } = *params;
        let base_color = Rgb::from_array(base_color);
        let specular = Rgb::from_array(specular_color);
        let dielectric = 1.0 - base_metalness;
        let metal = scale_color(base_color, base_weight);
        let diffuse_weight = positive_product(
            positive_product(dielectric, base_weight),
            1.0 - transmission_weight,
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
        let roughness = specular_roughness;
        let smooth = roughness <= 1e-4;
        let ggx = Ggx::new(roughness, specular_roughness_anisotropy);

        // Work with the signed square root of F0 to preserve which side has
        // the larger index. The resulting IOR is shared by Fresnel and Snell.
        let nominal = f64::from(specular_ior);
        let modulation = f64::from(specular_weight).sqrt();
        let root = ((nominal - 1.0) / (nominal + 1.0) * modulation).clamp(-1.0 + 1e-8, 1.0 - 1e-8);
        let effective = (1.0 + root) / (1.0 - root);
        let ior = if (effective - 1.0).abs() <= 1e-7 {
            1.0
        } else {
            effective
        };
        let reflection_weight = if ior == 1.0 { 0.0 } else { dielectric };
        let mixture = [specular, Rgb::ONE].map(|tint| {
            group_probabilities(
                [
                    f64::from(diffuse_weight) * precise_luminance(base_color),
                    f64::from(metal_weight),
                    f64::from(reflection_weight) * precise_luminance(tint)
                        + precise_luminance(transmission),
                ],
                [
                    diffuse_weight > 0.0 && base_color != Rgb::ZERO,
                    metal_weight > 0.0,
                    (reflection_weight > 0.0 && tint != Rgb::ZERO) || transmission != Rgb::ZERO,
                ],
            )
        });
        let conductor = || {
            (!smooth && metal_weight > 0.0).then(|| {
                let table = AlbedoTable::new(ggx, None);
                let scale = conductor_return(metal, specular, table.average_loss) * metal_weight;
                (table, scale)
            })
        };
        let (conductor_energy, dielectric_energy) = if !smooth && reflection_weight > 0.0 {
            let (conductor, dielectric) = DielectricEnergy::new(ggx, ior, conductor);
            (conductor, Some(dielectric))
        } else {
            (conductor(), None)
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
            ggx,
            smooth,
            multiscatter: options.multiscatter,
            conductor_energy,
            dielectric_energy,
            mixture,
            diffuse_layer: None,
        };
        if diffuse_weight > 0.0 && base_color != Rgb::ZERO && ior != 1.0 {
            let anisotropic = bsdf.is_anisotropic();
            bsdf.diffuse_layer = Some([Side(false), Side(true)].map(|side| {
                let critical = Interface::critical_cosine(side.eta(ior));
                let table = bsdf
                    .dielectric_energy
                    .as_ref()
                    .map(|energy| &energy.sides[side.index()]);
                if anisotropic {
                    let table = table.unwrap();
                    let loss_weight = if bsdf.multiscatter {
                        1.0 - bsdf.dielectric_energy.as_ref().unwrap().cross_probability
                            [side.index()]
                    } else {
                        0.0
                    };
                    if base_diffuse_roughness == 0.0 {
                        let mean = table.average_directional_reflection()
                            + loss_weight * table.average_loss;
                        return DiffuseLayer::lambert(mean.clamp(0.0, 1.0));
                    }
                    return DiffuseLayer::directional(base_diffuse_roughness, table, loss_weight);
                }
                DiffuseLayer::new(base_diffuse_roughness, critical, table, |mu| {
                    bsdf.reflected_albedo(side, Vec3::new((1.0 - mu * mu).sqrt(), 0.0, mu))
                })
            }));
        }
        Ok(bsdf)
    }

    /// Returns whether the rough specular distribution uses the local tangent axes.
    #[must_use]
    pub fn is_anisotropic(&self) -> bool {
        !self.smooth && self.ggx.is_anisotropic()
    }

    /// Returns whether the outgoing direction has a diffuse or rough lobe.
    #[must_use]
    pub fn has_continuous_lobe(&self, wo: Vec3) -> bool {
        let Some(wo) = direction(wo) else {
            return false;
        };
        let [diffuse, metal, dielectric] = self.mixture[Side::new(wo).index()];
        diffuse > 0.0
            || (metal > 0.0 && self.conductor_energy.is_some())
            || (dielectric > 0.0 && self.dielectric_energy.is_some())
    }

    /// Evaluates the continuous radiance BSDF. Delta events have zero density here.
    #[must_use]
    pub fn eval(&self, wo: Vec3, wi: Vec3) -> Rgb {
        self.eval_with_mode(wo, wi, TransportMode::Radiance)
    }

    /// Evaluates the continuous BSDF with the chosen transmission scaling.
    #[must_use]
    pub fn eval_with_mode(&self, wo: Vec3, wi: Vec3, mode: TransportMode) -> Rgb {
        self.evaluate(wo, wi, mode, false).total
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
        let lobes = directions(wo, wi).map_or_else(LobeValues::default, |(side, wo, wi)| {
            self.evaluate_local(side, wo, wi, mode)
        });
        BsdfEval {
            total: lobes.total(),
            lobes: include_lobes.then_some(lobes),
        }
    }

    fn evaluate_local(&self, side: Side, wo: Vec3, wi: Vec3, mode: TransportMode) -> LobeValues {
        let mut lobes = LobeValues::default();
        let eta = side.eta(self.ior);
        if wi.z > 0.0 {
            if self.mixture[side.index()][0] > 0.0 {
                let mut base = eon(
                    self.base_color,
                    self.diffuse_roughness,
                    wo,
                    wi,
                    self.multiscatter,
                );
                if let Some(layers) = &self.diffuse_layer {
                    let layer = &layers[side.index()];
                    let survival = (1.0 - self.reflected_albedo(side, wo))
                        * (1.0 - self.reflected_albedo(side, wi));
                    if self.multiscatter {
                        base += self.diffuse_return_color * layer.return_value(wo, wi);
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
                lobes.metallic = scale_color(
                    conductor_fresnel(self.metal, self.specular, cos as f32),
                    positive_product(single, self.metal_weight),
                ) + scale_color(*factor, multiple);
            }
            if let Some(energy) = &self.dielectric_energy {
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
                        self.reflection_weight,
                        positive_product(single, fresnel) + multiple,
                    ),
                );
            }
        } else if self.transmission != Rgb::ZERO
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
            let single = Refraction::new(wo, wi, side.indices(self.ior)).map_or(0.0, |event| {
                let numerator = self.ggx.density(event.half)
                    * self.ggx.geometry_over_cosines(wo, wi)
                    * event.cos_out
                    * (1.0 - event.fresnel);
                numerator * event.jacobian
            });
            lobes.transmission =
                self.transmitted_value(single + multiple, transmission_scale(mode, eta));
        }
        lobes
    }

    fn reflected_albedo(&self, side: Side, w: Vec3) -> f32 {
        if self.reflection_weight == 0.0 {
            return 0.0;
        }
        let albedo = self.dielectric_energy.as_ref().map_or_else(
            || Interface::new(f64::from(w.z), side.eta(self.ior)).reflectance,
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
        if self.is_anisotropic()
            || (tint != Rgb::ZERO && tint.luminance() < f32::EPSILON)
            || (self.transmits() && self.transmission.luminance() < f32::EPSILON)
        {
            let exchange = energy.cross_probability[side.index()];
            let reflects = self.reflection_weight > 0.0 && tint != Rgb::ZERO && exchange < 1.0;
            let transmits = self.transmits() && exchange > 0.0;
            return match (reflects, transmits) {
                (true, true) => {
                    let r = f64::from(self.reflection_weight)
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
        let reflect = self.reflection_weight * self.dielectric_tint(side).luminance();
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

    fn pdf_local(&self, side: Side, wo: Vec3, wi: Vec3) -> f32 {
        let mixture = self.mixture[side.index()];
        let cos_pdf = wi.z.abs() / PI;
        let mut pdf = if wi.z > 0.0 {
            mixture[0] * cos_pdf
        } else {
            0.0
        };
        // Each folded VNDF direction has up to two preimages in the sphere.
        let preimages = [wi, flip_z(wi)];
        if wi.z > 0.0
            && let Some((table, _)) = &self.conductor_energy
        {
            let p = self.loss_probability(table.at(wo).loss);
            let glossy: f32 = preimages
                .into_iter()
                .filter_map(|w| reflection_half(wo, w))
                .map(|(h, _)| self.ggx.reflection_pdf(wo, h))
                .sum();
            pdf += mixture[1] * (p * table.loss_pdf(wi) + (1.0 - p) * glossy);
        }
        if let Some(energy) = self.dielectric_energy.as_ref().filter(|_| mixture[2] > 0.0) {
            let eta = side.eta(self.ior);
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
                    .filter_map(|w| Refraction::new(wo, w, side.indices(self.ior)))
                    .map(|event| {
                        self.ggx.visible_pdf(wo, event.half, event.cos_out)
                            * self.transmission_probability(side, event.fresnel)
                            * event.jacobian
                    })
                    .sum::<f32>();
                (t * energy.sides[1 - side.index()].loss_pdf(wi), glossy)
            };
            pdf += mixture[2] * (p * compensation + (1.0 - p) * glossy);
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
    /// discrete event use value divided by its probability mass. The first
    /// direction uniform selects reflection or transmission for ideal glass;
    /// the lobe uniform selects the outer material group.
    #[must_use]
    pub fn sample_with_mode(
        &self,
        wo: Vec3,
        u_lobe: f32,
        u_dir: [f32; 2],
        mode: TransportMode,
    ) -> Option<BsdfSample> {
        let wo = direction(wo)?;
        if ![u_lobe, u_dir[0], u_dir[1]]
            .into_iter()
            .all(|u| (0.0..1.0).contains(&u))
        {
            return None;
        }
        let side = Side::new(wo);
        let wo = side.orient(wo);
        let group = self.select(side, u_lobe)?;
        let (wi, lobe) = match group {
            Group::Diffuse => (cosine_sample(u_dir), LobeKind::Diffuse),
            Group::Metal(_) if self.smooth => {
                return self.delta(side, wo, LobeKind::Metallic, mode);
            }
            Group::Metal(u) => {
                let (table, _) = self.conductor_energy.as_ref()?;
                let p = self.loss_probability(table.at(wo).loss);
                let w = if u < p {
                    table.sample_loss(u_dir)
                } else {
                    reflect(wo, self.ggx.sample_visible(wo, u_dir))
                };
                (wi_z(w), LobeKind::Metallic)
            }
            Group::Dielectric(_) if self.smooth || self.ior == 1.0 => {
                let f = Interface::new(f64::from(wo.z), side.eta(self.ior)).reflectance;
                let lobe = if u_dir[0] < self.transmission_probability(side, f) {
                    LobeKind::DielectricTransmission
                } else {
                    LobeKind::SpecularReflection
                };
                return self.delta(side, wo, lobe, mode);
            }
            Group::Dielectric(u) => self.sample_dielectric(side, wo, u, u_dir)?,
        };
        let normalized = direction(wi)?;
        let eta = if wi.z < 0.0 { side.eta(self.ior) } else { 1.0 };
        let pdf = self.pdf_local(side, wo, normalized);
        if pdf <= 0.0 {
            return None;
        }
        Some(BsdfSample {
            wi: side.orient(wi),
            value: self.evaluate_local(side, wo, normalized, mode).total(),
            pdf,
            lobe,
            is_delta: false,
            eta: eta as f32,
        })
    }

    fn select(&self, side: Side, u: f32) -> Option<Group> {
        let [diffuse, metal, dielectric] = self.mixture[side.index()];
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
        let eta = side.eta(self.ior);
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
                positive_product(self.reflection_weight, reflectance),
            ),
        ]
    }

    pub(crate) fn polar_specular_directions(
        &self,
        incident: Vec3,
        axis: Vec3,
        mut visit: impl FnMut(Vec3),
    ) {
        if self.smooth {
            return;
        }
        let side = Side::new(incident);
        let incident = side.orient(incident).as_dvec3().normalize();
        let eta = side.eta(self.ior);
        let reflection = self.conductor_energy.is_some() || self.dielectric_energy.is_some();
        let transmission = self.transmission != Rgb::ZERO && self.dielectric_energy.is_some();
        // A GGX peak has width proportional to alpha in half-vector space.
        // Mapping these tilts through Snell's law adapts the outgoing spacing
        // to the IOR and to the changing width near the critical angle.
        let offsets = [
            0.125, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 8.0, 16.0, 32.0, 64.0,
        ];
        let alpha = f64::from(self.ggx.plane_alpha(axis));
        for offset in std::iter::once(0.0).chain(offsets.into_iter().flat_map(|x| [x, -x])) {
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

    pub(crate) fn ideal_events(&self, wo: Vec3) -> Vec<crate::diagnostics::DeltaEvent> {
        use crate::diagnostics::DeltaEvent;

        let mut events = Vec::new();
        if !self.smooth && self.ior != 1.0 {
            return events;
        }
        let Some(wo) = direction(wo) else {
            return events;
        };
        let side = Side::new(wo);
        let wo = side.orient(wo);
        let eta = side.eta(self.ior);
        let interface = Interface::new(f64::from(wo.z), eta);
        let [metal, dielectric] = self.mirror_weights(side, wo.z, interface.reflectance);
        if self.smooth
            && let Some(reflected) = direction(reflect(wo, Vec3::Z))
        {
            for (lobe, weight) in [
                (LobeKind::Metallic, metal),
                (LobeKind::SpecularReflection, dielectric),
            ] {
                if weight != Rgb::ZERO {
                    events.push(DeltaEvent {
                        direction: side.orient(reflected),
                        lobe,
                        weight,
                    });
                }
            }
        }
        let weight = self.transmitted_value(1.0 - interface.reflectance, 1.0);
        if weight != Rgb::ZERO
            && let Some(refracted) = direction(interface.refract(wo, Vec3::Z, eta))
        {
            events.push(DeltaEvent {
                direction: side.orient(refracted),
                lobe: LobeKind::DielectricTransmission,
                weight,
            });
        }
        events
    }

    fn delta(
        &self,
        side: Side,
        wo: Vec3,
        lobe: LobeKind,
        mode: TransportMode,
    ) -> Option<BsdfSample> {
        let eta = side.eta(self.ior);
        let interface = Interface::new(f64::from(wo.z), eta);
        let t = self.transmission_probability(side, interface.reflectance);
        let mixture = self.mixture[side.index()];
        let (wi, value, pdf, eta) = if lobe == LobeKind::DielectricTransmission {
            (
                interface.refract(wo, Vec3::Z, eta),
                self.transmitted_value(1.0 - interface.reflectance, transmission_scale(mode, eta)),
                mixture[2] * t,
                eta,
            )
        } else {
            // Conductor and dielectric mirror events coincide. Combine their masses.
            let [metal, dielectric] = self.mirror_weights(side, wo.z, interface.reflectance);
            (
                reflect(wo, Vec3::Z),
                metal + dielectric,
                mixture[1] + mixture[2] * (1.0 - t),
                1.0,
            )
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

fn wi_z(w: Vec3) -> Vec3 {
    Vec3::new(w.x, w.y, w.z.abs())
}

fn flip_z(w: Vec3) -> Vec3 {
    Vec3::new(w.x, w.y, -w.z)
}

// The sampler supplies a 24-bit uniform. Store interval widths on that
// same grid so that the branch boundaries and reported probabilities agree.
fn group_probabilities(weights: [f64; 3], active: [bool; 3]) -> [f32; 3] {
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

fn directions(wo: Vec3, wi: Vec3) -> Option<(Side, Vec3, Vec3)> {
    let wo = direction(wo)?;
    let side = Side::new(wo);
    Some((side, side.orient(wo), side.orient(direction(wi)?)))
}

fn precise_luminance(color: Rgb) -> f64 {
    let [r, g, b] = color.to_array().map(f64::from);
    0.2126 * r + 0.7152 * g + 0.0722 * b
}

fn positive_float(value: f64) -> f32 {
    if value > 0.0 {
        (value as f32).max(f32::from_bits(1))
    } else {
        0.0
    }
}

// Preserve a positive support bit when rounding a product to the public
// f32 format would otherwise erase it. Ordinary products use f32 unchanged.
fn positive_product(a: f32, b: f32) -> f32 {
    let value = a * b;
    if value == 0.0 && a > 0.0 && b > 0.0 {
        f32::from_bits(1)
    } else {
        value
    }
}

fn scale_color(color: Rgb, scale: f32) -> Rgb {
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

fn transmission_scale(mode: TransportMode, eta: f64) -> f32 {
    match mode {
        TransportMode::Radiance => (eta * eta).recip() as f32,
        TransportMode::Importance => 1.0,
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

    fn new(
        roughness: f32,
        critical: Option<f64>,
        table: Option<&AlbedoTable>,
        reflection: impl Fn(f32) -> f32,
    ) -> Self {
        let quadrature = Self::quadrature(critical, table)
            .into_iter()
            .map(|(mu, weight)| (mu, reflection(mu), weight, eon_loss(mu)))
            .collect::<Vec<_>>();
        let (a, b) = eon_coefficients(roughness);
        let blocked = (0..=DIFFUSE_NODES)
            .map(|i| {
                let mu = i as f32 / DIFFUSE_NODES as f32;
                let sine = (1.0 - mu * mu).sqrt();
                let loss = eon_loss(mu);
                quadrature
                    .iter()
                    .map(|&(v, r, weight, other_loss)| {
                        // The positive and negative azimuth halves contribute
                        // opposite means, with a grazing boost on the positive half.
                        let shape = sine * (1.0 - v * v).sqrt() * (mu.max(v).recip() - 1.0) / PI;
                        let white = a + b * (shape + loss * other_loss / EON_LOSS_MEAN);
                        f64::from(white * r) * weight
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
            .map(|&(mu, r, weight, _)| f64::from(layer.blocked_at(mu) * (1.0 - r)) * weight)
            .sum::<f64>() as f32;
        layer
    }

    fn directional(roughness: f32, table: &AlbedoTable, loss_weight: f32) -> Self {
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
                (mu, (1.0 - mu * mu).sqrt(), weight, eon_loss(mu), moments)
            })
            .collect();
        let (a, b) = eon_coefficients(roughness);
        let mut blocked = Vec::with_capacity(DIFFUSE_NODES + 1);
        let mut harmonics = Vec::with_capacity(DIFFUSE_NODES + 1);
        for i in 0..=DIFFUSE_NODES {
            let mu = i as f32 / DIFFUSE_NODES as f32;
            let sine = (1.0 - mu * mu).sqrt();
            let loss = eon_loss(mu);
            let mut coefficients = [0.0_f64; DIFFUSE_HARMONICS];
            for &(v, other_sine, weight, other_loss, moments) in &quadrature {
                let shape = b * sine * other_sine * (mu.max(v).recip() - 1.0) / PI;
                let mean = a + shape + b * loss * other_loss / EON_LOSS_MEAN;
                coefficients[0] += weight * f64::from(mean * moments[0]);
                // Averaging opposite azimuths leaves a kernel proportional
                // to |cos(phi_o - phi_i)|. Convolve its even Fourier terms
                // with the matching cosine moments of interface reflection.
                for n in 1..DIFFUSE_HARMONICS {
                    let sign = if n % 2 == 0 { -1.0 } else { 1.0 };
                    let harmonic = 2.0 * sign / (4 * n * n - 1) as f32;
                    coefficients[n] += weight * f64::from(shape * harmonic * moments[n]);
                }
            }
            blocked.push(coefficients[0] as f32);
            harmonics.push(std::array::from_fn(|n| coefficients[n + 1] as f32));
        }
        let mut layer = Self {
            blocked: blocked.into_boxed_slice(),
            harmonics: Some(harmonics.into_boxed_slice()),
            average_deficit: 0.0,
        };
        layer.average_deficit = quadrature
            .iter()
            .map(|&(mu, _, weight, _, moments)| {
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
