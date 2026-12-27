use std::f32::consts::PI;
use std::fmt;

use physalis_math::{Rgb, Vec3};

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

/// A runtime material could not be created from non-finite parameters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InvalidMaterial;

impl fmt::Display for InvalidMaterial {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("OpenPBR parameters must be finite")
    }
}

impl std::error::Error for InvalidMaterial {}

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
    metal: Rgb,
    metal_weight: f32,
    specular: Rgb,
    reflection_weight: f32,
    transmission: Rgb,
    ior: f32,
    ggx: Ggx,
    smooth: bool,
    conductor_energy: Option<(AlbedoTable, Rgb)>,
    dielectric_energy: Option<DielectricEnergy>,
    mixture: [f32; 3],
}

impl OpenPbrBsdf {
    /// Rejects non-finite parameters and clamps finite inputs to the supported range.
    ///
    /// Colors, weights, and perceptual roughness use [0, 1]. The supplied IOR
    /// uses [1, 4], and the IOR-level-adjusted normal reflectance is capped at 0.64.
    pub fn new(params: &OpenPbrParams) -> Result<Self, InvalidMaterial> {
        let OpenPbrParams {
            base_color,
            base_diffuse_roughness,
            base_metalness,
            base_weight,
            specular_color,
            specular_ior,
            specular_ior_level,
            specular_roughness,
            specular_weight,
            transmission_color,
            transmission_weight,
        } = *params;
        let scalars = [
            base_diffuse_roughness,
            base_metalness,
            base_weight,
            specular_ior,
            specular_ior_level,
            specular_roughness,
            specular_weight,
            transmission_weight,
        ];
        if !scalars
            .into_iter()
            .chain(base_color)
            .chain(specular_color)
            .chain(transmission_color)
            .all(f32::is_finite)
        {
            return Err(InvalidMaterial);
        }

        let unit = |v: f32| v.clamp(0.0, 1.0);
        let color = |v: [f32; 3]| Rgb::from_array(v.map(unit));
        let base_color = color(base_color);
        let specular = color(specular_color);
        let metalness = unit(base_metalness);
        let dielectric = 1.0 - metalness;
        let specular_weight = unit(specular_weight);
        let transmission_weight = unit(transmission_weight);
        let base_weight = unit(base_weight);
        let metal = base_color * base_weight;
        let diffuse_weight = dielectric * base_weight * (1.0 - transmission_weight);
        let metal_weight = metalness * specular_weight;
        let transmission = color(transmission_color) * (dielectric * transmission_weight);
        let roughness = unit(specular_roughness);
        let smooth = roughness <= 1e-4;
        let ggx = Ggx::new(roughness);
        let nominal_ior = specular_ior.clamp(1.0, 4.0);
        let f0_root = (nominal_ior - 1.0) / (nominal_ior + 1.0);
        let adjusted = (f0_root * (2.0 * unit(specular_ior_level)).sqrt()).min(0.8);
        let adjusted_ior = (1.0 + adjusted) / (1.0 - adjusted);
        // Below this index contrast the refracted peak is numerically singular.
        let ior = if adjusted_ior - 1.0 <= 1e-4 {
            1.0
        } else {
            adjusted_ior
        };
        let reflection_weight = if ior == 1.0 {
            0.0
        } else {
            dielectric * specular_weight
        };
        let mut mixture = [
            diffuse_weight * base_color.luminance(),
            metal_weight,
            reflection_weight * specular.luminance() + transmission.luminance(),
        ];
        let sum: f32 = mixture.iter().sum();
        if sum > 0.0 {
            mixture = mixture.map(|weight| weight / sum);
        }
        let conductor_energy = (!smooth && metal_weight > 0.0).then(|| {
            let table = AlbedoTable::new(ggx, roughness, None);
            let scale = conductor_return(metal, specular, table.average_loss) * metal_weight;
            (table, scale)
        });
        let needs_interface = mixture[2] > 0.0 || (diffuse_weight > 0.0 && reflection_weight > 0.0);
        let dielectric_energy = (!smooth && needs_interface && ior != 1.0)
            .then(|| DielectricEnergy::new(ggx, roughness, ior));
        Ok(Self {
            base_color,
            diffuse_roughness: unit(base_diffuse_roughness),
            diffuse_weight,
            metal,
            metal_weight,
            specular,
            reflection_weight,
            transmission,
            ior,
            ggx,
            smooth,
            conductor_energy,
            dielectric_energy,
            mixture,
        })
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
            if self.mixture[0] > 0.0 {
                let base = eon(self.base_color, self.diffuse_roughness, wo, wi);
                let outgoing = 1.0 - self.reflected_albedo(side, wo.z);
                let incoming = 1.0 - self.reflected_albedo(side, wi.z);
                lobes.diffuse = base * (self.diffuse_weight * outgoing * incoming);
            }
            if self.smooth {
                return lobes;
            }
            if let Some(h) = reflection_half(wo, wi) {
                let cos = wo.dot(h);
                let single = self.ggx.density(h) * self.ggx.geometry_over_cosines(wo, wi) * 0.25;
                if let Some((table, factor)) = &self.conductor_energy {
                    let multiple = table.at(wo.z).loss * loss_shape(table, wi.z);
                    lobes.metallic = conductor_fresnel(self.metal, self.specular, cos)
                        * (single * self.metal_weight)
                        + *factor * multiple;
                }
                if let Some(energy) = &self.dielectric_energy {
                    let index = side.index();
                    let table = &energy.sides[index];
                    let multiple = (1.0 - energy.cross_probability[index])
                        * table.at(wo.z).loss
                        * loss_shape(table, wi.z);
                    let fresnel = Interface::new(cos, eta).reflectance;
                    lobes.specular =
                        self.specular * (self.reflection_weight * (single * fresnel + multiple));
                }
            }
        } else if self.transmission != Rgb::ZERO {
            if let Some(energy) = &self.dielectric_energy {
                let index = side.index();
                let multiple = energy.cross_probability[index]
                    * energy.sides[index].at(wo.z).loss
                    * loss_shape(&energy.sides[1 - index], -wi.z);
                let single = Refraction::new(wo, wi, eta).map_or(0.0, |event| {
                    let numerator = self.ggx.density(event.half)
                        * self.ggx.geometry_over_cosines(wo, wi)
                        * wo.dot(event.half)
                        * event.cos_in
                        * (1.0 - event.fresnel);
                    numerator * eta * eta / event.denominator
                });
                lobes.transmission =
                    self.transmission * ((single + multiple) * transmission_scale(mode, eta));
            }
        }
        lobes
    }

    fn reflected_albedo(&self, side: Side, mu: f32) -> f32 {
        if self.reflection_weight == 0.0 {
            return 0.0;
        }
        let albedo = self.dielectric_energy.as_ref().map_or_else(
            || Interface::new(mu, side.eta(self.ior)).reflectance,
            |energy| {
                let i = side.index();
                let a = energy.sides[i].at(mu);
                a.reflection + (1.0 - energy.cross_probability[i]) * a.loss
            },
        );
        (self.reflection_weight * albedo).min(1.0)
    }

    fn cosine_probability(loss: f32) -> f32 {
        loss.clamp(0.02, 0.8)
    }

    fn transmits(&self) -> bool {
        self.transmission != Rgb::ZERO
    }

    fn transmission_probability(&self, fresnel: f32) -> f32 {
        if self.transmits() { 1.0 - fresnel } else { 0.0 }
    }

    fn dielectric_cosine_transmission(&self, energy: &DielectricEnergy, side: Side) -> f32 {
        let reflect = self.reflection_weight * self.specular.luminance();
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
    #[must_use]
    pub fn pdf(&self, wo: Vec3, wi: Vec3) -> f32 {
        directions(wo, wi).map_or(0.0, |(side, wo, wi)| self.pdf_local(side, wo, wi))
    }

    fn pdf_local(&self, side: Side, wo: Vec3, wi: Vec3) -> f32 {
        let cos_pdf = wi.z.abs() / PI;
        let mut pdf = if wi.z > 0.0 {
            self.mixture[0] * cos_pdf
        } else {
            0.0
        };
        // Each folded VNDF direction has up to two preimages in the sphere.
        let preimages = [wi, flip_z(wi)];
        if wi.z > 0.0 {
            if let Some((table, _)) = &self.conductor_energy {
                let p = Self::cosine_probability(table.at(wo.z).loss);
                let glossy: f32 = preimages
                    .into_iter()
                    .filter_map(|w| reflection_half(wo, w))
                    .map(|h| self.ggx.reflection_pdf(wo, h))
                    .sum();
                pdf += self.mixture[1] * (p * cos_pdf + (1.0 - p) * glossy);
            }
        }
        if let Some(energy) = self
            .dielectric_energy
            .as_ref()
            .filter(|_| self.mixture[2] > 0.0)
        {
            let eta = side.eta(self.ior);
            let p = Self::cosine_probability(energy.sides[side.index()].at(wo.z).loss);
            let t = self.dielectric_cosine_transmission(energy, side);
            let (cosine_weight, glossy) = if wi.z > 0.0 {
                let glossy = preimages
                    .into_iter()
                    .filter_map(|w| reflection_half(wo, w))
                    .map(|h| {
                        let f = Interface::new(wo.dot(h), eta).reflectance;
                        self.ggx.reflection_pdf(wo, h) * (1.0 - self.transmission_probability(f))
                    })
                    .sum::<f32>();
                (1.0 - t, glossy)
            } else {
                let glossy = preimages
                    .into_iter()
                    .filter_map(|w| Refraction::new(wo, w, eta))
                    .map(|event| {
                        self.ggx.visible_pdf(wo, event.half)
                            * self.transmission_probability(event.fresnel)
                            * eta
                            * eta
                            * event.cos_in
                            / event.denominator
                    })
                    .sum::<f32>();
                (t, glossy)
            };
            pdf += self.mixture[2] * (p * cosine_weight * cos_pdf + (1.0 - p) * glossy);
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
    /// discrete event use value divided by its probability mass.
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
        let group = self.select(u_lobe)?;
        let (wi, lobe) = match group {
            Group::Diffuse => (cosine_sample(u_dir), LobeKind::Diffuse),
            Group::Metal(_) if self.smooth => {
                return self.delta(side, wo, LobeKind::Metallic, mode);
            }
            Group::Metal(u) => {
                let (table, _) = self.conductor_energy.as_ref()?;
                let p = Self::cosine_probability(table.at(wo.z).loss);
                let w = if u < p {
                    cosine_sample(u_dir)
                } else {
                    reflect(wo, self.ggx.sample_visible(wo, u_dir))
                };
                (wi_z(w), LobeKind::Metallic)
            }
            Group::Dielectric(u) if self.smooth || self.ior == 1.0 => {
                let f = Interface::new(wo.z, side.eta(self.ior)).reflectance;
                let lobe = if u < self.transmission_probability(f) {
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
        (pdf > 0.0).then(|| BsdfSample {
            wi: side.orient(wi),
            value: self.evaluate_local(side, wo, normalized, mode).total(),
            pdf,
            lobe,
            is_delta: false,
            eta,
        })
    }

    fn select(&self, u: f32) -> Option<Group> {
        let [diffuse, metal, dielectric] = self.mixture;
        if u < diffuse {
            Some(Group::Diffuse)
        } else if metal > 0.0 && (u < diffuse + metal || dielectric == 0.0) {
            Some(Group::Metal(remap(u - diffuse, metal)))
        } else if dielectric > 0.0 {
            Some(Group::Dielectric(remap(u - diffuse - metal, dielectric)))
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
        let p = Self::cosine_probability(energy.sides[side.index()].at(wo.z).loss);
        if u < p {
            let w = cosine_sample(u_dir);
            return Some(
                if u < p * self.dielectric_cosine_transmission(energy, side) {
                    (-w, LobeKind::DielectricTransmission)
                } else {
                    (w, LobeKind::SpecularReflection)
                },
            );
        }
        let h = self.ggx.sample_visible(wo, u_dir);
        let eta = side.eta(self.ior);
        let interface = Interface::new(wo.dot(h), eta);
        if remap(u - p, 1.0 - p) < self.transmission_probability(interface.reflectance) {
            let wi = interface.refract(wo, h, eta);
            Some((flip_z(wi_z(wi)), LobeKind::DielectricTransmission))
        } else {
            Some((wi_z(reflect(wo, h)), LobeKind::SpecularReflection))
        }
    }

    fn delta(
        &self,
        side: Side,
        wo: Vec3,
        lobe: LobeKind,
        mode: TransportMode,
    ) -> Option<BsdfSample> {
        let eta = side.eta(self.ior);
        let interface = Interface::new(wo.z, eta);
        let t = self.transmission_probability(interface.reflectance);
        let (wi, value, pdf, eta) = if lobe == LobeKind::DielectricTransmission {
            (
                interface.refract(wo, Vec3::Z, eta),
                self.transmission * (t * transmission_scale(mode, eta)),
                self.mixture[2] * t,
                eta,
            )
        } else {
            // Conductor and dielectric mirror events coincide. Combine their masses.
            let metal = conductor_fresnel(self.metal, self.specular, wo.z) * self.metal_weight;
            let dielectric = self.specular * (self.reflection_weight * interface.reflectance);
            (
                reflect(wo, Vec3::Z),
                metal + dielectric,
                self.mixture[1] + self.mixture[2] * (1.0 - t),
                1.0,
            )
        };
        Some(BsdfSample {
            wi: side.orient(direction(wi)?),
            value,
            pdf,
            lobe,
            is_delta: true,
            eta,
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

    fn eta(self, interior: f32) -> f32 {
        if self.0 { interior.recip() } else { interior }
    }
}

fn wi_z(w: Vec3) -> Vec3 {
    Vec3::new(w.x, w.y, w.z.abs())
}

fn flip_z(w: Vec3) -> Vec3 {
    Vec3::new(w.x, w.y, -w.z)
}

fn remap(offset: f32, width: f32) -> f32 {
    (offset / width).clamp(0.0, 1.0 - f32::EPSILON)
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

fn transmission_scale(mode: TransportMode, eta: f32) -> f32 {
    match mode {
        TransportMode::Radiance => (eta * eta).recip(),
        TransportMode::Importance => 1.0,
    }
}

// Portsmouth et al., Energy-preserving Oren–Nayar. The directional loss
// is integrated analytically in azimuth and elevation for the Fujii term.
fn eon(color: Rgb, roughness: f32, wo: Vec3, wi: Vec3) -> Rgb {
    const C1: f32 = 0.5 - 2.0 / (3.0 * PI);
    const C2: f32 = 2.0 / 3.0 - 28.0 / (15.0 * PI);
    if roughness == 0.0 {
        return color / PI;
    }
    let a = (1.0 + C1 * roughness).recip();
    let b = roughness * a;
    let s = wo.x * wi.x + wo.y * wi.y;
    let shape = if s > 0.0 { s / wo.z.max(wi.z) } else { s };
    let loss = |mu: f32| {
        let mu = mu.min(1.0);
        let sin = (1.0 - mu * mu).sqrt();
        let g = 2.0 * sin / PI
            * (mu * (1.0 + sin + sin * sin) / (3.0 * (1.0 + sin)) + (mu.acos() - mu * sin) * 0.5
                - 1.0 / 3.0);
        (C1 - g).max(0.0)
    };
    let average_loss = b * (C1 - C2);
    let multiple = b * loss(wo.z) * loss(wi.z) / (C1 - C2);
    let color_return = color * (1.0 - average_loss) / (Rgb::ONE - color * average_loss);
    color * (Rgb::ONE * (a + b * shape) + color_return * multiple) / PI
}
