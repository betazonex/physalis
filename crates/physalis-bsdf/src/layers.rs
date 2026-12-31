use std::f32::consts::PI;
use std::f64::consts::{PI as PI64, TAU};

use physalis_math::{Rgb, Vec3};

use crate::OpenPbrParams;
use crate::energy::{AlbedoTable, loss_shape};
use crate::microfacet::{Ggx, Interface, cosine_sample, reflect, reflection_half};

use crate::surface::{positive_float, positive_product};

pub(crate) const DELTA_ROUGHNESS: f32 = 1e-4;

#[derive(Debug, Clone)]
pub(crate) struct Coat {
    pub weight: f32,
    pub ggx: Ggx,
    pub smooth: bool,
    pub eta: f64,
    pub darkening: [Rgb; 2],
    color: Rgb,
    energy: Option<AlbedoTable>,
    return_factor: f32,
}

impl Coat {
    pub fn new(params: &OpenPbrParams, multiscatter: bool, lanes: usize) -> Self {
        let eta = f64::from(params.coat_ior);
        let ggx = Ggx::new(params.coat_roughness, params.coat_roughness_anisotropy);
        let smooth = params.coat_roughness <= DELTA_ROUGHNESS;
        let energy = (!smooth && eta != 1.0).then(|| AlbedoTable::coat(ggx, eta, lanes));
        let return_factor = energy
            .as_ref()
            .filter(|_| multiscatter)
            .map_or(0.0, |table| {
                let f = average_fresnel(eta);
                let loss = f64::from(table.average_loss);
                (f * f * (1.0 - loss) / (1.0 - f * loss)) as f32
            });
        Self {
            weight: params.coat_weight,
            ggx,
            smooth,
            eta,
            darkening: [Rgb::ONE; 2],
            color: Rgb::from_array(params.coat_color),
            energy,
            return_factor,
        }
    }

    pub fn mirror(&self, wo: Vec3) -> f32 {
        positive_product(
            self.weight,
            Interface::new(f64::from(wo.z), self.eta).reflectance,
        )
    }

    fn reflectance(&self, w: Vec3) -> f32 {
        self.energy.as_ref().map_or_else(
            || Interface::new(f64::from(w.z.abs()), self.eta).reflectance,
            |table| {
                let albedo = table.at(w);
                (albedo.reflection + self.return_factor * albedo.loss).clamp(0.0, 1.0)
            },
        )
    }

    pub fn leg_transmission(&self, w: Vec3) -> Rgb {
        let cosine = Interface::new(f64::from(w.z.abs()), self.eta).transmitted_cosine;
        if cosine <= 0.0 {
            return Rgb::ZERO;
        }
        let exponent = 0.5 / cosine;
        let escape = 1.0 - self.reflectance(w);
        Rgb::from_array(self.color.to_array().map(|channel| {
            if channel == 0.0 || escape == 0.0 {
                0.0
            } else {
                // Positive absorption can underflow even in f64 at grazing.
                positive_float(f64::from(channel).powf(exponent) * f64::from(escape))
                    .max(f32::from_bits(1))
            }
        }))
    }

    pub fn probability(&self, wo: Vec3) -> f32 {
        if self.eta == 1.0 {
            0.0
        } else {
            (self.weight * self.reflectance(wo).max(0.02)).clamp(0.01, 0.95)
        }
    }

    fn loss_probability(&self, wo: Vec3) -> f32 {
        self.energy
            .as_ref()
            .filter(|_| self.return_factor > 0.0)
            .map_or(0.0, |table| {
                (self.return_factor * table.at(wo).loss).clamp(0.01, 0.5)
            })
    }

    pub fn eval(&self, wo: Vec3, wi: Vec3) -> f32 {
        let Some(table) = &self.energy else {
            return 0.0;
        };
        let Some((h, cosine)) = reflection_half(wo, wi) else {
            return 0.0;
        };
        let f = Interface::new(cosine, self.eta).reflectance;
        let single = positive_product(
            0.25 * (self.ggx.density(h) * self.ggx.separable_geometry_over_cosines(wo, wi)),
            f,
        );
        let multiple = positive_product(
            positive_product(self.return_factor, table.at(wo).loss),
            loss_shape(table, wi),
        );
        positive_product(self.weight, single + multiple)
    }

    pub fn pdf(&self, wo: Vec3, wi: Vec3) -> f32 {
        if self.energy.is_none() || wi.z <= 0.0 {
            return 0.0;
        }
        // Fold the rejected VNDF hemisphere into the reflection hemisphere,
        // as for the substrate proposals, to keep the density normalized.
        let single: f32 = [wi, Vec3::new(wi.x, wi.y, -wi.z)]
            .into_iter()
            .filter_map(|w| reflection_half(wo, w))
            .map(|(h, _)| self.ggx.reflection_pdf(wo, h))
            .sum();
        let p = self.loss_probability(wo);
        (1.0 - p) * single + p * wi.z / PI
    }

    pub fn sample(&self, wo: Vec3, u: f32, u_dir: [f32; 2]) -> Vec3 {
        if u < self.loss_probability(wo) {
            cosine_sample(u_dir)
        } else {
            let wi = reflect(wo, self.ggx.sample_visible(wo, u_dir));
            Vec3::new(wi.x, wi.y, wi.z.abs())
        }
    }
}

pub(crate) fn average_fresnel(eta: f64) -> f64 {
    // Integrate over projected solid angle, splitting at the critical cosine.
    let critical = Interface::critical_cosine(eta).unwrap_or(0.0);
    let width = (1.0 - critical) / 1024.0;
    critical * critical
        + (0..1024)
            .map(|i| {
                let mu = critical + (f64::from(i) + 0.5) * width;
                2.0 * mu * width * f64::from(Interface::new(mu, eta).reflectance)
            })
            .sum::<f64>()
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct Fuzz {
    pub color: Rgb,
    pub weight: f32,
    pub roughness: f64,
}

impl Fuzz {
    pub fn new(params: &OpenPbrParams) -> Self {
        Self {
            color: Rgb::from_array(params.fuzz_color),
            weight: params.fuzz_weight,
            roughness: f64::from(params.fuzz_roughness).clamp(0.01, 1.0),
        }
    }

    // Zeltner et al. (2022) analytic sheen fit from MaterialX v1.39.4
    // (Apache-2.0). Use double precision for the narrow grazing lobes.
    pub fn energy(self, cosine: f32) -> f32 {
        let x = f64::from(cosine).clamp(0.0, 1.0);
        let r = self.roughness;
        let s = r * (0.0206607 + 1.58491 * r) / (0.0379424 + r * (1.32227 + r));
        let m = r * (-0.193854 + r * (-1.14885 + r * (1.7932 - 0.95943 * r * r))) / (0.046391 + r);
        let o =
            r * (0.000654023 + (-0.0207818 + 0.119681 * r) * r) / (1.26264 + r * (-1.92021 + r));
        let e = (-0.5 * ((x - m) / s).powi(2)).exp() / (s * (2.0 * PI64).sqrt()) + o;
        positive_float(f64::from(self.weight) * e.clamp(0.0, 1.0))
    }

    pub fn probability(self, energy: f32) -> f32 {
        let strength = energy * self.color.to_array().into_iter().fold(0.0, f32::max);
        if energy > 0.0 && self.color != Rgb::ZERO {
            strength.clamp(0.01, 0.95)
        } else {
            0.0
        }
    }

    pub fn ltc(self, wo: Vec3) -> FuzzLtc {
        let c = f64::from(wo.z).clamp(0.0, 1.0);
        let r = self.roughness;
        let a = (2.58126 * c + 0.813703 * r) * r / (1.0 + 0.310327 * c * c + 2.60994 * c * r);
        let b = (1.0 - c).sqrt() * (r - 1.0) * r.powi(3)
            / (0.0000254053 + 1.71228 * c - 1.71506 * c * r + 1.34174 * r * r);
        let tangent = Vec3::new(wo.x, wo.y, 0.0);
        let x = if tangent.length_squared() > 1e-12 {
            tangent.normalize()
        } else {
            Vec3::X
        };
        FuzzLtc {
            a,
            b,
            x,
            y: Vec3::Z.cross(x),
        }
    }
}

pub(crate) struct FuzzLtc {
    a: f64,
    b: f64,
    x: Vec3,
    y: Vec3,
}

impl FuzzLtc {
    pub fn pdf_over_cosine(&self, wi: Vec3) -> f64 {
        let z = f64::from(wi.z);
        let u = self.a * f64::from(self.x.dot(wi)) + self.b * z;
        let v = self.a * f64::from(self.y.dot(wi));
        self.a * self.a / (PI64 * (u * u + v * v + z * z).powi(2))
    }

    pub fn pdf(&self, wi: Vec3) -> f32 {
        if wi.z > 0.0 {
            (f64::from(wi.z) * self.pdf_over_cosine(wi)) as f32
        } else {
            0.0
        }
    }

    pub fn sample(&self, [u, v]: [f32; 2]) -> Vec3 {
        let (sin, cos) = (TAU * f64::from(u)).sin_cos();
        let radius = f64::from(v).sqrt();
        let z = (1.0 - f64::from(v)).sqrt();
        let x = radius * cos - self.b * z;
        let y = radius * sin;
        let z = self.a * z;
        let inv_length = (x * x + y * y + z * z).sqrt().recip();
        self.x * (x * inv_length) as f32
            + self.y * (y * inv_length) as f32
            + Vec3::Z * (z * inv_length) as f32
    }
}
