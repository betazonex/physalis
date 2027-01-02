use std::f32::consts::PI;
use std::f64::consts::{PI as PI64, TAU};
use std::sync::OnceLock;

use physalis_math::{Rgb, Sampler, SobolSampler, Vec3};

use crate::OpenPbrParams;
use crate::energy::{AlbedoTable, loss_shape};
use crate::microfacet::{Ggx, Interface, cosine_sample, reflect, reflection_half};

use crate::surface::{positive_float, positive_product};
use crate::thin::precise_abs_z;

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
            Interface::new(precise_abs_z(wo), self.eta).reflectance,
        )
    }

    pub(crate) fn energy_table(&self) -> Option<&AlbedoTable> {
        self.energy.as_ref()
    }

    pub(crate) fn return_factor(&self) -> f32 {
        self.return_factor
    }

    pub(crate) fn reflectance(&self, w: Vec3) -> f32 {
        self.energy.as_ref().map_or_else(
            || Interface::new(precise_abs_z(w), self.eta).reflectance,
            |table| {
                let albedo = table.at(w);
                (albedo.reflection + self.return_factor * albedo.loss).clamp(0.0, 1.0)
            },
        )
    }

    fn leg_path_cosine(&self, w: Vec3) -> f64 {
        let mu = precise_abs_z(w);
        let cosine = Interface::new(mu, self.eta).transmitted_cosine;
        if self.smooth || self.eta >= 1.0 {
            cosine
        } else {
            // Rough microfacets transmit into the coat even past macro TIR.
            // Smoothly floor the internal cosine on the coat roughness scale so
            // absorption stays continuous across the macro critical angle and
            // approaches the smooth Snell limit as roughness approaches zero.
            let alpha = f64::from(self.ggx.wide_alpha()).min(1.0);
            let floor = alpha * (0.5 * (1.0 - self.eta)).max(1e-4);
            cosine.hypot(floor)
        }
    }

    pub(crate) fn leg_absorption(&self, w: Vec3) -> Rgb {
        if self.color == Rgb::ONE {
            return Rgb::ONE;
        }
        let mu = precise_abs_z(w);
        let cosine = self.leg_path_cosine(w);
        // Outside the escape cone (smooth coat TIR), the ray reflects internally
        // rather than being absorbed; bound the internal path length by |w.z|.
        let path_cos = if cosine > 0.0 { cosine } else { mu.max(1e-4) };
        let exponent = 0.5 / path_cos;
        Rgb::from_array(self.color.to_array().map(|channel| {
            if channel == 0.0 {
                0.0
            } else if channel == 1.0 {
                1.0
            } else {
                positive_float(f64::from(channel).powf(exponent)).max(f32::from_bits(1))
            }
        }))
    }

    pub fn leg_transmission(&self, w: Vec3) -> Rgb {
        let cosine = self.leg_path_cosine(w);
        if cosine <= 0.0 {
            return Rgb::ZERO;
        }
        let escape = 1.0 - self.reflectance(w);
        if escape <= 0.0 {
            return Rgb::ZERO;
        }
        let exponent = 0.5 / cosine;
        Rgb::from_array(self.color.to_array().map(|channel| {
            if channel == 0.0 {
                0.0
            } else if channel == 1.0 {
                escape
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

#[derive(Debug, Clone)]
pub(crate) struct Fuzz {
    pub color: Rgb,
    pub weight: f32,
    pub roughness: f64,
    cosines: Box<[f32]>,
    deficit: Box<[f32]>,
    mean_deficit: f64,
}

fn fuzz_unit_samples() -> &'static [(f64, f64, f64)] {
    // Precompute LTC disk coordinates for a 256-point Sobol sequence.
    static SAMPLES: OnceLock<Box<[(f64, f64, f64)]>> = OnceLock::new();
    SAMPLES.get_or_init(|| {
        (0..256_u32)
            .map(|i| {
                let [u, v] = SobolSampler::new([0, 0], i, 0x5f37).next_2d();
                let (sin, cos) = (TAU * f64::from(u)).sin_cos();
                let radius = f64::from(v).sqrt();
                let z = (1.0 - f64::from(v)).sqrt();
                (radius * cos, radius * sin, z)
            })
            .collect()
    })
}

impl Fuzz {
    pub fn new(params: &OpenPbrParams) -> Self {
        let roughness = f64::from(params.fuzz_roughness).clamp(0.01, 1.0);
        let s = roughness * (0.0206607 + 1.58491 * roughness)
            / (0.0379424 + roughness * (1.32227 + roughness));
        let m = roughness
            * (-0.193854
                + roughness * (-1.14885 + roughness * (1.7932 - 0.95943 * roughness * roughness)))
            / (0.046391 + roughness);
        let o = roughness * (0.000654023 + (-0.0207818 + 0.119681 * roughness) * roughness)
            / (1.26264 + roughness * (-1.92021 + roughness));
        const NODES: usize = 32;
        let mut cosines: Vec<f32> = (0..=NODES)
            .map(|i| (i as f32 / NODES as f32).powi(2).max(1e-7))
            .collect();
        // Resolve the narrow grazing Gaussian peak at small fuzz roughness.
        let mut knot = (s * 0.25) as f32;
        while knot < 0.15 {
            if knot > 1e-7 {
                cosines.push(knot);
            }
            knot *= 1.8;
        }
        // Resolve the exact support boundary where the analytic sheen fit hits zero.
        if o < 0.0 {
            let arg = -o * s * (2.0 * PI64).sqrt();
            if arg > 0.0 && arg < 1.0 {
                let cutoff = m + s * (-2.0 * arg.ln()).sqrt();
                if cutoff > 1e-7 && cutoff < 1.0 {
                    cosines.push(cutoff as f32);
                }
            }
        }
        cosines.sort_unstable_by(f32::total_cmp);
        cosines.dedup();
        let mut fuzz = Self {
            color: Rgb::from_array(params.fuzz_color),
            weight: params.fuzz_weight,
            roughness,
            cosines: cosines.into_boxed_slice(),
            deficit: Box::default(),
            mean_deficit: 0.0,
        };
        let samples = fuzz_unit_samples();
        let inv_n = (samples.len() as f64).recip();
        let deficit: Box<[f32]> = fuzz
            .cosines
            .iter()
            .map(|&mu| {
                let e_o = fuzz.unit_energy(mu);
                if e_o <= 0.0 {
                    return 0.0;
                }
                let wo = Vec3::new((1.0 - mu * mu).sqrt(), 0.0, mu);
                let ltc_o = fuzz.ltc(wo);
                let mut sum = 0.0_f64;
                for &(rx, ry, rz) in samples {
                    let x = rx - ltc_o.b * rz;
                    let y = ry;
                    let z = ltc_o.a * rz;
                    let inv_len = (x * x + y * y + z * z).sqrt().recip();
                    let wi = ltc_o.x * (x * inv_len) as f32
                        + ltc_o.y * (y * inv_len) as f32
                        + Vec3::Z * (z * inv_len) as f32;
                    if wi.z <= 1e-7 {
                        sum += 1.0;
                        continue;
                    }
                    let g_o = e_o * ltc_o.pdf_over_cosine(wi);
                    if g_o > 0.0 {
                        let g_i = fuzz.unit_energy(wi.z) * fuzz.ltc(wi).pdf_over_cosine(wo);
                        if g_i < g_o {
                            sum += 1.0 - g_i / g_o;
                        }
                    }
                }
                (e_o * sum * inv_n).clamp(0.0, e_o) as f32
            })
            .collect();
        fuzz.deficit = deficit;
        // Normalize the exact bounded `deficit_at` function evaluated by
        // `eval_white` using 4-point Gauss-Legendre quadrature per interval.
        const GL_NODES: [f64; 4] = [
            -0.861_136_311_594_052_6,
            -0.339_981_043_584_856_26,
            0.339_981_043_584_856_26,
            0.861_136_311_594_052_6,
        ];
        const GL_WEIGHTS: [f64; 4] = [
            0.347_854_845_137_453_85,
            0.652_145_154_862_546_1,
            0.652_145_154_862_546_1,
            0.347_854_845_137_453_85,
        ];
        let mean_deficit = fuzz
            .cosines
            .windows(2)
            .map(|pair| {
                let [a, b] = [f64::from(pair[0]), f64::from(pair[1])];
                let mid = 0.5 * (a + b);
                let half = 0.5 * (b - a);
                let integral: f64 = GL_NODES
                    .iter()
                    .zip(GL_WEIGHTS)
                    .map(|(&x, w)| {
                        let mu = mid + half * x;
                        w * mu * fuzz.deficit_at(mu as f32)
                    })
                    .sum();
                (b - a) * integral
            })
            .sum::<f64>();
        fuzz.mean_deficit = mean_deficit;
        fuzz
    }

    // Zeltner et al. (2022) analytic sheen fit from MaterialX v1.39.4
    // (Apache-2.0). Use double precision for the narrow grazing lobes.
    pub fn unit_energy(&self, cosine: f32) -> f64 {
        let x = f64::from(cosine).clamp(0.0, 1.0);
        let r = self.roughness;
        let s = r * (0.0206607 + 1.58491 * r) / (0.0379424 + r * (1.32227 + r));
        let m = r * (-0.193854 + r * (-1.14885 + r * (1.7932 - 0.95943 * r * r))) / (0.046391 + r);
        let o =
            r * (0.000654023 + (-0.0207818 + 0.119681 * r) * r) / (1.26264 + r * (-1.92021 + r));
        let e = (-0.5 * ((x - m) / s).powi(2)).exp() / (s * (2.0 * PI64).sqrt()) + o;
        e.clamp(0.0, 1.0)
    }

    pub fn energy(&self, cosine: f32) -> f32 {
        positive_float(f64::from(self.weight) * self.unit_energy(cosine))
    }

    fn deficit_at(&self, cosine: f32) -> f64 {
        let energy = self.unit_energy(cosine);
        if energy <= 0.0 {
            return 0.0;
        }
        let mu = cosine.clamp(0.0, 1.0);
        let upper = self
            .cosines
            .partition_point(|&x| x < mu)
            .clamp(1, self.cosines.len() - 1);
        let lower = upper - 1;
        let t = ((mu - self.cosines[lower]) / (self.cosines[upper] - self.cosines[lower]))
            .clamp(0.0, 1.0);
        f64::from(self.deficit[lower] + (self.deficit[upper] - self.deficit[lower]) * t)
            .clamp(0.0, energy)
    }

    fn return_probability(&self, cosine: f32) -> f32 {
        if self.mean_deficit <= 0.0 {
            return 0.0;
        }
        let d = self.deficit_at(cosine);
        let e = self.unit_energy(cosine);
        if d > 0.0 && e > 0.0 {
            ((d / e) as f32).clamp(0.02, 0.8)
        } else {
            0.0
        }
    }

    pub fn eval_white(&self, wo: Vec3, wi: Vec3) -> f64 {
        if wo.z <= 0.0 || wi.z <= 0.0 {
            return 0.0;
        }
        let g = |a: Vec3, b: Vec3| self.unit_energy(a.z) * self.ltc(a).pdf_over_cosine(b);
        let single = g(wo, wi).min(g(wi, wo));
        let multiple = if self.mean_deficit > 0.0 {
            self.deficit_at(wo.z) * self.deficit_at(wi.z) / (PI64 * self.mean_deficit)
        } else {
            0.0
        };
        f64::from(self.weight) * (single + multiple)
    }

    pub fn pdf(&self, wo: Vec3, wi: Vec3) -> f32 {
        if wi.z <= 0.0 {
            return 0.0;
        }
        let p = self.return_probability(wo.z);
        (1.0 - p) * self.ltc(wo).pdf(wi) + p * (wi.z / PI)
    }

    pub fn sample(&self, wo: Vec3, u: f32, u_dir: [f32; 2]) -> Vec3 {
        if u < self.return_probability(wo.z) {
            cosine_sample(u_dir)
        } else {
            self.ltc(wo).sample(u_dir)
        }
    }

    pub fn probability(&self, energy: f32) -> f32 {
        let strength = energy * self.color.to_array().into_iter().fold(0.0, f32::max);
        if energy > 0.0 && self.color != Rgb::ZERO {
            strength.clamp(0.01, 0.95)
        } else {
            0.0
        }
    }

    pub fn ltc(&self, wo: Vec3) -> FuzzLtc {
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
