use std::f32::consts::{PI, TAU};

use physalis_math::{Rgb, Sampler, SobolSampler, Vec3};

use crate::microfacet::{Ggx, Interface, reflect};

// Integrate over visible normals rather than solid angle to resolve sharp GGX
// peaks and the reflection/transmission partition near a critical angle.
const COSINE_INTERVALS: usize = 128;
const QUADRATURE_COUNT: u32 = 4096;

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Albedo {
    pub reflection: f32,
    pub loss: f32,
}

#[derive(Clone, Debug)]
pub(crate) struct AlbedoTable {
    nodes: Box<[(f32, Albedo)]>,
    pub average_loss: f32,
    loss_cdf: Box<[f64]>,
}

impl AlbedoTable {
    pub fn new(ggx: Ggx, roughness: f32, eta: Option<f64>) -> Self {
        let mut cosines: Vec<_> = (0..=COSINE_INTERVALS)
            .map(|i| (i as f32 / COSINE_INTERVALS as f32).powi(2))
            .collect();
        let alpha = f64::from((roughness * roughness).max(1e-4));
        if eta.is_none() {
            // Resolve the conductor's grazing masking transition on the GGX
            // width scale, including when it falls between the regular nodes.
            let mut mu = alpha * 0.125;
            let growth = 2.0_f64.powf(1.0 / 8.0);
            while mu < 0.125 {
                cosines.push(mu as f32);
                mu *= growth;
            }
        }
        if let Some(eta) = eta.filter(|&eta| eta < 1.0) {
            let critical = (1.0 - eta * eta).sqrt();
            let width = alpha * eta;
            cosines.push(critical as f32);

            // Project the angular GGX width onto the cosine axis. At the
            // critical angle the magnitude of d(cos(theta))/d(theta) is eta.
            // Extend the grid into both tails with eight intervals per doubling.
            let mut offset = width * 0.125;
            let growth = 2.0_f64.powf(1.0 / 8.0);
            while offset < critical.max(1.0 - critical) {
                for mu in [critical - offset, critical + offset] {
                    let mu = mu as f32;
                    if (0.0..1.0).contains(&mu) {
                        cosines.push(mu);
                    }
                }
                offset *= growth;
            }
        }
        cosines.sort_unstable_by(f32::total_cmp);
        cosines.dedup();
        let samples: Vec<_> = (0..QUADRATURE_COUNT)
            .map(|i| SobolSampler::new([0, 0], i, 0x1492).next_2d())
            .collect();
        let nodes: Box<[_]> = cosines
            .into_iter()
            .map(|mu| (mu, integrate(ggx, mu.max(1e-7), eta, &samples)))
            .collect();

        // Exact cosine-weighted mean of the piecewise linear interpolant.
        let loss_cdf: Box<[_]> = std::iter::once(0.0)
            .chain(nodes.windows(2).scan(0.0, |sum, interval| {
                let [(a, left), (b, right)] = [interval[0], interval[1]];
                *sum += integrated_loss(a, left.loss, b, right.loss);
                Some(*sum)
            }))
            .collect();
        Self {
            average_loss: loss_cdf[nodes.len() - 1] as f32,
            nodes,
            loss_cdf,
        }
    }

    pub fn loss_pdf(&self, mu: f32) -> f32 {
        if self.average_loss > 0.0 {
            mu * self.at(mu).loss / (PI * self.average_loss)
        } else {
            mu / PI
        }
    }

    // Invert the projected loss CDF within the chosen linear table interval.
    pub fn sample_loss(&self, [u, v]: [f32; 2]) -> Vec3 {
        if self.average_loss == 0.0 {
            return crate::microfacet::cosine_sample([u, v]);
        }
        let mass = f64::from(u) * self.loss_cdf[self.nodes.len() - 1];
        let upper = self.loss_cdf.partition_point(|&cdf| cdf <= mass);
        let target = mass - self.loss_cdf[upper - 1];
        let (a, left) = self.nodes[upper - 1];
        let (b, right) = self.nodes[upper];
        let mut low = a;
        let mut high = b;
        for _ in 0..24 {
            let mid = low + 0.5 * (high - low);
            let loss = left.loss + (mid - a) / (b - a) * (right.loss - left.loss);
            if integrated_loss(a, left.loss, mid, loss) < target {
                low = mid;
            } else {
                high = mid;
            }
        }
        let mu = low + 0.5 * (high - low);
        let (sin, cos) = (TAU * v).sin_cos();
        let radius = (1.0 - mu * mu).sqrt();
        Vec3::new(radius * cos, radius * sin, mu)
    }

    pub fn cosines(&self) -> impl Iterator<Item = f32> + '_ {
        self.nodes.iter().map(|&(cosine, _)| cosine)
    }

    pub fn reflection_loss(&self, mu_o: f32, mu_i: f32) -> f32 {
        if self.average_loss > 0.0 {
            self.at(mu_o).loss * self.at(mu_i).loss / (PI * self.average_loss)
        } else {
            0.0
        }
    }

    pub fn at(&self, cosine: f32) -> Albedo {
        let index = self.nodes.partition_point(|(mu, _)| *mu < cosine);
        if index == 0 {
            return self.nodes[0].1;
        }
        let (b, right) = self.nodes[index.min(self.nodes.len() - 1)];
        let (a, left) = self.nodes[index.min(self.nodes.len() - 1) - 1];
        let t = ((cosine - a) / (b - a)).min(1.0);
        Albedo {
            reflection: left.reflection + t * (right.reflection - left.reflection),
            loss: left.loss + t * (right.loss - left.loss),
        }
    }
}

fn integrated_loss(a: f32, left: f32, b: f32, right: f32) -> f64 {
    let (a, left, b, right) = (
        f64::from(a),
        f64::from(left),
        f64::from(b),
        f64::from(right),
    );
    (b - a) * ((2.0 * a + b) * left + (a + 2.0 * b) * right) / 3.0
}

fn integrate(ggx: Ggx, mu: f32, eta: Option<f64>, samples: &[[f32; 2]]) -> Albedo {
    let wo = Vec3::new((1.0 - mu * mu).sqrt(), 0.0, mu);
    let mut reflection = 0.0_f64;
    let mut loss = 0.0_f64;
    for &u in samples {
        let h = ggx.sample_visible(wo, u);
        let wi = reflect(wo, h);
        let reflected = if wi.z > 0.0 {
            ggx.geometry_over_masking(wo, wi).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let (f, transmitted) = match eta {
            Some(eta) => {
                let interface = Interface::new(f64::from(wo.dot(h)), eta);
                let mut transmitted = 0.0;
                if interface.reflectance < 1.0 {
                    let wi = interface.refract(wo, h, eta);
                    if wi.z < 0.0 {
                        transmitted = ggx.geometry_over_masking(wo, wi).clamp(0.0, 1.0);
                    }
                }
                (interface.reflectance, transmitted)
            }
            None => (1.0, 0.0),
        };
        reflection += f64::from(f * reflected);
        loss += f64::from(f * (1.0 - reflected) + (1.0 - f) * (1.0 - transmitted));
    }
    let n = samples.len() as f64;
    Albedo {
        reflection: (reflection / n) as f32,
        loss: (loss / n) as f32,
    }
}

pub(crate) fn conductor_fresnel(f0: Rgb, tint: Rgb, cosine: f32) -> Rgb {
    let c = cosine.clamp(0.0, 1.0);
    let grazing = (1.0 - c).powi(5);
    let schlick = f0 + (Rgb::ONE - f0) * grazing;
    // Set the curve at cos(theta) = 1/7, preserving its two endpoints.
    let reference_grazing = (6.0_f32 / 7.0).powi(5);
    let reference = f0 + (Rgb::ONE - f0) * reference_grazing;
    let correction = c * (1.0 - c) * grazing / (6.0 / 49.0 * reference_grazing);
    (schlick - reference * (Rgb::ONE - tint) * correction).clamped_non_negative()
}

pub(crate) fn conductor_return(f0: Rgb, tint: Rgb, average_loss: f32) -> Rgb {
    let mut mean = Rgb::ZERO;
    for i in 0..128 {
        let mu = (i as f32 + 0.5) / 128.0;
        mean += conductor_fresnel(f0, tint, mu) * (2.0 * mu / 128.0);
    }
    // Kulla–Conty geometric series with the average microfacet Fresnel.
    let mean = Rgb::from_array(mean.to_array().map(|channel| channel.min(1.0)));
    mean * mean * (1.0 - average_loss) / (Rgb::ONE - mean * average_loss)
}

#[derive(Clone, Debug)]
pub(crate) struct DielectricEnergy {
    pub sides: [AlbedoTable; 2],
    pub cross_probability: [f32; 2],
}

impl DielectricEnergy {
    pub fn new(ggx: Ggx, roughness: f32, ior: f64) -> Self {
        let outside = AlbedoTable::new(ggx, roughness, Some(ior));
        let inside = AlbedoTable::new(ggx, roughness, Some(ior.recip()));
        // Balance exchange in projected optical measure (n² cos(theta) dω).
        // The shared budget is bounded by each side's missing single scatter.
        let budgets = [
            outside.average_loss,
            (ior * ior) as f32 * inside.average_loss,
        ];
        let escape = (0..128)
            .map(|i| {
                let mu = (i as f32 + 0.5) / 128.0;
                2.0 * mu * (1.0 - Interface::new(f64::from(mu), ior).reflectance) / 128.0
            })
            .sum::<f32>()
            .min(1.0);
        let exchange = budgets[0].min(budgets[1]) * escape;
        let cross_probability =
            budgets.map(|budget| if budget > 0.0 { exchange / budget } else { 0.0 });
        Self {
            sides: [outside, inside],
            cross_probability,
        }
    }
}

pub(crate) fn loss_shape(table: &AlbedoTable, cosine: f32) -> f32 {
    if table.average_loss > 0.0 {
        table.at(cosine).loss / (PI * table.average_loss)
    } else {
        0.0
    }
}
