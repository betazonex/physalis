use std::f64::consts::TAU;
use std::sync::OnceLock;

use physalis_math::{Rgb, Vec3};

use crate::energy::visible_disks;
use crate::microfacet::{Ggx, Interface, reflect};

const CENTERS: [f64; 4] = [1.6810e6, 1.7953e6, 2.2084e6, 2.2399e6];
const VARIANCES: [f64; 4] = [4.3278e9, 9.3046e9, 6.6121e9, 4.5282e9];

fn sensitivity_weights() -> &'static [[f64; 3]; 4] {
    static WEIGHTS: OnceLock<[[f64; 3]; 4]> = OnceLock::new();
    WEIGHTS.get_or_init(|| {
        // Belcour–Barla sensitivity fit, with MaterialX's XYZ to Rec.709 matrix.
        let amplitudes = [5.4856e-13, 4.4201e-13, 5.2481e-13, 9.7470e-14];
        let matrix = [
            [3.2406, -0.9689, 0.0557],
            [-1.5372, 1.8758, -0.2040],
            [-0.4986, 0.0415, 1.0570],
            [3.2406, -0.9689, 0.0557],
        ];
        let raw: [[f64; 3]; 4] = std::array::from_fn(|j| {
            matrix[j].map(|x| x * amplitudes[j] * (TAU * VARIANCES[j]).sqrt())
        });
        let white: [f64; 3] = std::array::from_fn(|c| raw.iter().map(|row| row[c]).sum());
        raw.map(|row| std::array::from_fn(|c| row[c] / white[c]))
    })
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Film {
    pub ior: f64,
    pub thickness: f64,
    pub weight: f32,
}

fn amplitudes(n0: f64, n1: f64, q0: f64, q1: f64) -> [f64; 2] {
    [
        (q0 - q1) / (q0 + q1),
        (n1 * n1 * q0 - n0 * n0 * q1) / (n1 * n1 * q0 + n0 * n0 * q1),
    ]
}

impl Film {
    pub fn airy(self, cosine: f64, n0: f64, substrate: [f64; 3]) -> Rgb {
        let cosine = cosine.clamp(0.0, 1.0);
        let n1 = self.ior;
        if self.thickness == 0.0 || n0 == n1 {
            return Rgb::from_array(
                substrate.map(|n2| Interface::new(cosine, n2 / n0).reflectance),
            );
        }
        let transverse = n0 * n0 * (1.0 - cosine * cosine);
        let q1_squared = n1 * n1 - transverse;
        if q1_squared <= 0.0 || cosine == 0.0 {
            return Rgb::ONE;
        }
        let q1 = q1_squared.sqrt();
        let first = amplitudes(n0, n1, n0 * cosine, q1);
        let mut dc = [0.0; 3];
        let mut coefficients = [[0.0; 2]; 3];
        let mut products = [[0.0; 2]; 3];
        for (c, n2) in substrate.into_iter().enumerate() {
            let q2_squared = n2 * n2 - transverse;
            if q2_squared <= 0.0 {
                dc[c] = 1.0;
                continue;
            }
            let second = amplitudes(n1, n2, q1, q2_squared.sqrt());
            for (p, (&r, s)) in first.iter().zip(second).enumerate() {
                let t = 1.0 - r * r;
                let g = -r * s;
                let series_dc = t * t * s * s / (1.0 - g * g).max(1e-30);
                dc[c] += (r * r + series_dc) * 0.5;
                coefficients[c][p] = series_dc - t;
                products[c][p] = g;
            }
        }

        let phase = TAU * 2.0 * q1 * self.thickness * 1e-6;
        let base = CENTERS.map(|x| (x * phase).cos());
        let mut previous = [1.0; 4];
        let mut current = base;
        let mut envelope = VARIANCES.map(|x| (-x * phase * phase).exp());
        let ratio = envelope.map(|x| x * x);
        let mut step = std::array::from_fn::<_, 4, _>(|j| ratio[j] * envelope[j]);
        let weights = sensitivity_weights();
        for _ in 0..256 {
            let mut sensitivity = [0.0; 3];
            for j in 0..4 {
                for (value, weight) in sensitivity.iter_mut().zip(weights[j]) {
                    *value += weight * current[j] * envelope[j];
                }
                let next = 2.0 * base[j] * current[j] - previous[j];
                previous[j] = current[j];
                current[j] = next;
                envelope[j] *= step[j];
                step[j] *= ratio[j];
            }
            let mut tail: f64 = 0.0;
            for c in 0..3 {
                let mut amplitude = 0.0;
                for p in 0..2 {
                    let g = products[c][p];
                    coefficients[c][p] *= g;
                    amplitude += coefficients[c][p];
                    tail =
                        tail.max(coefficients[c][p].abs() * g.abs() / (1.0 - g.abs()).max(1e-30));
                }
                dc[c] += amplitude * sensitivity[c];
            }
            if tail * envelope.into_iter().fold(0.0, f64::max) < 1e-9 {
                break;
            }
        }
        Rgb::from_array(dc.map(|x| x.clamp(0.0, 1.0) as f32))
    }
}

fn slab(f: f64, a: f64) -> (f64, f64) {
    if f >= 1.0 {
        return (1.0, 0.0);
    }
    let remaining = 1.0 - f;
    let through = remaining * remaining * a / (remaining * (1.0 + f) + f * f * (1.0 - a * a));
    (f + through * f * a, through)
}

pub(crate) fn sheet(cosine: f64, eta: f64, color: Rgb, film: Option<Rgb>) -> (Rgb, Rgb) {
    let interface = Interface::new(cosine, eta);
    let ct = interface.transmitted_cosine;
    let polarized = if eta == 1.0 {
        [0.0; 2]
    } else if ct == 0.0 {
        [1.0; 2]
    } else {
        amplitudes(1.0, eta, cosine, eta * ct).map(|r| r * r)
    };
    let f = film.map(Rgb::to_array);
    let pairs: [(f32, f32); 3] = std::array::from_fn(|c| {
        let channel = f64::from(color.to_array()[c]);
        let a = if channel == 1.0 {
            1.0
        } else if ct == 0.0 {
            0.0
        } else {
            channel.powf(ct.recip())
        };
        if let Some(f) = f {
            let (r, t) = slab(f64::from(f[c]), a);
            (r as f32, t as f32)
        } else {
            let (rs, ts) = slab(polarized[0], a);
            let (rp, tp) = slab(polarized[1], a);
            ((0.5 * (rs + rp)) as f32, (0.5 * (ts + tp)) as f32)
        }
    });
    (
        Rgb::from_array(pairs.map(|(r, _)| r)),
        Rgb::from_array(pairs.map(|(_, t)| t)),
    )
}

pub(crate) fn unit(color: Rgb) -> Rgb {
    Rgb::from_array(color.to_array().map(|x| x.clamp(0.0, 1.0)))
}

pub(crate) fn minimum(a: Rgb, b: Rgb) -> Rgb {
    let b = b.to_array();
    Rgb::from_array(std::array::from_fn(|c| a.to_array()[c].min(b[c])))
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Directional {
    pub single: Rgb,
    pub loss: Rgb,
}

impl Directional {
    fn lerp(self, other: Self, t: f32) -> Self {
        Self {
            single: self.single + (other.single - self.single) * t,
            loss: self.loss + (other.loss - self.loss) * t,
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct DirectionalTable {
    cosines: Vec<f32>,
    nodes: Vec<Directional>,
    azimuths: usize,
    pub mean_loss: Rgb,
}

impl DirectionalTable {
    pub fn new(ggx: Ggx, critical: Option<f64>, fresnel: impl Fn(f64) -> Rgb) -> Self {
        // The angle lookup amortizes the Airy Fourier transform across all VNDF rows.
        const FRESNEL_INTERVALS: usize = 2048;
        const ELEVATIONS: usize = 48;
        const SAMPLES: usize = 1024;
        let lookup: Vec<_> = (0..=FRESNEL_INTERVALS)
            .map(|i| fresnel(i as f64 / FRESNEL_INTERVALS as f64))
            .collect();
        let azimuths = if ggx.is_anisotropic() { 9 } else { 1 };
        let mut cosines: Vec<_> = (0..=ELEVATIONS)
            .map(|i| (i as f32 / ELEVATIONS as f32).powi(2).max(1e-7))
            .collect();
        let mut grazing = ggx.narrow_alpha() * 0.125;
        while grazing < 0.1 {
            cosines.push(grazing);
            grazing *= 1.65;
        }
        if let Some(mu) = critical {
            cosines.push(mu as f32);
        }
        cosines.sort_by(f32::total_cmp);
        cosines.dedup();
        let mut nodes = Vec::with_capacity(cosines.len() * azimuths);
        for &mu in &cosines {
            for j in 0..azimuths {
                let phi = std::f32::consts::FRAC_PI_2 * j as f32 / (azimuths - 1).max(1) as f32;
                let (sin, cos) = phi.sin_cos();
                let radius = (1.0 - mu * mu).sqrt();
                let wo = Vec3::new(radius * cos, radius * sin, mu);
                let sampler = ggx.visible_sampler(wo);
                let masking = ggx.outgoing_masking(wo);
                let mut row = Directional::default();
                for disk in &visible_disks()[..SAMPLES] {
                    let half = sampler.sample_disk(disk);
                    let wi = reflect(wo, half);
                    let position = wo.dot(half).clamp(0.0, 1.0) * FRESNEL_INTERVALS as f32;
                    let index = (position as usize).min(FRESNEL_INTERVALS - 1);
                    let f = lookup[index]
                        + (lookup[index + 1] - lookup[index]) * (position - index as f32);
                    let g = if wi.z > 0.0 { masking.ratio(wi) } else { 0.0 };
                    row.single += f * g;
                    row.loss += f * (1.0 - g);
                }
                row.single /= SAMPLES as f32;
                row.loss /= SAMPLES as f32;
                nodes.push(row);
            }
        }
        let mut mean_loss = Rgb::ZERO;
        for (i, pair) in cosines.windows(2).enumerate() {
            let interval = pair[1] * pair[1] - pair[0] * pair[0];
            for j in 0..azimuths {
                let azimuth_weight = if azimuths == 1 {
                    1.0
                } else if j == 0 || j == azimuths - 1 {
                    0.5 / (azimuths - 1) as f32
                } else {
                    1.0 / (azimuths - 1) as f32
                };
                mean_loss += (nodes[i * azimuths + j].loss + nodes[(i + 1) * azimuths + j].loss)
                    * (0.5 * interval * azimuth_weight);
            }
        }
        Self {
            cosines,
            nodes,
            azimuths,
            mean_loss,
        }
    }

    pub fn at(&self, w: Vec3) -> Directional {
        let mu = w.z.abs();
        let upper = self
            .cosines
            .partition_point(|&x| x < mu)
            .clamp(1, self.cosines.len() - 1);
        let lower = upper - 1;
        let t = ((mu - self.cosines[lower]) / (self.cosines[upper] - self.cosines[lower]))
            .clamp(0.0, 1.0);
        if self.azimuths == 1 {
            return self.nodes[lower].lerp(self.nodes[upper], t);
        }
        let phi = w.y.abs().atan2(w.x.abs()) / std::f32::consts::FRAC_PI_2;
        let position = phi * (self.azimuths - 1) as f32;
        let j = (position as usize).min(self.azimuths - 2);
        let row = |i: usize| {
            let offset = i * self.azimuths + j;
            self.nodes[offset].lerp(self.nodes[offset + 1], position - j as f32)
        };
        row(lower).lerp(row(upper), t)
    }
}

/// Local interface response for thin-walled or film-covered materials.
#[derive(Clone, Debug)]
pub(crate) struct ThinOptics {
    pub film: Option<Film>,
    ambient: f64,
    coat_weight: f32,
    substrate_ior: f64,
    pub thin_walled: bool,
    pub transmission_weight: f32,
    pub dielectric_weight: f32,
    pub transmission_color: Rgb,
    pub subsurface: Rgb,
    pub forward: f32,
    pub transmission_ggx: Ggx,
    pub reflection_continuous: f32,
    pub transmission_continuous: f32,
    pub dielectric: [Option<DirectionalTable>; 2],
    pub metal: Option<DirectionalTable>,
    pub sheet_transmission: Option<DirectionalTable>,
}

impl ThinOptics {
    pub fn new(params: &crate::OpenPbrParams, roughness: f32, ior: [f64; 2]) -> Option<Self> {
        let film =
            (params.thin_film_weight > 0.0 && params.thin_film_thickness > 0.0).then_some(Film {
                ior: f64::from(params.thin_film_ior),
                thickness: f64::from(params.thin_film_thickness),
                weight: params.thin_film_weight,
            });
        if film.is_none() && !params.geometry_thin_walled {
            return None;
        }
        let [eta, substrate_ior] = ior;
        let anisotropy = params.specular_roughness_anisotropy;
        let reciprocal_eta = eta.min(eta.recip());
        let scale = (3.4 * (1.0 - reciprocal_eta) * (1.0 - 0.5 * reciprocal_eta).powi(2)) as f32;
        let sheet = params.geometry_thin_walled;
        let continuous = |scale: f32| {
            let aspect = 1.0 - anisotropy;
            let stretch = (2.0 / (1.0 + aspect * aspect)).sqrt();
            let threshold = crate::layers::DELTA_ROUGHNESS.powi(2) * scale * stretch;
            let alpha = roughness * roughness * scale * stretch;
            ((alpha - threshold) / (1e-4 - threshold)).clamp(0.0_f32, 1.0_f32)
        };
        let subsurface = if sheet {
            Rgb::from_array(params.subsurface_color)
                * ((1.0 - params.base_metalness)
                    * (1.0 - params.transmission_weight)
                    * params.subsurface_weight)
        } else {
            Rgb::ZERO
        };
        let smooth = roughness <= crate::layers::DELTA_ROUGHNESS;
        Some(Self {
            film,
            ambient: f64::from(params.coat_ior),
            substrate_ior,
            coat_weight: params.coat_weight,
            thin_walled: sheet,
            transmission_weight: params.transmission_weight,
            dielectric_weight: 1.0 - params.base_metalness,
            transmission_color: Rgb::from_array(params.transmission_color),
            subsurface,
            forward: (1.0 + params.subsurface_scatter_anisotropy) * 0.5,
            transmission_ggx: Ggx::new(roughness * scale.sqrt(), anisotropy),
            reflection_continuous: if sheet {
                continuous(1.0)
            } else {
                f32::from(!smooth)
            },
            transmission_continuous: if sheet {
                continuous(scale)
            } else {
                f32::from(!smooth && eta != 1.0)
            },
            dielectric: [None, None],
            metal: None,
            sheet_transmission: None,
        })
    }

    pub fn dielectric_fresnel(&self, cos: f64, eta: f64, inside: bool) -> Rgb {
        let f = Interface::new(cos, eta).reflectance;
        let bare = Rgb::from_array([f; 3]);
        let Some(film) = self.film else { return bare };
        if f == 1.0 {
            return bare;
        }
        // The legacy reflective lobe folds coat coverage into its effective
        // IOR. The film needs the absolute substrate index at both interfaces.
        let base = self.substrate_ior;
        let evaluate = |ambient| {
            if inside {
                film.airy(cos, base, [ambient; 3])
            } else {
                let cosine = Interface::new(cos, ambient).transmitted_cosine;
                film.airy(cosine, ambient, [base; 3])
            }
        };
        let uncovered = evaluate(1.0);
        let covered = if self.coat_weight > 0.0 && self.ambient != 1.0 {
            uncovered + (evaluate(self.ambient) - uncovered) * self.coat_weight
        } else {
            uncovered
        };
        unit(bare + (covered - bare) * film.weight)
    }

    pub fn metal_fresnel(&self, cos: f32, f0: Rgb, tint: Rgb) -> Rgb {
        use crate::energy::conductor_fresnel;
        let bare = conductor_fresnel(f0, tint, cos);
        let Some(film) = self.film else { return bare };
        let substrate = f0.to_array().map(|f| {
            let root = f64::from(f).clamp(0.0, 0.999_999).sqrt();
            (1.0 + root) / (1.0 - root)
        });
        let evaluate = |ambient| {
            let cosine = Interface::new(f64::from(cos), ambient).transmitted_cosine;
            film.airy(cosine, ambient, substrate.map(|ior| ior * ambient))
        };
        let uncovered = evaluate(1.0);
        let airy = if self.coat_weight > 0.0 && self.ambient != 1.0 {
            uncovered + (evaluate(self.ambient) - uncovered) * self.coat_weight
        } else {
            uncovered
        };
        let schlick = (1.0 - cos.clamp(0.0, 1.0)).powi(5);
        let untinted = (f0 + (Rgb::ONE - f0) * schlick).to_array();
        let bare_channels = bare.to_array();
        let tint = Rgb::from_array(std::array::from_fn(|c| {
            if untinted[c] > 0.0 {
                (bare_channels[c] / untinted[c]).clamp(0.0, 1.0)
            } else {
                1.0
            }
        }));
        unit(bare + (airy * tint - bare) * film.weight)
    }

    pub fn coefficients(&self, cos: f64, eta: f64, inside: bool) -> (Rgb, Rgb) {
        let f = self.dielectric_fresnel(cos, eta, inside);
        if self.thin_walled && self.transmission_weight != 0.0 {
            let (r, t) = sheet(cos, eta, self.transmission_color, self.film.map(|_| f));
            (f + (r - f) * self.transmission_weight, t)
        } else {
            (f, Rgb::ONE - f)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spectral_reference(film: Film, cosine: f64, exterior: f64, substrate: [f64; 3]) -> Rgb {
        // Integrate exact complex-amplitude Airy intensities over the fitted
        // wavenumber sensor curves. Each Gaussian spans ten standard deviations
        // on either side of its center, with no Fourier expansion.
        let steps = if cosine < 0.01 && film.thickness >= 0.9 {
            262_144
        } else {
            4096
        };
        let transverse = exterior * exterior * (1.0 - cosine * cosine);
        let q0 = exterior * cosine;
        let q1 = (film.ior * film.ior - transverse).sqrt();
        let rgb = std::array::from_fn(|c| {
            let n2 = substrate[c];
            let q2 = (n2 * n2 - transverse).sqrt();
            if !q1.is_finite() || !q2.is_finite() {
                return 1.0;
            }
            let r = amplitudes(exterior, film.ior, q0, q1);
            let s = amplitudes(film.ior, n2, q1, q2);
            let mut value = 0.0;
            for (j, weight) in sensitivity_weights().iter().enumerate() {
                let mut sum = 0.0;
                let mut normalization = 0.0;
                for i in 0..steps {
                    let z = 20.0 * (f64::from(i) + 0.5) / f64::from(steps) - 10.0;
                    // exp(-v * phase²) corresponds to a spectral variance of 2v.
                    let wave = CENTERS[j] + (2.0 * VARIANCES[j]).sqrt() * z;
                    let phase = (TAU * 2.0 * q1 * film.thickness * 1e-6 * wave).cos();
                    let intensity = (0..2)
                        .map(|p| {
                            let mix = 2.0 * r[p] * s[p] * phase;
                            (r[p] * r[p] + s[p] * s[p] + mix) / (1.0 + (r[p] * s[p]).powi(2) + mix)
                        })
                        .sum::<f64>()
                        * 0.5;
                    let gaussian = (-0.5 * z * z).exp();
                    sum += intensity * gaussian;
                    normalization += gaussian;
                }
                value += weight[c] * sum / normalization;
            }
            value.clamp(0.0, 1.0) as f32
        });
        Rgb::from_array(rgb)
    }

    #[test]
    fn airy_matches_spectral_quadrature() {
        let mut maximum = 0.0_f32;
        let mut worst = (0.0, 0.0, 0.0, 0.0, [0.0; 3]);
        let mut cases = 0;
        for exterior in [1.0, 1.6] {
            for ior in [1.15, 1.4, 2.2] {
                for thickness in [0.0125, 0.12, 0.38, 0.9, 3.0] {
                    let film = Film {
                        ior,
                        thickness,
                        weight: 1.0,
                    };
                    for cosine in [0.005, 0.15, 0.43, 0.71, 0.9, 1.0] {
                        for substrate in [[1.0; 3], [1.52; 3], [2.1; 3], [30.0, 6.0, 1.2]] {
                            let exact = spectral_reference(film, cosine, exterior, substrate);
                            let actual = film.airy(cosine, exterior, substrate);
                            for (a, b) in actual.to_array().into_iter().zip(exact.to_array()) {
                                if (a - b).abs() > maximum {
                                    maximum = (a - b).abs();
                                    worst = (exterior, ior, thickness, cosine, substrate);
                                }
                            }
                            cases += 1;
                        }
                    }
                }
            }
        }
        println!("Airy quadrature: {cases} configurations, max RGB error {maximum:.9}");
        assert!(maximum < 3e-5, "{maximum} at {worst:?}");
    }
}
