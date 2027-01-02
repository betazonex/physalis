use std::f32::consts::{FRAC_PI_2, PI, TAU as TAU32};
use std::f64::consts::TAU;
use std::sync::OnceLock;

use physalis_math::{DVec3, Rgb, Vec3};

use crate::energy::visible_disks;
use crate::layers::Fuzz;
use crate::microfacet::{Ggx, Interface, cosine_sample};
use crate::surface::{positive_float, positive_product, scale_color};

const CENTERS: [f64; 4] = [1.6810e6, 1.7953e6, 2.2084e6, 2.2399e6];
const VARIANCES: [f64; 4] = [4.3278e9, 9.3046e9, 6.6121e9, 4.5282e9];

fn sensitivity_weights() -> &'static [[f64; 3]; 4] {
    static WEIGHTS: OnceLock<[[f64; 3]; 4]> = OnceLock::new();
    WEIGHTS.get_or_init(|| {
        // Gaussian XYZ spectral sensitivity fit from Belcour–Barla / MaterialX
        // 1.39.4 (mx_eval_sensitivity in mx_microfacet_specular.glsl:295-305,
        // evaluated in CIE RGB illuminant E there), transformed here into
        // linear Rec.709 primaries and normalized to a white illuminant.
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
}

fn amplitudes(n0: f64, n1: f64, q0: f64, q1: f64) -> [f64; 2] {
    [
        (q0 - q1) / (q0 + q1),
        (n1 * n1 * q0 - n0 * n0 * q1) / (n1 * n1 * q0 + n0 * n0 * q1),
    ]
}

impl Film {
    #[cfg(test)]
    pub fn airy(self, cosine: f64, n0: f64, substrate: [f64; 3]) -> Rgb {
        let cosine = cosine.clamp(0.0, 1.0);
        let transverse = n0 * n0 * (1.0 - cosine) * (1.0 + cosine);
        self.airy_transverse(transverse, n0, substrate)
    }

    pub fn airy_transverse(self, transverse: f64, n0: f64, substrate: [f64; 3]) -> Rgb {
        let transverse = transverse.max(0.0);
        let q0_squared = n0 * n0 - transverse;
        if q0_squared <= 0.0 {
            return Rgb::ONE;
        }
        let q0 = q0_squared.sqrt();
        let n1 = self.ior;
        if self.thickness == 0.0 || n0 == n1 {
            return Rgb::from_array(substrate.map(|n2| {
                let q2_squared = n2 * n2 - transverse;
                if q2_squared <= 0.0 {
                    1.0
                } else {
                    crate::microfacet::dielectric_fresnel(q0 / n0, q2_squared.sqrt() / n2, n0, n2)
                }
            }));
        }
        let q1_squared = n1 * n1 - transverse;
        if q1_squared <= 0.0 {
            return Rgb::ONE;
        }
        let q1 = q1_squared.sqrt();
        let first = amplitudes(n0, n1, q0, q1);
        let mut dc = [0.0; 3];
        let mut coefficients = [[0.0; 2]; 3];
        let mut products = [[0.0; 2]; 3];
        let mut interfaces = [None; 3];
        for (c, n2) in substrate.into_iter().enumerate() {
            let q2_squared = n2 * n2 - transverse;
            if q2_squared <= 0.0 {
                dc[c] = 1.0;
                continue;
            }
            let second = amplitudes(n1, n2, q1, q2_squared.sqrt());
            interfaces[c] = Some(second);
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
        let max_g = products
            .into_iter()
            .flatten()
            .fold(0.0_f64, |acc, g| acc.max(g.abs()));
        if max_g > 0.9 && max_g.powi(256) * (-VARIANCES[0] * (256.0 * phase).powi(2)).exp() > 1e-6 {
            return Self::spectral(phase, first, interfaces);
        }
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
                return Rgb::from_array(dc.map(|x| x.clamp(0.0, 1.0) as f32));
            }
        }
        Self::spectral(phase, first, interfaces)
    }

    fn spectral(phase: f64, first: [f64; 2], interfaces: [Option<[f64; 2]>; 3]) -> Rgb {
        // On the slow-converging branch the Gaussian band covers little phase.
        // Integrate the exact intensity in Gaussian coordinates. The squared
        // terms avoid subtracting nearly equal intensities at a resonance.
        const STEPS: usize = 96;
        static GAUSS: OnceLock<[f64; STEPS]> = OnceLock::new();
        let gauss = GAUSS.get_or_init(|| {
            let mut raw = [0.0; STEPS];
            let mut norm = 0.0;
            for (i, slot) in raw.iter_mut().enumerate() {
                let z = (i as f64 + 0.5) * (18.0 / STEPS as f64) - 9.0;
                let g = (-0.5 * z * z).exp();
                *slot = g;
                norm += g;
            }
            raw.map(|g| g / norm)
        });
        let eval_interface = |second: Option<[f64; 2]>, sin: f64, cos: f64| -> f64 {
            second.map_or(1.0, |s| {
                let mut total = 0.0;
                for p in 0..2 {
                    let r = first[p];
                    let sp = s[p];
                    let product = r * sp;
                    let (difference, interference) = if product < 0.0 {
                        (r + sp, -4.0 * product * sin * sin)
                    } else {
                        (r - sp, 4.0 * product * cos * cos)
                    };
                    total += (difference * difference + interference)
                        / ((1.0 - product.abs()).powi(2) + interference);
                }
                total * 0.5
            })
        };
        let uniform = interfaces[0] == interfaces[1] && interfaces[1] == interfaces[2];
        let mut rgb = [0.0; 3];
        for (j, weights) in sensitivity_weights().iter().enumerate() {
            let sigma = (2.0 * VARIANCES[j]).sqrt();
            let step_wave = sigma * (18.0 / STEPS as f64);
            let start_wave = CENTERS[j] + sigma * (0.5 * (18.0 / STEPS as f64) - 9.0);
            let (mut sin, mut cos) = (0.5 * phase * start_wave).sin_cos();
            let (ds, dc) = (0.5 * phase * step_wave).sin_cos();
            if uniform {
                let mut sum = 0.0;
                for &g in gauss {
                    sum += g * eval_interface(interfaces[0], sin, cos);
                    let next_sin = sin * dc + cos * ds;
                    cos = cos * dc - sin * ds;
                    sin = next_sin;
                }
                for c in 0..3 {
                    rgb[c] += weights[c] * sum;
                }
            } else {
                let mut sum = [0.0; 3];
                for &g in gauss {
                    for (value, second) in sum.iter_mut().zip(interfaces) {
                        *value += g * eval_interface(second, sin, cos);
                    }
                    let next_sin = sin * dc + cos * ds;
                    cos = cos * dc - sin * ds;
                    sin = next_sin;
                }
                for c in 0..3 {
                    rgb[c] += weights[c] * sum[c];
                }
            }
        }
        Rgb::from_array(rgb.map(|x| x.clamp(0.0, 1.0) as f32))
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

fn scalar_loss(loss: Rgb) -> f32 {
    let [r, g, b] = loss.to_array();
    (r + g + b) / 3.0
}

#[inline]
pub(crate) fn precise_abs_z(w: Vec3) -> f64 {
    let d = w.as_dvec3();
    let r2 = d.x * d.x + d.y * d.y;
    let zd = d.z.abs();
    let norm = (r2 + zd * zd).sqrt();
    if norm > 0.0 {
        (zd / norm).min(1.0)
    } else {
        0.0
    }
}

fn integrated_segment(a: f64, left: f32, b: f64, right: f32) -> f64 {
    let (left, right) = (f64::from(left), f64::from(right));
    (b - a) * ((2.0 * a + b) * left + (a + 2.0 * b) * right) / 3.0
}

// Bracket a critical cosine so that `(1 - lo) * (1 + lo)` and
// `(1 - hi) * (1 + hi)` strictly straddle the TIR threshold in `f64` even at
// small cosines where 1 ULP of `mu_c` is finer than 1 ULP of `1 - mu_c`.
fn critical_bracket_pair(mu_c: f64) -> (f64, f64) {
    let t = |mu: f64| (1.0 - mu) * (1.0 + mu);
    let t_c = t(mu_c);
    let t_lo = t_c.next_down().next_down().next_down().next_down().max(0.0);
    let t_hi = t_c.next_up().next_up().next_up().next_up().min(1.0);
    let mut lo = (1.0 - t_hi).max(0.0).sqrt().min(mu_c.next_down());
    while lo > 1e-7 && t(lo) <= t_hi {
        lo = lo.next_down();
    }
    let lo = lo.max(1e-7);
    let mut hi = (1.0 - t_lo).max(0.0).sqrt().max(mu_c.next_up());
    while hi < 1.0 && t(hi) >= t_lo {
        hi = hi.next_up();
    }
    let hi = hi.min(1.0);
    (lo, hi)
}

pub(crate) fn critical_brackets_f64(mut critical: Vec<f64>) -> Vec<(f64, f64, f64)> {
    critical.retain(|&mu| mu > 1e-7 && mu < 1.0);
    critical.sort_unstable_by(f64::total_cmp);
    critical.dedup_by(|a, b| (*b - *a).abs() <= 1e-15);
    critical
        .into_iter()
        .map(|mu_c| {
            let (lo, hi) = critical_bracket_pair(mu_c);
            (mu_c, lo, hi)
        })
        .collect()
}

pub(crate) fn critical_brackets(mut critical: Vec<f64>) -> Vec<(f64, f32, f32)> {
    critical.retain(|&mu| (mu as f32) > 1e-7 && (mu as f32) < 1.0);
    critical.sort_unstable_by(f64::total_cmp);
    critical.dedup_by(|a, b| *a as f32 == *b as f32);
    critical
        .into_iter()
        .map(|mu_c| {
            let mu_f = mu_c as f32;
            let lo = if f64::from(mu_f) <= mu_c {
                mu_f
            } else {
                mu_f.next_down()
            }
            .max(1e-7);
            let hi = lo.next_up().min(1.0);
            (mu_c, lo, hi)
        })
        .collect()
}

#[derive(Clone, Debug)]
pub(crate) struct DirectionalTable {
    cosines: Vec<f64>,
    nodes: Vec<Directional>,
    azimuths: Vec<f32>,
    pub mean_loss: Rgb,
    row_loss: Vec<f32>,
    row_cdfs: Vec<f64>,
    cosine_cdf: Vec<f64>,
    fuzz_deficit: Vec<Rgb>,
    pub mean_fuzz_deficit: Rgb,
}

#[derive(Clone, Debug)]
pub(crate) struct CosineLookup {
    segments: Vec<(f64, f64, Vec<Rgb>)>,
}

impl CosineLookup {
    pub fn build(
        mut critical: Vec<f64>,
        total_intervals: usize,
        eval: impl Fn(f64) -> Rgb,
    ) -> Self {
        critical.retain(|&mu| mu > 1e-7 && mu < 1.0);
        critical.sort_unstable_by(f64::total_cmp);
        critical.dedup_by(|a, b| (*b - *a).abs() <= 1e-15);
        let mut boundaries: Vec<(f64, f64)> = Vec::with_capacity(critical.len() + 2);
        boundaries.push((0.0, 0.0));
        for mu_c in critical {
            let (lo, hi) = critical_bracket_pair(mu_c);
            if let Some(prev) = boundaries.last_mut()
                && lo <= prev.1
            {
                prev.1 = prev.1.max(hi);
            } else {
                boundaries.push((lo, hi));
            }
        }
        boundaries.push((1.0, 1.0));
        let segments = boundaries
            .windows(2)
            .map(|ends| {
                let (lo_cut, lo_edge) = ends[0];
                let (hi_edge, _) = ends[1];
                let intervals =
                    (((hi_edge - lo_cut) * total_intervals as f64).ceil() as usize).max(16);
                let samples = (0..=intervals)
                    .map(|i| {
                        let t = i as f64 / intervals as f64;
                        let u = if lo_cut == 0.0 { t } else { t * t };
                        let x = if i == 0 && lo_cut != 0.0 {
                            lo_edge
                        } else if i == intervals && hi_edge != 1.0 {
                            hi_edge
                        } else {
                            (lo_cut + (hi_edge - lo_cut) * u).clamp(lo_edge, hi_edge)
                        };
                        eval(x)
                    })
                    .collect::<Vec<_>>();
                let span = (hi_edge - lo_cut).max(f64::MIN_POSITIVE);
                (lo_cut, span.recip(), samples)
            })
            .collect();
        Self { segments }
    }

    #[inline]
    pub fn eval(&self, cosine: f64) -> Rgb {
        let (lo, inverse_width, samples) = if self.segments.len() == 1 {
            &self.segments[0]
        } else {
            let segment = self
                .segments
                .partition_point(|&(lo, _, _)| lo < cosine)
                .saturating_sub(1);
            &self.segments[segment]
        };
        let t = ((cosine - lo) * inverse_width).clamp(0.0, 1.0);
        let t = if *lo == 0.0 { t } else { t.sqrt() };
        let position = t * (samples.len() - 1) as f64;
        let index = (position as usize).min(samples.len() - 2);
        let frac = (position - index as f64) as f32;
        samples[index] + (samples[index + 1] - samples[index]) * frac
    }
}

impl DirectionalTable {
    fn grid(ggx: Ggx, critical: &[f64], fine_critical: bool) -> (Vec<f64>, Vec<f32>, usize) {
        const ELEVATIONS: usize = 48;
        const SAMPLES: usize = 1024;
        let mut crit: Vec<f64> = critical
            .iter()
            .copied()
            .filter(|&mu| mu > 1e-7 && mu < 1.0)
            .collect();
        crit.sort_unstable_by(f64::total_cmp);
        crit.dedup_by(|a, b| (*b - *a).abs() <= 1e-15);
        let quadrant = std::f32::consts::FRAC_PI_2;
        let aspect = ggx.narrow_alpha() / ggx.wide_alpha();
        let azimuths: Vec<_> = if !ggx.is_anisotropic() {
            vec![0.0]
        } else if aspect >= 0.2 {
            (0..=8).map(|i| quadrant * i as f32 / 8.0).collect()
        } else {
            // The projected width grows from the narrow alpha at the bitangent
            // to the wide alpha away from it. Resolve that change on its own scale.
            let span = (quadrant / aspect).asinh();
            (0..=20)
                .map(|i| match i {
                    0 => 0.0,
                    20 => quadrant,
                    _ => quadrant - aspect * (span * (20 - i) as f32 / 20.0).sinh(),
                })
                .collect()
        };
        let mut cosines: Vec<f64> = (0..=ELEVATIONS)
            .map(|i| (i as f64 / ELEVATIONS as f64).powi(2).max(1e-7))
            .collect();
        let mut grazing = f64::from(ggx.narrow_alpha()) * 0.125;
        while grazing < 0.1 {
            cosines.push(grazing);
            grazing *= 1.65;
        }
        let has_critical = !crit.is_empty();
        let growth = if ggx.is_anisotropic() { 2.0_f64 } else { 1.35 };
        let alpha = f64::from(ggx.narrow_alpha());
        for &mu_c in &crit {
            let (lo, hi) = critical_bracket_pair(mu_c);
            let width = alpha * (1.0 - lo * lo).max(0.0).sqrt();
            let cap = (1.0 - mu_c).max(0.0);
            let min_offset = if cap < 1e-4 {
                (0.125 * alpha * alpha).min(0.125 * cap).max(1e-12)
            } else {
                (0.5 * alpha * alpha).max(1e-11)
            };
            // Bracket both sides of the critical cosine with adjacent f64
            // knots so table lookup never interpolates across the discontinuity.
            cosines.push(lo);
            cosines.push(hi);
            let mut offset = if fine_critical {
                1e-7_f64.min(min_offset)
            } else {
                (width * 0.125).max(min_offset)
            };
            let step = if fine_critical { 1.8_f64 } else { growth };
            while offset < 0.06 {
                cosines.extend([(lo - offset).max(1e-7), (hi + offset).min(1.0)]);
                offset *= step;
            }
        }
        cosines.sort_unstable_by(f64::total_cmp);
        cosines.dedup();
        // Spend the integration budget on angular resolution as the lobe
        // narrows. Use a nested Sobol prefix for each quadrature size.
        let disk_count = if aspect < 0.02 {
            SAMPLES / 4
        } else if ggx.is_anisotropic() {
            SAMPLES / 2
        } else if has_critical {
            2 * SAMPLES
        } else {
            SAMPLES
        };
        (cosines, azimuths, disk_count)
    }

    fn refine_fringe_cosines(cosines: &mut Vec<f64>, ggx: Ggx, lookups: &[&CosineLookup]) {
        // Refine intervals where coherent Airy fringes survive GGX convolution
        // so off-grid substrate screening tracks the pointwise specular lobe.
        let min_alpha = f64::from(ggx.narrow_alpha());
        if min_alpha >= 0.08 {
            return;
        }
        let tol = if ggx.is_anisotropic() { 0.006 } else { 0.003 };
        let max_extra = if ggx.is_anisotropic() { 96 } else { 192 };
        let mut added = 0usize;
        for _ in 0..8 {
            if added >= max_extra {
                break;
            }
            let mut inserts = Vec::new();
            for pair in cosines.windows(2) {
                let [a, b] = [pair[0], pair[1]];
                let span = b - a;
                if span <= 1e-4 {
                    continue;
                }
                let mid = 0.5 * (a + b);
                let sin = (1.0 - mid * mid).max(0.0).sqrt();
                let ggx_width = min_alpha * sin;
                if span <= ggx_width * 0.5 {
                    continue;
                }
                let mut max_err = 0.0_f32;
                for lookup in lookups {
                    let fa = lookup.eval(a).to_array();
                    let fb = lookup.eval(b).to_array();
                    for &frac in &[0.25_f64, 0.5, 0.75] {
                        let fm = lookup.eval(a + frac * span).to_array();
                        let frac32 = frac as f32;
                        for c in 0..3 {
                            let chord = fa[c] + (fb[c] - fa[c]) * frac32;
                            max_err = max_err.max((fm[c] - chord).abs());
                        }
                    }
                }
                let eff_tol = tol * (1.0 + (ggx_width / span).powi(2)) as f32;
                if max_err > eff_tol {
                    inserts.push(mid);
                    added += 1;
                    if added >= max_extra {
                        break;
                    }
                }
            }
            if inserts.is_empty() {
                break;
            }
            cosines.extend(inserts);
            cosines.sort_unstable_by(f64::total_cmp);
            cosines.dedup();
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new(
        ggx: Ggx,
        critical: Vec<f64>,
        eta: Option<f64>,
        fuzz: Option<&Fuzz>,
        multiscatter: bool,
        fine_critical: bool,
        lanes: usize,
        fresnel: impl Fn(f64) -> Rgb,
    ) -> Self {
        // The angle lookup amortizes the Airy Fourier transform across all VNDF rows.
        const FRESNEL_INTERVALS: usize = 1536;
        let (mut cosines, azimuths, disk_count) = Self::grid(ggx, &critical, fine_critical);
        let lookup = CosineLookup::build(critical, FRESNEL_INTERVALS, fresnel);
        Self::refine_fringe_cosines(&mut cosines, ggx, &[&lookup]);
        let columns = azimuths.len();
        let mut nodes = Vec::with_capacity(cosines.len() * columns);
        let mut fuzz_single = if fuzz.is_some() {
            Vec::with_capacity(cosines.len() * columns)
        } else {
            Vec::new()
        };
        let axes: Vec<_> = azimuths.iter().map(|phi| phi.sin_cos()).collect();
        let survival_lut = fuzz.map(|f| {
            std::array::from_fn::<f32, 257, _>(|i| {
                let t = i as f32 / 256.0;
                1.0 - f.energy(t * t)
            })
        });
        let disks = &visible_disks()[..disk_count];
        let eval_slice = |slice: &[f64]| -> (Vec<Directional>, Vec<Rgb>) {
            let mut local_nodes = Vec::with_capacity(slice.len() * columns);
            let mut local_fuzz = if fuzz.is_some() {
                Vec::with_capacity(slice.len() * columns)
            } else {
                Vec::new()
            };
            for &mu in slice {
                let radius = (1.0 - mu * mu).max(0.0).sqrt();
                let s_o = fuzz.map_or(1.0, |f| 1.0 - f.energy(mu as f32));
                for &(sin, cos) in &axes {
                    let wo_d = DVec3::new(radius * f64::from(cos), radius * f64::from(sin), mu);
                    let wo = wo_d.as_vec3();
                    let sampler = ggx.visible_sampler(wo);
                    let masking = ggx.outgoing_masking(wo);
                    let mut row = Directional::default();
                    let mut row_fuzz = Rgb::ZERO;
                    for disk in disks {
                        let (half, cosine) = sampler.sample_disk_with_cosine(disk, wo_d);
                        let dot = wo.dot(half);
                        let wi = 2.0 * dot * half - wo;
                        let f = lookup.eval(cosine);
                        let g = if wi.z > 0.0 { masking.ratio(wi) } else { 0.0 };
                        row.single += f * g;
                        row.loss += f * (1.0 - g);
                        if let Some(lut) = &survival_lut
                            && g > 0.0
                        {
                            let x = wi.z.min(1.0).sqrt() * 256.0;
                            let idx = (x as usize).min(255);
                            let s_i = lut[idx] + (lut[idx + 1] - lut[idx]) * (x - idx as f32);
                            if s_i < s_o {
                                row_fuzz += f * (g * (s_o - s_i));
                            }
                        }
                        if let Some(eta) = eta {
                            let interface = Interface::new(cosine, eta);
                            if interface.transmitted_cosine > 0.0 {
                                let through = interface.refract(wo, half, eta);
                                let g = if through.z < 0.0 {
                                    masking.ratio(through)
                                } else {
                                    0.0
                                };
                                row.loss += (Rgb::ONE - f) * (1.0 - g);
                            }
                        }
                    }
                    row.single /= disk_count as f32;
                    row.loss /= disk_count as f32;
                    local_nodes.push(row);
                    if fuzz.is_some() {
                        local_fuzz.push(row_fuzz / disk_count as f32);
                    }
                }
            }
            (local_nodes, local_fuzz)
        };
        if lanes > 1 && cosines.len() >= 16 {
            let chunk = cosines.len().div_ceil(lanes);
            let eval_ref = &eval_slice;
            let parts: Vec<_> = std::thread::scope(|scope| {
                let handles: Vec<_> = cosines
                    .chunks(chunk)
                    .map(|slice| scope.spawn(move || eval_ref(slice)))
                    .collect();
                handles.into_iter().map(|h| h.join().unwrap()).collect()
            });
            for (local_nodes, local_fuzz) in parts {
                nodes.extend(local_nodes);
                fuzz_single.extend(local_fuzz);
            }
        } else {
            let (local_nodes, local_fuzz) = eval_slice(&cosines);
            nodes = local_nodes;
            fuzz_single = local_fuzz;
        }
        let mut table = Self {
            cosines,
            nodes,
            azimuths,
            mean_loss: Rgb::ZERO,
            row_loss: Vec::new(),
            row_cdfs: Vec::new(),
            cosine_cdf: Vec::new(),
            fuzz_deficit: Vec::new(),
            mean_fuzz_deficit: Rgb::ZERO,
        };
        table.rebuild_loss_tables();
        if let Some(fuzz) = fuzz {
            table.build_fuzz_deficit(fuzz, multiscatter, &fuzz_single);
        }
        table
    }

    /// Builds two reflection tables sharing the same GGX distribution and VNDF
    /// samples, avoiding duplicate microfacet sampling on mixed thin sheets.
    pub fn new_pair(
        ggx: Ggx,
        critical_a: Vec<f64>,
        critical_b: Vec<f64>,
        lanes: usize,
        fresnel_a: impl Fn(f64) -> Rgb,
        fresnel_b: impl Fn(f64) -> Rgb,
    ) -> (Self, Self) {
        const FRESNEL_INTERVALS: usize = 1536;
        let mut critical = critical_a.clone();
        critical.extend(critical_b.iter().copied());
        let (mut cosines, azimuths, disk_count) = Self::grid(ggx, &critical, false);
        let lookup_a = CosineLookup::build(critical_a, FRESNEL_INTERVALS, fresnel_a);
        let lookup_b = CosineLookup::build(critical_b, FRESNEL_INTERVALS, fresnel_b);
        Self::refine_fringe_cosines(&mut cosines, ggx, &[&lookup_a, &lookup_b]);
        let columns = azimuths.len();
        let axes: Vec<_> = azimuths.iter().map(|phi| phi.sin_cos()).collect();
        let disks = &visible_disks()[..disk_count];
        let eval_slice = |slice: &[f64]| -> (Vec<Directional>, Vec<Directional>) {
            let mut local_a = Vec::with_capacity(slice.len() * columns);
            let mut local_b = Vec::with_capacity(slice.len() * columns);
            for &mu in slice {
                let radius = (1.0 - mu * mu).max(0.0).sqrt();
                for &(sin, cos) in &axes {
                    let wo_d = DVec3::new(radius * f64::from(cos), radius * f64::from(sin), mu);
                    let wo = wo_d.as_vec3();
                    let sampler = ggx.visible_sampler(wo);
                    let masking = ggx.outgoing_masking(wo);
                    let mut row_a = Directional::default();
                    let mut row_b = Directional::default();
                    for disk in disks {
                        let (half, cosine) = sampler.sample_disk_with_cosine(disk, wo_d);
                        let dot = wo.dot(half);
                        let wi = 2.0 * dot * half - wo;
                        let fa = lookup_a.eval(cosine);
                        let fb = lookup_b.eval(cosine);
                        let g = if wi.z > 0.0 { masking.ratio(wi) } else { 0.0 };
                        row_a.single += fa * g;
                        row_a.loss += fa * (1.0 - g);
                        row_b.single += fb * g;
                        row_b.loss += fb * (1.0 - g);
                    }
                    let inv = (disk_count as f32).recip();
                    row_a.single *= inv;
                    row_a.loss *= inv;
                    row_b.single *= inv;
                    row_b.loss *= inv;
                    local_a.push(row_a);
                    local_b.push(row_b);
                }
            }
            (local_a, local_b)
        };
        let (nodes_a, nodes_b) = if lanes > 1 && cosines.len() >= 16 {
            let chunk = cosines.len().div_ceil(lanes);
            let eval_ref = &eval_slice;
            let parts: Vec<_> = std::thread::scope(|scope| {
                let handles: Vec<_> = cosines
                    .chunks(chunk)
                    .map(|slice| scope.spawn(move || eval_ref(slice)))
                    .collect();
                handles.into_iter().map(|h| h.join().unwrap()).collect()
            });
            let mut na = Vec::with_capacity(cosines.len() * columns);
            let mut nb = Vec::with_capacity(cosines.len() * columns);
            for (la, lb) in parts {
                na.extend(la);
                nb.extend(lb);
            }
            (na, nb)
        } else {
            eval_slice(&cosines)
        };
        let mut table_a = Self {
            cosines: cosines.clone(),
            nodes: nodes_a,
            azimuths: azimuths.clone(),
            mean_loss: Rgb::ZERO,
            row_loss: Vec::new(),
            row_cdfs: Vec::new(),
            cosine_cdf: Vec::new(),
            fuzz_deficit: Vec::new(),
            mean_fuzz_deficit: Rgb::ZERO,
        };
        let mut table_b = Self {
            cosines,
            nodes: nodes_b,
            azimuths,
            mean_loss: Rgb::ZERO,
            row_loss: Vec::new(),
            row_cdfs: Vec::new(),
            cosine_cdf: Vec::new(),
            fuzz_deficit: Vec::new(),
            mean_fuzz_deficit: Rgb::ZERO,
        };
        table_a.rebuild_loss_tables();
        table_b.rebuild_loss_tables();
        (table_a, table_b)
    }

    fn rebuild_loss_tables(&mut self) {
        let columns = self.azimuths.len();
        let quadrant = FRAC_PI_2;
        let mut mean_loss = Rgb::ZERO;
        for (i, pair) in self.cosines.windows(2).enumerate() {
            let [a, b] = [pair[0], pair[1]];
            for j in 0..columns {
                let azimuth_weight = if columns == 1 {
                    1.0
                } else {
                    f64::from(
                        self.azimuths[(j + 1).min(columns - 1)]
                            - self.azimuths[j.saturating_sub(1)],
                    ) / (2.0 * f64::from(quadrant))
                };
                let scale = (b - a) * azimuth_weight / 3.0;
                mean_loss += self.nodes[i * columns + j].loss * (((2.0 * a + b) * scale) as f32)
                    + self.nodes[(i + 1) * columns + j].loss * (((a + 2.0 * b) * scale) as f32);
            }
        }
        let mut row_loss = Vec::with_capacity(self.cosines.len());
        let mut row_cdfs = if columns > 1 {
            Vec::with_capacity(self.cosines.len() * columns)
        } else {
            Vec::new()
        };
        for i in 0..self.cosines.len() {
            if columns == 1 {
                row_loss.push(scalar_loss(self.nodes[i].loss));
            } else {
                let offset = i * columns;
                let mut sum = 0.0_f64;
                row_cdfs.push(0.0);
                for j in 0..columns - 1 {
                    let a = scalar_loss(self.nodes[offset + j].loss);
                    let b = scalar_loss(self.nodes[offset + j + 1].loss);
                    sum +=
                        0.5 * f64::from(self.azimuths[j + 1] - self.azimuths[j]) * f64::from(a + b);
                    row_cdfs.push(sum);
                }
                row_loss.push((sum / f64::from(quadrant)) as f32);
            }
        }
        let mut cosine_cdf = Vec::with_capacity(self.cosines.len());
        let mut total = 0.0_f64;
        cosine_cdf.push(0.0);
        for (i, pair) in self.cosines.windows(2).enumerate() {
            total += integrated_segment(pair[0], row_loss[i], pair[1], row_loss[i + 1]);
            cosine_cdf.push(total);
        }
        self.mean_loss = mean_loss;
        self.row_loss = row_loss;
        self.row_cdfs = row_cdfs;
        self.cosine_cdf = cosine_cdf;
    }

    fn recompute_mean_fuzz_deficit(&mut self) {
        let columns = self.azimuths.len();
        let quadrant = FRAC_PI_2;
        let mut mean_fuzz_deficit = Rgb::ZERO;
        for (i, pair) in self.cosines.windows(2).enumerate() {
            let [a, b] = [pair[0], pair[1]];
            for j in 0..columns {
                let azimuth_weight = if columns == 1 {
                    1.0
                } else {
                    f64::from(
                        self.azimuths[(j + 1).min(columns - 1)]
                            - self.azimuths[j.saturating_sub(1)],
                    ) / (2.0 * f64::from(quadrant))
                };
                let scale = (b - a) * azimuth_weight / 3.0;
                mean_fuzz_deficit += self.fuzz_deficit[i * columns + j]
                    * (((2.0 * a + b) * scale) as f32)
                    + self.fuzz_deficit[(i + 1) * columns + j] * (((a + 2.0 * b) * scale) as f32);
            }
        }
        self.mean_fuzz_deficit = mean_fuzz_deficit;
    }

    fn build_fuzz_deficit(&mut self, fuzz: &Fuzz, multiscatter: bool, fuzz_single: &[Rgb]) {
        self.fuzz_deficit = fuzz_single
            .iter()
            .map(|&v| v.clamped_non_negative())
            .collect();
        if multiscatter {
            self.add_multiscatter_fuzz_deficit(fuzz, Rgb::ONE);
        } else {
            self.recompute_mean_fuzz_deficit();
        }
    }

    pub fn add_multiscatter_fuzz_deficit(&mut self, fuzz: &Fuzz, scale: Rgb) {
        if self.fuzz_deficit.is_empty() || self.mean_loss == Rgb::ZERO || scale == Rgb::ZERO {
            return;
        }
        let columns = self.azimuths.len();
        let quadrant = FRAC_PI_2;
        let survivals: Vec<f32> = self
            .cosines
            .iter()
            .map(|&mu| 1.0 - fuzz.energy(mu as f32))
            .collect();
        let row_mean_loss: Vec<Rgb> = (0..self.cosines.len())
            .map(|i| {
                let offset = i * columns;
                if columns == 1 {
                    return self.nodes[offset].loss;
                }
                let mut sum = Rgb::ZERO;
                for j in 0..columns - 1 {
                    let width = (self.azimuths[j + 1] - self.azimuths[j]) / (2.0 * quadrant);
                    sum += (self.nodes[offset + j].loss + self.nodes[offset + j + 1].loss) * width;
                }
                sum
            })
            .collect();
        let mean_loss = self.mean_loss.to_array();
        for (i, &s_o) in survivals.iter().enumerate() {
            let mut integral = [0.0_f64; 3];
            for (k, pair) in self.cosines.windows(2).enumerate() {
                let [a, b] = [pair[0], pair[1]];
                let dl = (s_o - s_o.min(survivals[k])).max(0.0);
                let dr = (s_o - s_o.min(survivals[k + 1])).max(0.0);
                let left = row_mean_loss[k].to_array();
                let right = row_mean_loss[k + 1].to_array();
                for c in 0..3 {
                    integral[c] += integrated_segment(a, dl * left[c], b, dr * right[c]);
                }
            }
            let ms_factor = Rgb::from_array(std::array::from_fn(|c| {
                if mean_loss[c] > 0.0 {
                    (integral[c] / f64::from(mean_loss[c])).clamp(0.0, 1.0) as f32
                } else {
                    0.0
                }
            })) * scale;
            let offset = i * columns;
            for j in 0..columns {
                let multiple = self.nodes[offset + j].loss * ms_factor;
                self.fuzz_deficit[offset + j] =
                    (self.fuzz_deficit[offset + j] + multiple).clamped_non_negative();
            }
        }
        self.recompute_mean_fuzz_deficit();
    }

    pub fn fuzz_deficit_at(&self, w: Vec3) -> Rgb {
        if self.fuzz_deficit.is_empty() {
            return Rgb::ZERO;
        }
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
            return self.fuzz_deficit[lower]
                + (self.fuzz_deficit[upper] - self.fuzz_deficit[lower]) * t;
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
            self.fuzz_deficit[offset]
                + (self.fuzz_deficit[offset + 1] - self.fuzz_deficit[offset]) * fraction
        };
        let a = row(lower);
        let b = row(upper);
        a + (b - a) * t
    }

    /// Replaces each node's stored loss with the unabsorbed residual after
    /// guarded single-scattering transmission and rebuilds the loss CDFs.
    #[allow(clippy::too_many_arguments)]
    pub fn restore_sheet_residual(
        &mut self,
        ggx: Ggx,
        optics_eval: impl Fn(f64) -> Rgb,
        continuous: f32,
        available_fn: impl Fn(f64, f32) -> Rgb,
        survival_fn: impl Fn(f64) -> Rgb,
        critical: Vec<f64>,
        lanes: usize,
    ) {
        let columns = self.azimuths.len();
        let mut available_grid = Vec::with_capacity(self.nodes.len());
        let mut smooth_t_grid = Vec::with_capacity(self.nodes.len());
        let mut scale_grid = Vec::with_capacity(self.nodes.len());
        let mut needs_guard_pass = false;

        for (i, &mu) in self.cosines.iter().enumerate() {
            let smooth_t = if continuous < 1.0 {
                optics_eval(mu)
            } else {
                Rgb::ZERO
            };
            for (j, &phi) in self.azimuths.iter().enumerate() {
                let avail = available_fn(mu, phi);
                let node = self.nodes[i * columns + j];
                let through = node.single * continuous + smooth_t * (1.0 - continuous);
                let scale = Rgb::from_array(std::array::from_fn(|c| {
                    let s = (avail.to_array()[c] / through.to_array()[c].max(f32::MIN_POSITIVE))
                        .min(1.0);
                    if s < 1.0 {
                        needs_guard_pass = true;
                    }
                    s
                }));
                available_grid.push(avail);
                smooth_t_grid.push(smooth_t);
                scale_grid.push(scale);
            }
        }

        let guarded_single: Vec<Rgb> = if needs_guard_pass && continuous > 0.0 {
            let cosines_ref = &self.cosines;
            let azimuths_ref = &self.azimuths;
            let scale_grid_ref = &scale_grid;
            let scale_at = |w: Vec3| -> Rgb {
                let mu = precise_abs_z(w);
                let upper = cosines_ref
                    .partition_point(|&x| x < mu)
                    .clamp(1, cosines_ref.len() - 1);
                let lower = upper - 1;
                let t = ((mu - cosines_ref[lower]) / (cosines_ref[upper] - cosines_ref[lower]))
                    .clamp(0.0, 1.0) as f32;
                if columns == 1 {
                    return scale_grid_ref[lower]
                        + (scale_grid_ref[upper] - scale_grid_ref[lower]) * t;
                }
                let phi = w.y.abs().atan2(w.x.abs());
                let j = azimuths_ref
                    .partition_point(|&x| x < phi)
                    .clamp(1, columns - 1)
                    - 1;
                let fraction = ((phi - azimuths_ref[j]) / (azimuths_ref[j + 1] - azimuths_ref[j]))
                    .clamp(0.0, 1.0);
                let row = |idx: usize| {
                    let offset = idx * columns + j;
                    scale_grid_ref[offset]
                        + (scale_grid_ref[offset + 1] - scale_grid_ref[offset]) * fraction
                };
                let a = row(lower);
                let b = row(upper);
                a + (b - a) * t
            };

            const FRESNEL_INTERVALS: usize = 1536;
            let lookup = CosineLookup::build(critical, FRESNEL_INTERVALS, optics_eval);

            let aspect = ggx.narrow_alpha() / ggx.wide_alpha();
            let disk_count = if aspect < 0.02 {
                256
            } else if aspect < 0.2 {
                384
            } else {
                512
            };
            let disks = &visible_disks()[..disk_count];
            let axes: Vec<_> = self.azimuths.iter().map(|phi| phi.sin_cos()).collect();
            let inv_disks = (disk_count as f32).recip();
            let eval_rows = |start: usize, slice: &[f64]| -> Vec<Rgb> {
                let mut local = Vec::with_capacity(slice.len() * columns);
                for (offset, &mu) in slice.iter().enumerate() {
                    let i = start + offset;
                    let radius = (1.0 - mu * mu).max(0.0).sqrt();
                    for (j, &(sin, cos)) in axes.iter().enumerate() {
                        let wo_d = DVec3::new(radius * f64::from(cos), radius * f64::from(sin), mu);
                        let wo = wo_d.as_vec3();
                        let scale_wo = scale_grid_ref[i * columns + j];
                        let sampler = ggx.visible_sampler(wo);
                        let masking = ggx.outgoing_masking(wo);
                        let mut sum = Rgb::ZERO;
                        for disk in disks {
                            let (half, cosine) = sampler.sample_disk_with_cosine(disk, wo_d);
                            let dot = wo.dot(half);
                            let wi = 2.0 * dot * half - wo;
                            if wi.z <= 0.0 {
                                continue;
                            }
                            let g = masking.ratio(wi);
                            if g <= 0.0 {
                                continue;
                            }
                            let f = lookup.eval(cosine);
                            sum += f * (g * minimum(scale_wo, scale_at(wi)));
                        }
                        local.push(sum * inv_disks);
                    }
                }
                local
            };
            if lanes > 1 && self.cosines.len() >= 16 {
                let chunk = self.cosines.len().div_ceil(lanes);
                let eval_ref = &eval_rows;
                std::thread::scope(|scope| {
                    let handles: Vec<_> = self
                        .cosines
                        .chunks(chunk)
                        .enumerate()
                        .map(|(block, slice)| {
                            let start = block * chunk;
                            scope.spawn(move || eval_ref(start, slice))
                        })
                        .collect();
                    handles
                        .into_iter()
                        .flat_map(|h| h.join().unwrap())
                        .collect()
                })
            } else {
                eval_rows(0, &self.cosines)
            }
        } else {
            self.nodes.iter().map(|n| n.single).collect()
        };

        for (i, &mu) in self.cosines.iter().enumerate() {
            let survival = survival_fn(mu);
            for j in 0..columns {
                let idx = i * columns + j;
                let budget = available_grid[idx] * survival;
                let actual_single = guarded_single[idx] * continuous
                    + smooth_t_grid[idx] * scale_grid[idx] * (1.0 - continuous);
                self.nodes[idx].loss = (budget - actual_single).clamped_non_negative();
            }
        }
        self.rebuild_loss_tables();
    }

    pub fn cosines(&self) -> &[f64] {
        &self.cosines
    }

    pub fn is_anisotropic(&self) -> bool {
        self.azimuths.len() > 1
    }

    pub fn reflection_moments<const N: usize>(
        &self,
        cross_scatter: Rgb,
        multiscatter: bool,
    ) -> Vec<(f64, [Rgb; N])> {
        let columns = self.azimuths.len();
        let kept = Rgb::ONE - cross_scatter;
        let albedo = |d: Directional| {
            unit(
                d.single
                    + if multiscatter {
                        d.loss * kept
                    } else {
                        Rgb::ZERO
                    },
            )
        };
        self.cosines
            .iter()
            .enumerate()
            .map(|(i, &cosine)| {
                let offset = i * columns;
                let mut moments = [Rgb::ZERO; N];
                if columns == 1 {
                    moments[0] = albedo(self.nodes[offset]);
                    return (cosine, moments);
                }
                for j in 0..columns - 1 {
                    let left = self.azimuths[j];
                    let right = self.azimuths[j + 1];
                    let center = left.midpoint(right);
                    let radius = 0.5 * (right - left);
                    let ar = albedo(self.nodes[offset + j]);
                    let br = albedo(self.nodes[offset + j + 1]);
                    let mean = (ar + br) * 0.5;
                    let difference = (br - ar) * 0.5;
                    moments[0] += mean * (2.0 * radius / FRAC_PI_2);
                    for (n, moment) in moments.iter_mut().enumerate().skip(1) {
                        let frequency = 2.0 * n as f32;
                        let (sine, cos) = (frequency * center).sin_cos();
                        let x = frequency * radius;
                        let (sinc, first_moment) = if x < 0.1 {
                            let x2 = x * x;
                            (1.0 - x2 / 6.0, x * (1.0 / 3.0 - x2 / 30.0))
                        } else {
                            let (sin, cos) = x.sin_cos();
                            (sin / x, (sin - x * cos) / (x * x))
                        };
                        *moment += (mean * (cos * sinc) - difference * (sine * first_moment))
                            * (2.0 * radius / FRAC_PI_2);
                    }
                }
                (cosine, moments)
            })
            .collect()
    }

    pub fn loss_pdf(&self, wi: Vec3) -> f32 {
        let mu = wi.z.abs();
        let mean = *self.cosine_cdf.last().unwrap_or(&0.0) as f32;
        if mean > 0.0 {
            mu * scalar_loss(self.at(wi).loss) / (PI * mean)
        } else {
            mu / PI
        }
    }

    pub fn sample_loss(&self, [u, v]: [f32; 2]) -> Vec3 {
        let total = *self.cosine_cdf.last().unwrap_or(&0.0);
        if total <= 0.0 {
            return cosine_sample([u, v]);
        }
        let mass = (f64::from(u) * total).min(total.next_down());
        let upper = self
            .cosine_cdf
            .partition_point(|&cdf| cdf <= mass)
            .clamp(1, self.cosine_cdf.len() - 1);
        let lower = upper - 1;
        let target = mass - self.cosine_cdf[lower];
        let a = self.cosines[lower];
        let b = self.cosines[upper];
        let left = self.row_loss[lower];
        let right = self.row_loss[upper];
        let mut low = a;
        let mut high = b;
        for _ in 0..24 {
            let mid = low + 0.5 * (high - low);
            let loss = left + ((mid - a) / (b - a)) as f32 * (right - left);
            if integrated_segment(a, left, mid, loss) < target {
                low = mid;
            } else {
                high = mid;
            }
        }
        let mu = (low + 0.5 * (high - low)).clamp(self.cosines[0], 1.0);
        let columns = self.azimuths.len();
        if columns == 1 {
            let (sin, cos) = (TAU32 * v).sin_cos();
            let radius = (1.0 - mu * mu).max(0.0).sqrt();
            return DVec3::new(radius * f64::from(cos), radius * f64::from(sin), mu).as_vec3();
        }
        let t = ((mu - a) / (b - a)).clamp(0.0, 1.0) as f32;
        let sectors = f64::from(v) * 4.0;
        let quadrant = (sectors as usize).min(3);
        let l = f64::from((1.0 - t) * left);
        let r = f64::from(t * right);
        let frac = sectors.fract();
        let phi = if l + r > 0.0 {
            let chosen = frac * (l + r);
            if chosen < l {
                self.sample_row(lower, chosen / l)
            } else {
                self.sample_row(upper, (chosen - l) / r)
            }
        } else {
            frac as f32 * FRAC_PI_2
        };
        let (sin, cos) = phi.sin_cos();
        let radius = (1.0 - mu * mu).max(0.0).sqrt();
        let x = radius * f64::from(cos);
        let y = radius * f64::from(sin);
        DVec3::new(
            if quadrant & 1 == 0 { x } else { -x },
            if quadrant & 2 == 0 { y } else { -y },
            mu,
        )
        .as_vec3()
    }

    fn sample_row(&self, row: usize, u: f64) -> f32 {
        let columns = self.azimuths.len();
        let offset = row * columns;
        let cdf = &self.row_cdfs[offset..offset + columns];
        let total = cdf[columns - 1];
        if total <= 0.0 {
            return (u as f32) * FRAC_PI_2;
        }
        let mass = (u * total).min(total.next_down());
        let upper = cdf
            .partition_point(|&cut| cut <= mass)
            .clamp(1, columns - 1);
        let lower = upper - 1;
        let a = f64::from(scalar_loss(self.nodes[offset + lower].loss));
        let b = f64::from(scalar_loss(self.nodes[offset + upper].loss));
        let span = cdf[upper] - cdf[lower];
        let fraction = if span > 0.0 {
            ((mass - cdf[lower]) / span).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let height = (a * a + fraction * (b * b - a * a)).max(0.0).sqrt();
        let t = if a + height > 0.0 {
            fraction * (a + b) / (a + height)
        } else {
            0.0
        };
        self.azimuths[lower] + t as f32 * (self.azimuths[upper] - self.azimuths[lower])
    }

    pub fn at_polar(&self, mu: f64, phi: f32) -> Directional {
        let upper = self
            .cosines
            .partition_point(|&x| x < mu)
            .clamp(1, self.cosines.len() - 1);
        let lower = upper - 1;
        let t = ((mu - self.cosines[lower]) / (self.cosines[upper] - self.cosines[lower]))
            .clamp(0.0, 1.0) as f32;
        let columns = self.azimuths.len();
        if columns == 1 {
            return self.nodes[lower].lerp(self.nodes[upper], t);
        }
        let j = self
            .azimuths
            .partition_point(|&x| x < phi)
            .clamp(1, columns - 1)
            - 1;
        let fraction =
            ((phi - self.azimuths[j]) / (self.azimuths[j + 1] - self.azimuths[j])).clamp(0.0, 1.0);
        let row = |i: usize| {
            let offset = i * columns + j;
            self.nodes[offset].lerp(self.nodes[offset + 1], fraction)
        };
        row(lower).lerp(row(upper), t)
    }

    pub fn at(&self, w: Vec3) -> Directional {
        let phi = if self.azimuths.len() > 1 {
            w.y.abs().atan2(w.x.abs())
        } else {
            0.0
        };
        self.at_polar(precise_abs_z(w), phi)
    }
}

/// Local interface response for thin-walled or film-covered materials.
#[derive(Clone, Debug)]
pub(crate) struct ThinOptics {
    pub film: Option<Film>,
    ambient: f64,
    coat_weight: f32,
    substrate_ior: f64,
    pub opaque_ior: f64,
    pub thin_walled: bool,
    pub transmission_weight: f32,
    pub dielectric_weight: f32,
    pub transmission_color: Rgb,
    pub subsurface: Rgb,
    pub subsurface_color: Rgb,
    pub subsurface_reflect: f32,
    pub subsurface_transmit: f32,
    pub transmission_ggx: Ggx,
    pub reflection_continuous: f32,
    pub transmission_continuous: f32,
    pub dielectric: [Option<DirectionalTable>; 2],
    pub opaque_dielectric: Option<DirectionalTable>,
    pub metal: Option<DirectionalTable>,
    pub cross_scatter: [Rgb; 2],
    pub sheet_transmission: Option<DirectionalTable>,
}

impl ThinOptics {
    pub fn new(
        params: &crate::OpenPbrParams,
        roughness: f32,
        opaque_ior: f64,
        substrate_ior: f64,
    ) -> Option<Self> {
        let ambient = f64::from(params.coat_ior);
        let film_ior = f64::from(params.thin_film_ior);
        // Bypass the thin-film path only when it is mathematically identical
        // to the bare air-relative interface: no active conductor lobe (which
        // uses Airy Fresnel rather than bare Schlick), no refracting coat
        // (which shifts the incident medium and angle), and no transmissive
        // thin sheet (whose bare path averages polarizations after the slab
        // geometric series rather than before it).
        let metal_active = params.base_metalness > 0.0 && params.specular_weight > 0.0;
        let coat_refracts = params.coat_weight > 0.0 && ambient != 1.0;
        let sheet_transmits = params.geometry_thin_walled && params.transmission_weight > 0.0;
        let inactive = !metal_active
            && !coat_refracts
            && !sheet_transmits
            && (film_ior == 1.0 || film_ior == substrate_ior);
        let film = (params.thin_film_weight > 0.0 && params.thin_film_thickness > 0.0 && !inactive)
            .then_some(Film {
                ior: film_ior,
                thickness: f64::from(params.thin_film_thickness),
            });
        if film.is_none() && !params.geometry_thin_walled {
            return None;
        }
        // An active thin film explicitly models ambient/coat optics on top of
        // the absolute substrate index, so both opaque and transmissive paths
        // use the absolute substrate IOR. Unfilmed thin sheets use `opaque_ior`
        // for the opaque branch and `substrate_ior` for the sheet branch.
        let opaque_ior = if film.is_some() {
            substrate_ior
        } else {
            opaque_ior
        };
        let eta = substrate_ior;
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
            let weight = positive_product(
                positive_product(
                    1.0 - params.base_metalness,
                    1.0 - params.transmission_weight,
                ),
                params.subsurface_weight,
            );
            scale_color(Rgb::from_array(params.subsurface_color), weight)
        } else {
            Rgb::ZERO
        };
        let smooth = roughness <= crate::layers::DELTA_ROUGHNESS;
        let g = f64::from(params.subsurface_scatter_anisotropy);
        let reflect_f64 = ((1.0 - g) * 0.5).clamp(0.0, 1.0);
        let transmit_f64 = ((1.0 + g) * 0.5).clamp(0.0, 1.0);
        let subsurface_reflect = positive_float(reflect_f64);
        let subsurface_transmit = positive_float(transmit_f64);
        Some(Self {
            film,
            ambient,
            substrate_ior,
            opaque_ior,
            coat_weight: params.coat_weight,
            thin_walled: sheet,
            transmission_weight: params.transmission_weight,
            dielectric_weight: 1.0 - params.base_metalness,
            transmission_color: Rgb::from_array(params.transmission_color),
            subsurface,
            subsurface_color: Rgb::from_array(params.subsurface_color),
            subsurface_reflect,
            subsurface_transmit,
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
            opaque_dielectric: None,
            metal: None,
            cross_scatter: [Rgb::ZERO; 2],
            sheet_transmission: None,
        })
    }

    pub fn critical_cosines(&self, eta: f64, inside: bool) -> Vec<f64> {
        let mut critical: Vec<_> = Interface::critical_cosine(eta).into_iter().collect();
        if let Some(film) = self.film {
            let incident = if inside { self.substrate_ior } else { 1.0 };
            let substrate = if inside { 1.0 } else { self.substrate_ior };
            critical.extend(
                [film.ior, substrate]
                    .into_iter()
                    .filter_map(|ior| Interface::critical_cosine(ior / incident)),
            );
            if self.coat_weight > 0.0 {
                critical.extend(Interface::critical_cosine(self.ambient / incident));
            }
        }
        critical
    }

    pub fn survival_cone_min(&self, eta: f64, inside: bool) -> f64 {
        let n_inc = if inside { self.substrate_ior } else { 1.0 };
        let mut ratio = eta.min(1.0);
        if let Some(film) = self.film {
            let n_cut = if inside {
                let max_exit = if self.coat_weight <= 0.0 {
                    1.0
                } else if self.coat_weight >= 1.0 {
                    self.ambient
                } else {
                    1.0_f64.max(self.ambient)
                };
                film.ior.min(max_exit)
            } else {
                let mut n_cut = film.ior.min(self.substrate_ior);
                if self.coat_weight >= 1.0 {
                    n_cut = n_cut.min(self.ambient);
                }
                n_cut
            };
            ratio = ratio.min(n_cut / n_inc);
        }
        if ratio < 1.0 {
            (1.0 - ratio * ratio).max(0.0).sqrt()
        } else {
            0.0
        }
    }

    pub fn dielectric_fresnel(&self, cos: f64, eta: f64, inside: bool) -> Rgb {
        let cos = cos.clamp(0.0, 1.0);
        let f = Interface::new(cos, eta).reflectance;
        let bare = Rgb::from_array([f; 3]);
        let Some(film) = self.film else { return bare };
        if f == 1.0 {
            return bare;
        }
        // The legacy reflective lobe folds coat coverage into its effective
        // IOR. The film needs the absolute substrate index at both interfaces,
        // and Snell's law preserves the transverse momentum invariant directly
        // across coat refraction without a cosine round-trip.
        let base = self.substrate_ior;
        let transverse = if inside {
            base * base * (1.0 - cos) * (1.0 + cos)
        } else {
            (1.0 - cos) * (1.0 + cos)
        };
        let evaluate = |ambient| {
            if inside {
                film.airy_transverse(transverse, base, [ambient; 3])
            } else {
                film.airy_transverse(transverse, ambient, [base; 3])
            }
        };
        let uncovered = evaluate(1.0);
        let covered = if self.coat_weight > 0.0 && self.ambient != 1.0 {
            uncovered + (evaluate(self.ambient) - uncovered) * self.coat_weight
        } else {
            uncovered
        };
        unit(covered)
    }

    pub fn metal_fresnel(&self, cos: f64, f0: Rgb, tint: Rgb) -> Rgb {
        use crate::energy::conductor_fresnel;
        let cos = cos.clamp(0.0, 1.0);
        let bare = conductor_fresnel(f0, tint, cos as f32);
        let Some(film) = self.film else { return bare };
        let substrate = f0.to_array().map(|f| {
            let root = f64::from(f).clamp(0.0, 0.999_999).sqrt();
            (1.0 + root) / (1.0 - root)
        });
        let transverse = (1.0 - cos) * (1.0 + cos);
        let evaluate = |ambient: f64| {
            film.airy_transverse(transverse, ambient, substrate.map(|ior| ior * ambient))
        };
        let uncovered = evaluate(1.0);
        let airy = if self.coat_weight > 0.0 && self.ambient != 1.0 {
            uncovered + (evaluate(self.ambient) - uncovered) * self.coat_weight
        } else {
            uncovered
        };
        let schlick = (1.0 - cos).powi(5) as f32;
        let untinted = (f0 + (Rgb::ONE - f0) * schlick).to_array();
        let bare_channels = bare.to_array();
        let tint = Rgb::from_array(std::array::from_fn(|c| {
            if untinted[c] > 0.0 {
                (bare_channels[c] / untinted[c]).clamp(0.0, 1.0)
            } else {
                1.0
            }
        }));
        unit(airy * tint)
    }

    pub fn sheet_survival(&self, cos: f64, eta: f64) -> Rgb {
        if self.transmission_color == Rgb::ONE {
            return Rgb::ONE;
        }
        if self.transmission_color == Rgb::ZERO {
            return Rgb::ZERO;
        }
        let f = self.dielectric_fresnel(cos, eta, false);
        let (r, t) = sheet(cos, eta, self.transmission_color, self.film.map(|_| f));
        let color = self.transmission_color.to_array();
        let r = r.to_array();
        let t = t.to_array();
        Rgb::from_array(std::array::from_fn(|c| {
            if color[c] == 1.0 {
                1.0
            } else if color[c] == 0.0 {
                0.0
            } else if r[c] < 1.0 {
                (t[c] / (1.0 - r[c])).clamp(0.0, 1.0)
            } else {
                color[c]
            }
        }))
    }

    pub fn opaque_fresnel(&self, cos: f64, inside: bool) -> Rgb {
        self.dielectric_fresnel(cos, self.opaque_ior, inside)
    }

    pub fn sheet_coefficients(&self, cos: f64, eta: f64) -> (Rgb, Rgb) {
        let f = self.dielectric_fresnel(cos, eta, false);
        sheet(cos, eta, self.transmission_color, self.film.map(|_| f))
    }

    pub fn coefficients(&self, cos: f64, eta: f64, inside: bool) -> (Rgb, Rgb) {
        if self.thin_walled {
            let opaque = self.opaque_fresnel(cos, false);
            if self.transmission_weight == 0.0 {
                return (opaque, Rgb::ONE - opaque);
            }
            let (r, t) = self.sheet_coefficients(cos, eta);
            (opaque + (r - opaque) * self.transmission_weight, t)
        } else {
            let f = self.dielectric_fresnel(cos, eta, inside);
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
    fn airy_near_critical_matches_spectral_quadrature() {
        let cosine = std::f64::consts::FRAC_PI_6.cos();
        for ior in [0.5_f32.next_up(), 0.500_001, 0.500_1] {
            let film = Film {
                ior: f64::from(ior),
                thickness: f64::from(0.01_f32),
            };
            let actual = film.airy(cosine, 1.0, [1.0; 3]);
            let exact = spectral_reference(film, cosine, 1.0, [1.0; 3]);
            let error = (actual - exact)
                .to_array()
                .map(f32::abs)
                .into_iter()
                .fold(0.0, f32::max);
            println!(
                "Near-critical Airy IOR {ior:.9}: RGB {:?}, reference {:?}, max error {error:.9}",
                actual.to_array(),
                exact.to_array()
            );
            assert!(error < 1e-6);
        }
    }

    #[test]
    fn airy_matches_spectral_quadrature() {
        let mut maximum = 0.0_f32;
        let mut worst = (0.0, 0.0, 0.0, 0.0, [0.0; 3]);
        let mut cases = 0;
        for exterior in [1.0, 1.6] {
            for ior in [1.15, 1.4, 2.2] {
                for thickness in [0.0125, 0.12, 0.38, 0.9, 3.0] {
                    let film = Film { ior, thickness };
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
