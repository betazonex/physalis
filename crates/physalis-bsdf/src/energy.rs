use std::{
    f32::consts::{PI, TAU},
    sync::{
        OnceLock,
        atomic::{AtomicUsize, Ordering},
    },
};

use physalis_math::{Rgb, Sampler, SobolSampler, Vec3};

use crate::microfacet::{Ggx, Interface, OutgoingMasking, VisibleDisk, cosine_sample};

// Integrate over visible normals rather than solid angle to resolve sharp GGX
// peaks and the reflection/transmission partition near a critical angle.
const COSINE_INTERVALS: usize = 128;
const QUADRATURE_COUNT: usize = 2048;
const INTERNAL_QUADRATURE_COUNT: usize = QUADRATURE_COUNT + 1024;

pub(crate) fn visible_disks() -> &'static [VisibleDisk] {
    static DISKS: OnceLock<Box<[VisibleDisk]>> = OnceLock::new();
    DISKS.get_or_init(|| {
        (0..INTERNAL_QUADRATURE_COUNT as u32)
            .map(|i| {
                let disk = cosine_sample(SobolSampler::new([0, 0], i, 0x1492).next_2d());
                VisibleDisk::new(disk)
            })
            .collect()
    })
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Albedo {
    pub reflection: f32,
    pub loss: f32,
}

#[derive(Clone, Debug)]
pub(crate) struct AlbedoTable {
    nodes: Box<[(f32, Albedo)]>,
    pub average_loss: f32,
    directional: Option<DirectionalAlbedo>,
    loss_cdf: Box<[f64]>,
}

impl AlbedoTable {
    pub fn base(ggx: Ggx, eta: Option<f64>, lanes: usize) -> Self {
        Self::build::<false>(ggx, eta, lanes)
    }

    pub fn coat(ggx: Ggx, eta: f64, lanes: usize) -> Self {
        Self::build::<true>(ggx, Some(eta), lanes)
    }

    fn build<const COAT: bool>(ggx: Ggx, eta: Option<f64>, lanes: usize) -> Self {
        let thin = ggx.narrow_alpha() <= 0.001 * ggx.wide_alpha();
        let intervals = if COAT && ggx.is_anisotropic() {
            // Coat interpolates reflection alone. Keep the grazing and
            // critical-angle knots while using fewer regular elevation knots.
            if thin { 14 } else { 18 }
        } else if ggx.is_anisotropic() {
            if thin { 18 } else { 22 }
        } else {
            COSINE_INTERVALS
        };
        let mut cosines: Vec<_> = (0..=intervals)
            .map(|i| (i as f32 / intervals as f32).powi(2))
            .collect();
        let alpha = f64::from(ggx.narrow_alpha());
        // Resolve the grazing masking transition on the GGX width scale.
        let growth = if ggx.is_anisotropic() {
            1.6
        } else {
            2.0_f64.powf(1.0 / 8.0)
        };
        let mut mu = alpha * 0.125;
        while mu < 0.125 {
            cosines.push(mu as f32);
            mu *= growth;
        }
        if !COAT
            && ggx.is_anisotropic()
            && let Some(delta) = eta.map(|eta| (eta - 1.0).abs()).filter(|&d| d < alpha)
        {
            // At grazing, Snell's change in the transmitted vertical
            // component can be of order |eta - 1| even above the narrow
            // masking scale. Keep this inner layer in the polar interpolant.
            let mut mu = (delta * 0.125).max(1e-7);
            while mu < alpha * 0.125 {
                cosines.push(mu as f32);
                mu *= 1.6;
            }
        }
        if let Some(eta) = eta.filter(|&eta| eta < 1.0) {
            let critical = (1.0 - eta * eta).sqrt();
            let width = alpha * eta;
            cosines.push(critical as f32);

            // Project the angular GGX width onto the cosine axis. At the
            // critical angle the magnitude of d(cos(theta))/d(theta) is eta.
            // Extend the grid into both tails with geometrically spaced knots.
            let mut offset = width * 0.125;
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
        if ggx.is_anisotropic() {
            let directional = DirectionalAlbedo::new::<COAT>(ggx, cosines, eta, lanes);
            return Self {
                average_loss: directional.average_loss,
                directional: Some(directional),
                nodes: Box::default(),
                loss_cdf: Box::default(),
            };
        }
        // A fixed visible-normal rule tracks sharp lobes without a roughness
        // cutoff. Use an extra block on the more difficult transmitting side.
        let count = if eta.is_some_and(|eta| eta < 1.0) {
            INTERNAL_QUADRATURE_COUNT
        } else {
            QUADRATURE_COUNT
        };
        let samples = &visible_disks()[..count];
        let nodes: Box<[_]> = cosines
            .into_iter()
            .map(|mu| {
                (
                    mu,
                    if COAT {
                        integrate_slopes::<true>(ggx, direction(mu.max(1e-7), 0.0), eta)
                    } else {
                        integrate(ggx, direction(mu.max(1e-7), 0.0), eta, samples)
                    },
                )
            })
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
            directional: None,
        }
    }

    pub fn loss_pdf(&self, wi: Vec3) -> f32 {
        let mu = wi.z.abs();
        if self.average_loss > 0.0 {
            mu * self.at(wi).loss / (PI * self.average_loss)
        } else {
            mu / PI
        }
    }

    pub fn sample_loss(&self, [u, v]: [f32; 2]) -> Vec3 {
        if self.average_loss == 0.0 {
            return cosine_sample([u, v]);
        }
        if let Some(table) = &self.directional {
            return table.sample_loss(u, v);
        }
        let mu = sample_cosine_loss(&self.loss_cdf, u, |i| {
            let (mu, albedo) = self.nodes[i];
            (mu, albedo.loss)
        });
        let (sin, cos) = (TAU * v).sin_cos();
        let radius = (1.0 - mu * mu).sqrt();
        Vec3::new(radius * cos, radius * sin, mu)
    }

    pub fn cosines(&self) -> impl Iterator<Item = f32> + '_ {
        self.nodes.iter().map(|&(cosine, _)| cosine).chain(
            self.directional
                .iter()
                .flat_map(|table| table.rows.iter().map(|row| row.cosine)),
        )
    }

    pub fn average_directional_reflection(&self) -> f32 {
        self.directional.as_ref().unwrap().average_reflection
    }

    pub fn directional_reflection_moments<const N: usize>(
        &self,
        loss_weight: f32,
    ) -> Vec<(f32, [f32; N])> {
        self.directional
            .as_ref()
            .unwrap()
            .rows
            .iter()
            .map(|row| (row.cosine, row.reflection_moments(loss_weight)))
            .collect()
    }

    pub fn reflection_loss(&self, wo: Vec3, wi: Vec3) -> f32 {
        if self.average_loss > 0.0 {
            self.at(wo).loss * self.at(wi).loss / (PI * self.average_loss)
        } else {
            0.0
        }
    }

    pub fn at(&self, direction: Vec3) -> Albedo {
        match &self.directional {
            Some(table) => table.at(direction),
            None => self.at_cosine(direction.z.abs()),
        }
    }

    fn at_cosine(&self, cosine: f32) -> Albedo {
        let index = self.nodes.partition_point(|(mu, _)| *mu < cosine);
        if index == 0 {
            return self.nodes[0].1;
        }
        let (b, right) = self.nodes[index.min(self.nodes.len() - 1)];
        let (a, left) = self.nodes[index.min(self.nodes.len() - 1) - 1];
        left.lerp(right, ((cosine - a) / (b - a)).min(1.0))
    }
}

impl Albedo {
    fn lerp(self, other: Self, t: f32) -> Self {
        Self {
            reflection: self.reflection + t * (other.reflection - self.reflection),
            loss: self.loss + t * (other.loss - self.loss),
        }
    }
}

// Axis symmetry reduces the azimuth domain to one quadrant.
const QUADRANT: f32 = std::f32::consts::FRAC_PI_2;
const AZIMUTH_INTERVALS: usize = 6;
const GAUSS_12: [(f32, f32); 12] = [
    (-0.98156065, 0.047175337),
    (-0.9041173, 0.10693932),
    (-0.76990265, 0.16007833),
    (-0.587318, 0.20316742),
    (-0.3678315, 0.23349254),
    (-0.12523341, 0.24914704),
    (0.12523341, 0.24914704),
    (0.3678315, 0.23349254),
    (0.587318, 0.20316742),
    (0.76990265, 0.16007833),
    (0.9041173, 0.10693932),
    (0.98156065, 0.047175337),
];
const GAUSS_4: [(f32, f32); 4] = [
    (-0.8611363, 0.34785485),
    (-0.33998105, 0.65214515),
    (0.33998105, 0.65214515),
    (0.8611363, 0.34785485),
];
const GAUSS_6: [(f32, f32); 6] = [
    (-0.9324695, 0.17132449),
    (-0.6612094, 0.36076158),
    (-0.23861918, 0.46791393),
    (0.23861918, 0.46791393),
    (0.6612094, 0.36076158),
    (0.9324695, 0.17132449),
];
const GAUSS_8: [(f32, f32); 8] = [
    (-0.96028984, 0.10122854),
    (-0.7966665, 0.22238104),
    (-0.5255324, 0.31370664),
    (-0.18343464, 0.36268377),
    (0.18343464, 0.36268377),
    (0.5255324, 0.31370664),
    (0.7966665, 0.22238104),
    (0.96028984, 0.10122854),
];

#[derive(Clone, Debug)]
struct DirectionalAlbedo {
    rows: Box<[AzimuthRow]>,
    cosine_cdf: Box<[f64]>,
    average_loss: f32,
    average_reflection: f32,
}

#[derive(Clone, Debug)]
struct AzimuthRow {
    cosine: f32,
    nodes: Box<[(f32, Albedo)]>,
    cdf: Box<[f64]>,
    average_loss: f32,
    average_reflection: f32,
}

fn build_rows<T: Send>(len: usize, workers: usize, build: impl Fn(usize) -> T + Sync) -> Vec<T> {
    if workers == 1 {
        return (0..len).map(build).collect();
    }

    let next = AtomicUsize::new(0);
    let collect = || {
        let mut results = Vec::new();
        loop {
            let index = next.fetch_add(1, Ordering::Relaxed);
            if index >= len {
                break;
            }
            results.push((index, build(index)));
        }
        results
    };
    std::thread::scope(|scope| {
        let threads: Vec<_> = (1..workers)
            .filter_map(|_| {
                std::thread::Builder::new()
                    .spawn_scoped(scope, collect)
                    .ok()
            })
            .collect();
        // The calling lane drains the same queue, including when spawning fails.
        let mut results = collect();
        for thread in threads {
            results.extend(thread.join().unwrap());
        }
        results.sort_unstable_by_key(|(index, _)| *index);
        results.into_iter().map(|(_, value)| value).collect()
    })
}

impl DirectionalAlbedo {
    fn new<const COAT: bool>(ggx: Ggx, cosines: Vec<f32>, eta: Option<f64>, lanes: usize) -> Self {
        let workers = std::thread::available_parallelism()
            .map_or(1, std::num::NonZero::get)
            .min(lanes)
            .min(cosines.len().div_ceil(12));
        Self::build::<COAT>(ggx, cosines, eta, workers)
    }

    fn build<const COAT: bool>(
        ggx: Ggx,
        cosines: Vec<f32>,
        eta: Option<f64>,
        workers: usize,
    ) -> Self {
        let evaluate =
            |mu: f32, phi| integrate_slopes::<COAT>(ggx, direction(mu.max(1e-7), phi), eta);
        let row = |mu| AzimuthRow::new::<COAT>(ggx, mu, eta, &evaluate);
        let base = build_rows(cosines.len(), workers, |i| row(cosines[i]));
        let rows = if let Some(eta) = eta.filter(|&eta| eta < 1.0) {
            let depth = if eta < 0.9999 { 1 } else { 3 };
            let (base, active, depth) = if eta < 0.25 || COAT {
                // Expose both halves of the first split to the queue. Large
                // critical-cone subtrees can then run on separate lanes.
                let splits = build_rows(base.len() - 1, workers, |i| {
                    elevation_midpoint::<COAT>(&evaluate, &base[i], &base[i + 1], eta, depth)
                        .map(row)
                });
                let mut knots = Vec::new();
                let mut active = Vec::new();
                let mut base = base.into_iter();
                for split in splits {
                    knots.push(base.next().unwrap());
                    active.push(split.is_some());
                    if let Some(middle) = split {
                        knots.push(middle);
                        active.push(true);
                    }
                }
                knots.push(base.next().unwrap());
                (knots, active, depth + 1)
            } else {
                (base, Vec::new(), depth)
            };
            let intervals = build_rows(base.len() - 1, workers, |i| {
                let mut rows = Vec::new();
                if active.is_empty() || active[i] {
                    refine_elevation::<COAT>(
                        &mut rows,
                        &row,
                        &evaluate,
                        &base[i],
                        &base[i + 1],
                        eta,
                        depth,
                    );
                }
                rows
            });
            let mut base = base.into_iter();
            let mut rows = vec![base.next().unwrap()];
            for interval in intervals {
                rows.extend(interval);
                rows.push(base.next().unwrap());
            }
            rows
        } else {
            base
        };
        let rows = rows.into_boxed_slice();
        let cosine_cdf: Box<[_]> = std::iter::once(0.0)
            .chain(rows.windows(2).scan(0.0, |sum, interval| {
                let (left, right) = (&interval[0], &interval[1]);
                *sum += integrated_loss(
                    left.cosine,
                    left.average_loss,
                    right.cosine,
                    right.average_loss,
                );
                Some(*sum)
            }))
            .collect();
        let average_reflection = rows
            .windows(2)
            .map(|pair| {
                integrated_loss(
                    pair[0].cosine,
                    pair[0].average_reflection,
                    pair[1].cosine,
                    pair[1].average_reflection,
                )
            })
            .sum::<f64>() as f32;
        Self {
            average_loss: cosine_cdf[rows.len() - 1] as f32,
            rows,
            cosine_cdf,
            average_reflection,
        }
    }

    fn elevation(&self, mu: f32) -> (&AzimuthRow, &AzimuthRow, f32) {
        let upper = self
            .rows
            .partition_point(|row| row.cosine < mu)
            .clamp(1, self.rows.len() - 1);
        let (left, right) = (&self.rows[upper - 1], &self.rows[upper]);
        let interpolation = ((mu - left.cosine) / (right.cosine - left.cosine)).clamp(0.0, 1.0);
        (left, right, interpolation)
    }

    fn sample_loss(&self, u: f32, v: f32) -> Vec3 {
        let mu = sample_cosine_loss(&self.cosine_cdf, u, |i| {
            let row = &self.rows[i];
            (row.cosine, row.average_loss)
        });
        let (left, right, t) = self.elevation(mu);
        let sectors = f64::from(v) * 4.0;
        let quadrant = sectors as usize;
        let (l, r) = (
            f64::from((1.0 - t) * left.average_loss),
            f64::from(t * right.average_loss),
        );
        let mass = sectors.fract() * (l + r);
        let phi = if mass < l {
            left.sample(mass / l)
        } else if r > 0.0 {
            right.sample((mass - l) / r)
        } else {
            sectors.fract() as f32 * QUADRANT
        };
        let w = direction(mu, phi);
        Vec3::new(
            if quadrant & 1 == 0 { w.x } else { -w.x },
            if quadrant & 2 == 0 { w.y } else { -w.y },
            w.z,
        )
    }

    fn at(&self, direction: Vec3) -> Albedo {
        let (left, right, t) = self.elevation(direction.z.abs());
        let phi = direction.y.abs().atan2(direction.x.abs());
        left.at(phi).lerp(right.at(phi), t)
    }
}

impl AzimuthRow {
    fn new<const COAT: bool>(
        ggx: Ggx,
        cosine: f32,
        eta: Option<f64>,
        evaluate: &impl Fn(f32, f32) -> Albedo,
    ) -> Self {
        let mut azimuths: Vec<_> = (0..=AZIMUTH_INTERVALS)
            .map(|i| i as f32 * QUADRANT / AZIMUTH_INTERVALS as f32)
            .collect();
        // At grazing, masking depends on the projected width divided by
        // cosine. Resolve the narrow-axis boundary layer wherever the broad
        // axis starts contributing to that ratio.
        let narrow = ggx.narrow_alpha();
        let wide = ggx.wide_alpha();
        if narrow <= 0.2 * wide {
            let scale = cosine.max(narrow) / wide;
            let mut offset = 0.25 * scale;
            while offset < 0.5 {
                azimuths.push(QUADRANT - offset);
                offset *= 1.6;
            }
        }
        // In the narrow-bitangent limit a microfacet cannot redirect the
        // bitangent component. Resolve the approach to total internal
        // reflection near |wo.y| = eta, in addition to the polar critical angle.
        if let Some(eta) = eta.filter(|&eta| {
            eta < 1.0
                && ggx.narrow_alpha() < 0.25
                && (eta < 0.9999 || f64::from(cosine) < 4.0 * (1.0 - eta * eta).sqrt())
        }) {
            let radius_squared = 1.0 - f64::from(cosine).powi(2);
            let critical_y_squared = eta * eta;
            let critical_cosine = (1.0 - critical_y_squared).sqrt();
            let width = 0.5 * f64::from(ggx.narrow_alpha()) * eta * critical_cosine;
            let mut offset = width;
            let mut insert = |y_squared: f64| {
                if (0.0..radius_squared).contains(&y_squared) && y_squared > 0.0 {
                    let x_squared = radius_squared - y_squared;
                    azimuths.push(y_squared.sqrt().atan2(x_squared.sqrt()) as f32);
                }
            };
            insert(critical_y_squared);
            let limit = if critical_cosine < 0.01 { 0.002 } else { 0.2 };
            while offset < limit {
                // Far below the macrosurface critical cosine, reflection
                // affects only coat proposal weights. Keep the cone and its
                // immediate flanks, and resolve other variation adaptively.
                if COAT && f64::from(cosine) < critical_cosine - 0.05 && offset > width * 10.0 {
                    break;
                }
                insert(critical_y_squared - offset);
                insert(critical_y_squared + offset);
                offset *= 3.0;
            }
        }
        azimuths.sort_unstable_by(f32::total_cmp);
        azimuths.dedup();
        let evaluate = |phi| evaluate(cosine, phi);
        let initial: Vec<_> = azimuths
            .into_iter()
            .map(|phi| (phi, evaluate(phi)))
            .collect();
        let mut nodes = vec![initial[0]];
        for interval in initial.windows(2) {
            refine_azimuth(&mut nodes, &evaluate, interval[0], interval[1], 0);
            nodes.push(interval[1]);
        }
        let nodes = nodes.into_boxed_slice();
        let cdf: Box<[_]> = std::iter::once(0.0)
            .chain(nodes.windows(2).scan(0.0, |sum, interval| {
                let [(left, a), (right, b)] = [interval[0], interval[1]];
                *sum += 0.5 * f64::from(right - left) * f64::from(a.loss + b.loss);
                Some(*sum)
            }))
            .collect();
        let average_reflection = nodes
            .windows(2)
            .map(|pair| {
                let [(left, a), (right, b)] = [pair[0], pair[1]];
                0.5 * f64::from(right - left) * f64::from(a.reflection + b.reflection)
            })
            .sum::<f64>()
            / f64::from(QUADRANT);
        Self {
            cosine,
            average_loss: (cdf[nodes.len() - 1] / f64::from(QUADRANT)) as f32,
            average_reflection: average_reflection as f32,
            nodes,
            cdf,
        }
    }

    fn at(&self, phi: f32) -> Albedo {
        let upper = self
            .nodes
            .partition_point(|&(x, _)| x < phi)
            .clamp(1, self.nodes.len() - 1);
        let ((left, a), (right, b)) = (self.nodes[upper - 1], self.nodes[upper]);
        a.lerp(b, ((phi - left) / (right - left)).clamp(0.0, 1.0))
    }

    fn reflection_moments<const N: usize>(&self, loss_weight: f32) -> [f32; N] {
        let mut moments = [0.0; N];
        moments[0] = self.average_reflection + loss_weight * self.average_loss;
        for interval in self.nodes.windows(2) {
            let [(left, a), (right, b)] = [interval[0], interval[1]];
            let center = left.midpoint(right);
            let radius = 0.5 * (right - left);
            let ar = a.reflection + loss_weight * a.loss;
            let br = b.reflection + loss_weight * b.loss;
            let mean = 0.5 * (ar + br);
            let difference = 0.5 * (br - ar);
            for (n, moment) in moments.iter_mut().enumerate().skip(1) {
                let frequency = 2.0 * n as f32;
                let (sine, cosine) = (frequency * center).sin_cos();
                let x = frequency * radius;
                let (sinc, first_moment) = if x < 0.1 {
                    // Series for sin(x)/x and (sin(x) - x*cos(x))/x².
                    let x2 = x * x;
                    (1.0 - x2 / 6.0, x * (1.0 / 3.0 - x2 / 30.0))
                } else {
                    let (sin, cos) = x.sin_cos();
                    (sin / x, (sin - x * cos) / (x * x))
                };
                *moment += (2.0 * radius / QUADRANT)
                    * (mean * cosine * sinc - difference * sine * first_moment);
            }
        }
        moments
    }

    fn sample(&self, u: f64) -> f32 {
        let total = self.cdf[self.cdf.len() - 1];
        let mass = (u * total).min(total.next_down());
        let upper = self.cdf.partition_point(|&cut| cut <= mass);
        let ((left, a), (right, b)) = (self.nodes[upper - 1], self.nodes[upper]);
        let a = f64::from(a.loss);
        let b = f64::from(b.loss);
        let fraction = (mass - self.cdf[upper - 1]) / (self.cdf[upper] - self.cdf[upper - 1]);
        // Invert the integrated linear density without subtracting close roots.
        let height = (a * a + fraction * (b * b - a * a)).max(0.0).sqrt();
        let t = if a + height > 0.0 {
            fraction * (a + b) / (a + height)
        } else {
            0.0
        };
        left + t as f32 * (right - left)
    }
}

fn refine_azimuth(
    nodes: &mut Vec<(f32, Albedo)>,
    evaluate: &impl Fn(f32) -> Albedo,
    left: (f32, Albedo),
    right: (f32, Albedo),
    depth: usize,
) {
    if depth == 3
        || right.0 - left.0 < 0.00002
        || (left.1.loss - right.1.loss)
            .abs()
            .max((left.1.reflection - right.1.reflection).abs())
            < 0.002
    {
        return;
    }
    let phi = left.0.midpoint(right.0);
    let value = evaluate(phi);
    let expected = left.1.lerp(right.1, 0.5);
    if (value.loss - expected.loss)
        .abs()
        .max((value.reflection - expected.reflection).abs())
        > if depth == 0 { 0.004 } else { 0.006 }
    {
        let mid = (phi, value);
        refine_azimuth(nodes, evaluate, left, mid, depth + 1);
        nodes.push(mid);
        refine_azimuth(nodes, evaluate, mid, right, depth + 1);
    }
}

fn elevation_midpoint<const COAT: bool>(
    evaluate: &impl Fn(f32, f32) -> Albedo,
    left: &AzimuthRow,
    right: &AzimuthRow,
    eta: f64,
    depth: usize,
) -> Option<f32> {
    // At high IOR the critical cosine approaches one and the cone
    // crosses the elevation grid over a smaller projected interval.
    let narrow_cone = eta < 0.25;
    let max_depth = if narrow_cone { 7 } else { 5 };
    let mu = left.cosine.midpoint(right.cosine);
    // Near normal incidence a critical cone can move substantially across
    // even a few representable cosine values.
    if depth == max_depth || mu <= left.cosine || mu >= right.cosine {
        return None;
    }
    if COAT {
        // Below the macrosurface critical cosine the coat has zero
        // transmittance. Its sampled loss is independent of Fresnel, so only
        // detect moving Fresnel features above the critical cosine.
        if right.cosine <= ((1.0 - eta) * (1.0 + eta)).sqrt() as f32 {
            return None;
        }
        // The initial elevation grid already resolves both sides of the cone
        // and includes the critical cosine. The azimuth rows resolve its
        // microfacet tails. Probe the interpolant at fixed azimuths here.
        let split = [0.0, QUADRANT * 0.5, QUADRANT].into_iter().any(|phi| {
            let expected = left.at(phi).lerp(right.at(phi), 0.5);
            (evaluate(mu, phi).reflection - expected.reflection).abs() > 0.004
        });
        return split.then_some(mu);
    }
    let fraction = (mu - left.cosine) / (right.cosine - left.cosine);
    // The largest changes between two linear azimuth profiles occur at their
    // knots. Probe where reflection and loss change most as the cone moves,
    // then split the elevation interval if the midpoint departs from it.
    let mut reflection = (0.0, 0.0);
    let mut loss = (0.0, 0.0);
    for &(phi, _) in left.nodes.iter().chain(&right.nodes) {
        let a = left.at(phi);
        let b = right.at(phi);
        let dr = (a.reflection - b.reflection).abs();
        let dl = (a.loss - b.loss).abs();
        if dr > reflection.0 {
            reflection = (dr, phi);
        }
        if dl > loss.0 {
            loss = (dl, phi);
        }
    }
    let cone_azimuth =
        |cosine: f32| ((eta / (1.0 - f64::from(cosine).powi(2)).sqrt()).min(1.0)).asin() as f32;
    let critical_phi = cone_azimuth(mu);
    // Include the public f32 endpoint in both orders of reciprocal rounding.
    let band_limit = f64::from(1.9_f32.recip()).max(f64::from(1.9_f32).recip());
    let threshold = if narrow_cone {
        0.004
    } else if depth < 3 {
        0.005
    } else if eta <= band_limit {
        0.0065
    } else {
        0.009
    };
    let mut probes = [f32::NAN; 8];
    let mut count = 0;
    let mut needs_split = |phi| {
        // Several candidates coincide at the axis or between similar rows.
        // A repeated probe has already passed the error test in this cell.
        if probes[..count].contains(&phi) {
            return false;
        }
        probes[count] = phi;
        count += 1;
        let expected = left.at(phi).lerp(right.at(phi), fraction);
        let actual = evaluate(mu, phi);
        (actual.reflection - expected.reflection).abs() > threshold
            || (actual.loss - expected.loss).abs() > threshold
    };
    // The moving critical curve can pass through the interior of a cell
    // even when neither endpoint row has a sharp feature at that azimuth.
    let change_threshold = if depth < 3 { 0.02 } else { 0.05 };
    let moving_narrow_cone = narrow_cone && critical_phi < QUADRANT;
    let split = [reflection, loss]
        .into_iter()
        .any(|(change, phi)| change > change_threshold && needs_split(phi))
        || ((moving_narrow_cone || reflection.0.max(loss.0) > change_threshold)
            && needs_split(0.5 * critical_phi + 0.5 * reflection.1))
        || needs_split(critical_phi)
        // The opposite flank can curve even with little endpoint change.
        || (moving_narrow_cone && {
            let sweep = cone_azimuth(right.cosine) - cone_azimuth(left.cosine);
            [
                2.0 * critical_phi - reflection.1,
                critical_phi - 0.25 * sweep,
                critical_phi + 0.25 * sweep,
            ]
            .into_iter()
            .any(|phi| needs_split(phi.clamp(0.0, QUADRANT)))
        })
        || (eta <= band_limit && needs_split(0.0));
    split.then_some(mu)
}

fn refine_elevation<const COAT: bool>(
    rows: &mut Vec<AzimuthRow>,
    build_row: &impl Fn(f32) -> AzimuthRow,
    evaluate: &impl Fn(f32, f32) -> Albedo,
    left: &AzimuthRow,
    right: &AzimuthRow,
    eta: f64,
    depth: usize,
) {
    if let Some(mu) = elevation_midpoint::<COAT>(evaluate, left, right, eta, depth) {
        let middle = build_row(mu);
        refine_elevation::<COAT>(rows, build_row, evaluate, left, &middle, eta, depth + 1);
        let mut second_half = Vec::new();
        refine_elevation::<COAT>(
            &mut second_half,
            build_row,
            evaluate,
            &middle,
            right,
            eta,
            depth + 1,
        );
        rows.push(middle);
        rows.extend(second_half);
    }
}

fn direction(mu: f32, azimuth: f32) -> Vec3 {
    let radius = (1.0 - mu * mu).sqrt();
    let (sin, cos) = if azimuth == QUADRANT {
        (1.0, 0.0)
    } else {
        azimuth.sin_cos()
    };
    Vec3::new(radius * cos, radius * sin, mu)
}

// Invert the projected loss CDF within the chosen linear table interval.
fn sample_cosine_loss(cdf: &[f64], u: f32, node: impl Fn(usize) -> (f32, f32)) -> f32 {
    let mass = f64::from(u) * cdf[cdf.len() - 1];
    let upper = cdf.partition_point(|&cdf| cdf <= mass);
    let target = mass - cdf[upper - 1];
    let (a, left) = node(upper - 1);
    let (b, right) = node(upper);
    let mut low = a;
    let mut high = b;
    for _ in 0..24 {
        let mid = low + 0.5 * (high - low);
        let loss = left + (mid - a) / (b - a) * (right - left);
        if integrated_loss(a, left, mid, loss) < target {
            low = mid;
        } else {
            high = mid;
        }
    }
    low + 0.5 * (high - low)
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

// Solve a*x² + 2*b*x + c with the cancellation-resistant form of the
// quadratic formula. Tangency has zero measure and needs no split.
fn split_quadratic(a: f64, b: f64, c: f64, mut insert: impl FnMut(f64)) {
    if a == 0.0 {
        if b != 0.0 {
            insert(-c / (2.0 * b));
        }
    } else {
        let discriminant = b * b - a * c;
        if discriminant > 0.0 {
            let q = -b - discriminant.sqrt().copysign(b);
            insert(q / a);
            insert(c / q);
        }
    }
}

struct AngleCuts {
    values: [f64; 16],
    len: usize,
}

impl AngleCuts {
    fn new() -> Self {
        let mut values = [0.0; 16];
        values[0] = -std::f64::consts::FRAC_PI_2;
        values[1] = std::f64::consts::FRAC_PI_2;
        Self { values, len: 2 }
    }

    fn slope(&mut self, slope: f64, scale: f64) {
        let angle = slope.atan2(scale);
        if angle.abs() < std::f64::consts::FRAC_PI_2 {
            self.values[self.len] = angle;
            self.len += 1;
        }
    }

    fn intervals(&mut self) -> impl Iterator<Item = (f64, f64)> + '_ {
        let values = &mut self.values[..self.len];
        values.sort_unstable_by(f64::total_cmp);
        values.windows(2).filter_map(|pair| {
            let [left, right] = [pair[0], pair[1]];
            (right - left > 1e-10).then_some((left, right))
        })
    }
}

// All slope angles lie in [-pi/2, pi/2]. Evaluate sine and cosine
// together without the general-purpose trigonometric range reduction.
fn slope_sin_cos(x: f32) -> (f32, f32) {
    let x2 = x * x;
    let sin = ((((-2.505_076e-8 * x2 + 2.755_731e-6) * x2 - 0.000_198_412_7) * x2 + 0.008_333_334)
        * x2
        - 0.166_666_67)
        * x2
        + 1.0;
    let cos = (((((2.087_676e-9 * x2 - 2.755_732e-7) * x2 + 0.000_024_801_588) * x2
        - 0.001_388_888_9)
        * x2
        + 0.041_666_668)
        * x2
        - 0.5)
        * x2
        + 1.0;
    (x * sin, cos)
}

fn integrate_slopes<const COAT: bool>(ggx: Ggx, wo: Vec3, eta: Option<f64>) -> Albedo {
    let [wx, wy, mu] = wo.to_array().map(f64::from);
    let ax = f64::from(ggx.wide_alpha());
    let ay = f64::from(ggx.narrow_alpha());
    let critical_sq = eta
        .filter(|&n| n < 1.0)
        .map_or(0.0, |n| (1.0 - n) * (1.0 + n));
    let mut outer = AngleCuts::new();
    // Bound the change in projected visibility and distance from the
    // transverse critical cone over the bulk of the slope measure.
    let index_scale = eta.map_or(0.0, |n| ((1.0 - n) * (1.0 + n)).abs());
    // At fixed physical transverse slope y, a fixed half-angle cosine
    // satisfies (wx*x + wy*y + mu)² = index_scale * (1 + x² + y²).
    // Its discriminant vanishes at these transverse slopes.
    if index_scale > 0.0 && index_scale < 1.0 {
        let a = wx * wx - index_scale;
        split_quadratic(wy * wy + a, wy * mu, mu * mu + a, |y| outer.slope(y, ay));
    }
    if wy != 0.0 && ax * wx < ay * wy {
        outer.slope(-mu / wy, ay);
    }
    let projected_y = ay * wy;
    let projected_x = ax * wx;
    // For a broad lobe viewed near grazing along the bitangent, the
    // projected Smith masking varies quickly around zero physical slope.
    let refine_masking = COAT && ax > 0.5 && mu + projected_x < 2.0 * projected_y;
    if index_scale > 0.0 && index_scale < 1.0 && projected_y > 0.025 * (mu + projected_x) {
        // The transverse integrand also bends where these roots cross the
        // center of the conditional slope distribution.
        split_quadratic(wy * wy - index_scale, wy * mu, mu * mu - index_scale, |y| {
            outer.slope(y, ay);
        });
    }
    // A transmitting coat can have a narrow critical shoulder in
    // the transverse slope distribution. Bracket its
    // flanks using the width of the conditional tangent slope.
    if COAT && critical_sq > 0.0 && wy > 0.0 {
        let center = (critical_sq.sqrt() - mu) / wy;
        let width = projected_x.abs() / wy * (1.0 + (center / ay).powi(2)).sqrt();
        if center.abs() <= 16.0 * ay && width > 0.0 && width < ay {
            for offset in [-16.0, -4.0, -1.0, 1.0, 4.0, 16.0] {
                outer.slope(center + offset * width, ay);
            }
        }
    }
    // The two inner reflected-horizon roots merge when the x
    // discriminant vanishes. At most 15 outer cuts fit in AngleCuts:
    // two endpoints, four index cuts, one visibility cut, six flank cuts
    // and these two.
    split_quadratic(mu, -wy, -mu - wx * wx / mu, |y| outer.slope(y, ay));
    let outer_rule: &[_] = if critical_sq > 0.0 && projected_y > 0.025 * (mu + projected_x) {
        &GAUSS_12
    } else {
        &GAUSS_8
    };
    let kernel = AlbedoKernel::new(ggx, wo, eta);
    // Outside this range the slope-space Fresnel coefficients can overflow f32.
    let wide_eta = if COAT {
        eta.filter(|eta| !(1e-10..=1e10).contains(eta))
    } else {
        None
    };
    let mut reflection = 0.0;
    let mut loss = 0.0;
    let mut mass = 0.0;
    for (lo, hi) in outer.intervals() {
        let radius = (hi - lo) * 0.5;
        // The conic cuts can create very short intervals in the slope
        // tails. Keep the cuts and use fewer nodes over those spans.
        let rule: &[_] = if radius < 0.08 && (lo > 1.25 || hi < -1.25) {
            &GAUSS_4
        } else {
            outer_rule
        };
        for &(node, weight) in rule {
            let v = lo + radius * (1.0 + f64::from(node));
            let (sv, cv) = v.sin_cos();
            let y = ay * sv / cv;
            let b = mu + wy * y;
            let norm = 1.0 + y * y;
            let scale = ax / cv;
            let mut inner = AngleCuts::new();
            if wx != 0.0 {
                inner.slope(-b / wx, scale);
            }
            let critical_begin = inner.len;
            if critical_sq > 0.0 {
                split_quadratic(
                    wx * wx - critical_sq,
                    wx * b,
                    b * b - critical_sq * norm,
                    |x| inner.slope(x, scale),
                );
            }
            let critical_end = inner.len;
            if critical_sq == 0.0 && index_scale > 0.0 && index_scale < 1.0 {
                split_quadratic(
                    wx * wx - index_scale,
                    wx * b,
                    b * b - index_scale * norm,
                    |x| {
                        inner.slope(x, scale);
                    },
                );
            }
            let mut critical = [f64::NAN; 2];
            critical[..critical_end - critical_begin]
                .copy_from_slice(&inner.values[critical_begin..critical_end]);
            // Reflection and refraction cross the macrosurface at roots of
            // the same polynomial with different constant terms.
            let horizon = mu * norm - 2.0 * b;
            split_quadratic(mu, -wx, horizon, |x| inner.slope(x, scale));
            if !COAT && let Some(n) = eta.filter(|&n| n < 1.0) {
                split_quadratic(mu, -wx, horizon - (n - 1.0) * (n + 1.0) / mu, |x| {
                    inner.slope(x, scale)
                });
            }
            if refine_masking {
                for slope in [-1.0, -0.25, 0.0, 0.25, 1.0] {
                    inner.slope(slope, scale);
                }
            }
            let outer_weight = radius as f32 * weight;
            let marginal = (b * cv) as f32;
            let projected = (wx * ax) as f32;
            for (left, right) in inner.intervals() {
                let radius = (right - left) as f32 * 0.5;
                let mid = ((left + right) * 0.5) as f32;
                let (mid_sin, mid_cos) = slope_sin_cos(mid);
                if marginal * mid_cos + projected * mid_sin <= 0.0 {
                    continue;
                }
                let root_left = critical.contains(&left);
                let root_right = critical.contains(&right);
                let h = Vec3::new(
                    ax as f32 * mid_sin,
                    (ay * sv) as f32 * mid_cos,
                    cv as f32 * mid_cos,
                );
                let above_critical =
                    (h.dot(wo) as f64).powi(2) > critical_sq * f64::from(h.length_squared());
                let cluster = above_critical && root_left != root_right;
                let rule: &[_] = if cluster || refine_masking {
                    &GAUSS_8
                } else if radius > 0.4 {
                    &GAUSS_6
                } else {
                    &GAUSS_4
                };
                for &(node, weight) in rule {
                    let (angle, jacobian) = if cluster {
                        let t = 0.5 * (1.0 + node);
                        let displacement = 2.0 * radius * t * t;
                        let angle = if root_left {
                            left as f32 + displacement
                        } else {
                            right as f32 - displacement
                        };
                        (angle, 2.0 * t)
                    } else {
                        (mid + radius * node, 1.0)
                    };
                    let (sin, cos) = slope_sin_cos(angle);
                    let visible = marginal * cos + projected * sin;
                    let h = Vec3::new(ax as f32 * sin, (ay * sv) as f32 * cos, cv as f32 * cos);
                    let a = kernel.at_slope::<COAT>(h, wide_eta);
                    // x/ax = sec(v) tan(u), y/ay = tan(v). The GGX slope
                    // density times its Jacobian and visibility is cos(u)
                    // times the projected visible slope factor below.
                    let w = outer_weight * radius * weight * jacobian * cos * visible;
                    reflection += w * a.reflection;
                    loss += w * a.loss;
                    mass += w;
                }
            }
        }
    }
    Albedo {
        reflection: reflection / mass,
        loss: loss / mass,
    }
}

fn integrate(ggx: Ggx, wo: Vec3, eta: Option<f64>, samples: &[VisibleDisk]) -> Albedo {
    let sampler = ggx.visible_sampler(wo);
    let kernel = AlbedoKernel::new(ggx, wo, eta);
    let mut reflection = 0.0_f64;
    let mut loss = 0.0_f64;
    for disk in samples {
        let a = kernel.at(sampler.sample_disk(disk));
        reflection += f64::from(a.reflection);
        loss += f64::from(a.loss);
    }
    let n = samples.len() as f64;
    Albedo {
        reflection: (reflection / n) as f32,
        loss: (loss / n) as f32,
    }
}

struct AlbedoKernel {
    ggx: Ggx,
    wo: Vec3,
    masking: OutgoingMasking,
    eta: Option<(f32, f32, f32, f32)>,
}

impl AlbedoKernel {
    fn new(ggx: Ggx, wo: Vec3, eta: Option<f64>) -> Self {
        Self {
            ggx,
            wo,
            masking: ggx.outgoing_masking(wo),
            eta: eta.map(|eta| {
                let inv_sq = (eta * eta).recip();
                (
                    eta as f32,
                    eta.recip() as f32,
                    inv_sq as f32,
                    (1.0 - inv_sq) as f32,
                )
            }),
        }
    }

    fn at_slope<const COAT: bool>(&self, h: Vec3, wide_eta: Option<f64>) -> Albedo {
        let wo = self.wo;
        let norm_squared = h.length_squared();
        let inverse_norm_squared = norm_squared.recip();
        let cosine = wo.dot(h).max(0.0);
        let wi = (2.0 * cosine * inverse_norm_squared) * h - wo;
        if COAT && wi.z <= 0.0 {
            return Albedo {
                reflection: 0.0,
                loss: 1.0,
            };
        }
        let reflected = if wi.z > 0.0 {
            if COAT {
                self.ggx.masking(wi)
            } else {
                self.masking.ratio(wi)
            }
        } else {
            0.0
        };
        if COAT && let Some(eta) = wide_eta {
            let cosine = f64::from(cosine) / f64::from(norm_squared).sqrt();
            return Albedo {
                reflection: Interface::new(cosine, eta).reflectance * reflected,
                loss: 1.0 - reflected,
            };
        }
        let (f, transmitted) = match self.eta {
            Some((eta, inverse_eta, inverse_eta_squared, offset)) => {
                // Carry the same factor |h| on both Fresnel cosines. It
                // cancels in their ratios and in the refraction formula.
                let radicand = cosine * cosine * inverse_eta_squared + offset * norm_squared;
                if radicand <= 0.0 {
                    (1.0, 0.0)
                } else {
                    let ct = radicand.sqrt();
                    let s = (cosine - eta * ct) / (cosine + eta * ct);
                    let p = (eta * cosine - ct) / (eta * cosine + ct);
                    if COAT {
                        return Albedo {
                            reflection: 0.5 * (s * s + p * p) * reflected,
                            loss: 1.0 - reflected,
                        };
                    }
                    let wi = -wo * inverse_eta
                        + ((cosine * inverse_eta - ct) * inverse_norm_squared) * h;
                    (
                        0.5 * (s * s + p * p),
                        if wi.z < 0.0 {
                            self.masking.ratio(wi)
                        } else {
                            0.0
                        },
                    )
                }
            }
            None => (1.0, 0.0),
        };
        Albedo {
            reflection: f * reflected,
            loss: if COAT {
                1.0 - reflected
            } else {
                f * (1.0 - reflected) + (1.0 - f) * (1.0 - transmitted)
            },
        }
    }

    fn at(&self, h: Vec3) -> Albedo {
        let wo = self.wo;
        let cosine = wo.dot(h);
        let wi = 2.0 * cosine * h - wo;
        let reflected = if wi.z > 0.0 {
            self.masking.ratio(wi)
        } else {
            0.0
        };
        let (f, transmitted) = match self.eta {
            Some((eta, inverse_eta, inverse_eta_squared, offset)) => {
                let cosine = cosine.clamp(0.0, 1.0);
                // Preserve the small index difference through the critical
                // radicand rather than subtracting two floats near one.
                let radicand = cosine * cosine * inverse_eta_squared + offset;
                if radicand <= 0.0 {
                    (1.0, 0.0)
                } else {
                    let ct = radicand.sqrt();
                    let s = (cosine - eta * ct) / (cosine + eta * ct);
                    let p = (eta * cosine - ct) / (eta * cosine + ct);
                    let f = 0.5 * (s * s + p * p);
                    let wi = -wo * inverse_eta + (cosine * inverse_eta - ct) * h;
                    (
                        f,
                        if wi.z < 0.0 {
                            self.masking.ratio(wi)
                        } else {
                            0.0
                        },
                    )
                }
            }
            None => (1.0, 0.0),
        };
        Albedo {
            reflection: f * reflected,
            loss: f * (1.0 - reflected) + (1.0 - f) * (1.0 - transmitted),
        }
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
    pub fn new<T: Send>(
        ggx: Ggx,
        [outside_eta, inside_eta]: [f64; 2],
        conductor: impl Fn(usize) -> T + Sync,
        lanes: usize,
    ) -> (T, Self) {
        let build = |eta, lanes| {
            if eta == 1.0 {
                // An index-matched interface has only straight-through delta transmission.
                AlbedoTable {
                    nodes: Box::default(),
                    average_loss: 0.0,
                    directional: None,
                    loss_cdf: Box::default(),
                }
            } else {
                AlbedoTable::base(ggx, Some(eta), lanes)
            }
        };
        let serial = || {
            (
                conductor(lanes),
                build(outside_eta, lanes),
                build(inside_eta, lanes),
            )
        };
        let (conductor, outside, inside) = if ggx.is_anisotropic() && lanes >= 2 {
            std::thread::scope(|scope| {
                // Reuse the lane building the side without total internal reflection.
                let short_side = outside_eta.max(inside_eta);
                // Share one lane between outside reflection and the conductor.
                let short_lanes = 1;
                let build_conductor = &conductor;
                match std::thread::Builder::new().spawn_scoped(scope, move || {
                    (build(short_side, short_lanes), build_conductor(short_lanes))
                }) {
                    Ok(short) => {
                        let long = build(outside_eta.min(inside_eta), lanes - short_lanes);
                        let (short, conductor) = short.join().unwrap();
                        if outside_eta >= inside_eta {
                            (conductor, short, long)
                        } else {
                            (conductor, long, short)
                        }
                    }
                    Err(_) => serial(),
                }
            })
        } else {
            serial()
        };
        // Balance exchange in projected optical measure (n² cos(theta) dω).
        // The shared budget is bounded by each side's missing single scatter.
        let budgets = [
            outside.average_loss,
            (outside_eta * outside_eta) as f32 * inside.average_loss,
        ];
        let escape = (0..128)
            .map(|i| {
                let mu = (i as f32 + 0.5) / 128.0;
                2.0 * mu * (1.0 - Interface::new(f64::from(mu), outside_eta).reflectance) / 128.0
            })
            .sum::<f32>()
            .min(1.0);
        let exchange = budgets[0].min(budgets[1]) * escape;
        let cross_probability =
            budgets.map(|budget| if budget > 0.0 { exchange / budget } else { 0.0 });
        (
            conductor,
            Self {
                sides: [outside, inside],
                cross_probability,
            },
        )
    }
}

pub(crate) fn loss_shape(table: &AlbedoTable, direction: Vec3) -> f32 {
    if table.average_loss > 0.0 {
        table.at(direction).loss / (PI * table.average_loss)
    } else {
        0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parallel_directional_tables_match_serial() {
        let cosines = vec![0.0, 0.0001, 0.1, 0.4, 0.8, 0.93, 0.96, 0.98, 0.99, 1.0];
        let ggx = Ggx::new(0.98, 1.0);
        let transition = f64::from(4.0_f32.next_up());
        for eta in [None, Some(transition), Some(transition.recip())] {
            let serial = DirectionalAlbedo::build::<false>(ggx, cosines.clone(), eta, 1);
            let parallel = DirectionalAlbedo::build::<false>(ggx, cosines.clone(), eta, 6);
            assert!(
                format!("{serial:?}") == format!("{parallel:?}"),
                "eta={eta:?}"
            );
        }
    }
    use crate::{OpenPbrBsdf, OpenPbrParams, diagnostics::white_furnace_at_azimuth};

    #[test]
    fn coat_quadrature_matches_dense_visible_normal_integration() {
        let cases = [
            (
                1.0,
                1.0,
                1.6,
                [
                    (3e-6, QUADRANT),
                    (5e-6, QUADRANT - 1e-4),
                    (0.000346, QUADRANT),
                ],
            ),
            (
                1.0,
                0.99,
                1.6,
                [
                    (3e-6, QUADRANT),
                    (1e-5, QUADRANT - 1e-4),
                    (0.000346, QUADRANT),
                ],
            ),
            (
                0.8,
                1.0,
                0.2,
                [(0.9799, 0.0), (0.9801, QUADRANT * 0.82), (0.994, QUADRANT)],
            ),
        ];
        check_coat_quadrature(cases, 65_536);
    }

    #[test]
    #[ignore = "run in release mode to screen grazing coat quadrature"]
    fn grazing_coat_quadrature_matches_dense_visible_normal_integration() {
        let cases = [0.2, 0.5, 0.8, 0.9, 0.95, 0.99, 1.0]
            .into_iter()
            .flat_map(|anisotropy| {
                [0.5, 1.6, 4.01, 10.0].map(|eta| {
                    (
                        1.0,
                        anisotropy,
                        eta,
                        [(3e-6, QUADRANT), (3e-6, 1.5697963), (0.000346, QUADRANT)],
                    )
                })
            });
        check_coat_quadrature(cases, 1_048_576);
    }

    #[test]
    #[ignore = "run in release mode to screen near-matched coat quadrature"]
    fn near_matched_coat_quadrature_matches_dense_visible_normal_integration() {
        let cases = [
            (0.025, 0.8, 0.999975_f32, 1.5636734_f32, 1.5675956),
            (0.025, 0.8, 0.99997, 1.5629973, 1.5675956),
            (0.03, 0.8, 0.99995, 1.5607455, 1.5675956),
            (0.014, 0.2, 0.999975, 1.5636735, 1.5675956),
            (0.014, 0.2, 0.99997, 1.5629973, 1.5675956),
            (0.014, 0.2, 0.99995, 1.5607455, 1.5675956),
            (0.02, 0.2, 0.9999, 1.5565398, 1.5637964),
            (0.022, 0.2, 0.99985, 1.5533373, 1.5617964),
            (0.03, 0.2, 0.9995, 1.5387738, 1.5367963),
            (0.035, 0.2, 0.999, 1.5255299, 1.5257964),
            (0.05, 0.2, 0.996, 1.4808801, 1.5427964),
            (0.06, 0.2, 0.99, 1.4282931, 1.5107964),
            (0.07, 0.2, 0.98, 1.369578, 1.5107964),
        ]
        .map(|(roughness, anisotropy, eta, theta, phi)| {
            (roughness, anisotropy, f64::from(eta), [(theta.cos(), phi)])
        });
        check_coat_quadrature(cases, 1_048_576);
    }

    fn check_coat_quadrature<const N: usize>(
        cases: impl IntoIterator<Item = (f32, f32, f64, [(f32, f32); N])>,
        count: u32,
    ) {
        for (roughness, anisotropy, eta, directions) in cases {
            let ggx = Ggx::new(roughness, anisotropy);
            let table = AlbedoTable::coat(ggx, eta, 6);
            for (mu, phi) in directions {
                let wo = direction(mu, phi);
                let (reference, reference_loss) = (0..count)
                    .map(|i| {
                        let h =
                            ggx.sample_visible(wo, SobolSampler::new([0, 0], i, 0x6827).next_2d());
                        let wi = crate::microfacet::reflect(wo, h);
                        let masking = if wi.z > 0.0 { ggx.masking(wi) } else { 0.0 };
                        let fresnel = Interface::new(f64::from(wo.dot(h)), eta).reflectance;
                        (f64::from(masking * fresnel), f64::from(1.0 - masking))
                    })
                    .fold((0.0, 0.0), |(r, l), (rs, ls)| (r + rs, l + ls));
                let reference = (reference / f64::from(count)) as f32;
                let reference_loss = (reference_loss / f64::from(count)) as f32;
                let direct = integrate_slopes::<true>(ggx, wo, Some(eta));
                let tabulated = table.at(wo);
                println!(
                    "coat eta={eta} a={anisotropy} mu={mu} phi={phi}: reflection reference={reference:.6} direct={:.6} table={:.6}, loss reference={reference_loss:.6} direct={:.6} table={:.6}",
                    direct.reflection, tabulated.reflection, direct.loss, tabulated.loss,
                );
                assert!((direct.reflection - reference).abs() <= 0.005);
                assert!((tabulated.reflection - reference).abs() <= 0.008);
                assert!((direct.loss - reference_loss).abs() <= 0.005);
                assert!((tabulated.loss - reference_loss).abs() <= 0.008);
            }
        }
    }

    #[test]
    #[ignore = "run in release mode to compare quadrature with dense VNDF integration"]
    fn critical_quadrature_reference() {
        let disks: Box<[_]> = (0..1_048_576)
            .map(|i| {
                VisibleDisk::new(cosine_sample(
                    SobolSampler::new([0, 0], i, 0x6827).next_2d(),
                ))
            })
            .collect();
        let cases: [(f32, f32, f32, f32, f32, f32); 24] = [
            (0.85, 1.0, 1.5, 1.0, 1.3_f32.cos(), QUADRANT),
            (0.85, 1.0, 1.5, 1.0, 1.55_f32.cos(), QUADRANT),
            (0.85, 1.0, 1.5, 1.0, -1.7_f32.cos(), QUADRANT),
            (0.85, 1.0, 1.5, 1.0, -2.3_f32.cos(), QUADRANT),
            (0.45, 1.0, 1.5, 1.0, -2.3_f32.cos(), 0.0),
            (
                0.17613399,
                0.51006776,
                1.0058519,
                0.0,
                0.061067276,
                1.4355341,
            ),
            (1.0, 0.8, 1.5, 1.0, 0.7093288, 0.61740005),
            (0.5907797, 1.0, 1.0077368, 1.0, 0.11557362, QUADRANT),
            (0.2, 1.0, 1.000004, 0.0, 0.002834365, QUADRANT),
            (0.6, 1.0, 1.5, 0.0, 0.74535453, 1.4994856),
            (0.6, 1.0, 1.5, 0.0, 0.6200404, 1.0154586),
            (0.25, 1.0, 1.5, 0.0, 0.7380156, 1.415534),
            (1.0, 1.0, 1.0000008, 1.0, 1e-6, 1.3940187),
            (0.6, 0.999, 1.01, 0.0, 0.10866882, 1.4812831),
            (0.4, 0.99, 1.01, 0.0, 0.13656981, 1.567864),
            (0.05, 1.0, 1.000005, 1.0, 0.001638064, 1.4747994),
            (0.1, 1.0, 1.000001, 1.0, 0.0007179065, 1.5609924),
            (
                0.10439435,
                0.99099857,
                1.000023,
                0.0,
                0.006891106,
                1.5656712,
            ),
            (
                0.20465475,
                1.0,
                1.0000037,
                0.0,
                0.0027113673,
                QUADRANT.next_down(),
            ),
            (0.17498696, 0.9866618, 1.0008858, 0.0, 0.04200705, QUADRANT),
            (0.4565158, 0.9914187, 1.0077807, 0.0, 0.12126598, QUADRANT),
            (
                0.051039204,
                0.9915392,
                1.0000056,
                1.0,
                0.0006785325,
                1.4386824,
            ),
            (
                0.09291464,
                0.68637973,
                1.0002204,
                1.0,
                0.004874513,
                1.5539298,
            ),
            (
                0.027131647,
                0.9999419,
                1.0000066,
                1.0,
                0.00021144748,
                1.1831087,
            ),
        ];
        let horizon_and_high_ior = [
            (0.065, 0.4, 1.5, 1.0, 0.0, 0.008238692, QUADRANT),
            (0.065, 0.4, 0.6666667, 1.0, 0.0, -0.008238692, QUADRANT),
            (0.065, 0.4, 1.5, 1.0, 0.0, 0.00825, 1.5697963),
            (0.03, 0.2, 1.5, 1.0, 0.0, 0.0020672777, QUADRANT),
            (0.065, 0.4, 1.7, 1.0, 0.0, 0.008238692, QUADRANT),
            (0.6, 0.2, 15.0, 1.0, 0.0, 0.98593265, 1.4107964),
            (0.6, 0.2, 15.0, 0.0, 0.0, 0.98593265, 1.4107964),
            (0.6, 0.2, 15.0, 0.0, 1.0, 0.98593265, 1.4107964),
            (
                0.7290896, 0.9999944, 7.8023567, 0.0, 0.0, -0.9594289, 0.47192487,
            ),
            (
                0.7290896, 0.9999944, 7.8023567, 0.0, 0.0, -0.9401902, 0.38577804,
            ),
            (0.4, 0.999, 10.0, 0.0, 0.0, -0.97894067, 0.5119947),
        ];
        let narrow_cones: [(f32, f32, f32, f32, f32); 14] = [
            (0.17, 0.985, 38.0, -0.99936545, 0.8485281),
            (0.17, 0.985, 40.0, -0.9994351, 0.8571054),
            (1.0, 0.95, 2.0_f32.next_up(), -0.4958226, 0.02225611),
            (0.2, 0.99, 36.0, -0.99920017, 0.7891637),
            (0.16, 0.985, 38.0, -0.99927723, 0.7860735),
            (0.17, 0.99, 40.0, -0.9995192, 0.957683),
            (0.5, 0.9999, 1.9, -0.8157258, 1.1432788),
            (0.085, 0.995, 15.0, -0.9977485, 1.4615525),
            (0.085, 0.9999944, 25.0, -0.9991728, 1.389654),
            (0.085, 0.9999944, 40.0, -0.9996631, 1.2987473),
            (0.1, 1.0, 12.0, -0.9964871, 1.4725996),
            (0.085, 1.0, 15.0, -0.99774754, 1.4610924),
            (0.085, 1.0, 25.0, -0.99917305, 1.3928021),
            (0.085, 1.0, 40.0, -0.99966276, 1.3006685),
        ];
        let narrow_alpha = Ggx::new(0.065, 0.4).narrow_alpha();
        let narrow_axis = [2.0, 2.5, 3.0, 3.5, 4.0]
            .into_iter()
            .flat_map(|relative_mu| {
                [QUADRANT, QUADRANT - 0.003]
                    .into_iter()
                    .flat_map(move |phi| {
                        [0.0, 1.0].map(|metal| {
                            (
                                0.065,
                                0.4,
                                1.5,
                                1.0 - metal,
                                metal,
                                relative_mu * narrow_alpha,
                                phi,
                            )
                        })
                    })
            });
        let mut maximum = 0.0_f32;
        let mut maximum_lookup = 0.0_f32;
        for (r, a, ior, _, metal, mu, phi) in cases
            .map(|(r, a, ior, t, mu, phi)| (r, a, ior, t, 0.0, mu, phi))
            .into_iter()
            .chain(horizon_and_high_ior)
            .chain(narrow_cones.map(|(r, a, ior, mu, phi)| (r, a, ior, 0.0, 0.0, mu, phi)))
            .chain(narrow_axis)
        {
            let ggx = Ggx::new(r, a);
            let wo = direction(mu.abs(), phi);
            let orientations = [
                Some(f64::from(ior)),
                Some(f64::from(ior.recip())),
                Some(f64::from(ior).recip()),
            ];
            let orientations: &[_] = if metal == 0.0 {
                &orientations[..if mu < 0.0 { 3 } else { 2 }]
            } else {
                &[None]
            };
            for &eta in orientations {
                let expected = integrate(ggx, wo, eta, &disks);
                let actual = integrate_slopes::<false>(ggx, wo, eta);
                let table = AlbedoTable::base(ggx, eta, 6);
                let t = table.at(wo);
                let dr = (expected.reflection - actual.reflection).abs();
                let dl = (expected.loss - actual.loss).abs();
                maximum = maximum.max(dr.max(dl));
                let table_errors = [t.reflection - expected.reflection, t.loss - expected.loss];
                maximum_lookup =
                    maximum_lookup.max(table_errors[0].abs().max(table_errors[1].abs()));
                println!(
                    "r={r} a={a} eta={eta:?} mu={mu} phi={phi}: reflection error {dr:.7}, loss error {dl:.7}, table errors {table_errors:?}"
                );
            }
        }
        println!("Maximum quadrature error {maximum:.7}, maximum table error {maximum_lookup:.7}");
        assert!(maximum < 0.005, "maximum quadrature error {maximum}");
        assert!(
            maximum_lookup < 0.01,
            "maximum table error {maximum_lookup}"
        );
    }

    #[test]
    #[ignore = "run in release mode to screen off-grid table lookups"]
    fn adversarial_dielectric_furnace_screen() {
        let disks: Box<[_]> = (0..4096)
            .map(|i| {
                let disk = cosine_sample(SobolSampler::new([0, 0], i, 0x1070).next_2d());
                VisibleDisk::new(disk)
            })
            .collect();
        let confirmation: Box<_> = (0..65_536)
            .map(|i| {
                VisibleDisk::new(cosine_sample(
                    SobolSampler::new([0, 0], i, 0x6827).next_2d(),
                ))
            })
            .collect();
        let mut worst = 0.0_f32;
        let mut band_reflection_deficit = 0.0_f32;
        let mut directions = 0;
        let mut excessive = Vec::new();
        for (case, (roughness, anisotropy, ior)) in [
            (0.05, 1.0, 1.001),
            (0.15, 1.0, 1.001),
            (0.25, 1.0, 1.5),
            (0.35, 0.99, 1.001),
            (0.35, 0.95, 1.01),
            (0.45, 0.8, 1.08),
            (0.5, 0.98, 1.01),
            (0.5, 1.0, 2.0),
            (0.6, 0.979, 1.5),
            (0.6, 0.98, 1.5),
            (0.6, 0.999, 1.01),
            (0.6, 1.0, 1.5),
            (0.6, 0.5, 2.0),
            (0.7, 0.999, 1.1),
            (0.75, 1.0, 1.035),
            (0.8, 0.8, 1.2),
            (0.8, 0.98, 1.3),
            (1.0, 0.8, 1.5),
            (1.0, 0.98, 2.0),
            (1.0, 0.999, 1.01),
            (1.0, 1.0, 1.001),
            (1.0, 1.0, 1.5),
            (1.0, 1.0, 1.0 + 7.0 * f32::EPSILON),
            (0.6, 0.979, 1.5_f32.recip()),
            (0.065, 0.4, 1.5),
            (0.6, 0.2, 15.0),
            (0.7290896, 0.9999944, 7.8023567),
            (0.4, 0.999, 10.0),
            (0.5, 0.999, 40.0),
        ]
        .into_iter()
        .chain((0..48).map(|i| {
            let mut rng = SobolSampler::new([29, 43], i, 0x6827);
            let r = 0.02 + 0.98 * rng.next_1d();
            let a = 1.0 - 0.5 * rng.next_1d().powi(3);
            let n = 1.0 + 1e-6 * 1.5e6_f32.powf(rng.next_1d());
            (r, a, n)
        }))
        .chain((0..24).map(|i| {
            let mut rng = SobolSampler::new([31, 47], i, 0x6827);
            let r = 0.02 + 0.98 * rng.next_1d();
            let a = 1.0 - 0.5 * rng.next_1d().powi(3);
            let n = 2.5 * 16.0_f32.powf(rng.next_1d());
            (r, a, n)
        }))
        .chain([0.05, 0.085, 0.1, 0.2].into_iter().flat_map(|r| {
            [0.995, 1.0].into_iter().flat_map(move |a| {
                [
                    1.9,
                    2.0_f32.next_down(),
                    2.0,
                    2.0_f32.next_up(),
                    2.1,
                    10.0,
                    12.0,
                    15.0,
                    25.0,
                    40.0,
                ]
                .map(|ior| (r, a, ior))
            })
        }))
        .chain([0.16, 0.17, 0.2].into_iter().flat_map(|r| {
            [0.95, 0.975, 0.985, 0.99]
                .into_iter()
                .flat_map(move |a| [36.0, 38.0, 40.0].map(|ior| (r, a, ior)))
        }))
        .chain([0.05, 0.2, 0.5, 1.0].into_iter().flat_map(|r| {
            [0.95, 0.9999, 1.0].into_iter().flat_map(move |a| {
                [
                    1.9,
                    2.0,
                    2.0_f32.next_up(),
                    2.01,
                    2.1,
                    2.25,
                    2.5,
                    3.0,
                    3.5,
                    4.0,
                ]
                .map(|ior| (r, a, ior))
            })
        }))
        .enumerate()
        {
            if case % 8 == 0 {
                println!(
                    "Screening from material {case}, maximum confirmed excess so far {worst:.7}"
                );
            }
            let ggx = Ggx::new(roughness, anisotropy);
            for interior in [false, true] {
                let eta = f64::from(if interior { ior.recip() } else { ior });
                let table = AlbedoTable::base(ggx, Some(eta), 6);
                let critical = Interface::critical_cosine(eta.min(eta.recip())).unwrap() as f32;
                let mut candidates = [Vec::new(), Vec::new()];
                let broad_screen = (0..1600).map(|i| {
                    let mut rng = SobolSampler::new([case as u32, 19], i, 0x3157);
                    let [u, v] = rng.next_2d();
                    let mu = match i % 4 {
                        0 => u,
                        1 => critical * (0.01 + 1.18 * u),
                        2 => critical * (0.94 + 0.12 * u),
                        _ => 0.12 * u * u,
                    }
                    .clamp(1e-6, 1.0);
                    let cone =
                        ((eta.min(eta.recip()) as f32 / (1.0 - mu * mu).sqrt()).min(1.0)).asin();
                    let phi = if i % 4 == 0 {
                        v * QUADRANT
                    } else {
                        (cone + 0.45 * (v - 0.5)).clamp(0.0, QUADRANT)
                    };
                    (mu, phi)
                });
                // Probe interiors of the actual elevation cells around
                // the critical cone, with azimuths on either side of it.
                let cone_cells = table
                    .directional
                    .as_ref()
                    .unwrap()
                    .rows
                    .windows(2)
                    .filter(|pair| {
                        ior >= 1.9
                            && pair[0].cosine < critical + 0.25 * (1.0 - critical)
                            && pair[1].cosine > critical - 3.0 * (1.0 - critical)
                    })
                    .flat_map(|pair| {
                        [0.25, 0.5, 0.67, 0.85]
                            .map(|t| pair[0].cosine + t * (pair[1].cosine - pair[0].cosine))
                    })
                    .flat_map(|mu| {
                        let cone = ((eta.min(eta.recip()) as f32 / (1.0 - mu * mu).sqrt())
                            .min(1.0))
                        .asin();
                        // Convert the narrow slope width to an azimuth span
                        // at this elevation, keeping fixed probes as well.
                        let span = ggx.narrow_alpha().atan2((1.0 - mu * mu).sqrt());
                        [
                            -0.16,
                            -0.08,
                            -0.02,
                            0.0,
                            0.02,
                            0.08,
                            0.16,
                            -span,
                            -0.5 * span,
                            0.5 * span,
                            span,
                        ]
                        .map(|offset| (mu, (cone + offset).clamp(0.0, QUADRANT)))
                    });
                for (mu, phi) in broad_screen.chain(cone_cells) {
                    directions += 1;
                    let wo = direction(mu, phi);
                    let expected = integrate(ggx, wo, Some(eta), &disks);
                    let actual = table.at(wo);
                    let excesses = [
                        expected.reflection - actual.reflection,
                        actual.loss - expected.loss,
                    ];
                    for (cases, excess) in candidates.iter_mut().zip(excesses) {
                        if excess > 0.005 {
                            cases.push((excess, mu, phi));
                        }
                    }
                }
                for (transmission, candidates) in candidates.iter_mut().enumerate() {
                    candidates.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
                    let bsdf = OpenPbrBsdf::new(&OpenPbrParams {
                        base_color: [1.0; 3],
                        specular_roughness: roughness,
                        specular_roughness_anisotropy: anisotropy,
                        specular_ior: ior,
                        transmission_weight: transmission as f32,
                        ..OpenPbrParams::default()
                    })
                    .unwrap();
                    for &(_, mu, phi) in candidates.iter().take(12) {
                        let wo = direction(mu, phi);
                        let expected = integrate(ggx, wo, Some(eta), &confirmation);
                        let actual = table.at(wo);
                        let estimate = if transmission == 0 {
                            expected.reflection - actual.reflection
                        } else {
                            actual.loss - expected.loss
                        };
                        if transmission == 0 && (1.9..=4.0).contains(&ior) {
                            band_reflection_deficit = band_reflection_deficit.max(estimate);
                        }
                        if estimate < 0.007 {
                            continue;
                        }
                        let theta = if interior { (-mu).acos() } else { mu.acos() };
                        let evaluate = |seed, count| {
                            white_furnace_at_azimuth(&bsdf, &[theta], phi, count, seed)
                                .unwrap()
                                .samples[0]
                                .directional_albedo
                                .luminance()
                        };
                        let first = evaluate(1451, 65_536);
                        let excess = if first > 1.007 {
                            (evaluate(1451, 262_144) + evaluate(57433, 262_144)) * 0.5 - 1.0
                        } else {
                            first - 1.0
                        };
                        worst = worst.max(excess);
                        if excess > 0.01 {
                            let failure = (
                                roughness,
                                anisotropy,
                                ior,
                                interior,
                                transmission,
                                mu,
                                phi,
                                estimate,
                                excess,
                            );
                            println!("Excessive furnace sample {failure:?}");
                            excessive.push(failure);
                        }
                    }
                }
            }
        }
        println!(
            "{directions} directional lookups screened, maximum confirmed furnace excess {worst:.7}"
        );
        println!(
            "Maximum confirmed reflection deficit for IOR 1.9 through 4: {band_reflection_deficit:.7}"
        );
        assert!(excessive.is_empty(), "{excessive:#?}");
    }
}
