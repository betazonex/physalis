use std::f64::consts::TAU;

use physalis_bsdf::{OpenPbrBsdf, OpticalCoefficients};
use physalis_math::{Onb, Ray, Rgb, Sampler, Vec3};
use physalis_scene::Hit;

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct BoundaryId {
    pub mesh: usize,
    pub instance: Option<usize>,
}

impl From<Hit> for BoundaryId {
    fn from(hit: Hit) -> Self {
        Self {
            mesh: hit.mesh_index,
            instance: hit.instance_index,
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) struct MaterialMedia {
    pub probability: f32,
    pub solid: bool,
    pub transmission: OpticalCoefficients,
    pub subsurface: OpticalCoefficients,
}

impl MaterialMedia {
    pub fn new(bsdf: &OpenPbrBsdf) -> Self {
        let (params, _) = bsdf.source();
        let solid = !params.geometry_thin_walled && params.base_metalness < 1.0;
        let probability = if solid {
            ((1.0 - f64::from(params.transmission_weight)) * f64::from(params.subsurface_weight))
                as f32
        } else {
            0.0
        };
        Self {
            probability,
            solid: solid && (probability > 0.0 || params.transmission_weight > 0.0),
            transmission: OpticalCoefficients::transmission(params),
            subsurface: OpticalCoefficients::subsurface(params),
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) struct Medium {
    pub boundary: BoundaryId,
    pub material: usize,
    pub ior: f64,
    pub exterior_ior: f64,
    pub coefficients: OpticalCoefficients,
    pub subsurface: bool,
    pub entry_normal: Vec3,
    pub strength: f64,
}

#[derive(Clone, Default)]
pub(crate) struct MediumStack {
    inline: [Option<Medium>; 8],
    inline_len: usize,
    overflow: Vec<Medium>,
}

impl MediumStack {
    pub fn current(&self) -> Option<Medium> {
        self.overflow
            .last()
            .copied()
            .or_else(|| self.inline_len.checked_sub(1).and_then(|i| self.inline[i]))
    }

    pub fn push(&mut self, medium: Medium) {
        if self.inline_len < self.inline.len() {
            self.inline[self.inline_len] = Some(medium);
            self.inline_len += 1;
        } else {
            self.overflow.push(medium);
        }
    }

    pub fn find(&self, boundary: BoundaryId) -> Option<Medium> {
        self.media()
            .rev()
            .find(|medium| medium.boundary == boundary)
    }

    pub fn after_exit(&self, boundary: BoundaryId) -> Option<Medium> {
        let mut media = self.media().rev();
        let top = media.next()?;
        if top.boundary == boundary {
            media.next()
        } else {
            Some(top)
        }
    }

    pub fn remove(&mut self, boundary: BoundaryId) {
        if let Some(index) = self
            .overflow
            .iter()
            .rposition(|medium| medium.boundary == boundary)
        {
            self.overflow.remove(index);
        } else if let Some(index) = self.inline[..self.inline_len]
            .iter()
            .rposition(|medium| medium.is_some_and(|medium| medium.boundary == boundary))
        {
            self.inline.copy_within(index + 1..self.inline_len, index);
            let last = self.inline_len - 1;
            if self.overflow.is_empty() {
                self.inline[last] = None;
                self.inline_len -= 1;
            } else {
                self.inline[last] = Some(self.overflow.remove(0));
            }
        }
    }

    fn media(&self) -> impl DoubleEndedIterator<Item = Medium> + '_ {
        self.inline[..self.inline_len]
            .iter()
            .flatten()
            .copied()
            .chain(self.overflow.iter().copied())
    }
}

pub(crate) fn extinction(coefficients: OpticalCoefficients) -> [f64; 3] {
    let absorption = coefficients.absorption.to_array();
    let scattering = coefficients.scattering.to_array();
    std::array::from_fn(|i| f64::from(absorption[i]) + f64::from(scattering[i]))
}

fn beer(rate: f64, distance: f64) -> f64 {
    if rate == 0.0 {
        1.0
    } else {
        (-rate * distance).exp()
    }
}

pub(crate) fn transmittance(coefficients: OpticalCoefficients, distance: f64) -> Rgb {
    Rgb::from_array(extinction(coefficients).map(|rate| beer(rate, distance) as f32))
}

#[derive(Clone, Copy)]
pub(crate) struct FlightProposal {
    guided_probability: f64,
    scale: f64,
}

impl Default for FlightProposal {
    fn default() -> Self {
        Self {
            guided_probability: 0.0,
            scale: 1.0,
        }
    }
}

pub(crate) struct Flight {
    pub distance: f64,
    pub weight: Rgb,
    pub scattered: bool,
}

pub(crate) fn sample_flight(
    coefficients: OpticalCoefficients,
    limit: f64,
    throughput: Rgb,
    proposal: FlightProposal,
    sampler: &mut impl Sampler,
) -> Flight {
    let scattering = coefficients.scattering.to_array().map(f64::from);
    let rates = extinction(coefficients);
    let channels = throughput.to_array().map(f64::from);
    let floor = channels.into_iter().fold(0.0, f64::max) * 1e-6;
    let masses = channels.map(|value| value.max(floor));
    let sum: f64 = masses.iter().sum();
    if sum == 0.0 {
        return Flight {
            distance: limit,
            weight: Rgb::ZERO,
            scattered: false,
        };
    }
    // Use integer cuts for both sampling and the PDF. In particular, a
    // channel near the probability floor can occupy very few strata.
    const STRATA: f64 = 4_294_967_296.0;
    let cuts = [
        0,
        (masses[0] / sum * STRATA).round() as u64,
        ((masses[0] + masses[1]) / sum * STRATA).round() as u64,
        STRATA as u64,
    ];
    let guided = std::array::from_fn::<_, 3, _>(|i| {
        ((cuts[i + 1] - cuts[i]) as f64 * proposal.guided_probability).round() as u64
    });
    let draw = u64::from(sampler.next_u32());
    let channel = usize::from(draw >= cuts[1]) + usize::from(draw >= cuts[2]);
    let rate = rates[channel]
        * if draw - cuts[channel] < guided[channel] {
            proposal.scale
        } else {
            1.0
        };
    // Center each 32-bit distance stratum so neither endpoint can be sampled.
    let u = (f64::from(sampler.next_u32()) + 0.5) / STRATA;
    let candidate = if rate > 0.0 {
        -(-u).ln_1p() / rate
    } else {
        f64::INFINITY
    };
    let scattered = candidate < limit;
    let distance = candidate.min(limit);
    let physical = rates.map(|rate| beer(rate, distance));
    let density = (0..3)
        .map(|i| {
            let ordinary = physical[i] * if scattered { rates[i] } else { 1.0 };
            let stretched = if guided[i] == 0 {
                0.0
            } else {
                let rate = rates[i] * proposal.scale;
                beer(rate, distance) * if scattered { rate } else { 1.0 }
            };
            let ordinary_count = cuts[i + 1] - cuts[i] - guided[i];
            (ordinary_count as f64 * ordinary + guided[i] as f64 * stretched) / STRATA
        })
        .sum::<f64>();
    let weight = if density > 0.0 {
        Rgb::from_array(std::array::from_fn(|i| {
            if channels[i] == 0.0 {
                0.0
            } else {
                (physical[i] * if scattered { scattering[i] } else { 1.0 } / density) as f32
            }
        }))
    } else {
        Rgb::ZERO
    };
    Flight {
        distance,
        weight,
        scattered,
    }
}

pub(crate) fn phase(cosine: f32, g: f64) -> f64 {
    let cosine = f64::from(cosine).clamp(-1.0, 1.0);
    let denominator = (1.0 - g).powi(2) + 2.0 * g * (1.0 - cosine);
    (1.0 - g * g) / (2.0 * TAU * denominator * denominator.sqrt())
}

fn polar(axis: Vec3, cosine: f64, azimuth: f32) -> Vec3 {
    let cosine = cosine.clamp(-1.0, 1.0);
    let sin_theta = (1.0 - cosine * cosine).sqrt();
    let (sin_phi, cos_phi) = (TAU * f64::from(azimuth)).sin_cos();
    Onb::from_normal(axis)
        .to_world(Vec3::new(
            (sin_theta * cos_phi) as f32,
            (sin_theta * sin_phi) as f32,
            cosine as f32,
        ))
        .normalize()
}

fn sample_hg(incoming: Vec3, g: f64, [u, azimuth]: [f32; 2]) -> Vec3 {
    let a = 1.0 - 2.0 * f64::from(u);
    // Expanded HG inverse CDF avoids cancellation around isotropic scatter.
    let cosine = (a + 0.5 * g * (a * a + 3.0) + g * g * a + 0.5 * g.powi(3) * (a * a - 1.0))
        / (1.0 + g * a).powi(2);
    polar(incoming, cosine, azimuth)
}

pub(crate) fn diffusion_root(coefficients: OpticalCoefficients) -> f64 {
    let albedo = coefficients
        .scattering
        .to_array()
        .into_iter()
        .zip(extinction(coefficients))
        .filter(|&(_, rate)| rate > 0.0)
        .map(|(scatter, rate)| f64::from(scatter) / rate)
        .fold(0.0, f64::max);
    if albedo <= 0.0 || albedo >= 0.99999 {
        return 0.0;
    }
    let mut low = 0.0_f64;
    // The root approaches one at low albedo. Cap k so the exit-facing
    // rate stays at least 5% of the nominal rate and the angular density
    // remains bounded. The estimator evaluates the resulting proposal.
    let mut high = 0.95;
    for _ in 0..24 {
        let k = (low + high) * 0.5;
        if albedo * k.atanh() < k {
            low = k;
        } else {
            high = k;
        }
    }
    (low + high) * 0.5
}

pub(crate) struct PhaseProposal {
    normal: Vec3,
    k: f64,
    log_ratio: f64,
}

impl PhaseProposal {
    pub fn new(medium: Medium) -> Self {
        let k = medium.strength;
        Self {
            normal: medium.entry_normal,
            k,
            log_ratio: k.ln_1p() - (-k).ln_1p(),
        }
    }

    fn rate_scale(&self, direction: Vec3) -> f64 {
        1.0 - self.k * f64::from(self.normal.dot(direction)).clamp(-1.0, 1.0)
    }

    fn guided_pdf(&self, direction: Vec3) -> f64 {
        self.k / (TAU * self.log_ratio * self.rate_scale(direction))
    }

    pub fn pdf(&self, incoming: Vec3, direction: Vec3, g: f64) -> f64 {
        let physical = phase(incoming.dot(direction), g);
        if self.k == 0.0 {
            physical
        } else {
            0.5 * (physical + self.guided_pdf(direction))
        }
    }

    pub fn sample(
        &self,
        incoming: Vec3,
        g: f64,
        [u, azimuth]: [f32; 2],
    ) -> (Vec3, FlightProposal, bool) {
        if self.k == 0.0 {
            return (
                sample_hg(incoming, g, [u, azimuth]),
                FlightProposal::default(),
                false,
            );
        }
        let dwivedi_guided = u >= 0.5;
        let direction = if dwivedi_guided {
            let u = f64::from(2.0 * u - 1.0);
            let cosine = (1.0 - (1.0 + self.k) * (-u * self.log_ratio).exp()) / self.k;
            polar(self.normal, cosine, azimuth)
        } else {
            sample_hg(incoming, g, [2.0 * u, azimuth])
        };
        let proposal = FlightProposal {
            guided_probability: 0.5 * self.guided_pdf(direction) / self.pdf(incoming, direction, g),
            scale: self.rate_scale(direction),
        };
        (direction, proposal, dwivedi_guided)
    }
}

pub(crate) fn spawn_volume_ray(position: Vec3, direction: Vec3) -> Ray {
    Ray::new(position, direction)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct FlightDraw(std::array::IntoIter<u32, 2>);

    impl Sampler for FlightDraw {
        fn next_1d(&mut self) -> f32 {
            (self.next_u32() >> 8) as f32 / 16_777_216.0
        }

        fn next_u32(&mut self) -> u32 {
            self.0.next().unwrap()
        }
    }

    #[test]
    fn rare_transparent_channel_uses_actual_stratum_mass() {
        const STRATA: f64 = 4_294_967_296.0;
        const RED_COUNT: u32 = 2147;
        const GREEN_END: u32 = 2_147_484_722;
        const GREEN_GUIDED: u32 = 644_244_773;
        let coefficients = OpticalCoefficients {
            absorption: Rgb::ZERO,
            scattering: Rgb::new(0.0, 100.0, 100.0),
            anisotropy: 0.0,
        };
        let proposal = FlightProposal {
            guided_probability: 0.3,
            scale: 0.5,
        };
        let flight = |draw| {
            sample_flight(
                coefficients,
                1.0,
                Rgb::new(1e-6, 1.0, 1.0),
                proposal,
                &mut FlightDraw([draw, 1 << 31].into_iter()),
            )
        };

        let red = flight(RED_COUNT - 1);
        assert!(!red.scattered);
        let survival = f64::from(red.weight.to_array()[0]) * f64::from(RED_COUNT) / STRATA;
        assert!((survival - 1.0).abs() < 1e-7);

        let stretched = flight(RED_COUNT);
        let ordinary = flight(RED_COUNT + GREEN_GUIDED);
        assert!(stretched.scattered && ordinary.scattered);
        assert!((stretched.distance - 2.0 * ordinary.distance).abs() < 1e-15);

        let blue_guided = (f64::from(u32::MAX - GREEN_END + 1) * 0.3).round();
        let stretched_mass = (f64::from(GREEN_GUIDED) + blue_guided) / STRATA;
        let ordinary_mass = 1.0 - f64::from(RED_COUNT) / STRATA - stretched_mass;
        let recovered_collision_density = |flight: &Flight| {
            let target = 100.0 * (-100.0 * flight.distance).exp();
            let mixture =
                ordinary_mass * target + stretched_mass * 50.0 * (-50.0 * flight.distance).exp();
            assert_eq!(flight.weight.to_array()[0], 0.0);
            f64::from(flight.weight.to_array()[1]) * mixture / target
        };
        let stretched_collision = recovered_collision_density(&stretched);
        let ordinary_collision = recovered_collision_density(&ordinary);
        assert!((stretched_collision - 1.0).abs() < 1e-7);
        assert!((ordinary_collision - 1.0).abs() < 1e-7);
        println!(
            "Rare red channel: {RED_COUNT}/2^32 strata, survival {survival:.9}; collision density ratios {stretched_collision:.9} stretched and {ordinary_collision:.9} ordinary"
        );
    }

    #[test]
    fn overlapping_boundaries_preserve_stack_order_through_overflow() {
        let id = |mesh| BoundaryId {
            mesh,
            instance: Some(0),
        };
        let mut stack = MediumStack::default();
        for mesh in 0..10 {
            stack.push(Medium {
                boundary: id(mesh),
                material: mesh,
                ior: 1.5,
                exterior_ior: 1.0,
                coefficients: OpticalCoefficients::default(),
                subsurface: false,
                entry_normal: Vec3::Y,
                strength: 0.0,
            });
            if mesh < 8 {
                assert_eq!(stack.overflow.capacity(), 0);
            }
        }
        stack.remove(id(2));
        assert!(stack.find(id(2)).is_none());
        assert_eq!(stack.after_exit(id(9)).unwrap().material, 8);
        stack.remove(id(9));
        assert_eq!(stack.current().unwrap().material, 8);
        for mesh in [8, 7, 6, 5, 4, 3, 1, 0] {
            assert_eq!(stack.current().unwrap().material, mesh);
            stack.remove(id(mesh));
        }
        assert!(stack.current().is_none());
    }
}
