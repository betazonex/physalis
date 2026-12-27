use std::f32::consts::{PI, TAU};

use physalis_math::Vec3;

pub(crate) fn cosine_sample([u, v]: [f32; 2]) -> Vec3 {
    let (sin, cos) = (TAU * v).sin_cos();
    let radius = u.sqrt();
    Vec3::new(radius * cos, radius * sin, (1.0 - u).sqrt())
}

pub(crate) fn reflect(wo: Vec3, h: Vec3) -> Vec3 {
    2.0 * wo.dot(h) * h - wo
}

/// The microfacet interface shared by Fresnel and Snell's law.
pub(crate) struct Interface {
    pub reflectance: f32,
    pub transmitted_cosine: f32,
}

impl Interface {
    pub fn new(cosine: f32, eta: f32) -> Self {
        if eta == 1.0 {
            return Self {
                reflectance: 0.0,
                transmitted_cosine: cosine,
            };
        }
        let co = f64::from(cosine.clamp(0.0, 1.0));
        let eta = f64::from(eta);
        let sin_t_squared = (1.0 - co * co) / (eta * eta);
        if sin_t_squared >= 1.0 {
            return Self {
                reflectance: 1.0,
                transmitted_cosine: 0.0,
            };
        }
        let ct = (1.0 - sin_t_squared).sqrt();
        let s = (co - eta * ct) / (co + eta * ct);
        let p = (eta * co - ct) / (eta * co + ct);
        Self {
            reflectance: (0.5 * (s * s + p * p)) as f32,
            transmitted_cosine: ct as f32,
        }
    }

    pub fn refract(&self, wo: Vec3, h: Vec3, eta: f32) -> Vec3 {
        -wo / eta + (wo.dot(h) / eta - self.transmitted_cosine) * h
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct Ggx {
    alpha: f32,
}

impl Ggx {
    pub fn new(roughness: f32) -> Self {
        Self {
            alpha: (roughness * roughness).max(1e-4),
        }
    }

    pub fn density(self, h: Vec3) -> f32 {
        let alpha_hz = self.alpha * h.z;
        let denominator = h.x * h.x + h.y * h.y + alpha_hz * alpha_hz;
        self.alpha * self.alpha / (PI * denominator * denominator)
    }

    fn stretch_length(self, w: Vec3) -> f32 {
        Vec3::new(self.alpha * w.x, self.alpha * w.y, w.z).length()
    }

    fn masking_denominator(self, wo: Vec3) -> f32 {
        wo.z + self.stretch_length(wo)
    }

    fn correlated_denominator(self, wo: Vec3, wi: Vec3) -> f32 {
        wo.z * self.stretch_length(wi) + wi.z.abs() * self.stretch_length(wo)
    }

    // Smith G2 / (cos_o cos_i), with the cosine factors cancelled.
    pub fn geometry_over_cosines(self, wo: Vec3, wi: Vec3) -> f32 {
        2.0 / self.correlated_denominator(wo, wi)
    }

    pub fn geometry_over_masking(self, wo: Vec3, wi: Vec3) -> f32 {
        self.masking_denominator(wo) * wi.z.abs() / self.correlated_denominator(wo, wi)
    }

    pub fn reflection_pdf(self, wo: Vec3, h: Vec3) -> f32 {
        self.density(h) / (2.0 * self.masking_denominator(wo))
    }

    pub fn visible_pdf(self, wo: Vec3, h: Vec3) -> f32 {
        2.0 * self.density(h) * wo.dot(h) / self.masking_denominator(wo)
    }

    // Heitz's projected-disk construction of the GGX visible-normal distribution.
    pub fn sample_visible(self, wo: Vec3, u: [f32; 2]) -> Vec3 {
        let view = Vec3::new(self.alpha * wo.x, self.alpha * wo.y, wo.z).normalize();
        let tangent = if view.z < 0.99999 {
            Vec3::new(-view.y, view.x, 0.0).normalize()
        } else {
            // Keep the basis orthogonal even for nearly normal views.
            Vec3::new(view.z, 0.0, -view.x).normalize()
        };
        let bitangent = view.cross(tangent);
        let disk = cosine_sample(u);
        let edge = (1.0 - disk.x * disk.x).max(0.0).sqrt();
        let blend = 0.5 * (1.0 + view.z);
        let y = (1.0 - blend) * edge + blend * disk.y;
        let z = (1.0 - disk.x * disk.x - y * y).max(0.0).sqrt();
        let normal = disk.x * tangent + y * bitangent + z * view;
        Vec3::new(
            self.alpha * normal.x,
            self.alpha * normal.y,
            normal.z.max(0.0),
        )
        .normalize()
    }
}

pub(crate) fn reflection_half(wo: Vec3, wi: Vec3) -> Option<Vec3> {
    let h = (wo + wi).try_normalize()?;
    (h.z > 0.0).then_some(h)
}

pub(crate) struct Refraction {
    pub half: Vec3,
    /// The squared half-vector Jacobian denominator.
    pub denominator: f32,
    pub cos_in: f32,
    pub fresnel: f32,
}

impl Refraction {
    pub fn new(wo: Vec3, wi: Vec3, eta: f32) -> Option<Self> {
        // Near matched indices, the tangential components nearly cancel.
        let sum = wo.as_dvec3() + f64::from(eta) * wi.as_dvec3();
        let half = (sum.try_normalize()? * sum.z.signum()).as_vec3();
        let cos_out = wo.dot(half);
        let cos_in = -wi.dot(half);
        if half.z <= 0.0 || cos_out <= 0.0 || cos_in <= 0.0 {
            return None;
        }
        let fresnel = Interface::new(cos_out, eta).reflectance;
        Some(Self {
            half,
            denominator: sum.length_squared() as f32,
            cos_in,
            fresnel,
        })
    }
}
