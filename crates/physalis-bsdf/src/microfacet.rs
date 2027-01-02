use std::f32::consts::{PI, TAU};

use physalis_math::{DVec3, Vec3};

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
    pub transmitted_cosine: f64,
}

impl Interface {
    pub fn critical_cosine(eta: f64) -> Option<f64> {
        if eta < 1.0 {
            Some((1.0 - eta * eta).sqrt())
        } else {
            None
        }
    }

    pub fn new(cosine: f64, eta: f64) -> Self {
        if eta == 1.0 {
            return Self {
                reflectance: 0.0,
                transmitted_cosine: cosine,
            };
        }
        let co = cosine.clamp(0.0, 1.0);
        let sin_t_squared = (1.0 - co * co) / (eta * eta);
        if sin_t_squared >= 1.0 {
            return Self {
                reflectance: 1.0,
                transmitted_cosine: 0.0,
            };
        }
        let ct = (1.0 - sin_t_squared).sqrt();
        Self {
            reflectance: dielectric_fresnel(co, ct, 1.0, eta),
            transmitted_cosine: ct,
        }
    }

    pub fn refract(&self, wo: Vec3, h: Vec3, eta: f64) -> Vec3 {
        let wo = wo.as_dvec3().normalize();
        let h = h.as_dvec3().normalize();
        (-wo / eta + (wo.dot(h) / eta - self.transmitted_cosine) * h).as_vec3()
    }
}

pub(crate) fn dielectric_fresnel(co: f64, ct: f64, incident: f64, transmitted: f64) -> f32 {
    let s = (incident * co - transmitted * ct) / (incident * co + transmitted * ct);
    let p = (transmitted * co - incident * ct) / (transmitted * co + incident * ct);
    (0.5 * (s * s + p * p)) as f32
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct Ggx {
    alpha: f32,
    alpha_x: f32,
    alpha_y: f32,
    anisotropic: bool,
}

impl Ggx {
    pub fn new(roughness: f32, anisotropy: f32) -> Self {
        let roughness_squared = roughness * roughness;
        let alpha = roughness_squared.max(1e-4);
        if anisotropy == 0.0 {
            return Self {
                alpha,
                alpha_x: alpha,
                alpha_y: alpha,
                anisotropic: false,
            };
        }
        let aspect = 1.0 - anisotropy;
        let tangent = roughness_squared * (2.0 / (1.0 + aspect * aspect)).sqrt();
        let alpha_x = tangent.max(1e-4);
        let alpha_y = (aspect * tangent).max(1e-4);
        Self {
            alpha,
            alpha_x,
            alpha_y,
            anisotropic: alpha_x != alpha_y,
        }
    }

    pub fn is_anisotropic(self) -> bool {
        self.anisotropic
    }

    pub fn wide_alpha(self) -> f32 {
        self.alpha_x
    }

    pub fn narrow_alpha(self) -> f32 {
        self.alpha_y
    }

    pub fn plane_alpha(self, axis: Vec3) -> f32 {
        if self.anisotropic {
            (axis.x / self.alpha_x).hypot(axis.y / self.alpha_y).recip()
        } else {
            self.alpha
        }
    }

    pub fn density(self, h: Vec3) -> f32 {
        if self.anisotropic {
            let denominator =
                Vec3::new(h.x / self.alpha_x, h.y / self.alpha_y, h.z).length_squared();
            return (PI * self.alpha_x * self.alpha_y * denominator * denominator).recip();
        }
        let alpha_hz = self.alpha * h.z;
        let denominator = h.x * h.x + h.y * h.y + alpha_hz * alpha_hz;
        self.alpha * self.alpha / (PI * denominator * denominator)
    }

    fn stretch_length(self, w: Vec3) -> f32 {
        Vec3::new(self.alpha_x * w.x, self.alpha_y * w.y, w.z).length()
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

    // Separable Smith G2 / (cos_o cos_i) for the OpenPBR coat.
    pub fn separable_geometry_over_cosines(self, wo: Vec3, wi: Vec3) -> f32 {
        4.0 / (self.masking_denominator(wo) * self.masking_denominator(wi))
    }

    // G2 / G1(wo) for the coat's visible-normal quadrature.
    pub fn masking(self, wi: Vec3) -> f32 {
        2.0 * wi.z / self.masking_denominator(wi)
    }

    pub fn outgoing_masking(self, wo: Vec3) -> OutgoingMasking {
        OutgoingMasking {
            ggx: self,
            cosine: wo.z,
            length: self.stretch_length(wo),
        }
    }

    pub fn reflection_pdf(self, wo: Vec3, h: Vec3) -> f32 {
        self.density(h) / (2.0 * self.masking_denominator(wo))
    }

    pub fn visible_pdf(self, wo: Vec3, h: Vec3, cosine: f32) -> f32 {
        let cosine = if self.anisotropic { cosine } else { wo.dot(h) };
        2.0 * self.density(h) * cosine / self.masking_denominator(wo)
    }

    // Heitz's projected-disk construction of the GGX visible-normal distribution.
    pub fn sample_visible(self, wo: Vec3, u: [f32; 2]) -> Vec3 {
        self.visible_sampler(wo).sample(cosine_sample(u))
    }

    pub fn sample_visible_with_cosine(self, wo: Vec3, u: [f32; 2]) -> (Vec3, f64) {
        self.visible_sampler(wo).sample_disk_with_cosine(
            &VisibleDisk::new(cosine_sample(u)),
            wo.as_dvec3().normalize(),
        )
    }

    pub fn visible_sampler(self, wo: Vec3) -> VisibleSampler {
        let view = Vec3::new(self.alpha_x * wo.x, self.alpha_y * wo.y, wo.z).normalize();
        let tangent = if self.anisotropic {
            Vec3::new(-view.y, view.x, 0.0)
                .try_normalize()
                .unwrap_or(Vec3::X)
        } else if view.z < 0.99999 {
            Vec3::new(-view.y, view.x, 0.0).normalize()
        } else {
            // Keep the basis orthogonal even for nearly normal views.
            Vec3::new(view.z, 0.0, -view.x).normalize()
        };
        VisibleSampler {
            view,
            tangent,
            bitangent: view.cross(tangent),
            alpha_x: self.alpha_x,
            alpha_y: self.alpha_y,
        }
    }
}

pub(crate) struct OutgoingMasking {
    ggx: Ggx,
    cosine: f32,
    length: f32,
}

impl OutgoingMasking {
    pub fn ratio(&self, wi: Vec3) -> f32 {
        let mu = wi.z.abs();
        ((self.cosine + self.length) * mu
            / (self.cosine * self.ggx.stretch_length(wi) + mu * self.length))
            .min(1.0)
    }
}

pub(crate) struct VisibleSampler {
    view: Vec3,
    tangent: Vec3,
    bitangent: Vec3,
    alpha_x: f32,
    alpha_y: f32,
}

pub(crate) struct VisibleDisk {
    x: f32,
    y: f32,
    edge: f32,
}

impl VisibleDisk {
    pub fn new(disk: Vec3) -> Self {
        Self {
            x: disk.x,
            y: disk.y,
            edge: (1.0 - disk.x * disk.x).max(0.0).sqrt(),
        }
    }
}

impl VisibleSampler {
    pub fn sample(&self, disk: Vec3) -> Vec3 {
        self.sample_disk(&VisibleDisk::new(disk))
    }

    pub fn sample_disk(&self, disk: &VisibleDisk) -> Vec3 {
        let blend = 0.5 * (1.0 + self.view.z);
        let y = (1.0 - blend) * disk.edge + blend * disk.y;
        let z = (1.0 - disk.x * disk.x - y * y).max(0.0).sqrt();
        let normal = disk.x * self.tangent + y * self.bitangent + z * self.view;
        Vec3::new(
            self.alpha_x * normal.x,
            self.alpha_y * normal.y,
            normal.z.max(0.0),
        )
        .normalize()
    }

    pub fn sample_disk_with_cosine(&self, disk: &VisibleDisk, wo: DVec3) -> (Vec3, f64) {
        let blend = 0.5 * (1.0 + self.view.z);
        let y = (1.0 - blend) * disk.edge + blend * disk.y;
        let z = (1.0 - disk.x * disk.x - y * y).max(0.0).sqrt();
        let normal = disk.x * self.tangent + y * self.bitangent + z * self.view;
        let half = DVec3::new(
            f64::from(self.alpha_x) * f64::from(normal.x),
            f64::from(self.alpha_y) * f64::from(normal.y),
            f64::from(normal.z.max(0.0)),
        )
        .normalize();
        (half.as_vec3(), wo.dot(half).clamp(0.0, 1.0))
    }
}

// Normalize in f64 before adding to avoid cancellation at grazing angles.
// The sum length gives a reciprocal half-angle cosine near the critical angle.
pub(crate) fn reflection_half(wo: Vec3, wi: Vec3) -> Option<(Vec3, f64)> {
    let sum = wo.as_dvec3().normalize() + wi.as_dvec3().normalize();
    let length = sum.length();
    if length == 0.0 {
        return None;
    }
    let h = (sum / length).as_vec3();
    (h.z > 0.0).then_some((h, (0.5 * length).min(1.0)))
}

pub(crate) struct Refraction {
    pub half: Vec3,
    pub cos_out: f64,
    pub jacobian: f32,
    pub fresnel: f32,
}

impl Refraction {
    pub fn new(wo: Vec3, wi: Vec3, [incident, transmitted]: [f64; 2]) -> Option<Self> {
        // In either direction the same index-weighted vectors cancel near
        // index matching. Use that common sum for the normal and Jacobian.
        let wo = wo.as_dvec3().normalize();
        let wi = wi.as_dvec3().normalize();
        let sum = incident * wo + transmitted * wi;
        let half = sum.try_normalize()? * sum.z.signum();
        let cos_out = wo.dot(half);
        let cos_in = -wi.dot(half);
        if half.z <= 0.0 || cos_out <= 0.0 || cos_in <= 0.0 {
            return None;
        }
        Some(Self {
            half: half.as_vec3(),
            cos_out,
            jacobian: (transmitted * transmitted * cos_in / sum.length_squared()) as f32,
            fresnel: dielectric_fresnel(cos_out, cos_in, incident, transmitted),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn openpbr_ggx_widths_preserve_rms_until_clamped() {
        let roughness = 0.5_f32;
        for anisotropy in [0.0, 0.35, 0.85] {
            let ggx = Ggx::new(roughness, anisotropy);
            assert!((ggx.alpha_y / ggx.alpha_x - (1.0 - anisotropy)).abs() < 1e-6);
            let rms = (0.5 * (ggx.alpha_x.powi(2) + ggx.alpha_y.powi(2))).sqrt();
            assert!((rms - roughness.powi(2)).abs() < 1e-6);
        }
        assert_eq!(Ggx::new(roughness, 1.0).alpha_y, 1e-4);
    }
}
