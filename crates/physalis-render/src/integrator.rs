use physalis_bsdf::OpenPbrBsdf;
use physalis_math::{DVec3, IndependentSampler, Onb, Ray, Rgb, Sampler, SobolSampler, Vec3};
use physalis_scene::{Hit as SurfaceHit, Light, LightPdf};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::framebuffer::pixel_count;
use crate::{
    CompiledScene, Emission, Framebuffer, Hit, LightSource, Miss, Nee, NoOpRecorder, PathRecorder,
    PathTracer, PixelTrace, PrimaryRay, RenderError, Scatter, Terminate, TerminateReason,
};

/// Sample sequence used to generate primary rays and scattering decisions.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SamplerKind {
    /// An independent PCG stream for each pixel sample.
    Independent,
    /// An Owen-scrambled Sobol sequence with independent fallback dimensions.
    #[default]
    Sobol,
}

/// Settings shared by full-frame renders and pixel re-traces.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct RenderConfig {
    /// Image width in pixels.
    pub width: u32,
    /// Image height in pixels.
    pub height: u32,
    /// Number of primary samples per pixel.
    pub spp: u32,
    /// Maximum number of surface scattering events. Zero allows only primary emission.
    pub max_bounces: u32,
    /// First zero-based surface bounce eligible for Russian roulette.
    pub rr_start_bounce: u32,
    /// Global sampling seed.
    pub seed: u64,
    /// Sample emitters at surface vertices.
    pub enable_nee: bool,
    /// Combine emitter and BSDF sampling with the power heuristic.
    pub enable_mis: bool,
    /// Sample sequence used at each pixel.
    pub sampler_kind: SamplerKind,
    /// Optional peak-channel clamp applied to each sample. Enabling it introduces bias.
    pub firefly_clamp: Option<f32>,
}

impl Default for RenderConfig {
    fn default() -> Self {
        Self {
            width: 512,
            height: 512,
            spp: 64,
            max_bounces: 12,
            rr_start_bounce: 3,
            seed: 0,
            enable_nee: true,
            enable_mis: true,
            sampler_kind: SamplerKind::default(),
            firefly_clamp: None,
        }
    }
}

impl RenderConfig {
    fn validate(&self) -> Result<(), RenderError> {
        pixel_count(self.width, self.height)?;
        if self.spp == 0 {
            return Err(RenderError::Invalid("samples per pixel must be positive"));
        }
        if self
            .firefly_clamp
            .is_some_and(|limit| !limit.is_finite() || limit <= 0.0)
        {
            return Err(RenderError::Invalid(
                "firefly clamp must be finite and positive",
            ));
        }
        Ok(())
    }
}

/// Renders the image in parallel with static no-op recording.
///
/// Each pixel sums samples in index order, independent of Rayon thread count.
///
/// # Errors
///
/// Returns an error for invalid settings or non-finite rendered radiance.
pub fn render(scene: &CompiledScene, config: &RenderConfig) -> Result<Framebuffer, RenderError> {
    PathTracer::default().render(scene, config)
}

impl PathTracer<NoOpRecorder> {
    /// Renders the image using the no-op recorder specialization.
    ///
    /// # Errors
    ///
    /// Returns an error for invalid settings or non-finite rendered radiance.
    pub fn render(
        &self,
        scene: &CompiledScene,
        config: &RenderConfig,
    ) -> Result<Framebuffer, RenderError> {
        config.validate()?;
        let mut frame = Framebuffer::empty(config.width, config.height)?;
        let width = config.width as usize;
        frame.pixels.par_iter_mut().enumerate().try_for_each_init(
            Self::default,
            |tracer, (index, pixel)| {
                *pixel = tracer.pixel(
                    scene,
                    [(index % width) as u32, (index / width) as u32],
                    config,
                )?;
                Ok::<_, RenderError>(())
            },
        )?;
        Ok(frame)
    }
}

/// Renders one pixel with every path event retained.
///
/// # Errors
///
/// Returns an error for invalid settings, coordinates, or non-finite rendered radiance.
pub fn render_pixel_trace(
    scene: &CompiledScene,
    x: u32,
    y: u32,
    config: &RenderConfig,
) -> Result<PixelTrace, RenderError> {
    let mut tracer = PathTracer::new(crate::TraceRecorder::default());
    let radiance = tracer.render_pixel(scene, x, y, config)?;
    Ok(PixelTrace {
        x,
        y,
        radiance,
        samples: tracer.into_recorder().into_samples(),
    })
}

impl<R: PathRecorder> PathTracer<R> {
    /// Renders a pixel and reports its path events to this tracer's recorder.
    ///
    /// # Errors
    ///
    /// Returns an error for invalid settings, coordinates, or non-finite rendered radiance.
    pub fn render_pixel(
        &mut self,
        scene: &CompiledScene,
        x: u32,
        y: u32,
        config: &RenderConfig,
    ) -> Result<Rgb, RenderError> {
        config.validate()?;
        if x >= config.width || y >= config.height {
            return Err(RenderError::Invalid(
                "pixel coordinates are outside the image",
            ));
        }
        self.pixel(scene, [x, y], config)
    }

    fn pixel(
        &mut self,
        scene: &CompiledScene,
        pixel: [u32; 2],
        config: &RenderConfig,
    ) -> Result<Rgb, RenderError> {
        let mut sum = DVec3::ZERO;
        for index in 0..config.spp {
            let sample = match config.sampler_kind {
                SamplerKind::Independent => self.trace(
                    scene,
                    pixel,
                    config,
                    IndependentSampler::new(pixel, index, config.seed),
                ),
                SamplerKind::Sobol => self.trace(
                    scene,
                    pixel,
                    config,
                    SobolSampler::new(pixel, index, config.seed),
                ),
            }?;
            sum += Vec3::from_array(sample.to_array()).as_dvec3();
        }
        Ok(Rgb::from_array(
            (sum / f64::from(config.spp)).as_vec3().to_array(),
        ))
    }

    fn trace(
        &mut self,
        scene: &CompiledScene,
        [x, y]: [u32; 2],
        config: &RenderConfig,
        mut sampler: impl Sampler,
    ) -> Result<Rgb, RenderError> {
        let mut ray = scene.camera.generate_ray(
            x,
            y,
            config.width,
            config.height,
            sampler.next_2d(),
            sampler.next_2d(),
        );
        if !ray.is_valid() {
            return Err(RenderError::Invalid("camera produced an invalid ray"));
        }
        self.recorder.on_primary_ray(PrimaryRay { ray });
        let mut radiance = Rgb::ZERO;
        let mut throughput = Rgb::ONE;
        // Delta vertices leave no continuous density competing with light sampling.
        let mut previous = None::<ContinuousVertex>;
        let mut eta_scale = 1.0;
        let mut bounce = 0;
        let reason = loop {
            let hit = scene.geometry.closest_hit(&ray);
            // A light may share its triangle with scene geometry. Compare hit distances
            // at the same precision so the light takes precedence at a coincident hit.
            let emitter = scene
                .emitters
                .closest_hit(&ray)
                .filter(|emitter| hit.is_none_or(|hit| emitter.t <= hit.t));
            if let Some(emitter) = emitter {
                let light_index = emitter.material_index;
                let Light::TriangleArea(light) = scene.lights[light_index] else {
                    unreachable!("the emitter BVH only contains triangle lights");
                };
                let le = if emitter.front_face || light.two_sided {
                    light.radiance
                } else {
                    Rgb::ZERO
                };
                let weight = emission_weight(config, scene, previous, |vertex| {
                    let direction = (emitter.position.as_dvec3() - vertex.position.as_dvec3())
                        .normalize()
                        .as_vec3();
                    light.pdf(vertex.position, direction)
                });
                let contribution = throughput * le * weight;
                radiance += contribution;
                self.recorder.on_emission(Emission {
                    light_index,
                    position: emitter.position,
                    radiance: le,
                    mis_weight: weight,
                    contribution,
                });
                break TerminateReason::Emitter;
            }
            let Some(hit) = hit else {
                let le = scene.environment.eval(ray.direction);
                let weight = emission_weight(config, scene, previous, |_| {
                    if scene.sample_environment {
                        scene.environment.pdf(ray.direction)
                    } else {
                        0.0
                    }
                });
                let contribution = throughput * le * weight;
                radiance += contribution;
                self.recorder.on_miss(Miss {
                    ray,
                    radiance: le,
                    mis_weight: weight,
                    contribution,
                });
                break TerminateReason::Escaped;
            };

            self.recorder.on_hit(Hit {
                position: hit.position,
                geometric_normal: hit.geometric_normal,
                shading_normal: hit.shading_normal,
                front_face: hit.front_face,
                material_index: hit.material_index,
                mesh_index: hit.mesh_index,
                primitive_index: hit.primitive_index,
                instance_index: hit.instance_index,
            });
            if bounce == config.max_bounces {
                break TerminateReason::DepthLimit;
            }
            let surface = Surface::new(hit, -ray.direction, &scene.materials[hit.material_index]);
            if config.enable_nee {
                if let Some(event) =
                    surface.direct(scene, &mut sampler, config.enable_mis, throughput)
                {
                    radiance += Rgb::from_array(event.contribution.to_array());
                    self.recorder.on_nee(event);
                }
            }
            let Some(sample) =
                surface
                    .bsdf
                    .sample(surface.wo, sampler.next_1d(), sampler.next_2d())
            else {
                break TerminateReason::NoThroughput;
            };
            let wi = surface.frame.to_world(sample.wi).normalize();
            if sample.pdf <= 0.0 {
                break TerminateReason::NoThroughput;
            }
            let cosine = if sample.is_delta {
                1.0
            } else {
                sample.wi.z.abs()
            };
            if surface.valid_direction(wi, sample.wi) {
                throughput *= sample.value * (cosine / sample.pdf);
            } else {
                throughput = Rgb::ZERO;
            }
            if !throughput.is_finite() {
                return Err(RenderError::Invalid("path throughput is non-finite"));
            }
            self.recorder.on_scatter(Scatter {
                direction: wi,
                wi,
                wo: -ray.direction,
                lobe: sample.lobe,
                bsdf: sample.value,
                pdf: sample.pdf,
                is_delta: sample.is_delta,
                mis_weight: 1.0,
                throughput: Vec3::from_array(throughput.to_array()),
            });
            let peak = peak_channel(throughput);
            if peak <= 0.0 {
                break TerminateReason::NoThroughput;
            }
            // Cancel the radiance-mode IOR conversion for roulette only.
            eta_scale *= f64::from(sample.eta).powi(2);
            if bounce >= config.rr_start_bounce {
                let survival = (f64::from(peak) * eta_scale).clamp(0.05, 0.95) as f32;
                if sampler.next_1d() >= survival {
                    break TerminateReason::RussianRoulette;
                }
                throughput /= survival;
            }
            previous = (!sample.is_delta).then_some(ContinuousVertex {
                position: hit.position,
                pdf: sample.pdf,
            });
            ray = Ray::new(offset_origin(hit.position, hit.geometric_normal, wi), wi);
            bounce += 1;
        };
        if !radiance.is_finite() {
            return Err(RenderError::Invalid("path radiance is non-finite"));
        }
        if let Some(limit) = config.firefly_clamp {
            let peak = peak_channel(radiance);
            if peak > limit {
                radiance *= limit / peak;
            }
        }
        self.recorder.on_terminate(Terminate {
            reason,
            radiance: Vec3::from_array(radiance.to_array()),
        });
        Ok(radiance)
    }
}

struct ContinuousVertex {
    position: Vec3,
    pdf: f32,
}

fn emission_weight(
    config: &RenderConfig,
    scene: &CompiledScene,
    previous: Option<ContinuousVertex>,
    conditional_pdf: impl FnOnce(&ContinuousVertex) -> f32,
) -> f32 {
    if config.enable_nee {
        if let Some(vertex) = previous {
            let light_pdf = conditional_pdf(&vertex) / scene.emitter_count().max(1) as f32;
            if light_pdf > 0.0 {
                // Without MIS, direct lighting alone estimates reachable continuous emitters.
                return if config.enable_mis {
                    power_heuristic(vertex.pdf, light_pdf)
                } else {
                    0.0
                };
            }
        }
    }
    1.0
}

fn power_heuristic(pdf: f32, other_pdf: f32) -> f32 {
    let a = f64::from(pdf).powi(2);
    (a / (a + f64::from(other_pdf).powi(2))) as f32
}

fn peak_channel(color: Rgb) -> f32 {
    Vec3::from_array(color.to_array()).max_element()
}

struct Surface<'a> {
    hit: SurfaceHit,
    frame: Onb,
    wo: Vec3,
    bsdf: &'a OpenPbrBsdf,
}

impl<'a> Surface<'a> {
    fn new(hit: SurfaceHit, wo: Vec3, bsdf: &'a OpenPbrBsdf) -> Self {
        let mut normal = hit.shading_normal;
        // At a silhouette an interpolated normal can face away from the previous vertex.
        if normal.dot(wo) <= 0.0 {
            normal = hit.geometric_normal;
        }
        // The BSDF's +Z is the exterior even when the BVH normals face inward.
        if !hit.front_face {
            normal = -normal;
        }
        let frame = Onb::from_normal(normal);
        Self {
            hit,
            frame,
            wo: frame.to_local(wo),
            bsdf,
        }
    }

    fn valid_direction(&self, world: Vec3, local: Vec3) -> bool {
        let geometric_cosine = self.hit.geometric_normal.dot(world);
        geometric_cosine != 0.0 && (geometric_cosine > 0.0) == (self.wo.z * local.z > 0.0)
    }

    fn direct(
        &self,
        scene: &CompiledScene,
        sampler: &mut impl Sampler,
        mis: bool,
        throughput: Rgb,
    ) -> Option<Nee> {
        let count = scene.emitter_count();
        if count == 0 {
            return None;
        }
        let index = (f64::from(sampler.next_1d()) * count as f64) as usize;
        let u = sampler.next_2d();
        let position = self.hit.position;
        let (light, source, target) = if let Some(&light) = scene.lights.get(index) {
            let sample = light.sample(position, u)?;
            let target = match light {
                Light::Point(point) => Some(point.position),
                Light::Directional(_) => None,
                Light::TriangleArea(area) => {
                    let [a, b, c] = area.vertices.map(|point| point.as_dvec3());
                    let normal = (b - a).cross(c - a).normalize();
                    let reference = position.as_dvec3();
                    let direction = sample.direction.as_dvec3();
                    let t = (a - reference).dot(normal) / direction.dot(normal);
                    Some(offset_origin(
                        (reference + t * direction).as_vec3(),
                        normal.as_vec3(),
                        -sample.direction,
                    ))
                }
            };
            (sample, LightSource::Light(index), target)
        } else {
            let sample = scene.environment.sample(u);
            (
                physalis_scene::LightSample {
                    direction: sample.direction,
                    distance: f32::INFINITY,
                    radiance: sample.radiance,
                    pdf: LightPdf::SolidAngle(sample.pdf),
                },
                LightSource::Environment,
                None,
            )
        };
        let (conditional_pdf, is_delta) = match light.pdf {
            LightPdf::Delta => (1.0, true),
            LightPdf::SolidAngle(pdf) => (pdf, false),
        };
        let pdf = conditional_pdf / count as f32;
        if !pdf.is_finite() || pdf <= 0.0 || !light.radiance.is_finite() {
            return None;
        }
        let local = self.frame.to_local(light.direction);
        let (bsdf, bsdf_pdf) = if self.valid_direction(light.direction, local) {
            (
                self.bsdf.eval(self.wo, local),
                self.bsdf.pdf(self.wo, local),
            )
        } else {
            (Rgb::ZERO, 0.0)
        };
        let weight = if mis && !is_delta {
            power_heuristic(pdf, bsdf_pdf)
        } else {
            1.0
        };
        let origin = offset_origin(position, self.hit.geometric_normal, light.direction);
        let shadow = match target {
            Some(target) => Ray::with_interval(origin, target - origin, 0.0, next_down(1.0)),
            None => Ray::new(origin, light.direction),
        };
        let visible = shadow.is_valid()
            && !scene.geometry.any_hit(&shadow, shadow.tmax)
            && !scene.emitters.any_hit(&shadow, shadow.tmax);
        let contribution = if visible {
            throughput * bsdf * light.radiance * (local.z.abs() * weight / pdf)
        } else {
            Rgb::ZERO
        };
        Some(Nee {
            source,
            direction: light.direction,
            distance: light.distance.is_finite().then_some(light.distance),
            radiance: light.radiance,
            visible,
            bsdf,
            pdf,
            bsdf_pdf,
            is_delta,
            mis_weight: weight,
            contribution: Vec3::from_array(contribution.to_array()),
        })
    }
}

fn offset_origin(position: Vec3, geometric_normal: Vec3, direction: Vec3) -> Vec3 {
    let normal = if geometric_normal.dot(direction) >= 0.0 {
        geometric_normal
    } else {
        -geometric_normal
    };
    // The BVH interpolates in f64 and rounds each coordinate once. Project
    // the local rounding bounds onto the normal, then round outward.
    let error = Vec3::from_array(position.to_array().map(|v| v.abs() - next_down(v.abs())));
    let distance = error.dot(normal.abs());
    let mut origin = position + distance * normal;
    for axis in 0..3 {
        if normal[axis] > 0.0 {
            origin[axis] = -next_down(-origin[axis]);
        } else if normal[axis] < 0.0 {
            origin[axis] = next_down(origin[axis]);
        }
    }
    origin
}

// Keep this operation available on the workspace MSRV.
fn next_down(value: f32) -> f32 {
    if value == 0.0 {
        -f32::from_bits(1)
    } else if value.is_finite() {
        let bits = value.to_bits();
        f32::from_bits(if value > 0.0 { bits - 1 } else { bits + 1 })
    } else {
        value
    }
}
