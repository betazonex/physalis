use std::{
    ops::Range,
    sync::atomic::{AtomicBool, Ordering},
};

use physalis_bsdf::{LobeKind, OpenPbrBsdf};
use physalis_math::{
    DVec3, IndependentSampler, Onb, Ray, Rgb, Sampler, SobolSampler, Vec3, next_down, next_up,
};
use physalis_scene::{Hit as SurfaceHit, Light, LightPdf, LightSample};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::framebuffer::{AccumulatedPixel, pixel_count};
use crate::{
    CompiledScene, Emission, EmissionSource, Framebuffer, Hit, LightSource, MeshEmitter, Miss, Nee,
    NoOpRecorder, OpacityPassThrough, PathRecorder, PathTracer, PixelTrace, PrimaryRay,
    ProgressiveFramebuffer, RenderError, Scatter, Terminate, TerminateReason,
};

const TILE_EDGE: u32 = 16;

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
    /// Sample triangle emitters and the environment at surface vertices.
    /// Point and directional lights are sampled whenever the BSDF has continuous support.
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
        self.validate_sampling()
    }

    fn validate_sampling(&self) -> Result<(), RenderError> {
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

/// Accumulates the given absolute sample indices across the whole framebuffer.
///
/// Each pass uses the supplied range in place of [`RenderConfig::spp`]. See
/// [`render_tile_samples`] for range and scene consistency requirements.
///
/// # Errors
///
/// Returns an error for invalid settings, mismatched dimensions or sample
/// ranges, allocation failure, or non-finite rendered radiance.
pub fn accumulate_samples(
    scene: &CompiledScene,
    config: &RenderConfig,
    samples: Range<u32>,
    accum: &mut ProgressiveFramebuffer,
) -> Result<(), RenderError> {
    render_tile_samples(
        scene,
        config,
        0..config.width,
        0..config.height,
        samples,
        accum,
    )
}

/// Accumulates absolute sample indices for a rectangular pixel region.
///
/// The region is partitioned into tiles for parallel rendering. At each pixel,
/// a nonempty sample range must start where the previous range ended. The first
/// range may start at any index. Use the same scene and sampling settings for
/// successive passes. `config.spp` is ignored. A failed pass leaves the
/// accumulation buffer intact.
///
/// # Errors
///
/// Returns an error for invalid settings, an empty or out-of-bounds region,
/// mismatched dimensions, reversed or noncontiguous ranges, allocation failure,
/// or non-finite rendered radiance.
pub fn render_tile_samples(
    scene: &CompiledScene,
    config: &RenderConfig,
    x: Range<u32>,
    y: Range<u32>,
    samples: Range<u32>,
    accum: &mut ProgressiveFramebuffer,
) -> Result<(), RenderError> {
    render_tile_samples_with_cancel_check(scene, config, [x, y], samples, accum, || false)
        .map(|_| ())
}

/// Accumulates samples like [render_tile_samples], with cooperative cancellation.
///
/// Each 16×16 tile checks the flag once before rendering. Returns `Ok(false)`
/// and leaves the framebuffer unchanged if any tile observes cancellation.
/// Returns `Ok(true)` when all tiles finish, including for an empty sample range.
///
/// # Errors
///
/// Returns the same errors as [render_tile_samples].
pub fn render_tile_samples_cancellable(
    scene: &CompiledScene,
    config: &RenderConfig,
    x: Range<u32>,
    y: Range<u32>,
    samples: Range<u32>,
    accum: &mut ProgressiveFramebuffer,
    cancel: &AtomicBool,
) -> Result<bool, RenderError> {
    render_tile_samples_with_cancel_check(scene, config, [x, y], samples, accum, || {
        cancel.load(Ordering::Relaxed)
    })
}

/// Accumulates samples with a cancellation predicate checked before each tile.
///
/// The predicate may run concurrently on render threads. Returns `Ok(false)`
/// and leaves the framebuffer unchanged if any tile observes cancellation.
///
/// # Errors
///
/// Returns the same errors as [render_tile_samples].
pub fn render_tile_samples_with_cancel_check(
    scene: &CompiledScene,
    config: &RenderConfig,
    [x, y]: [Range<u32>; 2],
    samples: Range<u32>,
    accum: &mut ProgressiveFramebuffer,
    cancelled: impl Fn() -> bool + Sync,
) -> Result<bool, RenderError> {
    config.validate_sampling()?;
    if (accum.width, accum.height) != (config.width, config.height) {
        return Err(RenderError::Invalid(
            "progressive framebuffer dimensions differ",
        ));
    }
    if x.is_empty() || y.is_empty() || x.end > config.width || y.end > config.height {
        return Err(RenderError::Invalid("tile is empty or outside the image"));
    }
    if samples.start > samples.end {
        return Err(RenderError::Invalid("sample range is reversed"));
    }
    if samples.is_empty() {
        return Ok(true);
    }
    let tiles_x = (x.end - x.start).div_ceil(TILE_EDGE) as usize;
    let tiles_y = (y.end - y.start).div_ceil(TILE_EDGE) as usize;
    let frame_width = accum.width as usize;
    // Stage the requested region so a failed pass can be retried without
    // replaying any samples that have already been added to the buffer.
    let tiles = (0..tiles_x * tiles_y)
        .into_par_iter()
        .map(|tile| {
            if cancelled() {
                return Ok(None);
            }
            let left = x.start + (tile % tiles_x) as u32 * TILE_EDGE;
            let top = y.start + (tile / tiles_x) as u32 * TILE_EDGE;
            let width = (x.end - left).min(TILE_EDGE) as usize;
            let height = (y.end - top).min(TILE_EDGE);
            let mut pixels = Vec::new();
            pixels
                .try_reserve_exact(width * height as usize)
                .map_err(|_| RenderError::Invalid("unable to allocate render tile"))?;
            let mut tracer = PathTracer::default();
            for row in top..top + height {
                let start = row as usize * frame_width + left as usize;
                for (column, &pixel) in accum.pixels[start..start + width].iter().enumerate() {
                    let mut pixel = pixel;
                    tracer.add_samples::<true>(
                        scene,
                        [left + column as u32, row],
                        config,
                        samples.clone(),
                        &mut pixel,
                    )?;
                    pixels.push(pixel);
                }
            }
            Ok(Some((left as usize, top as usize, width, pixels)))
        })
        .collect::<Result<Vec<_>, RenderError>>()?;
    if tiles.iter().any(Option::is_none) {
        return Ok(false);
    }
    for (left, top, width, pixels) in tiles.into_iter().flatten() {
        for (row, pixels) in pixels.chunks_exact(width).enumerate() {
            let start = (top + row) * frame_width + left;
            accum.pixels[start..start + width].copy_from_slice(pixels);
        }
    }
    Ok(true)
}

impl PathTracer<NoOpRecorder> {
    // Compile the same loop with event construction and dispatch removed.
    // This entry point is used by the release benchmark.
    #[doc(hidden)]
    #[inline]
    pub fn render_pixel_uninstrumented(
        &mut self,
        scene: &CompiledScene,
        x: u32,
        y: u32,
        config: &RenderConfig,
    ) -> Result<Rgb, RenderError> {
        self.render_pixel_impl::<false>(scene, x, y, config)
    }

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
        let mut accum = ProgressiveFramebuffer::new(config.width, config.height)?;
        accumulate_samples(scene, config, 0..config.spp, &mut accum)?;
        accum.try_resolve()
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
        self.render_pixel_impl::<true>(scene, x, y, config)
    }

    fn render_pixel_impl<const RECORD: bool>(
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
        let mut accum = AccumulatedPixel::default();
        self.add_samples::<RECORD>(scene, [x, y], config, 0..config.spp, &mut accum)?;
        Ok(accum.resolve())
    }

    fn add_samples<const RECORD: bool>(
        &mut self,
        scene: &CompiledScene,
        pixel: [u32; 2],
        config: &RenderConfig,
        samples: Range<u32>,
        accum: &mut AccumulatedPixel,
    ) -> Result<(), RenderError> {
        if accum.count > 0 && samples.start != accum.next_sample {
            return Err(RenderError::Invalid(
                "sample range does not continue the pixel",
            ));
        }
        for index in samples.clone() {
            let sample = match config.sampler_kind {
                SamplerKind::Independent => self.trace::<RECORD>(
                    scene,
                    pixel,
                    config,
                    IndependentSampler::new(pixel, index, config.seed),
                ),
                SamplerKind::Sobol => self.trace::<RECORD>(
                    scene,
                    pixel,
                    config,
                    SobolSampler::new(pixel, index, config.seed),
                ),
            }?;
            accum.sum += Vec3::from_array(sample.to_array()).as_dvec3();
        }
        accum.count += samples.end - samples.start;
        accum.next_sample = samples.end;
        Ok(())
    }

    fn trace<const RECORD: bool>(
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
        if RECORD && R::RECORDS {
            self.recorder.on_primary_ray(PrimaryRay { ray });
        }
        let mut radiance = Rgb::ZERO;
        let mut throughput = Rgb::ONE;
        // Delta vertices leave no continuous density competing with light sampling.
        let mut previous = None::<ContinuousVertex>;
        let mut eta_scale = 1.0;
        let mut bounce = 0;
        let reason = loop {
            let (hit, emitter) = intersect_present_surface::<RECORD, R>(
                scene,
                &ray,
                bounce,
                config.max_bounces,
                &mut sampler,
                &mut self.recorder,
            );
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
                    light.pdf(vertex.position, vertex.direction_to(emitter.position))
                });
                let contribution = throughput * le * weight;
                radiance += contribution;
                if RECORD && R::RECORDS {
                    self.recorder.on_emission(Emission {
                        source: EmissionSource::Light(light_index),
                        position: emitter.position,
                        radiance: le,
                        mis_weight: weight,
                        contribution,
                    });
                }
                break TerminateReason::Emitter;
            }
            let Some((hit, tangent)) = hit else {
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
                if RECORD && R::RECORDS {
                    self.recorder.on_miss(Miss {
                        ray,
                        radiance: le,
                        mis_weight: weight,
                        contribution,
                    });
                }
                break TerminateReason::Escaped;
            };

            if RECORD && R::RECORDS {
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
            }
            let bsdf = &scene.materials[hit.material_index];
            let emissive = bsdf.emission() != Rgb::ZERO;
            if bounce == config.max_bounces && !emissive {
                break TerminateReason::DepthLimit;
            }
            let surface = Surface::new(hit, tangent, -ray.direction, bsdf);
            if emissive {
                let le = bsdf.coated_emission(surface.wo);
                let weight = emission_weight(config, scene, previous, |vertex| {
                    scene.mesh_lights.at_hit(hit).map_or(0.0, |(light, mass)| {
                        mass * light.area.pdf_at(vertex.position, hit.position)
                    })
                });
                let contribution = throughput * le * weight;
                radiance += contribution;
                if RECORD && R::RECORDS {
                    self.recorder.on_emission(Emission {
                        source: EmissionSource::Mesh(hit.into()),
                        position: hit.position,
                        radiance: le,
                        mis_weight: weight,
                        contribution,
                    });
                }
            }
            if bounce == config.max_bounces {
                break TerminateReason::DepthLimit;
            }
            if surface.bsdf.has_continuous_lobe(surface.wo)
                && let Some(contribution) = surface.direct::<RECORD, R>(
                    scene,
                    &mut sampler,
                    config,
                    config.max_bounces - bounce - 1,
                    throughput,
                    &mut self.recorder,
                )
            {
                radiance += contribution;
            }
            let Some(sample) =
                surface
                    .bsdf
                    .sample(surface.wo, sampler.next_1d(), sampler.next_2d())
            else {
                break TerminateReason::NoThroughput;
            };
            let straight_sheet = sample.is_delta
                && sample.lobe == LobeKind::DielectricTransmission
                && bsdf.has_straight_transmission();
            let wi = if straight_sheet {
                ray.direction
            } else {
                surface.frame.to_world(sample.wi).normalize()
            };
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
            if RECORD && R::RECORDS {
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
            }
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
            if straight_sheet {
                if let Some(vertex) = &mut previous {
                    vertex.through_sheet = true;
                }
            } else {
                previous = (!sample.is_delta).then_some(ContinuousVertex {
                    position: hit.position,
                    pdf: sample.pdf,
                    through_sheet: false,
                });
            }
            ray = Ray::new(surface.offset(wi), wi);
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
        if RECORD && R::RECORDS {
            self.recorder.on_terminate(Terminate {
                reason,
                radiance: Vec3::from_array(radiance.to_array()),
            });
        }
        Ok(radiance)
    }
}

#[derive(Clone, Copy)]
struct ContinuousVertex {
    position: Vec3,
    pdf: f32,
    through_sheet: bool,
}

impl ContinuousVertex {
    fn direction_to(&self, position: Vec3) -> Vec3 {
        (position.as_dvec3() - self.position.as_dvec3())
            .normalize()
            .as_vec3()
    }
}

fn emission_weight(
    config: &RenderConfig,
    scene: &CompiledScene,
    previous: Option<ContinuousVertex>,
    conditional_pdf: impl FnOnce(&ContinuousVertex) -> f32,
) -> f32 {
    if config.enable_nee
        && let Some(vertex) = previous
    {
        let light_pdf = conditional_pdf(&vertex) / scene.emitter_count().max(1) as f32;
        if light_pdf > 0.0 && light_pdf.is_finite() {
            // Without MIS, direct lighting alone estimates reachable continuous emitters.
            return if vertex.through_sheet {
                // NEE owns straight connections with at least one sheet impulse.
                0.0
            } else if config.enable_mis {
                power_heuristic(vertex.pdf, light_pdf)
            } else {
                0.0
            };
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

type MaterialHit = (SurfaceHit, Option<Vec3>);

fn intersect_present_surface<const RECORD: bool, R: PathRecorder>(
    scene: &CompiledScene,
    ray: &Ray,
    bounce: u32,
    max_bounces: u32,
    sampler: &mut impl Sampler,
    recorder: &mut R,
) -> (Option<MaterialHit>, Option<SurfaceHit>) {
    let closest = |ray: &Ray| {
        if scene.has_anisotropic_materials {
            scene.geometry.closest_hit_with_tangent(ray, |material| {
                let bsdf = &scene.materials[material];
                bsdf.is_anisotropic() && (bounce < max_bounces || bsdf.emission() != Rgb::ZERO)
            })
        } else {
            scene.geometry.closest_hit(ray).map(|hit| (hit, None))
        }
    };
    let mut hit = closest(ray);
    // Give an explicit emitter precedence at a coincident hit before rounding distances.
    let emitter = scene.emitters.closest_hit(ray);
    let emitter_first = |hit: Option<MaterialHit>| {
        emitter.is_some_and(|light| hit.is_none_or(|(hit, _)| light.t_exact <= hit.t_exact))
    };
    if !scene.has_opacity_materials {
        return if emitter_first(hit) {
            (None, emitter)
        } else {
            (hit, None)
        };
    }
    let mut query = *ray;
    while let Some((surface, _)) = hit {
        if emitter_first(hit) {
            return (None, emitter);
        }
        let opacity = scene.materials[surface.material_index].opacity();
        if opacity >= 1.0 || (opacity > 0.0 && sampler.next_1d() < opacity) {
            return (hit, None);
        }
        if RECORD && R::RECORDS {
            recorder.on_opacity_pass_through(OpacityPassThrough {
                position: surface.position,
                material_index: surface.material_index,
                opacity,
                bounce,
            });
        }
        if !advance_past(&mut query, surface) {
            break;
        }
        hit = closest(&query);
    }
    (None, emitter)
}

fn advance_past(ray: &mut Ray, hit: SurfaceHit) -> bool {
    // Keep the original origin. Strict progress past the exact parameter means
    // each triangle is visited at most once, even at tiny or very large scales.
    let next = next_up(hit.t);
    if !next.is_finite() || next <= ray.tmin || next > ray.tmax || f64::from(next) <= hit.t_exact {
        return false;
    }
    ray.tmin = next;
    true
}

#[derive(Default)]
struct ShadowTransmittance {
    holes: Rgb,
    sheets: Rgb,
}

fn shadow_transmittance(
    scene: &CompiledScene,
    mut ray: Ray,
    direction: Vec3,
    sheet_budget: u32,
) -> ShadowTransmittance {
    if !ray.is_valid() || scene.emitters.any_hit(&ray, ray.tmax) {
        return ShadowTransmittance::default();
    }
    if !scene.has_opacity_materials && (!scene.has_straight_transmission || sheet_budget == 0) {
        return ShadowTransmittance {
            holes: if scene.geometry.any_hit(&ray, ray.tmax) {
                Rgb::ZERO
            } else {
                Rgb::ONE
            },
            sheets: Rgb::ZERO,
        };
    }

    let mut holes = Rgb::ONE;
    // Entry k carries paths with k+1 present sheets. With zero opacity
    // decisions these reduce to a single product. The scatter depth budget
    // also applies to NEE, so discard paths requiring too many sheet impulses.
    let mut sheets = Vec::<Rgb>::new();
    while let Some((hit, tangent)) = scene.geometry.closest_hit_with_tangent(&ray, |material| {
        let bsdf = &scene.materials[material];
        sheet_budget > 0 && bsdf.has_straight_transmission() && bsdf.is_anisotropic()
    }) {
        let bsdf = &scene.materials[hit.material_index];
        let opacity = bsdf.opacity();
        if opacity > 0.0 {
            let absent = 1.0 - opacity;
            let through = if sheet_budget > 0 && bsdf.has_straight_transmission() {
                let surface = Surface::new(hit, tangent, -direction, bsdf);
                bsdf.straight_transmission(surface.wo) * opacity
            } else {
                Rgb::ZERO
            };
            if through != Rgb::ZERO && sheets.len() < sheet_budget as usize {
                sheets.push(Rgb::ZERO);
            }
            for k in (0..sheets.len()).rev() {
                let fewer = if k == 0 { holes } else { sheets[k - 1] };
                sheets[k] = sheets[k] * absent + fewer * through;
            }
            holes *= absent;
            if holes == Rgb::ZERO && sheets.iter().all(|&term| term == Rgb::ZERO) {
                return ShadowTransmittance::default();
            }
        }
        if !advance_past(&mut ray, hit) {
            break;
        }
    }
    ShadowTransmittance {
        holes,
        sheets: sheets
            .into_iter()
            .fold(Rgb::ZERO, |total, term| total + term),
    }
}

struct Surface<'a> {
    hit: SurfaceHit,
    frame: Onb,
    wo: Vec3,
    bsdf: &'a OpenPbrBsdf,
}

impl<'a> Surface<'a> {
    fn new(hit: SurfaceHit, tangent: Option<Vec3>, wo: Vec3, bsdf: &'a OpenPbrBsdf) -> Self {
        let mut normal = hit.shading_normal;
        // At a silhouette an interpolated normal can face away from the previous vertex.
        if normal.dot(wo) <= 0.0 {
            normal = hit.geometric_normal;
        }
        // The BSDF's +Z is the exterior even when the BVH normals face inward.
        if !hit.front_face {
            normal = -normal;
        }
        let frame = if let Some(tangent) = tangent {
            Onb::from_normal_and_tangent(normal, tangent)
        } else {
            Onb::from_normal(normal)
        };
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

    fn offset(&self, direction: Vec3) -> Vec3 {
        offset_origin(
            self.hit.position,
            self.hit.position_error,
            self.hit.geometric_normal,
            direction,
        )
    }

    fn direct<const RECORD: bool, R: PathRecorder>(
        &self,
        scene: &CompiledScene,
        sampler: &mut impl Sampler,
        config: &RenderConfig,
        sheet_budget: u32,
        throughput: Rgb,
        recorder: &mut R,
    ) -> Option<Rgb> {
        let count = if config.enable_nee {
            scene.emitter_count()
        } else {
            scene.analytic_lights.len()
        };
        if count == 0 {
            return None;
        }
        let index = (f64::from(sampler.next_1d()) * count as f64) as usize;
        let index = if config.enable_nee {
            index
        } else {
            scene.analytic_lights[index]
        };
        let u = sampler.next_2d();
        let position = self.hit.position;
        let (light, target, selection, source) = if let Some(&light) = scene.lights.get(index) {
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
                        DVec3::ZERO,
                        normal.as_vec3(),
                        -sample.direction,
                    ))
                }
            };
            (sample, target, 1.0, LightSource::Light(index))
        } else if scene.sample_environment && index == scene.lights.len() {
            let sample = scene.environment.sample(u);
            (
                LightSample {
                    direction: sample.direction,
                    distance: f32::INFINITY,
                    radiance: sample.radiance,
                    pdf: LightPdf::SolidAngle(sample.pdf),
                },
                None,
                1.0,
                LightSource::Environment,
            )
        } else {
            let (emitter, mass) = scene.mesh_lights.sample(sampler.next_1d())?;
            let mut sample = emitter.area.sample(position, u)?;
            let bsdf = &scene.materials[emitter.material];
            let connection = Ray::new(position, sample.direction);
            let (hit, tangent) = scene.geometry.hit_triangle(
                emitter.triangle,
                &connection,
                bsdf.is_anisotropic(),
            )?;
            let source = MeshEmitter::from(hit);
            // The shadow segment ends before the target. Resolve ties at the
            // endpoint separately so it has the same owner as a traced path.
            let endpoint = Ray::with_interval(
                connection.origin,
                connection.direction,
                next_down(hit.t).max(0.0),
                next_up(hit.t),
            );
            let coincident_explicit = scene
                .emitters
                .closest_hit(&endpoint)
                .is_some_and(|other| other.t_exact == hit.t_exact);
            let coincident_mesh = scene.geometry.closest_hit(&endpoint).is_some_and(|other| {
                other.t_exact == hit.t_exact && MeshEmitter::from(other) != source
            });
            if coincident_explicit || coincident_mesh {
                return None;
            }
            let surface = Surface::new(hit, tangent, -sample.direction, bsdf);
            sample.radiance = bsdf.coated_emission(surface.wo) * bsdf.opacity();
            (
                sample,
                Some(surface.offset(-sample.direction)),
                mass,
                LightSource::Mesh(source),
            )
        };
        let (conditional_pdf, is_delta) = match light.pdf {
            LightPdf::Delta => (1.0, true),
            LightPdf::SolidAngle(pdf) => (pdf, false),
        };
        let pdf = conditional_pdf * selection / count as f32;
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
        let weight = if config.enable_mis && !is_delta {
            power_heuristic(pdf, bsdf_pdf)
        } else {
            1.0
        };
        let origin = self.offset(light.direction);
        let shadow = match target {
            Some(target) => Ray::with_interval(origin, target - origin, 0.0, next_down(1.0)),
            None => Ray::new(origin, light.direction),
        };
        let visibility = shadow_transmittance(scene, shadow, light.direction, sheet_budget);
        // Holes preserve the directional PDF and use ordinary emitter MIS.
        // A straight sheet chain is integrated here with unit MIS weight.
        let visible = visibility.holes != Rgb::ZERO || visibility.sheets != Rgb::ZERO;
        let contribution = if !visible {
            Rgb::ZERO
        } else if visibility.sheets == Rgb::ZERO {
            throughput * bsdf * light.radiance * (local.z.abs() * weight / pdf) * visibility.holes
        } else {
            throughput
                * bsdf
                * light.radiance
                * (local.z.abs() / pdf)
                * (visibility.holes * weight + visibility.sheets)
        };
        if RECORD && R::RECORDS {
            recorder.on_nee(Nee {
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
                opacity_transmittance: visibility.holes,
                sheet_transmittance: visibility.sheets,
                contribution: Vec3::from_array(contribution.to_array()),
            });
        }
        Some(contribution)
    }
}

fn offset_origin(
    position: Vec3,
    position_error: DVec3,
    geometric_normal: Vec3,
    direction: Vec3,
) -> Vec3 {
    let normal = if geometric_normal.dot(direction) >= 0.0 {
        geometric_normal
    } else {
        -geometric_normal
    };
    // Project the reconstruction bound onto the normal and round outward.
    let ulp = Vec3::from_array(position.to_array().map(|v| v.abs() - next_down(v.abs())));
    let normal = normal.as_dvec3();
    let distance = position_error.max(ulp.as_dvec3()).dot(normal.abs());
    let mut origin = (position.as_dvec3() + distance * normal).as_vec3();
    for axis in 0..3 {
        if normal[axis] > 0.0 {
            origin[axis] = next_up(origin[axis]);
        } else if normal[axis] < 0.0 {
            origin[axis] = next_down(origin[axis]);
        }
    }
    origin
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pre_cancelled_tiles_leave_the_framebuffer_unchanged_and_can_be_retried() {
        let scene = CompiledScene::new(physalis_scene::Scene::default()).unwrap();
        let config = RenderConfig {
            width: 17,
            height: 17,
            ..RenderConfig::default()
        };
        let mut accum = ProgressiveFramebuffer::new(config.width, config.height).unwrap();
        let cancel = AtomicBool::new(true);
        assert!(
            !render_tile_samples_cancellable(
                &scene,
                &config,
                0..config.width,
                0..config.height,
                0..2,
                &mut accum,
                &cancel,
            )
            .unwrap()
        );
        assert!(accum.pixels.iter().all(|pixel| pixel.count == 0));

        cancel.store(false, Ordering::Relaxed);
        assert!(
            render_tile_samples_cancellable(
                &scene,
                &config,
                0..config.width,
                0..config.height,
                0..2,
                &mut accum,
                &cancel,
            )
            .unwrap()
        );
        assert!(accum.pixels.iter().all(|pixel| pixel.count == 2));
    }

    #[test]
    fn cancellation_after_the_first_tile_discards_the_staged_pass() {
        let scene = CompiledScene::new(physalis_scene::Scene {
            environment: physalis_scene::EnvironmentMap::Uniform(Rgb::ONE),
            ..physalis_scene::Scene::default()
        })
        .unwrap();
        let config = RenderConfig {
            width: 32,
            height: 16,
            ..RenderConfig::default()
        };
        let mut accum = ProgressiveFramebuffer::new(config.width, config.height).unwrap();
        accumulate_samples(&scene, &config, 7..8, &mut accum).unwrap();
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        let cancel = AtomicBool::new(false);
        let checks = std::sync::atomic::AtomicUsize::new(0);
        let completed = pool
            .install(|| {
                render_tile_samples_with_cancel_check(
                    &scene,
                    &config,
                    [0..32, 0..16],
                    8..9,
                    &mut accum,
                    || {
                        checks.fetch_add(1, Ordering::Relaxed);
                        // Permit the first tile to stage its result, then cancel at the next tile.
                        cancel.swap(true, Ordering::Relaxed)
                    },
                )
            })
            .unwrap();
        assert!(!completed);
        assert_eq!(checks.load(Ordering::Relaxed), 2);
        assert!(accum.pixels.iter().all(|pixel| {
            pixel.count == 1 && pixel.next_sample == 8 && pixel.sum == DVec3::ONE
        }));
        accumulate_samples(&scene, &config, 8..9, &mut accum).unwrap();
        assert!(accum.pixels.iter().all(|pixel| pixel.count == 2));
    }
}
