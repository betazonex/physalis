use std::{
    cmp::Reverse,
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
use crate::medium::{
    BoundaryId, FlightProposal, Medium, MediumStack, PhaseProposal, diffusion_root, phase,
    sample_flight, spawn_volume_ray, transmittance,
};
use crate::{
    CompiledScene, Emission, EmissionSource, Framebuffer, Hit, LightSource, MeshEmitter, Miss, Nee,
    NoOpRecorder, OpacityPassThrough, PathRecorder, PathTracer, PixelTrace, PrimaryRay,
    ProgressiveFramebuffer, RenderError, Scatter, SubsurfaceExit, Terminate, TerminateReason,
    VolumeScatter,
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
    /// Maximum number of volume collisions per path.
    pub max_volume_scatters: u32,
    /// First zero-based volume collision eligible for Russian roulette.
    pub volume_rr_start: u32,
    /// Use Dwivedi guiding in solid subsurface media.
    pub enable_sss_guiding: bool,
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
            max_volume_scatters: 1024,
            volume_rr_start: 16,
            enable_sss_guiding: false,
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
        let mut bounce = 0;
        let mut volume_scatters = 0;
        let mut media = initial_media(scene, config, ray, &mut sampler);
        let mut eta_scale = media.current().map_or(1.0, |medium| medium.ior.powi(2));
        let mut proposal = FlightProposal::default();
        let mut opacity_events = Vec::new();
        let mut touching = Vec::new();
        let reason = loop {
            touching.clear();
            let (hit, emitter) = intersect_present_surface::<RECORD, R>(
                scene,
                &ray,
                bounce,
                config.max_bounces,
                &mut sampler,
                (&mut opacity_events, &mut touching),
                &media,
            );
            let incident = media.current();
            if let Some(medium) = incident {
                let end = hit.map(|(hit, _)| hit).or(emitter);
                let speed = ray.direction.as_dvec3().length();
                let limit = end.map_or(f64::INFINITY, |hit| hit.t_exact.max(0.0) * speed);
                let coefficients = medium.coefficients;
                if coefficients.scattering == Rgb::ZERO {
                    if coefficients.absorption != Rgb::ZERO {
                        throughput *= transmittance(coefficients, limit);
                    }
                } else {
                    let flight =
                        sample_flight(coefficients, limit, throughput, proposal, &mut sampler);
                    throughput *= flight.weight;
                    if flight.scattered {
                        let t = flight.distance / speed;
                        if RECORD && R::RECORDS {
                            for (_, event) in
                                opacity_events.drain(..).take_while(|(time, _)| *time <= t)
                            {
                                self.recorder.on_opacity_pass_through(event);
                            }
                        }
                        if peak_channel(throughput) <= 0.0 {
                            break TerminateReason::NoThroughput;
                        }
                        if volume_scatters == config.max_volume_scatters {
                            break TerminateReason::VolumeDepthLimit;
                        }
                        let incoming = (ray.direction.as_dvec3() / speed).as_vec3();
                        let position = volume_position(ray, t, end);
                        let guide = PhaseProposal::new(medium);
                        let (direction, next_proposal, dwivedi_guided) =
                            guide.sample(incoming, coefficients.anisotropy, sampler.next_2d());
                        let pdf = guide.pdf(incoming, direction, coefficients.anisotropy);
                        let continuation = narrow(
                            wide(throughput)
                                * (phase(incoming.dot(direction), coefficients.anisotropy) / pdf),
                        );
                        if RECORD && R::RECORDS {
                            self.recorder.on_volume_scatter(VolumeScatter {
                                position,
                                direction,
                                material_index: medium.material,
                                subsurface: medium.subsurface,
                                dwivedi_guided,
                                pdf: pdf as f32,
                                throughput: continuation,
                            });
                        }
                        if let Some(contribution) = (DirectVertex::Volume {
                            position,
                            incoming,
                            guide,
                            medium,
                            media: &media,
                        })
                        .direct::<RECORD, R>(
                            scene,
                            &mut sampler,
                            config,
                            config.max_bounces - bounce,
                            throughput,
                            &mut self.recorder,
                        ) {
                            radiance += contribution;
                        }
                        throughput = continuation;
                        let peak = peak_channel(throughput);
                        if peak <= 0.0 {
                            break TerminateReason::NoThroughput;
                        }
                        if volume_scatters >= config.volume_rr_start || peak < f32::MIN_POSITIVE {
                            let survival = (f64::from(peak) * eta_scale)
                                .clamp(f64::from(f32::from_bits(1)), 1.0)
                                as f32;
                            if !sampler.bernoulli(survival) {
                                break TerminateReason::RussianRoulette;
                            }
                            throughput = narrow(wide(throughput) / f64::from(survival));
                        }
                        previous = Some(ContinuousVertex {
                            position,
                            pdf: pdf as f32,
                            through_sheet: false,
                        });
                        ray = spawn_volume_ray(position, direction);
                        proposal = next_proposal;
                        volume_scatters += 1;
                        continue;
                    }
                }
            }
            if RECORD && R::RECORDS {
                for (_, event) in opacity_events.drain(..) {
                    self.recorder.on_opacity_pass_through(event);
                }
            }
            if peak_channel(throughput) <= 0.0 {
                break TerminateReason::NoThroughput;
            }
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
                    f64::from(light.pdf(vertex.position, vertex.direction_to(emitter.position)))
                });
                let contribution = weighted_emission(throughput, le, weight);
                radiance += contribution;
                if RECORD && R::RECORDS {
                    self.recorder.on_emission(Emission {
                        source: EmissionSource::Light(light_index),
                        position: emitter.position,
                        radiance: le,
                        mis_weight: weight as f32,
                        contribution,
                    });
                }
                break TerminateReason::Emitter;
            }
            let Some((hit, tangent)) = hit else {
                let le = scene.environment.eval(ray.direction);
                let weight = emission_weight(config, scene, previous, |_| {
                    if scene.sample_environment {
                        f64::from(scene.environment.pdf(ray.direction))
                    } else {
                        0.0
                    }
                });
                let contribution = weighted_emission(throughput, le, weight);
                radiance += contribution;
                if RECORD && R::RECORDS {
                    self.recorder.on_miss(Miss {
                        ray,
                        radiance: le,
                        mis_weight: weight as f32,
                        contribution,
                    });
                }
                break TerminateReason::Escaped;
            };

            let mut destination = None;
            let mut representative = (hit, tangent);
            if !touching.is_empty() {
                touching.push((hit, tangent));
                touching.sort_unstable_by_key(|(crossing, _)| {
                    (crossing.front_face, entry_priority(scene, *crossing))
                });
                let mut next = media.clone();
                for &(crossing, tangent) in &touching {
                    if !crossing.front_face {
                        let id = BoundaryId::from(crossing);
                        if incident.is_some_and(|medium| medium.boundary == id) {
                            representative = (crossing, tangent);
                        }
                        next.remove(id);
                    }
                }
                for &(crossing, tangent) in &touching {
                    if crossing.front_face {
                        let exterior = next.current().map_or(1.0, |medium| medium.ior);
                        let entered =
                            select_medium(scene, config, crossing, exterior, &mut sampler);
                        next.push(entered);
                        representative = (crossing, tangent);
                    }
                }
                destination = Some(next);
            }
            let (hit, tangent) = representative;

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
            let material = hit.material_index;
            let base = &scene.materials[material];
            let emissive = base.emission() != Rgb::ZERO;
            if bounce == config.max_bounces && !emissive {
                break TerminateReason::DepthLimit;
            }
            let boundary_id = BoundaryId::from(hit);
            let material_media = scene.media[material];
            let exiting = (!hit.front_face && material_media.solid)
                .then(|| media.find(boundary_id))
                .flatten();
            let outside = if exiting.is_some() {
                media.after_exit(boundary_id)
            } else {
                incident
            };
            let exterior_ior = outside.map_or(1.0, |medium| medium.ior);
            let subsurface = if let Some(medium) = exiting {
                medium.subsurface
            } else {
                destination.is_none()
                    && hit.front_face
                    && sampler.bernoulli(material_media.probability)
            };
            let resolved = exiting.and_then(|medium| {
                let interior = incident.map_or(medium.ior, |active| active.ior);
                (exterior_ior != medium.exterior_ior || interior != medium.ior).then_some(interior)
            });
            let (exterior_ior, resolved, subsurface) = if let Some(next) = &destination {
                let incident_ior = incident.map_or(1.0, |medium| medium.ior);
                let outgoing_ior = next.current().map_or(1.0, |medium| medium.ior);
                if hit.front_face {
                    (
                        incident_ior,
                        Some(outgoing_ior),
                        next.current().is_some_and(|m| m.subsurface),
                    )
                } else {
                    (outgoing_ior, Some(incident_ior), subsurface)
                }
            } else {
                (exterior_ior, resolved, subsurface)
            };
            let variant = scene.boundary_bsdf(material, exterior_ior, resolved, subsurface);
            let bsdf = variant.as_deref().unwrap_or(base);
            let entered = (destination.is_none() && hit.front_face && material_media.solid)
                .then(|| entering_medium(scene, config, hit, exterior_ior, bsdf, subsurface));
            let transmitted = if let Some(next) = &destination {
                next.current()
            } else if hit.front_face {
                entered.or(incident)
            } else {
                outside
            };
            let surface = Surface::new(hit, tangent, -ray.direction, bsdf);
            if emissive {
                let le = bsdf.coated_emission(surface.wo);
                let weight = emission_weight(config, scene, previous, |vertex| {
                    scene.mesh_lights.at_hit(hit).map_or(0.0, |(light, mass)| {
                        mass * f64::from(light.area.pdf_at(vertex.position, hit.position))
                    })
                });
                let contribution = weighted_emission(throughput, le, weight);
                radiance += contribution;
                if RECORD && R::RECORDS {
                    self.recorder.on_emission(Emission {
                        source: EmissionSource::Mesh(hit.into()),
                        position: hit.position,
                        radiance: le,
                        mis_weight: weight as f32,
                        contribution,
                    });
                }
            }
            if bounce == config.max_bounces {
                break TerminateReason::DepthLimit;
            }
            if surface.bsdf.has_continuous_lobe(surface.wo)
                && let Some(contribution) = (DirectVertex::Surface {
                    surface: &surface,
                    incident,
                    transmitted,
                    media: &media,
                    destination: destination.as_ref(),
                })
                .direct::<RECORD, R>(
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
                throughput = narrow(
                    wide(throughput)
                        * wide(sample.value)
                        * (f64::from(cosine) / f64::from(sample.pdf)),
                );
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
            if sample.lobe == LobeKind::DielectricTransmission && surface.wo.z * sample.wi.z < 0.0 {
                if RECORD && R::RECORDS {
                    for crossing in touching
                        .iter()
                        .map(|&(hit, _)| hit)
                        .chain(touching.is_empty().then_some(hit))
                    {
                        if !crossing.front_face
                            && let Some(medium) = media.find(crossing.into())
                            && medium.subsurface
                        {
                            self.recorder.on_subsurface_exit(SubsurfaceExit {
                                position: crossing.position,
                                material_index: medium.material,
                                mesh_index: crossing.mesh_index,
                                instance_index: crossing.instance_index,
                            });
                        }
                    }
                }
                if let Some(next) = destination {
                    media = next;
                } else if exiting.is_some() {
                    media.remove(boundary_id);
                } else if let Some(medium) = entered {
                    media.push(medium);
                }
            }
            proposal = FlightProposal::default();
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

fn initial_media(
    scene: &CompiledScene,
    config: &RenderConfig,
    ray: Ray,
    sampler: &mut impl Sampler,
) -> MediumStack {
    let mut stack = MediumStack::default();
    let contains = |bounds: physalis_math::Aabb| {
        bounds.min.cmplt(ray.origin).all() && ray.origin.cmplt(bounds.max).all()
    };
    if !contains(scene.solid_bounds) {
        return stack;
    }
    let mut candidates: Vec<_> = scene
        .medium_bounds
        .iter()
        .filter_map(|(&(id, material), &bounds)| {
            (scene.media[material].solid && contains(bounds)).then_some(id)
        })
        .collect();

    // Walk towards the space behind the origin. The first crossing of
    // each enclosing boundary is an exit. Replay planes from far to near
    // as entries from the exterior, independently of any visible endpoint.
    let reverse = Ray::new(ray.origin, -ray.direction);
    let mut enclosing = Vec::new();
    let mut after = None;
    while !candidates.is_empty()
        && let Some((hit, _)) = scene.geometry.closest_hit_after(&reverse, after, |_| false)
    {
        after = Some(hit);
        let id = BoundaryId::from(hit);
        if let Some(index) = candidates.iter().position(|&candidate| candidate == id) {
            candidates.swap_remove(index);
            if !hit.front_face {
                enclosing.push(hit);
            }
        }
    }
    for group in enclosing.chunk_by_mut(|a, b| a.is_coplanar_with(*b)).rev() {
        group.sort_unstable_by_key(|&hit| entry_priority(scene, hit));
        for &hit in group.iter() {
            if sampler.bernoulli(scene.materials[hit.material_index].opacity()) {
                let exterior = stack.current().map_or(1.0, |medium| medium.ior);
                stack.push(select_medium(scene, config, hit, exterior, sampler));
            }
        }
    }
    stack
}

fn entry_priority(scene: &CompiledScene, hit: SurfaceHit) -> (Reverse<u64>, usize, BoundaryId) {
    let id = BoundaryId::from(hit);
    let material = hit.material_index;
    let volume = scene
        .medium_bounds
        .get(&(id, material))
        .map_or(0.0, |bounds| {
            let extent = bounds.max.as_dvec3() - bounds.min.as_dvec3();
            extent.x * extent.y * extent.z
        });
    // Larger bounds enter first so the nested medium is on top. Nonnegative
    // finite volumes have the same ordering as their bit representations.
    (Reverse(volume.to_bits()), material, id)
}

fn select_medium(
    scene: &CompiledScene,
    config: &RenderConfig,
    hit: SurfaceHit,
    exterior: f64,
    sampler: &mut impl Sampler,
) -> Medium {
    let subsurface = sampler.bernoulli(scene.media[hit.material_index].probability);
    let boundary = scene.boundary_bsdf(hit.material_index, exterior, None, subsurface);
    let bsdf = boundary
        .as_deref()
        .unwrap_or(&scene.materials[hit.material_index]);
    entering_medium(scene, config, hit, exterior, bsdf, subsurface)
}

fn entering_medium(
    scene: &CompiledScene,
    config: &RenderConfig,
    hit: SurfaceHit,
    exterior_ior: f64,
    bsdf: &OpenPbrBsdf,
    subsurface: bool,
) -> Medium {
    let material = scene.media[hit.material_index];
    let coefficients = if subsurface {
        material.subsurface
    } else {
        material.transmission
    };
    Medium {
        boundary: hit.into(),
        material: hit.material_index,
        ior: exterior_ior * bsdf.substrate_ior(),
        exterior_ior,
        coefficients,
        subsurface,
        entry_normal: if hit.front_face {
            hit.geometric_normal
        } else {
            -hit.geometric_normal
        },
        strength: if config.enable_sss_guiding && subsurface {
            diffusion_root(coefficients)
        } else {
            0.0
        },
    }
}

fn volume_position(ray: Ray, t: f64, end: Option<SurfaceHit>) -> Vec3 {
    let position = (ray.origin.as_dvec3() + t * ray.direction.as_dvec3()).as_vec3();
    // A collision can round onto or beyond the bounding triangle. Keep it
    // on the incident side without advancing the continuation by a fixed epsilon.
    if let Some(end) = end
        && (position.as_dvec3() - end.position.as_dvec3()).dot(end.geometric_normal.as_dvec3())
            <= 0.0
    {
        let inside = offset_origin(
            end.position,
            end.position_error,
            end.geometric_normal,
            end.geometric_normal,
        );
        if (inside.as_dvec3() - ray.origin.as_dvec3()).dot(ray.direction.as_dvec3()) >= 0.0 {
            inside
        } else {
            ray.origin
        }
    } else {
        position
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
    conditional_pdf: impl FnOnce(&ContinuousVertex) -> f64,
) -> f64 {
    if config.enable_nee
        && let Some(vertex) = previous
    {
        let light_pdf = conditional_pdf(&vertex) / scene.emitter_count().max(1) as f64;
        if light_pdf > 0.0 && light_pdf.is_finite() {
            // Without MIS, direct lighting alone estimates reachable continuous emitters.
            return if vertex.through_sheet {
                // NEE owns straight connections with at least one sheet impulse.
                0.0
            } else if config.enable_mis {
                power_heuristic(f64::from(vertex.pdf), light_pdf)
            } else {
                0.0
            };
        }
    }
    1.0
}

fn uniform_emitter_index(sampler: &mut impl Sampler, count: usize) -> usize {
    let count = count as u128;
    let shift = if count > (1 << 32) { 64 } else { 32 };
    let range = 1 << shift;
    let excess = range % count;
    loop {
        let mut draw = u128::from(sampler.next_u32());
        if shift == 64 {
            draw = (draw << 32) | u128::from(sampler.next_u32());
        }
        // Multiply-high preserves the ordering of the sampler's strata.
        // Reject the surplus draws so each top-level slot has mass 1 / count.
        let product = draw * count;
        if product & (range - 1) >= excess {
            return (product >> shift) as usize;
        }
    }
}

fn power_heuristic(pdf: f64, other_pdf: f64) -> f64 {
    let a = pdf.powi(2);
    a / (a + other_pdf.powi(2))
}

fn wide(color: Rgb) -> DVec3 {
    DVec3::from_array(color.to_array().map(f64::from))
}

fn narrow(color: DVec3) -> Rgb {
    Rgb::from_array(color.as_vec3().to_array())
}

fn weighted_emission(throughput: Rgb, radiance: Rgb, weight: f64) -> Rgb {
    if weight == 0.0 {
        Rgb::ZERO
    } else {
        narrow(wide(throughput) * wide(radiance) * weight)
    }
}

fn explicit_owns_hit(light: SurfaceHit, mesh: SurfaceHit) -> bool {
    light.t_exact <= mesh.t_exact || light.is_coplanar_with(mesh)
}

fn peak_channel(color: Rgb) -> f32 {
    Vec3::from_array(color.to_array()).max_element()
}

type MaterialHit = (SurfaceHit, Option<Vec3>);
type OpacityEvents = Vec<(f64, OpacityPassThrough)>;

fn intersect_present_surface<const RECORD: bool, R: PathRecorder>(
    scene: &CompiledScene,
    ray: &Ray,
    bounce: u32,
    max_bounces: u32,
    sampler: &mut impl Sampler,
    (opacity_events, touching): (&mut OpacityEvents, &mut Vec<MaterialHit>),
    media: &MediumStack,
) -> (Option<MaterialHit>, Option<SurfaceHit>) {
    let needs_tangent = |material: usize| {
        let bsdf = &scene.materials[material];
        scene.has_anisotropic_materials
            && bsdf.is_anisotropic()
            && (bounce < max_bounces || bsdf.emission() != Rgb::ZERO)
    };
    let mut hit = if scene.has_anisotropic_materials {
        scene.geometry.closest_hit_with_tangent(ray, needs_tangent)
    } else {
        scene.geometry.closest_hit(ray).map(|hit| (hit, None))
    };
    let emitter = scene.emitters.closest_hit(ray);
    let emitter_first = |hit: Option<MaterialHit>| {
        emitter.is_some_and(|light| hit.is_none_or(|(mesh, _)| explicit_owns_hit(light, mesh)))
    };
    // Coverage of a solid is chosen on entry. A covered exit must close
    // its medium, and the far wall of a coverage hole stays absent.
    let mut present = |surface: SurfaceHit| {
        let opacity = scene.materials[surface.material_index].opacity();
        let coverage = surface_coverage(scene, surface, |id| media.find(id).is_some());
        let covered = sampler.bernoulli(coverage);
        if !covered && RECORD && R::RECORDS {
            opacity_events.push((
                surface.t_exact,
                OpacityPassThrough {
                    position: surface.position,
                    material_index: surface.material_index,
                    opacity,
                    bounce,
                },
            ));
        }
        covered
    };
    let mut skipped = Vec::new();
    while let Some((surface, _)) = hit {
        if emitter_first(hit) {
            return (None, emitter);
        }
        if skipped
            .first()
            .is_some_and(|old: &SurfaceHit| !old.is_coplanar_with(surface))
        {
            skipped.clear();
        }
        if !skipped
            .iter()
            .any(|&last| same_boundary_face(last, surface))
            && present(surface)
        {
            if scene.media[surface.material_index].solid {
                let bounded = Ray {
                    tmax: ray.tmax.min(next_up(surface.t)),
                    ..*ray
                };
                let mut cursor = surface;
                while let Some(candidate) =
                    scene
                        .geometry
                        .closest_hit_after(&bounded, Some(cursor), needs_tangent)
                {
                    let other = candidate.0;
                    if !surface.is_coplanar_with(other) {
                        break;
                    }
                    cursor = other;
                    if scene.media[other.material_index].solid
                        && !same_boundary_face(surface, other)
                        && !skipped.iter().any(|&last| same_boundary_face(last, other))
                        && !touching
                            .iter()
                            .any(|&(last, _)| same_boundary_face(last, other))
                    {
                        if present(other) {
                            touching.push(candidate);
                        } else {
                            skipped.push(other);
                        }
                    }
                }
            }
            return (hit, None);
        }
        skipped.push(surface);
        hit = scene
            .geometry
            .closest_hit_after(ray, Some(surface), needs_tangent);
    }
    (None, emitter)
}

fn same_boundary_face(first: SurfaceHit, other: SurfaceHit) -> bool {
    BoundaryId::from(first) == BoundaryId::from(other)
        && first.front_face == other.front_face
        && first.is_coplanar_with(other)
}

fn surface_coverage(
    scene: &CompiledScene,
    hit: SurfaceHit,
    contains: impl FnOnce(BoundaryId) -> bool,
) -> f32 {
    let opacity = scene.materials[hit.material_index].opacity();
    if opacity < 1.0 && !hit.front_face && scene.media[hit.material_index].solid {
        f32::from(contains(hit.into()))
    } else {
        opacity
    }
}

struct ShadowMedia<'a> {
    stack: &'a MediumStack,
    active: Option<Medium>,
    exited: Option<BoundaryId>,
}

impl ShadowMedia<'_> {
    fn contains(&self, id: BoundaryId) -> bool {
        self.active.is_some_and(|medium| medium.boundary == id)
            || (self.exited != Some(id) && self.stack.find(id).is_some())
    }
}

#[derive(Default)]
struct ShadowTransmittance {
    holes: Rgb,
    sheets: Rgb,
}

#[derive(Clone, Copy)]
enum ShadowEndpoint {
    Mesh(SurfaceHit),
    Explicit(SurfaceHit),
}

fn shadow_transmittance(
    scene: &CompiledScene,
    ray: Ray,
    direction: Vec3,
    sheet_budget: u32,
    endpoint: Option<ShadowEndpoint>,
    media: &ShadowMedia<'_>,
) -> ShadowTransmittance {
    let ambient_ior = media.active.map_or(1.0, |medium| medium.ior);
    if !ray.is_valid() {
        return ShadowTransmittance::default();
    }
    let explicit_occluder = match endpoint {
        Some(ShadowEndpoint::Mesh(mesh)) => scene
            .emitters
            .closest_hit(&ray)
            .is_some_and(|light| explicit_owns_hit(light, mesh)),
        Some(ShadowEndpoint::Explicit(target)) => scene
            .emitters
            .closest_hit(&ray)
            .is_some_and(|light| light.precedes(target)),
        None => scene.emitters.any_hit(&ray, ray.tmax),
    };
    if explicit_occluder {
        return ShadowTransmittance::default();
    }
    if !scene.has_opacity_materials
        && (sheet_budget == 0
            || !(scene.has_straight_transmission || (ambient_ior != 1.0 && scene.has_thin_walled)))
        && !matches!(endpoint, Some(ShadowEndpoint::Explicit(_)))
    {
        return ShadowTransmittance {
            holes: {
                let blocked = if let Some(ShadowEndpoint::Mesh(endpoint)) = endpoint {
                    scene
                        .geometry
                        .closest_hit(&ray)
                        .is_some_and(|hit| hit.precedes(endpoint))
                } else {
                    scene.geometry.any_hit(&ray, ray.tmax)
                };
                if blocked { Rgb::ZERO } else { Rgb::ONE }
            },
            sheets: Rgb::ZERO,
        };
    }

    let mut holes = Rgb::ONE;
    // Entry k carries paths with k+1 present sheets. With zero opacity
    // decisions these reduce to a single product. The scatter depth budget
    // also applies to NEE, so discard paths requiring too many sheet impulses.
    let mut sheets = Vec::<Rgb>::new();
    let can_transmit = |bsdf: &OpenPbrBsdf| {
        sheet_budget > 0
            && (bsdf.has_straight_transmission() || (ambient_ior != 1.0 && bsdf.is_thin_walled()))
    };
    let mut after = None;
    let mut coverage_faces = Vec::new();
    while let Some((hit, tangent)) = scene.geometry.closest_hit_after(&ray, after, |material| {
        let bsdf = &scene.materials[material];
        can_transmit(bsdf) && bsdf.is_anisotropic()
    }) {
        match endpoint {
            Some(ShadowEndpoint::Mesh(target)) if !hit.precedes(target) => break,
            Some(ShadowEndpoint::Explicit(target)) => {
                if hit.t_exact >= target.t_exact {
                    break;
                }
                // A differently triangulated coplanar mesh can sort earlier
                // numerically. Skip it and keep looking for closer blockers.
                if explicit_owns_hit(target, hit) {
                    after = Some(hit);
                    continue;
                }
            }
            _ => {}
        }
        let bsdf = &scene.materials[hit.material_index];
        let solid = scene.media[hit.material_index].solid;
        if solid && hit.front_face && bsdf.opacity() > 0.0 && bsdf.opacity() < 1.0 {
            if coverage_faces
                .first()
                .is_some_and(|old: &SurfaceHit| !old.is_coplanar_with(hit))
            {
                coverage_faces.clear();
            }
            if coverage_faces
                .iter()
                .any(|&old| same_boundary_face(old, hit))
            {
                after = Some(hit);
                continue;
            }
            coverage_faces.push(hit);
        }
        let opacity = surface_coverage(scene, hit, |id| media.contains(id));
        if opacity > 0.0 {
            let absent = 1.0 - opacity;
            let through = if can_transmit(bsdf) {
                let boundary = scene.boundary_bsdf(hit.material_index, ambient_ior, None, false);
                let bsdf = boundary.as_deref().unwrap_or(bsdf);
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
        after = Some(hit);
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
}

enum DirectVertex<'a> {
    Surface {
        surface: &'a Surface<'a>,
        incident: Option<Medium>,
        transmitted: Option<Medium>,
        media: &'a MediumStack,
        destination: Option<&'a MediumStack>,
    },
    Volume {
        position: Vec3,
        incoming: Vec3,
        guide: PhaseProposal,
        medium: Medium,
        media: &'a MediumStack,
    },
}

impl DirectVertex<'_> {
    fn explicit_shadow_segment(
        &self,
        scene: &CompiledScene,
        triangle: usize,
        position: Vec3,
        origin: Vec3,
        direction: Vec3,
    ) -> Option<(Ray, Option<ShadowEndpoint>)> {
        let connection = Ray::new(position, direction);
        let (sample, _) = scene.emitters.hit_triangle(triangle, &connection, false)?;
        let shifted = Ray::new(origin, sample.position - origin);
        let (ray, endpoint) =
            if let Some((endpoint, _)) = scene.emitters.hit_triangle(triangle, &shifted, false) {
                (shifted, endpoint)
            } else {
                // The shifted direction can miss a sample on a triangle edge.
                // Keep the original hit and start outside the source error bound.
                let Self::Surface { surface, .. } = self else {
                    return None;
                };
                let normal = surface.hit.geometric_normal.as_dvec3();
                let start = (origin.as_dvec3() - connection.origin.as_dvec3()).dot(normal)
                    / direction.as_dvec3().dot(normal);
                let ray = Ray {
                    tmin: (start as f32).max(0.0),
                    ..connection
                };
                (ray, sample)
            };
        Some((
            Ray {
                tmax: next_up(endpoint.t),
                ..ray
            },
            Some(ShadowEndpoint::Explicit(endpoint)),
        ))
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
        let index = uniform_emitter_index(sampler, count);
        let index = if config.enable_nee {
            index
        } else {
            scene.analytic_lights[index]
        };
        let u = sampler.next_2d();
        let position = match self {
            Self::Surface { surface, .. } => surface.hit.position,
            Self::Volume { position, .. } => *position,
        };
        let (mut light, target, selection, source, mesh_target) =
            if let Some(&light) = scene.lights.get(index) {
                let sample = light.sample(position, u)?;
                let target = match light {
                    Light::Point(point) => Some(point.position),
                    Light::Directional(_) | Light::TriangleArea(_) => None,
                };
                (sample, target, 1.0, LightSource::Light(index), None)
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
                    None,
                )
            } else {
                let (emitter, mass) = scene.mesh_lights.sample(sampler.next_u32())?;
                let mut sample = emitter.area.sample(position, u)?;
                let bsdf = &scene.materials[emitter.material];
                let connection = Ray::new(position, sample.direction);
                let (hit, tangent) = scene.geometry.hit_triangle(
                    emitter.triangle,
                    &connection,
                    bsdf.is_anisotropic(),
                )?;
                let source = MeshEmitter::from(hit);
                let surface = Surface::new(hit, tangent, -sample.direction, bsdf);
                sample.radiance = bsdf.coated_emission(surface.wo);
                (
                    sample,
                    Some(surface.offset(-sample.direction)),
                    mass,
                    LightSource::Mesh(source),
                    Some((emitter.triangle, hit, tangent)),
                )
            };
        let (conditional_pdf, is_delta) = match light.pdf {
            LightPdf::Delta => (1.0, true),
            LightPdf::SolidAngle(pdf) => (pdf, false),
        };
        let pdf = f64::from(conditional_pdf) * selection / count as f64;
        if !pdf.is_finite() || pdf <= 0.0 {
            return None;
        }
        let (bsdf, bsdf_pdf, cosine, origin, shadow_media) = match self {
            Self::Surface {
                surface,
                incident,
                transmitted,
                media,
                destination,
            } => {
                let local = surface.frame.to_local(light.direction);
                let (bsdf, pdf) = if surface.valid_direction(light.direction, local) {
                    (
                        surface.bsdf.eval(surface.wo, local),
                        surface.bsdf.pdf(surface.wo, local),
                    )
                } else {
                    (Rgb::ZERO, 0.0)
                };
                let shadow_media = if surface.wo.z * local.z > 0.0 {
                    ShadowMedia {
                        stack: media,
                        active: *incident,
                        exited: None,
                    }
                } else {
                    ShadowMedia {
                        stack: destination.unwrap_or(media),
                        active: *transmitted,
                        exited: (destination.is_none() && !surface.hit.front_face)
                            .then(|| surface.hit.into()),
                    }
                };
                (
                    bsdf,
                    f64::from(pdf),
                    f64::from(local.z.abs()),
                    surface.offset(light.direction),
                    shadow_media,
                )
            }
            Self::Volume {
                position,
                incoming,
                guide,
                medium,
                media,
            } => {
                let g = medium.coefficients.anisotropy;
                let physical = phase(incoming.dot(light.direction), g);
                (
                    Rgb::ONE * physical as f32,
                    guide.pdf(*incoming, light.direction, g),
                    1.0,
                    *position,
                    ShadowMedia {
                        stack: media,
                        active: Some(*medium),
                        exited: None,
                    },
                )
            }
        };
        let outgoing = shadow_media.active;
        let weight = if config.enable_mis && !is_delta {
            power_heuristic(pdf, bsdf_pdf)
        } else {
            1.0
        };
        let emitter_opacity = if let Some((_, hit, tangent)) = mesh_target {
            let base = &scene.materials[hit.material_index];
            if let Some(medium) = outgoing {
                let boundary = (!hit.front_face && medium.boundary == hit.into()).then_some(medium);
                let exterior = boundary.map_or(medium.ior, |medium| medium.exterior_ior);
                let variant = scene.boundary_bsdf(hit.material_index, exterior, None, false);
                let bsdf = variant.as_deref().unwrap_or(base);
                let surface = Surface::new(hit, tangent, -light.direction, bsdf);
                light.radiance = bsdf.coated_emission(surface.wo);
            }
            f64::from(surface_coverage(scene, hit, |id| shadow_media.contains(id)))
        } else {
            1.0
        };
        if !light.radiance.is_finite() {
            return None;
        }
        // Area-light visibility ends at the ordered triangle hit, so blockers
        // in the same f32 distance bin are still visited before the endpoint.
        let mesh_segment = mesh_target.and_then(|(triangle, hit, _)| {
            let query = Ray::new(origin, hit.position - origin);
            let (endpoint, _) = scene.geometry.hit_triangle(triangle, &query, false)?;
            let ray = Ray {
                tmax: next_up(endpoint.t),
                ..query
            };
            Some((ray, Some(ShadowEndpoint::Mesh(endpoint))))
        });
        if mesh_segment.is_none()
            && let Some((triangle, _, _)) = mesh_target
        {
            let connection = Ray::new(position, light.direction);
            let (endpoint, _) = scene.geometry.hit_triangle(triangle, &connection, false)?;
            let query = Ray {
                tmax: next_up(endpoint.t),
                ..connection
            };
            if scene
                .emitters
                .closest_hit(&query)
                .is_some_and(|light| light.is_coplanar_with(endpoint))
            {
                return None;
            }
        }
        let explicit_triangle = match source {
            LightSource::Light(index) => scene.area_light_triangles[index],
            _ => None,
        };
        let (shadow, endpoint) = if let Some(triangle) = explicit_triangle {
            self.explicit_shadow_segment(scene, triangle, position, origin, light.direction)?
        } else if let Some(segment) = mesh_segment {
            segment
        } else {
            let ray = match target {
                Some(target) => Ray::with_interval(origin, target - origin, 0.0, next_down(1.0)),
                None => Ray::new(origin, light.direction),
            };
            (ray, None)
        };
        let mut visibility = shadow_transmittance(
            scene,
            shadow,
            light.direction,
            sheet_budget,
            endpoint,
            &shadow_media,
        );
        if let Some(medium) = outgoing {
            let distance = match endpoint {
                Some(ShadowEndpoint::Mesh(hit) | ShadowEndpoint::Explicit(hit)) => {
                    (hit.position.as_dvec3() - position.as_dvec3()).length()
                }
                None => target.map_or(f64::INFINITY, |target| {
                    (target.as_dvec3() - position.as_dvec3()).length()
                }),
            };
            let beer = transmittance(medium.coefficients, distance);
            visibility.holes *= beer;
            visibility.sheets *= beer;
        }
        // Holes preserve the directional PDF and use ordinary emitter MIS.
        // A straight sheet chain is integrated here with unit MIS weight.
        let visible = visibility.holes != Rgb::ZERO || visibility.sheets != Rgb::ZERO;
        let contribution = if !visible {
            Rgb::ZERO
        } else {
            let transmittance = wide(visibility.holes) * weight + wide(visibility.sheets);
            let scale = cosine * emitter_opacity / pdf;
            narrow(wide(throughput) * wide(bsdf) * wide(light.radiance) * transmittance * scale)
        };
        if RECORD && R::RECORDS {
            let event = Nee {
                source,
                direction: light.direction,
                distance: light.distance.is_finite().then_some(light.distance),
                radiance: narrow(wide(light.radiance) * emitter_opacity),
                visible,
                bsdf,
                pdf: pdf as f32,
                bsdf_pdf: bsdf_pdf as f32,
                is_delta,
                mis_weight: weight as f32,
                opacity_transmittance: visibility.holes,
                sheet_transmittance: visibility.sheets,
                contribution: Vec3::from_array(contribution.to_array()),
            };
            match self {
                Self::Surface { .. } => recorder.on_nee(event),
                Self::Volume { .. } => recorder.on_volume_nee(event),
            }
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
    fn emission_weight_is_applied_before_narrowing() {
        let bright = Rgb::ONE * 1e36;
        let throughput = Rgb::ONE * 1e8;
        assert_eq!(weighted_emission(throughput, bright, 0.0), Rgb::ZERO);
        let weight = power_heuristic(1.0, 1e24);
        assert_eq!(weight as f32, 0.0);
        let contribution = weighted_emission(throughput, bright, weight).to_array()[0];
        assert!((contribution - 1e-4).abs() < 1e-11);
    }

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
