use physalis_bsdf::LobeKind;
use physalis_math::{Ray, Rgb, Vec3};
use serde::{Serialize, Serializer};

/// The camera ray that starts a path.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct PrimaryRay {
    /// The world-space camera ray.
    #[serde(serialize_with = "serialize_ray")]
    pub ray: Ray,
}

/// A ray intersection with a material surface.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct Hit {
    /// The world-space hit position.
    pub position: Vec3,
    /// The world-space geometric normal facing the incoming segment.
    pub geometric_normal: Vec3,
    /// The world-space shading normal facing the geometric normal.
    pub shading_normal: Vec3,
    /// Whether the ray hit the exterior side.
    pub front_face: bool,
    /// Index of the intersected material.
    pub material_index: usize,
    /// Index of the source mesh.
    pub mesh_index: usize,
    /// Index of the triangle within the mesh.
    pub primitive_index: usize,
    /// Index of the scene instance, if explicitly placed.
    pub instance_index: Option<usize>,
}

/// The emitter sampled by next-event estimation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum LightSource {
    /// An explicit light at the given scene index.
    Light(usize),
    /// A triangle of an emissive material surface.
    Mesh(MeshEmitter),
    /// The scene environment.
    Environment,
}

/// Identifies a placed triangle with an emissive material.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct MeshEmitter {
    /// Index of the source mesh.
    pub mesh_index: usize,
    /// Index of the triangle within the mesh.
    pub primitive_index: usize,
    /// Index of the scene instance, if explicitly placed.
    pub instance_index: Option<usize>,
}

impl From<physalis_scene::Hit> for MeshEmitter {
    fn from(hit: physalis_scene::Hit) -> Self {
        Self {
            mesh_index: hit.mesh_index,
            primitive_index: hit.primitive_index,
            instance_index: hit.instance_index,
        }
    }
}

/// A next-event estimation sample.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct Nee {
    /// The sampled emitter.
    pub source: LightSource,
    /// The world-space direction toward the emitter.
    pub direction: Vec3,
    /// The distance to the emitter, or None for distant emitters.
    pub distance: Option<f32>,
    /// The emitter's incident linear radiance.
    pub radiance: Rgb,
    /// Whether the shadow segment reaches the emitter.
    pub visible: bool,
    /// The evaluated continuous BSDF.
    pub bsdf: Rgb,
    /// Joint light selection and directional density or discrete probability mass.
    pub pdf: f32,
    /// Solid-angle BSDF density in the sampled direction.
    pub bsdf_pdf: f32,
    /// Whether the light direction is discrete.
    pub is_delta: bool,
    /// MIS weight for connections through only opacity holes.
    pub mis_weight: f32,
    /// Transmittance along connections containing only opacity holes.
    pub opacity_transmittance: Rgb,
    /// Transmittance along connections through present sheets, with unit MIS weight.
    pub sheet_transmittance: Rgb,
    /// The linear RGB contribution including path throughput and visibility.
    pub contribution: Vec3,
}

/// A sampled surface scattering event.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct Scatter {
    /// The continuation direction in world space, also stored as wi.
    pub direction: Vec3,
    /// The direction leaving the surface toward the next vertex.
    pub wi: Vec3,
    /// The direction leaving the surface toward the previous vertex.
    pub wo: Vec3,
    /// The selected BSDF component.
    #[serde(serialize_with = "serialize_lobe")]
    pub lobe: LobeKind,
    /// The BSDF value or integrated delta coefficient.
    pub bsdf: Rgb,
    /// Solid-angle density or discrete probability mass.
    pub pdf: f32,
    /// Whether the scattering direction is discrete.
    pub is_delta: bool,
    /// Weight at the next emitter reached by this sample, or one if none was reached.
    pub mis_weight: f32,
    /// The updated linear RGB path throughput before Russian roulette.
    pub throughput: Vec3,
}

/// A subsurface scattering event.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct Subsurface {
    /// The world-space entry point.
    pub entry: Vec3,
    /// The world-space exit point.
    pub exit: Vec3,
}

/// A collision and continuation inside a homogeneous medium.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct VolumeScatter {
    /// World-space collision position.
    pub position: Vec3,
    /// World-space continuation direction.
    pub direction: Vec3,
    /// Material index of the active medium.
    pub material_index: usize,
    /// Whether the active medium is the solid subsurface slab.
    pub subsurface: bool,
    /// Whether the continuation direction was sampled via Dwivedi subsurface guiding.
    pub dwivedi_guided: bool,
    /// Phase proposal density per steradian.
    pub pdf: f32,
    /// Updated path throughput before Russian roulette.
    pub throughput: Rgb,
}

/// A transmission event leaving a solid subsurface slab.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct SubsurfaceExit {
    /// World-space exit position.
    pub position: Vec3,
    /// Material index of the exited medium.
    pub material_index: usize,
    /// Mesh containing the boundary.
    pub mesh_index: usize,
    /// Placement of the mesh when explicitly instanced.
    pub instance_index: Option<usize>,
}

/// A recorded volume vertex and its direct-light estimate.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct VolumeTrace {
    /// Number of material hits preceding the vertex.
    pub surface_hits: usize,
    /// The volume collision and its continuation.
    pub scatter: VolumeScatter,
    /// The direct-light sample, if one was generated.
    pub nee: Option<Nee>,
    /// MIS weight applied when this continuation reaches an emitter.
    pub mis_weight: f32,
}

/// A ray that left the scene without an intersection.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct Miss {
    /// The escaping world-space ray.
    #[serde(serialize_with = "serialize_ray")]
    pub ray: Ray,
    /// Environment radiance before weighting.
    pub radiance: Rgb,
    /// Weight applied to the BSDF sample.
    pub mis_weight: f32,
    /// The resulting linear RGB contribution.
    pub contribution: Rgb,
}

/// Emitter reached by a camera or scattering ray.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum EmissionSource {
    /// An explicit area light at the given scene index.
    Light(usize),
    /// A triangle of an emissive material surface.
    Mesh(MeshEmitter),
}

/// Intersection with a visible triangle emitter.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct Emission {
    /// The intersected emitter.
    pub source: EmissionSource,
    /// The world-space intersection point.
    pub position: Vec3,
    /// Radiance emitted toward the previous vertex.
    pub radiance: Rgb,
    /// Weight applied to the BSDF sample.
    pub mis_weight: f32,
    /// The resulting linear RGB contribution.
    pub contribution: Rgb,
}

/// A surface skipped by stochastic geometry opacity.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct OpacityPassThrough {
    /// World-space position of the skipped intersection.
    pub position: Vec3,
    /// Index of the skipped material.
    pub material_index: usize,
    /// Probability of surface presence.
    pub opacity: f32,
    /// Number of scattering events before this intersection.
    pub bounce: u32,
}

/// The reason a path ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum TerminateReason {
    /// The path reached the environment.
    Escaped,
    /// The path hit an explicit area emitter.
    Emitter,
    /// The configured bounce limit was reached.
    DepthLimit,
    /// The next volume collision would exceed the configured collision limit.
    VolumeDepthLimit,
    /// The path was stopped by Russian roulette.
    RussianRoulette,
    /// The path can no longer contribute radiance.
    NoThroughput,
}

/// The final event for a path.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct Terminate {
    /// The reason the path ended.
    pub reason: TerminateReason,
    /// The path's accumulated radiance in linear RGB.
    pub radiance: Vec3,
}

/// Observes the decisions and contributions of a traced path.
///
/// Hooks accept event data by value and may accumulate state in the recorder.
/// The tracer selects the recorder at compile time.
pub trait PathRecorder {
    /// Whether the tracer should construct events for this recorder.
    const RECORDS: bool = true;

    /// Records the camera ray.
    fn on_primary_ray(&mut self, event: PrimaryRay);
    /// Records a surface intersection.
    fn on_hit(&mut self, event: Hit);
    /// Records a next-event estimation sample.
    fn on_nee(&mut self, event: Nee);
    /// Records a sampled surface scattering event.
    fn on_scatter(&mut self, event: Scatter);
    /// Records a subsurface scattering event.
    fn on_subsurface(&mut self, event: Subsurface);
    /// Records a scattering event inside a volume, including subsurface slabs.
    fn on_volume_scatter(&mut self, _event: VolumeScatter) {}
    /// Records the light sampled at the latest volume vertex.
    fn on_volume_nee(&mut self, _event: Nee) {}
    /// Records transmission out of a solid subsurface slab.
    fn on_subsurface_exit(&mut self, _event: SubsurfaceExit) {}
    /// Records a ray that misses the scene.
    fn on_miss(&mut self, event: Miss);
    /// Records an intersection with an emitter.
    fn on_emission(&mut self, _event: Emission) {}
    /// Records a surface skipped without a scattering event.
    fn on_opacity_pass_through(&mut self, _event: OpacityPassThrough) {}
    /// Records the end of the path.
    fn on_terminate(&mut self, event: Terminate);
}

/// A zero-sized recorder for rendering without instrumentation.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct NoOpRecorder;

impl PathRecorder for NoOpRecorder {
    const RECORDS: bool = false;

    #[inline(always)]
    fn on_primary_ray(&mut self, _: PrimaryRay) {}

    #[inline(always)]
    fn on_hit(&mut self, _: Hit) {}

    #[inline(always)]
    fn on_nee(&mut self, _: Nee) {}

    #[inline(always)]
    fn on_scatter(&mut self, _: Scatter) {}

    #[inline(always)]
    fn on_subsurface(&mut self, _: Subsurface) {}

    #[inline(always)]
    fn on_miss(&mut self, _: Miss) {}

    #[inline(always)]
    fn on_emission(&mut self, _: Emission) {}

    #[inline(always)]
    fn on_terminate(&mut self, _: Terminate) {}
}

/// A primary sample's material bounces and terminal events.
#[derive(Debug, Clone, Serialize)]
pub struct SampleTrace {
    /// Zero-based sample index.
    pub sample_index: usize,
    /// The primary camera ray.
    pub primary_ray: PrimaryRay,
    /// Surface bounces in order from the camera.
    pub hits: Vec<BounceTrace>,
    /// Volume collisions in path order.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub volume: Vec<VolumeTrace>,
    /// Solid subsurface exits in path order.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub subsurface_exits: Vec<SubsurfaceExit>,
    /// A terminal environment event, if the ray escaped.
    pub miss: Option<Miss>,
    /// A terminal area-emitter event, if the ray hit one.
    pub emission: Option<Emission>,
    /// Skipped intersections in ray order, including on the terminal segment.
    pub opacity_pass_through: Vec<OpacityPassThrough>,
    /// How the path ended.
    pub terminate_reason: TerminateReason,
    /// Total linear RGB contribution of this sample.
    pub radiance: Rgb,
}

/// One material surface and the events evaluated there.
#[derive(Debug, Clone, Serialize)]
pub struct BounceTrace {
    /// The ray's intersection with the surface.
    pub hit: Hit,
    /// Emission contributed by this material surface, if emissive.
    pub emission: Option<Emission>,
    /// The direct light sample, if the emitter yielded a direction.
    pub nee: Option<Nee>,
    /// The sampled continuation, if one was generated.
    pub scatter: Option<Scatter>,
    /// Subsurface events associated with this bounce.
    pub subsurface: Vec<Subsurface>,
}

/// The rendered pixel and its individual primary samples.
#[derive(Debug, Clone, Serialize)]
pub struct PixelTrace {
    /// Horizontal raster coordinate, from the left.
    pub x: u32,
    /// Vertical raster coordinate, from the top.
    pub y: u32,
    /// The pixel's average linear RGB radiance.
    pub radiance: Rgb,
    /// Path trees in sample order.
    pub samples: Vec<SampleTrace>,
}

/// A recorder that retains full path trees for later inspection.
///
/// The tracer emits one primary event before each path and one termination
/// event after it. Only terminated paths appear in the serialized output.
#[derive(Debug, Clone, Default, Serialize)]
pub struct TraceRecorder {
    samples: Vec<SampleTrace>,
    #[serde(skip)]
    active: Option<SampleTrace>,
}

impl TraceRecorder {
    /// Completed samples in recording order.
    pub fn samples(&self) -> &[SampleTrace] {
        &self.samples
    }

    /// Consumes the recorder and returns the completed samples.
    pub fn into_samples(self) -> Vec<SampleTrace> {
        self.samples
    }

    fn last_hit(&mut self) -> Option<&mut BounceTrace> {
        self.active.as_mut()?.hits.last_mut()
    }

    fn set_emitter_weight(&mut self, weight: f32) {
        if let Some(path) = self.active.as_mut() {
            Self::set_previous_weight(path, path.hits.len(), weight);
        }
    }

    fn set_previous_weight(path: &mut SampleTrace, surface_hits: usize, weight: f32) {
        if let Some(volume) = path
            .volume
            .last_mut()
            .filter(|volume| volume.surface_hits == surface_hits)
        {
            volume.mis_weight = weight;
        } else if let Some(scatter) = path.hits[..surface_hits]
            .last_mut()
            .and_then(|hit| hit.scatter.as_mut())
        {
            scatter.mis_weight = weight;
        }
    }
}

impl PathRecorder for TraceRecorder {
    fn on_primary_ray(&mut self, event: PrimaryRay) {
        self.active = Some(SampleTrace {
            sample_index: self.samples.len(),
            primary_ray: event,
            hits: Vec::new(),
            volume: Vec::new(),
            subsurface_exits: Vec::new(),
            miss: None,
            emission: None,
            opacity_pass_through: Vec::new(),
            terminate_reason: TerminateReason::NoThroughput,
            radiance: Rgb::ZERO,
        });
    }

    fn on_hit(&mut self, event: Hit) {
        if let Some(path) = self.active.as_mut() {
            path.hits.push(BounceTrace {
                hit: event,
                emission: None,
                nee: None,
                scatter: None,
                subsurface: Vec::new(),
            });
        }
    }

    fn on_nee(&mut self, event: Nee) {
        if let Some(hit) = self.last_hit() {
            hit.nee = Some(event);
        }
    }

    fn on_scatter(&mut self, event: Scatter) {
        if let Some(hit) = self.last_hit() {
            hit.scatter = Some(event);
        }
    }

    fn on_subsurface(&mut self, event: Subsurface) {
        if let Some(hit) = self.last_hit() {
            hit.subsurface.push(event);
        }
    }

    fn on_volume_scatter(&mut self, event: VolumeScatter) {
        if let Some(path) = self.active.as_mut() {
            path.volume.push(VolumeTrace {
                surface_hits: path.hits.len(),
                scatter: event,
                nee: None,
                mis_weight: 1.0,
            });
        }
    }

    fn on_volume_nee(&mut self, event: Nee) {
        if let Some(volume) = self.active.as_mut().and_then(|path| path.volume.last_mut()) {
            volume.nee = Some(event);
        }
    }

    fn on_subsurface_exit(&mut self, event: SubsurfaceExit) {
        if let Some(path) = self.active.as_mut() {
            path.subsurface_exits.push(event);
            if let Some(entry) = path.hits.iter().rev().find(|bounce| {
                let hit = bounce.hit;
                hit.front_face
                    && hit.mesh_index == event.mesh_index
                    && hit.instance_index == event.instance_index
                    && bounce
                        .scatter
                        .is_some_and(|scatter| scatter.lobe == LobeKind::DielectricTransmission)
            }) {
                let entry = entry.hit.position;
                self.on_subsurface(Subsurface {
                    entry,
                    exit: event.position,
                });
            }
        }
    }

    fn on_miss(&mut self, event: Miss) {
        self.set_emitter_weight(event.mis_weight);
        if let Some(path) = self.active.as_mut() {
            path.miss = Some(event);
        }
    }

    fn on_emission(&mut self, event: Emission) {
        match event.source {
            EmissionSource::Light(_) => {
                self.set_emitter_weight(event.mis_weight);
                if let Some(path) = self.active.as_mut() {
                    path.emission = Some(event);
                }
            }
            EmissionSource::Mesh(_) => {
                if let Some(path) = self.active.as_mut()
                    && let Some((hit, previous)) = path.hits.split_last_mut()
                {
                    hit.emission = Some(event);
                    let surface_hits = previous.len();
                    Self::set_previous_weight(path, surface_hits, event.mis_weight);
                }
            }
        }
    }

    fn on_opacity_pass_through(&mut self, event: OpacityPassThrough) {
        if let Some(path) = self.active.as_mut() {
            path.opacity_pass_through.push(event);
        }
    }

    fn on_terminate(&mut self, event: Terminate) {
        if let Some(mut path) = self.active.take() {
            path.terminate_reason = event.reason;
            path.radiance = Rgb::from_array(event.radiance.to_array());
            self.samples.push(path);
        }
    }
}

fn serialize_ray<S: Serializer>(ray: &Ray, serializer: S) -> Result<S::Ok, S::Error> {
    #[derive(Serialize)]
    struct RayFields {
        origin: Vec3,
        direction: Vec3,
        tmin: f32,
        tmax: Option<f32>,
    }

    RayFields {
        origin: ray.origin,
        direction: ray.direction,
        tmin: ray.tmin,
        tmax: ray.tmax.is_finite().then_some(ray.tmax),
    }
    .serialize(serializer)
}

fn serialize_lobe<S: Serializer>(lobe: &LobeKind, serializer: S) -> Result<S::Ok, S::Error> {
    serializer.serialize_str(match lobe {
        LobeKind::Diffuse => "diffuse",
        LobeKind::Subsurface => "subsurface",
        LobeKind::SpecularReflection => "specular_reflection",
        LobeKind::Metallic => "metallic",
        LobeKind::DielectricTransmission => "dielectric_transmission",
        LobeKind::Coat => "coat",
        LobeKind::Fuzz => "fuzz",
    })
}
