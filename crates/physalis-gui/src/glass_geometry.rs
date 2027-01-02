use physalis_bsdf::LobeKind;
use physalis_gui::gpu_bytes::{ALIGNMENT, pack_vec4};
use physalis_math::{Mat4, Vec3};
use physalis_render::{Nee, PixelTrace, SampleTrace, VolumeTrace};
use physalis_scene::{Light, Scene, TriangleMesh};

const WIRE: [f32; 3] = [0.42, 0.59, 0.73];
const LIGHT: [f32; 3] = [1.0, 0.79, 0.30];
const PRIMARY: [f32; 3] = [0.76, 0.90, 1.0];
const ESCAPED: [f32; 3] = [0.67, 0.70, 0.86];
const EMITTER: [f32; 3] = [1.0, 0.90, 0.45];
const OCCLUDED: [f32; 3] = [1.0, 0.24, 0.22];
const GEOMETRIC: [f32; 3] = [0.47, 0.83, 0.41];
const SHADING: [f32; 3] = [0.79, 0.97, 0.56];
pub(crate) const DWIVEDI_GUIDED: [f32; 3] = [1.0, 0.38, 0.68];
pub(crate) const EMISSIVE_HIT: [f32; 3] = [1.0, 0.95, 0.35];
pub(crate) const OPACITY_PASS: [f32; 3] = [0.72, 0.94, 0.98];
pub(crate) const SSS_EXIT: [f32; 3] = [0.18, 0.95, 0.72];

#[derive(Debug)]
pub(crate) struct Vertex {
    pub(crate) position: Vec3,
    pub(crate) color: [f32; 4],
}

impl Vertex {
    pub(crate) const STRIDE: usize = 2 * ALIGNMENT;

    pub(crate) fn pack(&self) -> [[u8; ALIGNMENT]; 2] {
        [
            pack_vec4(self.position.extend(1.0).to_array()),
            pack_vec4(self.color),
        ]
    }
}

type Lines = Vec<Vertex>;

fn line(lines: &mut Lines, a: Vec3, b: Vec3, rgb: [f32; 3], alpha: f32) {
    if a.is_finite() && b.is_finite() && a != b {
        let [r, g, b_channel] = rgb;
        let color = [r, g, b_channel, alpha];
        lines.extend([Vertex { position: a, color }, Vertex { position: b, color }]);
    }
}

fn triangle(lines: &mut Lines, [a, b, c]: [Vec3; 3], rgb: [f32; 3], alpha: f32) {
    for (p, q) in [(a, b), (b, c), (c, a)] {
        line(lines, p, q, rgb, alpha);
    }
}

fn cross(lines: &mut Lines, center: Vec3, radius: f32, rgb: [f32; 3], alpha: f32) {
    for axis in [Vec3::X, Vec3::Y, Vec3::Z] {
        line(
            lines,
            center - axis * radius,
            center + axis * radius,
            rgb,
            alpha,
        );
    }
}

fn diamond(lines: &mut Lines, center: Vec3, radius: f32, rgb: [f32; 3], alpha: f32) {
    let px = center + Vec3::X * radius;
    let nx = center - Vec3::X * radius;
    let py = center + Vec3::Y * radius;
    let ny = center - Vec3::Y * radius;
    let pz = center + Vec3::Z * radius;
    let nz = center - Vec3::Z * radius;
    for (a, b) in [
        (px, py),
        (py, nx),
        (nx, ny),
        (ny, px),
        (pz, px),
        (pz, nx),
        (pz, py),
        (pz, ny),
        (nz, px),
        (nz, nx),
        (nz, py),
        (nz, ny),
    ] {
        line(lines, a, b, rgb, alpha);
    }
}

fn mesh_lines(lines: &mut Lines, mesh: &TriangleMesh, transform: Mat4) {
    let points: Vec<_> = mesh
        .positions
        .iter()
        .map(|&p| transform.transform_point3(p))
        .collect();
    for &[a, b, c] in &mesh.indices {
        if let (Some(&a), Some(&b), Some(&c)) = (
            points.get(a as usize),
            points.get(b as usize),
            points.get(c as usize),
        ) {
            triangle(lines, [a, b, c], WIRE, 0.30);
        }
    }
}

#[derive(Debug)]
pub(crate) struct SceneLines {
    pub(crate) vertices: Lines,
    pub(crate) scale: f32,
}

impl SceneLines {
    pub(crate) fn build(scene: &Scene) -> Self {
        let mut vertices = Vec::new();
        if scene.instances.is_empty() {
            for mesh in &scene.meshes {
                mesh_lines(&mut vertices, mesh, Mat4::IDENTITY);
            }
        } else {
            for instance in &scene.instances {
                if let Some(mesh) = scene.meshes.get(instance.mesh_index) {
                    mesh_lines(&mut vertices, mesh, instance.transform);
                }
            }
        }
        let (min, max) = vertices.iter().map(|v| v.position).fold(
            (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY)),
            |(min, max), p| (min.min(p), max.max(p)),
        );
        let extent = (max.as_dvec3() - min.as_dvec3()).length();
        let scale = if min.is_finite() && extent > 0.0 {
            extent.clamp(1e-9, 1e30) as f32
        } else {
            (scene.camera.position.as_dvec3() - scene.camera.target.as_dvec3())
                .length()
                .clamp(1e-9, 1e30) as f32
        };
        let center = if min.is_finite() {
            min * 0.5 + max * 0.5
        } else {
            scene.camera.target
        };
        let radius = scale * 0.022;
        for (index, light) in scene.lights.iter().enumerate() {
            match *light {
                Light::TriangleArea(area) => triangle(&mut vertices, area.vertices, LIGHT, 0.9),
                Light::Point(point) => cross(&mut vertices, point.position, radius, LIGHT, 0.9),
                Light::Directional(light) => {
                    let direction = light.direction.as_dvec3().normalize().as_vec3();
                    let tip = center - direction * scale * 0.5
                        + Vec3::Y * (scale * (0.30 + 0.04 * index as f32));
                    let stem = tip - direction * 4.0 * radius;
                    let side = direction.any_orthonormal_vector() * radius;
                    line(&mut vertices, stem, tip, LIGHT, 0.9);
                    for wing in [-side, side] {
                        line(
                            &mut vertices,
                            tip,
                            tip - direction * radius + wing,
                            LIGHT,
                            0.9,
                        );
                    }
                }
            }
        }
        Self { vertices, scale }
    }
}

pub(crate) fn lobe_color(lobe: LobeKind) -> [f32; 3] {
    match lobe {
        LobeKind::Diffuse => [0.28, 0.78, 0.47],
        LobeKind::Subsurface => [0.31, 0.86, 0.83],
        LobeKind::SpecularReflection => [0.38, 0.71, 1.0],
        LobeKind::Metallic => [1.0, 0.53, 0.28],
        LobeKind::DielectricTransmission => [0.92, 0.50, 0.96],
        LobeKind::Coat => [0.96, 0.83, 0.32],
        LobeKind::Fuzz => [0.64, 0.54, 0.99],
    }
}

pub(crate) fn path_lines(
    trace: &PixelTrace,
    active: usize,
    bounce: Option<usize>,
    all: bool,
    scale: f32,
) -> Lines {
    let mut lines = Vec::new();
    for (index, sample) in trace.samples.iter().enumerate() {
        if all && index != active {
            sample_lines(&mut lines, sample, false, None, scale);
        }
    }
    if let Some(sample) = trace.samples.get(active) {
        sample_lines(&mut lines, sample, true, bounce, scale);
    }
    lines
}

fn draw_nee(lines: &mut Lines, origin: Vec3, nee: Nee, alpha: f32, scale: f32) {
    let end = origin + nee.direction * nee.distance.unwrap_or(scale * 0.65);
    if nee.visible {
        line(lines, origin, end, LIGHT, alpha);
    } else {
        for dash in 0..8 {
            let a = origin.lerp(end, dash as f32 / 8.0);
            let b = origin.lerp(end, (dash as f32 + 0.54) / 8.0);
            line(lines, a, b, OCCLUDED, alpha);
        }
    }
}

fn draw_volume_vertex(
    lines: &mut Lines,
    start: Vec3,
    vertex: &VolumeTrace,
    incoming_color: [f32; 3],
    alpha: f32,
    scale: f32,
) -> (Vec3, [f32; 3], Vec3) {
    let scatter = vertex.scatter;
    line(lines, start, scatter.position, incoming_color, alpha);
    let next_color = volume_color(scatter.subsurface, scatter.dwivedi_guided);
    if scatter.subsurface && scatter.dwivedi_guided {
        diamond(
            lines,
            scatter.position,
            scale * 0.014,
            DWIVEDI_GUIDED,
            alpha,
        );
    } else {
        cross(lines, scatter.position, scale * 0.010, next_color, alpha);
    }
    if let Some(nee) = vertex.nee {
        draw_nee(lines, scatter.position, nee, alpha, scale);
    }
    (scatter.position, next_color, scatter.direction)
}

fn sample_lines(
    lines: &mut Lines,
    sample: &SampleTrace,
    selected: bool,
    bounce: Option<usize>,
    scale: f32,
) {
    let primary = sample.primary_ray.ray;
    let miss = sample.miss.map(|miss| miss.ray.at(scale * 0.65));
    let emission = sample.emission.map(|emission| emission.position);
    let end = emission.or(miss);
    let alpha = if !selected {
        0.28
    } else if bounce.is_some() {
        0.48
    } else {
        1.0
    };
    let mut volume = sample.volume.iter().peekable();
    let mut origin = primary.origin;
    let mut color = PRIMARY;
    let mut last_volume_dir = None;
    while let Some(vertex) = volume.next_if(|vertex| vertex.surface_hits == 0) {
        let (pos, next_color, dir) = draw_volume_vertex(lines, origin, vertex, color, alpha, scale);
        origin = pos;
        color = next_color;
        last_volume_dir = Some(dir);
    }
    if let Some(first) = sample.hits.first() {
        line(lines, origin, first.hit.position, color, alpha);
    } else if let Some(end) = end {
        let joint = origin.lerp(end, 0.75);
        line(lines, origin, joint, color, alpha);
        line(
            lines,
            joint,
            end,
            if emission.is_some() { EMITTER } else { ESCAPED },
            alpha,
        );
    } else if let Some(direction) = last_volume_dir {
        line(
            lines,
            origin,
            origin + direction * scale * 0.09,
            color,
            alpha,
        );
    }

    for (index, event) in sample.hits.iter().enumerate() {
        let hit = event.hit;
        let emphasized = selected && bounce == Some(index);
        let alpha = if emphasized { 1.0 } else { alpha };
        let tick = scale * if emphasized { 0.045 } else { 0.022 };
        line(
            lines,
            hit.position,
            hit.position + hit.geometric_normal * tick,
            GEOMETRIC,
            alpha,
        );
        line(
            lines,
            hit.position,
            hit.position + hit.shading_normal * tick * 0.72,
            SHADING,
            alpha,
        );
        if emphasized {
            cross(lines, hit.position, tick * 0.18, PRIMARY, 1.0);
        }
        if event.emission.is_some() {
            diamond(lines, hit.position, tick * 0.55, EMISSIVE_HIT, alpha);
            cross(lines, hit.position, tick * 0.35, EMISSIVE_HIT, alpha);
        }
        if let Some(nee) = event.nee {
            draw_nee(lines, hit.position, nee, alpha, scale);
        }
        if let Some(scatter) = event.scatter {
            let mut start = hit.position;
            let mut color = lobe_color(scatter.lobe);
            let mut direction = scatter.direction;
            while let Some(vertex) = volume.next_if(|vertex| vertex.surface_hits == index + 1) {
                let (pos, next_color, dir) =
                    draw_volume_vertex(lines, start, vertex, color, alpha, scale);
                start = pos;
                color = next_color;
                direction = dir;
            }
            if let Some(next) = sample.hits.get(index + 1) {
                line(lines, start, next.hit.position, color, alpha);
            } else if let Some(end) = end {
                let joint = start.lerp(end, 0.75);
                line(lines, start, joint, color, alpha);
                line(
                    lines,
                    joint,
                    end,
                    if emission.is_some() { EMITTER } else { ESCAPED },
                    alpha,
                );
            } else {
                line(lines, start, start + direction * scale * 0.09, color, alpha);
            }
        }
    }

    for exit in &sample.subsurface_exits {
        diamond(lines, exit.position, scale * 0.016, SSS_EXIT, alpha);
    }

    for pass in &sample.opacity_pass_through {
        let pass_emphasized = selected && bounce == Some(pass.bounce as usize);
        let pass_alpha = if pass_emphasized { 1.0 } else { alpha };
        let pass_radius = scale * if pass_emphasized { 0.022 } else { 0.014 };
        diamond(lines, pass.position, pass_radius, OPACITY_PASS, pass_alpha);
    }
}

fn volume_color(subsurface: bool, dwivedi_guided: bool) -> [f32; 3] {
    if subsurface && dwivedi_guided {
        DWIVEDI_GUIDED
    } else if subsurface {
        lobe_color(LobeKind::Subsurface)
    } else {
        lobe_color(LobeKind::DielectricTransmission)
    }
}

#[cfg(test)]
mod tests {
    use physalis_math::{Ray, Rgb};
    use physalis_render::{
        BounceTrace, Hit, LightSource, Miss, Nee, PrimaryRay, Scatter, TerminateReason,
    };
    use physalis_scene::{DirectionalLight, MeshInstance, PointLight, TriangleAreaLight};

    use super::*;

    #[test]
    fn scene_wireframes_use_explicit_placements_and_draw_each_light_kind() {
        let mesh = TriangleMesh {
            positions: vec![Vec3::ZERO, Vec3::X, Vec3::Y],
            indices: vec![[0, 1, 2]],
            ..Default::default()
        };
        let offset = Vec3::new(2.0, 3.0, -4.0);
        let transform = Mat4::from_translation(offset)
            * Mat4::from_rotation_z(std::f32::consts::FRAC_PI_2)
            * Mat4::from_scale(Vec3::splat(2.0));
        let point = Vec3::new(-2.0, 3.0, 1.0);
        let area = [Vec3::Z, Vec3::Z + Vec3::X, Vec3::Z + Vec3::Y];
        let mut scene = Scene {
            meshes: vec![mesh.clone(), mesh],
            instances: vec![MeshInstance {
                mesh_index: 1,
                transform,
            }],
            lights: vec![
                Light::TriangleArea(TriangleAreaLight {
                    vertices: area,
                    radiance: Rgb::ONE,
                    two_sided: true,
                }),
                Light::Point(PointLight {
                    position: point,
                    intensity: Rgb::ONE,
                }),
                Light::Directional(DirectionalLight {
                    direction: Vec3::NEG_Z,
                    radiance: Rgb::ONE,
                }),
            ],
            ..Default::default()
        };
        let lines = SceneLines::build(&scene);
        assert_eq!(lines.vertices.len(), 24);
        assert_eq!(lines.vertices[0].position, offset);
        assert!(
            lines.vertices[1]
                .position
                .abs_diff_eq(offset + 2.0 * Vec3::Y, 1e-6)
        );
        assert_eq!(lines.vertices[6].position, area[0]);
        assert_eq!(lines.vertices[7].position, area[1]);
        assert!(
            (lines.vertices[12]
                .position
                .lerp(lines.vertices[13].position, 0.5))
            .abs_diff_eq(point, 1e-6)
        );
        let direction = (lines.vertices[19].position - lines.vertices[18].position).normalize();
        assert!(direction.abs_diff_eq(Vec3::NEG_Z, 1e-6));

        scene.instances.clear();
        scene.lights.clear();
        let lines = SceneLines::build(&scene);
        assert_eq!(lines.vertices.len(), 12);
        assert_eq!(lines.vertices[0].position, Vec3::ZERO);
        assert_eq!(lines.vertices[1].position, Vec3::X);
    }

    fn sample(index: usize, visible: bool) -> SampleTrace {
        SampleTrace {
            volume: Vec::new(),
            subsurface_exits: Vec::new(),
            sample_index: index,
            primary_ray: PrimaryRay {
                ray: Ray::new(Vec3::Z, Vec3::NEG_Z),
            },
            hits: vec![BounceTrace {
                emission: None,
                hit: Hit {
                    position: Vec3::ZERO,
                    geometric_normal: Vec3::Z,
                    shading_normal: Vec3::Y,
                    front_face: true,
                    material_index: 0,
                    mesh_index: 0,
                    primitive_index: 0,
                    instance_index: Some(1),
                },
                scatter: Some(Scatter {
                    direction: Vec3::Y,
                    wi: Vec3::Y,
                    wo: Vec3::Z,
                    lobe: LobeKind::Metallic,
                    bsdf: Rgb::ONE,
                    pdf: 1.0,
                    is_delta: false,
                    mis_weight: 1.0,
                    throughput: Vec3::ONE,
                }),
                nee: Some(Nee {
                    source: LightSource::Light(0),
                    direction: Vec3::X,
                    distance: Some(2.0),
                    radiance: Rgb::ONE,
                    visible,
                    bsdf: Rgb::ONE,
                    pdf: 1.0,
                    bsdf_pdf: 1.0,
                    is_delta: false,
                    mis_weight: 1.0,
                    opacity_transmittance: Rgb::ONE,
                    sheet_transmittance: Rgb::ZERO,
                    contribution: Vec3::ONE,
                }),
                subsurface: Vec::new(),
            }],
            miss: Some(Miss {
                ray: Ray::new(Vec3::ZERO, Vec3::Y),
                radiance: Rgb::ONE,
                mis_weight: 1.0,
                contribution: Rgb::ONE,
            }),
            emission: None,
            opacity_pass_through: Vec::new(),
            terminate_reason: TerminateReason::Escaped,
            radiance: Rgb::ONE,
        }
    }

    #[test]
    fn path_geometry_marks_shadow_visibility_normals_and_selection() {
        let trace = PixelTrace {
            x: 0,
            y: 0,
            radiance: Rgb::ONE,
            samples: vec![sample(0, false), sample(1, true)],
        };
        let lines = path_lines(&trace, 1, Some(0), true, 2.0);
        let vertices = |rgb: [f32; 3]| lines.iter().filter(move |v| v.color[..3] == rgb);
        let dashes: Vec<_> = vertices(OCCLUDED).collect();
        assert_eq!(dashes.len(), 16);
        assert_eq!(dashes[0].position, Vec3::ZERO);
        assert!(dashes[1].position.x < dashes[2].position.x);
        assert!(dashes.iter().all(|v| v.color[3] == 0.28));
        let solid: Vec<_> = vertices(LIGHT).collect();
        assert_eq!(solid.len(), 2);
        assert_eq!(solid[1].position, 2.0 * Vec3::X);
        assert_eq!(solid[1].color[3], 1.0);
        let normals: Vec<_> = vertices(GEOMETRIC).collect();
        assert_eq!(normals[1].position, Vec3::Z * 0.044);
        assert_eq!(normals[3].position, Vec3::Z * 0.09);
        assert_eq!(vertices(SHADING).count(), 4);
        assert_eq!(vertices(ESCAPED).count(), 4);
        assert_eq!(vertices(lobe_color(LobeKind::Metallic)).count(), 4);
        let only_selected = path_lines(&trace, 1, None, false, 2.0);
        assert!(only_selected.iter().all(|v| v.color[..3] != OCCLUDED));
        assert!(only_selected.iter().all(|v| v.color[3] == 1.0));
        assert!(lines.len() > only_selected.len() + dashes.len());
        let colors = [
            LobeKind::Diffuse,
            LobeKind::SpecularReflection,
            LobeKind::Metallic,
            LobeKind::DielectricTransmission,
            LobeKind::Coat,
            LobeKind::Fuzz,
            LobeKind::Subsurface,
        ]
        .map(lobe_color);
        for (index, color) in colors.iter().enumerate() {
            assert!(!colors[..index].contains(color));
        }
        for special in [DWIVEDI_GUIDED, EMISSIVE_HIT, OPACITY_PASS, SSS_EXIT] {
            assert!(!colors.contains(&special));
        }
    }

    #[test]
    fn path_geometry_renders_sss_walk_dwivedi_steps_emissive_hits_and_opacity_passes() {
        use physalis_render::{
            Emission, EmissionSource, MeshEmitter, OpacityPassThrough, SubsurfaceExit,
            VolumeScatter,
        };

        let mut trace_sample = sample(0, true);
        trace_sample.hits[0].emission = Some(Emission {
            source: EmissionSource::Mesh(MeshEmitter {
                mesh_index: 0,
                primitive_index: 0,
                instance_index: Some(1),
            }),
            position: Vec3::ZERO,
            radiance: Rgb::new(4.0, 2.0, 1.0),
            mis_weight: 0.5,
            contribution: Rgb::new(2.0, 1.0, 0.5),
        });
        trace_sample.hits[0].scatter.as_mut().unwrap().lobe = LobeKind::Coat;
        trace_sample.volume = vec![
            VolumeTrace {
                surface_hits: 1,
                scatter: VolumeScatter {
                    position: Vec3::new(0.0, 0.2, -0.3),
                    direction: Vec3::new(0.0, 0.3, -0.2).normalize(),
                    material_index: 0,
                    subsurface: true,
                    dwivedi_guided: false,
                    pdf: 0.25,
                    throughput: Rgb::ONE,
                },
                nee: None,
                mis_weight: 1.0,
            },
            VolumeTrace {
                surface_hits: 1,
                scatter: VolumeScatter {
                    position: Vec3::new(0.0, 0.5, -0.5),
                    direction: Vec3::Z,
                    material_index: 0,
                    subsurface: true,
                    dwivedi_guided: true,
                    pdf: 0.4,
                    throughput: Rgb::ONE,
                },
                nee: Some(Nee {
                    source: LightSource::Light(0),
                    direction: Vec3::Y,
                    distance: Some(1.5),
                    radiance: Rgb::ONE,
                    visible: false,
                    bsdf: Rgb::ONE,
                    pdf: 1.0,
                    bsdf_pdf: 1.0,
                    is_delta: false,
                    mis_weight: 1.0,
                    opacity_transmittance: Rgb::ONE,
                    sheet_transmittance: Rgb::ZERO,
                    contribution: Vec3::ZERO,
                }),
                mis_weight: 1.0,
            },
        ];
        trace_sample.subsurface_exits = vec![SubsurfaceExit {
            position: Vec3::new(0.0, 0.6, 0.0),
            material_index: 0,
            mesh_index: 0,
            instance_index: Some(1),
        }];
        trace_sample.opacity_pass_through = vec![OpacityPassThrough {
            position: Vec3::new(0.0, 0.0, 0.5),
            material_index: 0,
            opacity: 0.4,
            bounce: 0,
        }];
        trace_sample.miss = None;

        let trace = PixelTrace {
            x: 0,
            y: 0,
            radiance: Rgb::ONE,
            samples: vec![trace_sample],
        };
        let lines = path_lines(&trace, 0, Some(0), false, 2.0);
        let count_rgb = |rgb: [f32; 3]| lines.iter().filter(|v| v.color[..3] == rgb).count();

        // Coat lobe outgoing segment into first volume vertex.
        assert_eq!(count_rgb(lobe_color(LobeKind::Coat)), 2);
        // Unguided SSS vertex cross (6 verts) + segment to second volume vertex (2 verts).
        assert_eq!(count_rgb(lobe_color(LobeKind::Subsurface)), 8);
        // Dwivedi-guided SSS diamond (24 verts) + outgoing stub segment (2 verts).
        assert_eq!(count_rgb(DWIVEDI_GUIDED), 26);
        // Volume occluded NEE produces 8 dashed segments = 16 verts.
        assert_eq!(count_rgb(OCCLUDED), 16);
        // Emissive mesh hit diamond (24 verts) + cross (6 verts).
        assert_eq!(count_rgb(EMISSIVE_HIT), 30);
        // Subsurface exit diamond (24 verts).
        assert_eq!(count_rgb(SSS_EXIT), 24);
        // Opacity pass-through diamond (24 verts), emphasized for bounce 0.
        let opacity_verts: Vec<_> = lines
            .iter()
            .filter(|v| v.color[..3] == OPACITY_PASS)
            .collect();
        assert_eq!(opacity_verts.len(), 24);
        assert!(opacity_verts.iter().all(|v| v.color[3] == 1.0));
    }
}
