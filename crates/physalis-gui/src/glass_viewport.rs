use std::sync::Arc;

use iced::{Rectangle, Size, wgpu};
use physalis_gui::gpu_bytes::{ALIGNMENT, pack_mat4, pack_vec4};
use physalis_math::{Mat4, Onb, Vec3};
use physalis_scene::Camera;

use crate::glass_geometry::{SceneLines, Vertex};

const WGSL: &str = concat!(
    include_str!("display_color.wgsl"),
    include_str!("glass_viewport.wgsl")
);
const DEPTH: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
const UNIFORM_SIZE: usize = 8 * ALIGNMENT;

#[derive(Debug, Clone)]
pub(crate) struct GlassView {
    pub(crate) camera: Camera,
    pub(crate) match_aspect: bool,
    pub(crate) scene: Arc<SceneLines>,
    pub(crate) paths: Arc<Vec<Vertex>>,
}

fn projection(camera: Camera, near: f32) -> Option<Mat4> {
    let frame = Onb::look_at(camera.position, camera.target, camera.up)?;
    let right = frame.to_world(Vec3::X);
    let up = frame.to_world(Vec3::Y);
    let forward = frame.to_world(Vec3::NEG_Z);
    let half_height = (f64::from(camera.vertical_fov).to_radians() * 0.5).tan();
    let x = right * (half_height * f64::from(camera.aspect_ratio)).recip() as f32;
    let y = up * half_height.recip() as f32;
    // Reversed Z with an infinite far plane. Primary rays have no far bound.
    Some(
        Mat4::from_cols_array_2d(&[
            x.extend(0.0).to_array(),
            y.extend(0.0).to_array(),
            [0.0, 0.0, 0.0, near],
            forward.extend(0.0).to_array(),
        ])
        .transpose(),
    )
}

fn view_bytes(
    matrix: Mat4,
    eye: Vec3,
    rect: Rectangle,
    size: Size<u32>,
    marker: [f32; 4],
    target_is_srgb: bool,
) -> [u8; UNIFORM_SIZE] {
    let mut bytes = [0; UNIFORM_SIZE];
    bytes[..64].copy_from_slice(&pack_mat4(matrix));
    for (chunk, vector) in bytes[64..].as_chunks_mut::<ALIGNMENT>().0.iter_mut().zip([
        eye.extend(0.0).to_array(),
        [rect.x, rect.y, rect.width, rect.height],
        [
            size.width as f32,
            size.height as f32,
            f32::from(target_is_srgb),
            0.0,
        ],
        marker,
    ]) {
        *chunk = pack_vec4(vector);
    }
    bytes
}

#[derive(Default)]
struct VertexBuffers(Vec<(wgpu::Buffer, u32)>);

impl VertexBuffers {
    fn upload(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, vertices: &[Vertex]) {
        // Keep each chunk within the adapter's buffer limit and on a line boundary.
        let max = device.limits().max_buffer_size.min(16 * 1024 * 1024) as usize;
        let chunk_size = 2 * (max / (2 * Vertex::STRIDE));
        self.0.truncate(vertices.len().div_ceil(chunk_size));
        for (index, chunk) in vertices.chunks(chunk_size).enumerate() {
            let bytes: Vec<_> = chunk.iter().flat_map(Vertex::pack).flatten().collect();
            let size = bytes.len() as u64;
            if self
                .0
                .get(index)
                .is_none_or(|(buffer, _)| buffer.size() < size)
            {
                let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("Glass-Box line vertices"),
                    size,
                    usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                let entry = (buffer, chunk.len() as u32);
                if index == self.0.len() {
                    self.0.push(entry);
                } else {
                    self.0[index] = entry;
                }
            }
            let (buffer, count) = &mut self.0[index];
            *count = chunk.len() as u32;
            queue.write_buffer(buffer, 0, &bytes);
        }
    }

    fn draw(&self, pass: &mut wgpu::RenderPass<'_>) {
        for (buffer, count) in &self.0 {
            pass.set_vertex_buffer(0, buffer.slice(..));
            pass.draw(0..*count, 0..1);
        }
    }
}

pub(crate) struct GlassPipeline {
    pipeline: wgpu::RenderPipeline,
    uniform: wgpu::Buffer,
    target_is_srgb: bool,
    bindings: wgpu::BindGroup,
    depth: Option<(Size<u32>, wgpu::TextureView)>,
    scene: Option<Arc<SceneLines>>,
    paths: Option<Arc<Vec<Vertex>>>,
    scene_buffers: VertexBuffers,
    path_buffers: VertexBuffers,
    ready: bool,
}

impl GlassPipeline {
    pub(crate) fn new(device: &wgpu::Device, format: wgpu::TextureFormat) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Glass-Box lines"),
            source: wgpu::ShaderSource::Wgsl(WGSL.into()),
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Glass-Box view layout"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: wgpu::BufferSize::new(UNIFORM_SIZE as u64),
                },
                count: None,
            }],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Glass-Box pipeline layout"),
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Glass-Box view uniform"),
            size: UNIFORM_SIZE as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bindings = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Glass-Box view bindings"),
            layout: &layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform.as_entire_binding(),
            }],
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Glass-Box depth-tested lines"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vertex"),
                buffers: &[wgpu::VertexBufferLayout {
                    array_stride: Vertex::STRIDE as u64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &wgpu::vertex_attr_array![0 => Float32x4, 1 => Float32x4],
                }],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::LineList,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::GreaterEqual,
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fragment"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview: None,
            cache: None,
        });
        Self {
            pipeline,
            uniform,
            target_is_srgb: format.is_srgb(),
            bindings,
            depth: None,
            scene: None,
            paths: None,
            scene_buffers: VertexBuffers::default(),
            path_buffers: VertexBuffers::default(),
            ready: false,
        }
    }

    pub(crate) fn prepare(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        glass: &GlassView,
        size: Size<u32>,
        raster: Rectangle,
        marker: [f32; 4],
    ) {
        self.ready = false;
        if size.width == 0 || size.height == 0 || raster.width <= 0.0 || raster.height <= 0.0 {
            return;
        }
        let mut camera = glass.camera;
        if !glass.match_aspect {
            camera.aspect_ratio = raster.width / raster.height;
        }
        let near = (glass.scene.scale * 1e-6).max(f32::MIN_POSITIVE);
        let Some(matrix) = projection(camera, near) else {
            return;
        };
        if self.depth.as_ref().is_none_or(|(old, _)| *old != size) {
            let texture = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("Glass-Box depth"),
                size: wgpu::Extent3d {
                    width: size.width,
                    height: size.height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: DEPTH,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            });
            self.depth = Some((
                size,
                texture.create_view(&wgpu::TextureViewDescriptor::default()),
            ));
        }
        queue.write_buffer(
            &self.uniform,
            0,
            &view_bytes(
                matrix,
                camera.position,
                raster,
                size,
                marker,
                self.target_is_srgb,
            ),
        );
        if self
            .scene
            .as_ref()
            .is_none_or(|old| !Arc::ptr_eq(old, &glass.scene))
        {
            self.scene_buffers
                .upload(device, queue, &glass.scene.vertices);
            self.scene = Some(Arc::clone(&glass.scene));
        }
        if self
            .paths
            .as_ref()
            .is_none_or(|old| !Arc::ptr_eq(old, &glass.paths))
        {
            self.path_buffers.upload(device, queue, &glass.paths);
            self.paths = Some(Arc::clone(&glass.paths));
        }
        self.ready = true;
    }

    pub(crate) fn render(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        target: &wgpu::TextureView,
        clip: &Rectangle<u32>,
    ) {
        let Some((_, depth)) = self.depth.as_ref().filter(|_| self.ready) else {
            return;
        };
        if clip.width == 0 || clip.height == 0 {
            return;
        }
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("Glass-Box viewport"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: depth,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(0.0),
                    store: wgpu::StoreOp::Discard,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
        });
        pass.set_scissor_rect(clip.x, clip.y, clip.width, clip.height);
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bindings, &[]);
        self.scene_buffers.draw(&mut pass);
        self.path_buffers.draw(&mut pass);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn overlay_projection_matches_generate_ray_in_top_left_raster() {
        let width = 731;
        let height = 413;
        let camera = Camera {
            position: Vec3::new(4.0, -2.0, 8.0),
            target: Vec3::new(1.0, 3.0, -4.0),
            up: Vec3::new(0.2, 1.0, 0.1),
            vertical_fov: 56.0,
            aspect_ratio: width as f32 / height as f32,
            ..Camera::default()
        };
        let near = 1e-4;
        let matrix = projection(camera, near).unwrap();
        let forward = (camera.target - camera.position).normalize();
        let focus = 11.0;
        let lens_camera = Camera {
            aperture_radius: Some(0.12),
            focus_distance: Some(focus),
            ..camera
        };
        for (x, y, offset) in [
            (0, 0, [0.5, 0.5]),
            (495, 71, [0.23, 0.91]),
            (730, 412, [0.01, 0.99]),
        ] {
            let pinhole = camera.generate_ray(x, y, width, height, offset, [0.5; 2]);
            let lens = lens_camera.generate_ray(x, y, width, height, offset, [0.1, 0.8]);
            let lens_t = (focus - (lens.origin - camera.position).dot(forward))
                / lens.direction.dot(forward);
            for point in [pinhole.at(4.0), pinhole.at(5000.0), lens.at(lens_t)] {
                let clip = matrix * (point - camera.position).extend(1.0);
                let ndc = clip / clip.w;
                let screen_x = (1.0 + ndc.x) * 0.5 * width as f32;
                let screen_y = (1.0 - ndc.y) * 0.5 * height as f32;
                assert!((screen_x - (x as f32 + offset[0])).abs() < 2e-4);
                assert!((screen_y - (y as f32 + offset[1])).abs() < 2e-4);
                assert!((0.0..=1.0).contains(&ndc.z));
                assert_eq!(clip.z, near);
            }
        }
        let close = matrix * (forward * near).extend(1.0);
        assert!((close.z / close.w - 1.0).abs() < 1e-6);
    }

    #[test]
    fn view_uniform_and_vertex_attributes_match_wgsl_layout() {
        let module = wgpu::naga::front::wgsl::parse_str(WGSL).unwrap();
        wgpu::naga::valid::Validator::new(
            wgpu::naga::valid::ValidationFlags::all(),
            wgpu::naga::valid::Capabilities::empty(),
        )
        .validate(&module)
        .unwrap();
        let view = module
            .types
            .iter()
            .find(|(_, ty)| ty.name.as_deref() == Some("View"))
            .unwrap()
            .1;
        let wgpu::naga::TypeInner::Struct { members, span } = &view.inner else {
            panic!("expected uniform struct");
        };
        assert_eq!(*span as usize, UNIFORM_SIZE);
        assert_eq!(
            members.iter().map(|m| m.offset).collect::<Vec<_>>(),
            [0, 64, 80, 96, 112]
        );
        let marker = [22.0, 23.0, 2.0, 1.0];
        let bytes = view_bytes(
            Mat4::IDENTITY,
            Vec3::ONE,
            Rectangle::with_size(Size::new(12.0, 13.0)),
            Size::new(20, 30),
            marker,
            true,
        );
        assert_eq!(&bytes[..64], &pack_mat4(Mat4::IDENTITY));
        assert_eq!(&bytes[64..80], &pack_vec4([1.0, 1.0, 1.0, 0.0]));
        assert_eq!(&bytes[80..96], &pack_vec4([0.0, 0.0, 12.0, 13.0]));
        assert_eq!(&bytes[96..112], &pack_vec4([20.0, 30.0, 1.0, 0.0]));
        assert_eq!(&bytes[112..], &pack_vec4(marker));
        let vertex = Vertex {
            position: Vec3::new(-1.0, 0.5, 2.0),
            color: [0.0, 0.25, 0.75, 1.0],
        };
        assert_eq!(Vertex::STRIDE, 32);
        let [position, color] = vertex.pack();
        assert_eq!(&position[..4], &(-1.0f32).to_le_bytes());
        assert_eq!(&position[12..], &1.0f32.to_le_bytes());
        assert_eq!(&color[4..8], &0.25f32.to_le_bytes());
    }
}
