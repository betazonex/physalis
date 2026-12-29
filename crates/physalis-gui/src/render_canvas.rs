use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

use iced::widget::shader::{self, Action, Pipeline, Primitive, Viewport};
use iced::{Event, Point, Rectangle, Size, Vector, mouse, wgpu, window};
use physalis_gui::{gpu_bytes::pack_vec4, render_worker::FrameSnapshot};

use crate::glass_viewport::{GlassPipeline, GlassView};
use crate::state::Message;
use crate::viewport::ViewportTransform;

const CLICK_SLOP: f32 = 3.0;
const WGSL: &str = concat!(
    include_str!("display_color.wgsl"),
    include_str!("render_canvas.wgsl")
);
pub(crate) const EXPOSURE_RANGE: std::ops::RangeInclusive<f32> = -8.0..=8.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) enum InteractionMode {
    #[default]
    Image,
    Camera,
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum Gesture {
    ImagePan(Vector),
    ImageZoom { stops: f32, at: Point, size: Size },
    Orbit(Vector),
    CameraPan(Vector),
    Dolly(f32),
}

pub(crate) struct RenderCanvas {
    pub(crate) frame: Option<Arc<FrameSnapshot>>,
    pub(crate) exposure: f32,
    pub(crate) transform: ViewportTransform,
    pub(crate) mode: InteractionMode,
    pub(crate) selected: Option<[u32; 2]>,
    pub(crate) glass: Option<GlassView>,
    pub(crate) standalone: bool,
}

#[derive(Default)]
pub(crate) struct CanvasState {
    drag: Option<Drag>,
    scale_factor: Arc<AtomicU32>,
}

struct Drag {
    button: mouse::Button,
    mode: InteractionMode,
    last: Point,
    moved: bool,
    standalone: bool,
}

fn canvas_scale(state: &CanvasState) -> f32 {
    let value = f32::from_bits(state.scale_factor.load(Ordering::Relaxed));
    if value.is_finite() && value > 0.0 {
        value
    } else {
        1.0
    }
}

fn scroll_stops(delta: mouse::ScrollDelta, scale_factor: f32) -> f32 {
    let scale = if scale_factor.is_finite() && scale_factor > 0.0 {
        scale_factor
    } else {
        1.0
    };
    match delta {
        mouse::ScrollDelta::Lines { y, .. } => y * 0.2,
        mouse::ScrollDelta::Pixels { y, .. } => y / scale * 0.005,
    }
    .clamp(-4.0, 4.0)
}

impl shader::Program<Message> for RenderCanvas {
    type State = CanvasState;
    type Primitive = CanvasPrimitive;

    fn update(
        &self,
        state: &mut CanvasState,
        event: &Event,
        bounds: Rectangle,
        cursor: mouse::Cursor,
    ) -> Option<Action<Message>> {
        if state
            .drag
            .as_ref()
            .is_some_and(|drag| drag.mode != self.mode || drag.standalone != self.standalone)
        {
            state.drag = None;
        }
        let gesture = match *event {
            Event::Mouse(mouse::Event::ButtonPressed(button))
                if button == mouse::Button::Left
                    || (self.mode == InteractionMode::Camera && button == mouse::Button::Right) =>
            {
                let last = cursor.position_over(bounds)?;
                state.drag = Some(Drag {
                    button,
                    mode: self.mode,
                    last,
                    moved: false,
                    standalone: self.standalone,
                });
                return Some(Action::capture());
            }
            Event::Mouse(mouse::Event::ButtonReleased(button))
                if state
                    .drag
                    .as_ref()
                    .is_some_and(|drag| drag.button == button) =>
            {
                let drag = state.drag.take()?;
                if button == mouse::Button::Left
                    && !drag.moved
                    && let Some(frame) = &self.frame
                    && let Some(at) = cursor.position_in(bounds)
                    && cursor.position_over(bounds)?.distance(drag.last) <= CLICK_SLOP
                    && let Some(pixel) = self.transform.pixel_at(
                        bounds,
                        canvas_scale(state),
                        at,
                        [frame.width, frame.height],
                    )
                {
                    return Some(
                        Action::publish(Message::InspectPixel {
                            pixel,
                            generation: frame.generation,
                        })
                        .and_capture(),
                    );
                }
                return Some(Action::capture());
            }
            Event::Window(window::Event::Unfocused) | Event::Mouse(mouse::Event::CursorLeft) => {
                state.drag = None;
                return None;
            }
            Event::Mouse(mouse::Event::CursorMoved { position }) => {
                let drag = state.drag.as_mut()?;
                let delta = position - drag.last;
                if !drag.moved && self.frame.is_some() && position.distance(drag.last) <= CLICK_SLOP
                {
                    return Some(Action::capture());
                }
                drag.moved = true;
                drag.last = position;
                match (drag.mode, drag.button) {
                    (InteractionMode::Image, _) => Gesture::ImagePan(delta),
                    (InteractionMode::Camera, mouse::Button::Left) => Gesture::Orbit(delta),
                    (InteractionMode::Camera, _) => {
                        Gesture::CameraPan(delta / bounds.height.max(1.0))
                    }
                }
            }
            Event::Mouse(mouse::Event::WheelScrolled { delta }) => {
                let at = cursor.position_in(bounds)?;
                let stops = scroll_stops(
                    delta,
                    f32::from_bits(state.scale_factor.load(Ordering::Relaxed)),
                );
                match self.mode {
                    InteractionMode::Image => Gesture::ImageZoom {
                        stops,
                        at,
                        size: bounds.size(),
                    },
                    InteractionMode::Camera => Gesture::Dolly(stops),
                }
            }
            _ => return None,
        };
        let message = if self.standalone {
            Message::GlassGesture(gesture)
        } else {
            Message::CanvasGesture(gesture)
        };
        Some(Action::publish(message).and_capture())
    }

    fn draw(
        &self,
        state: &CanvasState,
        _cursor: mouse::Cursor,
        _bounds: Rectangle,
    ) -> CanvasPrimitive {
        CanvasPrimitive {
            frame: self.frame.clone(),
            exposure: self.exposure,
            transform: self.transform,
            scale_factor: Arc::clone(&state.scale_factor),
            selected: self.selected,
            glass: self.glass.clone(),
            standalone: self.standalone,
        }
    }

    fn mouse_interaction(
        &self,
        state: &CanvasState,
        bounds: Rectangle,
        cursor: mouse::Cursor,
    ) -> mouse::Interaction {
        if state.drag.is_some() {
            mouse::Interaction::Grabbing
        } else if cursor.is_over(bounds) {
            mouse::Interaction::Grab
        } else {
            mouse::Interaction::None
        }
    }
}

#[derive(Debug)]
pub(crate) struct CanvasPrimitive {
    scale_factor: Arc<AtomicU32>,
    frame: Option<Arc<FrameSnapshot>>,
    exposure: f32,
    transform: ViewportTransform,
    selected: Option<[u32; 2]>,
    glass: Option<GlassView>,
    standalone: bool,
}

pub(crate) struct CanvasPipeline {
    pipeline: wgpu::RenderPipeline,
    layout: wgpu::BindGroupLayout,
    uniforms: wgpu::Buffer,
    target_is_srgb: bool,
    image: Option<CanvasTexture>,
    upload: Vec<u8>,
    glass: GlassPipeline,
}

struct CanvasTexture {
    texture: wgpu::Texture,
    bindings: wgpu::BindGroup,
    version: Option<u64>,
}

fn display_bytes(
    rect: Rectangle,
    exposure: f32,
    target_is_srgb: bool,
    marker: [f32; 4],
) -> [u8; 48] {
    let mut bytes = [0; 48];
    bytes[..16].copy_from_slice(&pack_vec4([rect.x, rect.y, rect.width, rect.height]));
    bytes[16..32].copy_from_slice(&pack_vec4([exposure, f32::from(target_is_srgb), 0.0, 0.0]));
    bytes[32..].copy_from_slice(&pack_vec4(marker));
    bytes
}

impl Pipeline for CanvasPipeline {
    fn new(device: &wgpu::Device, _queue: &wgpu::Queue, format: wgpu::TextureFormat) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("HDR preview"),
            source: wgpu::ShaderSource::Wgsl(WGSL.into()),
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("HDR preview bindings"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(48),
                    },
                    count: None,
                },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("HDR preview pipeline layout"),
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("HDR preview pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vertex"),
                buffers: &[],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fragment"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(format.into())],
            }),
            multiview: None,
            cache: None,
        });
        let uniforms = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("HDR preview display uniforms"),
            size: 48,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self {
            pipeline,
            layout,
            uniforms,
            target_is_srgb: format.is_srgb(),
            image: None,
            upload: Vec::new(),
            glass: GlassPipeline::new(device, format),
        }
    }
}

impl CanvasPipeline {
    fn upload_frame(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, frame: &FrameSnapshot) {
        let size = wgpu::Extent3d {
            width: frame.width,
            height: frame.height,
            depth_or_array_layers: 1,
        };
        if self
            .image
            .as_ref()
            .is_none_or(|image| image.texture.size() != size)
        {
            let texture = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("Linear HDR render"),
                size,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba32Float,
                usage: wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
            let bindings = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("HDR preview texture and uniforms"),
                layout: &self.layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: self.uniforms.as_entire_binding(),
                    },
                ],
            });
            self.image = Some(CanvasTexture {
                texture,
                bindings,
                version: None,
            });
            self.upload.resize(frame.rgba.len() * 4, 0);
        }

        let image = self.image.as_mut().expect("HDR texture initialized");
        if image.version != Some(frame.version) {
            for (bytes, &channel) in self
                .upload
                .as_chunks_mut::<4>()
                .0
                .iter_mut()
                .zip(&frame.rgba)
            {
                *bytes = channel.to_le_bytes();
            }
            queue.write_texture(
                image.texture.as_image_copy(),
                &self.upload,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(frame.width * 16),
                    rows_per_image: None,
                },
                size,
            );
            image.version = Some(frame.version);
        }
    }
}

impl Primitive for CanvasPrimitive {
    type Pipeline = CanvasPipeline;

    fn prepare(
        &self,
        pipeline: &mut CanvasPipeline,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        bounds: &Rectangle,
        viewport: &Viewport,
    ) {
        let scale = viewport.scale_factor();
        // The shader event interface has no viewport; share the scale from preparation.
        self.scale_factor.store(scale.to_bits(), Ordering::Relaxed);
        if viewport.physical_width() == 0
            || viewport.physical_height() == 0
            || bounds.width <= 0.0
            || bounds.height <= 0.0
        {
            return;
        }
        let mut raster = *bounds * scale;
        let mut marker = [0.0; 4];
        if let Some(frame) = &self.frame
            && frame.width > 0
            && frame.height > 0
        {
            pipeline.upload_frame(device, queue, frame);
            let mut rect = self.transform.image_rect(
                *bounds,
                scale,
                Size::new(frame.width as f32, frame.height as f32),
            );
            rect.x += bounds.x * scale;
            rect.y += bounds.y * scale;
            raster = rect;
            if let Some([x, y]) = self.selected
                && x < frame.width
                && y < frame.height
            {
                marker = [
                    rect.x + (x as f32 + 0.5) * rect.width / frame.width as f32,
                    rect.y + (y as f32 + 0.5) * rect.height / frame.height as f32,
                    scale,
                    1.0,
                ];
            }
            queue.write_buffer(
                &pipeline.uniforms,
                0,
                &display_bytes(rect, self.exposure, pipeline.target_is_srgb, marker),
            );
        }
        if let Some(glass) = &self.glass {
            if self.standalone && glass.match_aspect {
                let width = raster.width.min(raster.height * glass.camera.aspect_ratio);
                let height = width / glass.camera.aspect_ratio;
                raster.x += (raster.width - width) * 0.5;
                raster.y += (raster.height - height) * 0.5;
                raster.width = width;
                raster.height = height;
            }
            pipeline.glass.prepare(
                device,
                queue,
                glass,
                viewport.physical_size(),
                raster,
                marker,
            );
        }
    }

    fn draw(&self, pipeline: &CanvasPipeline, pass: &mut wgpu::RenderPass<'_>) -> bool {
        // The render and split layouts show at most one HDR canvas per window.
        if self
            .frame
            .as_ref()
            .is_some_and(|frame| frame.width > 0 && frame.height > 0)
            && let Some(image) = &pipeline.image
        {
            pass.set_pipeline(&pipeline.pipeline);
            pass.set_bind_group(0, &image.bindings, &[]);
            pass.draw(0..3, 0..1);
        }
        // iced finishes its HDR pass before invoking the depth-backed pass.
        self.glass.is_none()
    }

    fn render(
        &self,
        pipeline: &CanvasPipeline,
        encoder: &mut wgpu::CommandEncoder,
        target: &wgpu::TextureView,
        clip: &Rectangle<u32>,
    ) {
        pipeline.glass.render(encoder, target, clip);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use physalis_math::Rgb;
    use physalis_render::preview_srgb;

    #[test]
    fn pixel_scroll_is_logical_and_line_scroll_ignores_display_scale() {
        let pixels = |y| mouse::ScrollDelta::Pixels { x: 0.0, y };
        let lines = mouse::ScrollDelta::Lines { x: 0.0, y: 2.0 };
        assert_eq!(
            scroll_stops(pixels(100.0), 2.0),
            scroll_stops(pixels(50.0), 1.0)
        );
        assert_eq!(scroll_stops(pixels(-75.0), 1.5), -0.25);
        for scale in [0.0, -1.0, f32::NAN, f32::INFINITY] {
            assert_eq!(scroll_stops(pixels(50.0), scale), 0.25);
        }
        for scale in [1.0, 1.5, 2.0] {
            assert_eq!(scroll_stops(lines, scale), 0.4);
        }
    }

    #[test]
    fn display_uniform_has_little_endian_floats_at_wgsl_offsets() {
        let rect = Rectangle::new(Point::new(1.0, -2.0), Size::new(3.0, 4.0));
        let bytes = display_bytes(rect, -3.5, true, [5.0, 6.0, 2.0, 1.0]);
        let floats: [f32; 12] =
            std::array::from_fn(|i| f32::from_le_bytes(bytes.as_chunks::<4>().0[i]));
        assert_eq!(
            floats,
            [1.0, -2.0, 3.0, 4.0, -3.5, 1.0, 0.0, 0.0, 5.0, 6.0, 2.0, 1.0]
        );
    }

    #[test]
    fn shader_validates_without_float_texture_filtering() {
        let module = wgpu::naga::front::wgsl::parse_str(WGSL).expect("parse WGSL");
        wgpu::naga::valid::Validator::new(
            wgpu::naga::valid::ValidationFlags::all(),
            wgpu::naga::valid::Capabilities::empty(),
        )
        .validate(&module)
        .expect("validate WGSL");
        assert!(WGSL.contains("textureLoad("));
        assert!(!WGSL.contains("textureSample"));
    }

    #[test]
    fn shader_tonemap_math_matches_cpu_preview() {
        for ev in [
            *EXPOSURE_RANGE.start(),
            -2.5,
            0.0,
            1.5,
            *EXPOSURE_RANGE.end(),
        ] {
            let breakpoint = 0.0031308 / (1.0 - 0.0031308) * (-ev).exp2();
            for rgb in [
                [-1.0, 0.0, 0.18],
                [breakpoint * 0.99, breakpoint, breakpoint * 1.01],
                [1.0, 2.0, 1024.0],
                [f32::MIN_POSITIVE, 1e30, f32::MAX],
            ] {
                let shader = rgb.map(|channel| {
                    let positive = channel.max(0.0);
                    let knee = (-ev).exp2();
                    let linear = if positive <= knee {
                        positive / (knee + positive)
                    } else {
                        1.0 / (1.0 + knee / positive)
                    };
                    if linear <= 0.0031308 {
                        12.92 * linear
                    } else {
                        1.055 * linear.powf(1.0 / 2.4) - 0.055
                    }
                });
                for (actual, expected) in shader
                    .into_iter()
                    .zip(preview_srgb(Rgb::from_array(rgb), ev))
                {
                    assert!(
                        (actual - expected).abs() <= 2e-7,
                        "EV {ev}, RGB {rgb:?}: {actual} vs {expected}"
                    );
                }
            }
        }
    }

    #[test]
    fn shader_offscreen_readback_matches_cpu_preview_on_both_target_formats() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        let instance = wgpu::Instance::default();
        let adapter = runtime.block_on(async {
            let mut options = wgpu::RequestAdapterOptions::default();
            match instance.request_adapter(&options).await {
                Err(wgpu::RequestAdapterError::NotFound { .. }) => {
                    options.force_fallback_adapter = true;
                    instance.request_adapter(&options).await
                }
                result => result,
            }
        });
        let adapter = match adapter {
            Ok(adapter) => adapter,
            Err(wgpu::RequestAdapterError::NotFound { .. }) => {
                eprintln!("Skipping HDR readback: no wgpu adapter available");
                return;
            }
            Err(error) => panic!("requesting a wgpu adapter: {error}"),
        };

        let (device, queue) = runtime
            .block_on(adapter.request_device(&wgpu::DeviceDescriptor {
                required_limits:
                    wgpu::Limits::downlevel_webgl2_defaults().using_resolution(adapter.limits()),
                ..Default::default()
            }))
            .expect("create offscreen render device");
        for format in [
            wgpu::TextureFormat::Rgba8UnormSrgb,
            wgpu::TextureFormat::Rgba8Unorm,
        ] {
            let mut pipeline = CanvasPipeline::new(&device, &queue, format);
            for ev in [-8.0_f32, -2.5, 0.0, 1.5, 8.0] {
                let breakpoint = 0.0031308 / (1.0 - 0.0031308) * (-ev).exp2();
                let pixels = [
                    [-1.0, 0.0, 0.18],
                    [breakpoint * 0.99, breakpoint, breakpoint * 1.01],
                    [1.0, 2.0, 1024.0],
                    [f32::MIN_POSITIVE, 1e30, f32::MAX],
                ];
                let actual = render_offscreen(&device, &queue, &mut pipeline, format, pixels, ev);
                let (rgba, remainder) = actual.as_chunks::<4>();
                assert!(remainder.is_empty());
                assert_eq!(rgba.len(), pixels.len());
                for (pixel, bytes) in pixels.into_iter().zip(rgba) {
                    let reference = preview_srgb(Rgb::from_array(pixel), ev);
                    for (&actual, expected) in bytes.iter().zip(reference) {
                        let expected = (expected * 255.0).round() as u8;
                        assert!(
                            actual.abs_diff(expected) <= 1,
                            "{format:?}, EV {ev}, RGB {pixel:?}: {actual} vs {expected}"
                        );
                    }
                    assert_eq!(bytes[3], 255);
                }
            }
            overlay_preserves_the_render_and_depth_tests_lines(
                &device,
                &queue,
                &mut pipeline,
                format,
            );
        }
        eprintln!(
            "HDR and Glass-Box readback passed on {:?}",
            adapter.get_info()
        );
    }

    fn render_offscreen(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        pipeline: &mut CanvasPipeline,
        format: wgpu::TextureFormat,
        pixels: [[f32; 3]; 4],
        exposure: f32,
    ) -> Vec<u8> {
        let frame = FrameSnapshot {
            generation: 1,
            version: pipeline
                .image
                .as_ref()
                .and_then(|image| image.version)
                .unwrap_or(0)
                + 1,
            width: pixels.len() as u32,
            height: 1,
            spp: 1,
            samples_per_second: 0.0,
            rgba: pixels
                .into_iter()
                .flat_map(|[r, g, b]| [r, g, b, 1.0])
                .collect(),
        };
        let size = Size::new(frame.width, frame.height);
        let primitive = CanvasPrimitive {
            frame: Some(Arc::new(frame)),
            exposure,
            transform: ViewportTransform::default(),
            scale_factor: Arc::default(),
            glass: None,
            standalone: false,
            selected: None,
        };
        readback_canvas(device, queue, pipeline, format, size, &primitive)
    }

    fn overlay_preserves_the_render_and_depth_tests_lines(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        pipeline: &mut CanvasPipeline,
        format: wgpu::TextureFormat,
    ) {
        use crate::glass_geometry::{SceneLines, Vertex};
        use physalis_math::Vec3;

        let camera = physalis_scene::Camera::default();
        let mut vertices = Vec::new();
        // Near and far lines project to the same pixels. Draw the near line first
        // so the far line would win if the depth attachment were missing.
        for (depth, color) in [(1.0, [0.35, 0.65, 0.20, 1.0]), (2.0, [1.0, 0.0, 0.0, 1.0])] {
            for x in [-1.0, 1.0] {
                vertices.push(Vertex {
                    position: camera.position + Vec3::new(x * depth, depth * 0.09, -depth),
                    color,
                });
            }
        }
        let primitive = CanvasPrimitive {
            frame: Some(Arc::new(FrameSnapshot {
                generation: 1,
                version: 1000,
                width: 16,
                height: 16,
                spp: 1,
                samples_per_second: 0.0,
                rgba: vec![0.25; 16 * 16 * 4],
            })),
            exposure: 0.0,
            transform: ViewportTransform::default(),
            scale_factor: Arc::default(),
            glass: Some(GlassView {
                camera,
                match_aspect: true,
                scene: Arc::new(SceneLines {
                    vertices,
                    scale: 2.0,
                }),
                paths: Arc::default(),
            }),
            standalone: false,
            selected: Some([8, 8]),
        };
        let actual = readback_canvas(
            device,
            queue,
            pipeline,
            format,
            Size::new(64, 32),
            &primitive,
        );
        let pixels = actual.as_chunks::<4>().0;
        let at = |x, y| pixels[(y * 64 + x) as usize];
        for y in 0..32 {
            assert_eq!(at(10, y), [0; 4], "Glass-Box left the image rectangle");
            assert_eq!(at(54, y), [0; 4], "Glass-Box left the image rectangle");
            assert!(at(20, y)[0] < 255, "Far red line passed the depth test");
        }
        let matches_palette = |actual: [u8; 4], palette: [f32; 4]| {
            actual
                .into_iter()
                .zip(palette)
                .all(|(actual, expected)| actual.abs_diff((expected * 255.0).round() as u8) <= 1)
        };
        assert!(
            (0..32).any(|y| matches_palette(at(20, y), [0.35, 0.65, 0.20, 1.0])),
            "{format:?}: Glass-Box line did not match its sRGB palette"
        );
        let crosshair = at(33, 17);
        assert!(
            matches_palette(crosshair, [0.97, 0.91, 0.48, 1.0]),
            "{format:?}: crosshair color {crosshair:?} did not match its sRGB palette"
        );
        let hdr = at(20, 27);
        assert!(hdr[0] > 0 && hdr[0] == hdr[1] && hdr[0] == hdr[2]);
    }

    fn readback_canvas(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        pipeline: &mut CanvasPipeline,
        format: wgpu::TextureFormat,
        dimensions: Size<u32>,
        primitive: &CanvasPrimitive,
    ) -> Vec<u8> {
        let size = wgpu::Extent3d {
            width: dimensions.width,
            height: dimensions.height,
            depth_or_array_layers: 1,
        };
        let bounds = Rectangle::with_size(Size::new(size.width as f32, size.height as f32));
        let viewport = Viewport::with_physical_size(dimensions, 1.0);
        primitive.prepare(pipeline, device, queue, &bounds, &viewport);
        let target = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("HDR preview test output"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = target.create_view(&wgpu::TextureViewDescriptor::default());
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("HDR preview test readback"),
            size: u64::from(size.width * 4) * u64::from(size.height),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                ..Default::default()
            });
            assert_eq!(
                primitive.draw(pipeline, &mut pass),
                primitive.glass.is_none()
            );
        }
        if primitive.glass.is_some() {
            primitive.render(
                pipeline,
                &mut encoder,
                &view,
                &Rectangle {
                    x: 0,
                    y: 0,
                    width: size.width,
                    height: size.height,
                },
            );
        }
        encoder.copy_texture_to_buffer(
            target.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    bytes_per_row: (size.height > 1).then_some(size.width * 4),
                    ..Default::default()
                },
            },
            size,
        );
        let submission = queue.submit([encoder.finish()]);
        let (sent, received) = std::sync::mpsc::channel();
        buffer
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                sent.send(result).unwrap();
            });
        device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(submission),
                timeout: Some(std::time::Duration::from_secs(10)),
            })
            .expect("wait for offscreen render");
        received
            .try_recv()
            .expect("readback callback")
            .expect("map readback");
        buffer.slice(..).get_mapped_range().to_vec()
    }
}
