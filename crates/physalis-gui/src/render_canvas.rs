use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Weak};

use iced::widget::shader::{self, Action, Pipeline, Primitive, Viewport};
use iced::{Event, Point, Rectangle, Size, Vector, mouse, wgpu, window};
use physalis_gui::{gpu_bytes::pack_vec4, render_worker::FrameSnapshot};

use crate::comparison::{Comparison, ComparisonMode};
use crate::glass_viewport::{GlassPipeline, GlassView};
use crate::state::Message;
use crate::viewport::ViewportTransform;

const CLICK_SLOP: f32 = 3.0;
const WIPE_HIT_SLOP: f32 = 7.0;
const DISPLAY_SIZE: usize = 64;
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
    pub(crate) comparison: CanvasComparison,
    pub(crate) exposure: f32,
    pub(crate) transform: ViewportTransform,
    pub(crate) mode: InteractionMode,
    pub(crate) selected: Option<[u32; 2]>,
    pub(crate) glass: Option<GlassView>,
    pub(crate) standalone: bool,
}

#[derive(Debug, Clone, Default)]
pub(crate) struct CanvasComparison {
    snapshot: Option<Arc<FrameSnapshot>>,
    mode: ComparisonMode,
    wipe: f32,
    gain: f32,
}

impl From<&Comparison> for CanvasComparison {
    fn from(comparison: &Comparison) -> Self {
        Self {
            snapshot: comparison.snapshot().map(|a| Arc::clone(&a.frame)),
            mode: comparison.mode(),
            wipe: comparison.wipe(),
            gain: comparison.gain(),
        }
    }
}

impl CanvasComparison {
    fn mode(&self, live: Option<&FrameSnapshot>) -> ComparisonMode {
        match (self.mode, self.snapshot.is_some(), live.is_some()) {
            (_, false, _) => ComparisonMode::Live,
            (ComparisonMode::Wipe | ComparisonMode::Difference, true, false) => {
                ComparisonMode::Snapshot
            }
            (mode, true, _) => mode,
        }
    }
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
    wipe_offset: Option<f32>,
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

impl RenderCanvas {
    fn wipe_rect(&self, bounds: Rectangle, scale: f32) -> Option<Rectangle> {
        let frame = self.frame.as_deref()?;
        (self.comparison.mode(Some(frame)) == ComparisonMode::Wipe
            && frame.width > 0
            && frame.height > 0)
            .then(|| {
                self.transform.image_rect(
                    bounds,
                    scale,
                    Size::new(frame.width as f32, frame.height as f32),
                )
            })
            .filter(|rect| rect.width > 0.0 && rect.height > 0.0)
    }

    fn wipe_hit(&self, bounds: Rectangle, scale: f32, at: Point) -> Option<f32> {
        let rect = self.wipe_rect(bounds, scale)?;
        let y = at.y * scale;
        let distance = at.x * scale - (rect.x + self.comparison.wipe * rect.width);
        (y >= rect.y && y < rect.y + rect.height && distance.abs() <= WIPE_HIT_SLOP * scale)
            .then_some(distance / rect.width)
    }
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
        if state.drag.as_ref().is_some_and(|drag| {
            drag.mode != self.mode
                || drag.standalone != self.standalone
                || (drag.wipe_offset.is_some()
                    && self.comparison.mode(self.frame.as_deref()) != ComparisonMode::Wipe)
        }) {
            state.drag = None;
        }
        let gesture = match *event {
            Event::Mouse(mouse::Event::ButtonPressed(button))
                if button == mouse::Button::Left
                    || (self.mode == InteractionMode::Camera && button == mouse::Button::Right) =>
            {
                let last = cursor.position_over(bounds)?;
                let wipe_offset = if button == mouse::Button::Left {
                    self.wipe_hit(bounds, canvas_scale(state), cursor.position_in(bounds)?)
                } else {
                    None
                };
                state.drag = Some(Drag {
                    button,
                    mode: self.mode,
                    last,
                    moved: false,
                    standalone: self.standalone,
                    wipe_offset,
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
                    && drag.wipe_offset.is_none()
                    && !drag.moved
                    && self.comparison.mode(self.frame.as_deref()) != ComparisonMode::Snapshot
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
                if let Some(offset) = state.drag.as_ref()?.wipe_offset {
                    let scale = canvas_scale(state);
                    let rect = self.wipe_rect(bounds, scale)?;
                    let x = (position.x - bounds.x) * scale;
                    let wipe = ((x - rect.x) / rect.width - offset).clamp(0.0, 1.0);
                    return Some(Action::publish(Message::WipePosition(wipe)).and_capture());
                }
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
            comparison: self.comparison.clone(),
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
        if state
            .drag
            .as_ref()
            .is_some_and(|drag| drag.wipe_offset.is_some())
            || (state.drag.is_none()
                && cursor
                    .position_in(bounds)
                    .is_some_and(|at| self.wipe_hit(bounds, canvas_scale(state), at).is_some()))
        {
            mouse::Interaction::ResizingHorizontally
        } else if state.drag.is_some() {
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
    comparison: CanvasComparison,
    exposure: f32,
    transform: ViewportTransform,
    selected: Option<[u32; 2]>,
    glass: Option<GlassView>,
    standalone: bool,
}

pub(crate) struct CanvasPipeline {
    pipeline: wgpu::RenderPipeline,
    texture_layout: wgpu::BindGroupLayout,
    uniforms: wgpu::Buffer,
    uniform_bindings: wgpu::BindGroup,
    target_is_srgb: bool,
    image: Option<CanvasTexture>,
    snapshot: Option<CanvasTexture>,
    texture_bindings: Option<CanvasBindings>,
    upload: Vec<u8>,
    glass: GlassPipeline,
}

struct CanvasTexture {
    texture: wgpu::Texture,
    view: wgpu::TextureView,
    frame: Weak<FrameSnapshot>,
}

struct CanvasBindings {
    live: wgpu::TextureView,
    snapshot: wgpu::TextureView,
    group: wgpu::BindGroup,
}

fn display_bytes(
    rect: Rectangle,
    exposure: f32,
    target_is_srgb: bool,
    marker: [f32; 4],
    comparison: [f32; 4],
) -> [u8; DISPLAY_SIZE] {
    let mut bytes = [0; DISPLAY_SIZE];
    bytes[..16].copy_from_slice(&pack_vec4([rect.x, rect.y, rect.width, rect.height]));
    bytes[16..32].copy_from_slice(&pack_vec4([exposure, f32::from(target_is_srgb), 0.0, 0.0]));
    bytes[32..48].copy_from_slice(&pack_vec4(marker));
    bytes[48..].copy_from_slice(&pack_vec4(comparison));
    bytes
}

impl Pipeline for CanvasPipeline {
    fn new(device: &wgpu::Device, _queue: &wgpu::Queue, format: wgpu::TextureFormat) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("HDR preview"),
            source: wgpu::ShaderSource::Wgsl(WGSL.into()),
        });
        let texture_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("HDR preview texture layout"),
            entries: &[0, 1].map(|binding| wgpu::BindGroupLayoutEntry {
                binding,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: false },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            }),
        });
        let uniform_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("HDR preview uniform layout"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: wgpu::BufferSize::new(DISPLAY_SIZE as u64),
                },
                count: None,
            }],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("HDR preview pipeline layout"),
            bind_group_layouts: &[&uniform_layout, &texture_layout],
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
            size: DISPLAY_SIZE as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let uniform_bindings = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("HDR preview uniforms"),
            layout: &uniform_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniforms.as_entire_binding(),
            }],
        });
        Self {
            pipeline,
            texture_layout,
            uniforms,
            uniform_bindings,
            target_is_srgb: format.is_srgb(),
            image: None,
            snapshot: None,
            texture_bindings: None,
            upload: Vec::new(),
            glass: GlassPipeline::new(device, format),
        }
    }
}

impl CanvasPipeline {
    fn bind_textures(&mut self, device: &wgpu::Device, mode: ComparisonMode) {
        let live = if mode == ComparisonMode::Snapshot {
            &self.snapshot
        } else {
            &self.image
        };
        let snapshot = if mode == ComparisonMode::Live {
            live
        } else {
            &self.snapshot
        };
        let (Some(live), Some(snapshot)) = (live, snapshot) else {
            self.texture_bindings = None;
            return;
        };
        if self.texture_bindings.as_ref().is_some_and(|bindings| {
            bindings.live == live.view && bindings.snapshot == snapshot.view
        }) {
            return;
        }
        self.texture_bindings = Some(CanvasBindings {
            live: live.view.clone(),
            snapshot: snapshot.view.clone(),
            group: device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("HDR preview textures"),
                layout: &self.texture_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&live.view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&snapshot.view),
                    },
                ],
            }),
        });
    }
}

impl CanvasTexture {
    fn upload(
        slot: &mut Option<Self>,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        upload: &mut Vec<u8>,
        frame: &Arc<FrameSnapshot>,
    ) {
        let size = wgpu::Extent3d {
            width: frame.width,
            height: frame.height,
            depth_or_array_layers: 1,
        };
        if slot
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
            *slot = Some(Self {
                texture,
                view,
                frame: Weak::new(),
            });
        }

        let image = slot.as_mut().expect("HDR texture initialized");
        if !std::ptr::eq(image.frame.as_ptr(), Arc::as_ptr(frame)) {
            upload.resize(frame.rgba.len() * 4, 0);
            for (bytes, &channel) in upload.as_chunks_mut::<4>().0.iter_mut().zip(&frame.rgba) {
                *bytes = channel.to_le_bytes();
            }
            queue.write_texture(
                image.texture.as_image_copy(),
                upload,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(frame.width * 16),
                    rows_per_image: None,
                },
                size,
            );
            image.frame = Arc::downgrade(frame);
        }
    }
}

impl CanvasPrimitive {
    fn mode(&self) -> ComparisonMode {
        self.comparison.mode(self.frame.as_deref())
    }

    fn raster_frame(&self) -> Option<&Arc<FrameSnapshot>> {
        let frame = if self.mode() == ComparisonMode::Snapshot {
            &self.comparison.snapshot
        } else {
            &self.frame
        };
        frame.as_ref().filter(|f| f.width > 0 && f.height > 0)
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
        let mode = self.mode();
        if !self.standalone
            && self.comparison.snapshot.is_none()
            && pipeline.snapshot.take().is_some()
        {
            pipeline.texture_bindings = None;
        }
        if let Some(frame) = self.raster_frame() {
            if mode != ComparisonMode::Snapshot {
                CanvasTexture::upload(
                    &mut pipeline.image,
                    device,
                    queue,
                    &mut pipeline.upload,
                    frame,
                );
            }
            if mode != ComparisonMode::Live
                && let Some(snapshot) = &self.comparison.snapshot
            {
                CanvasTexture::upload(
                    &mut pipeline.snapshot,
                    device,
                    queue,
                    &mut pipeline.upload,
                    snapshot,
                );
            }
            pipeline.bind_textures(device, mode);
            let mut rect = self.transform.image_rect(
                *bounds,
                scale,
                Size::new(frame.width as f32, frame.height as f32),
            );
            rect.x += bounds.x * scale;
            rect.y += bounds.y * scale;
            raster = rect;
            if let Some([x, y]) = self.selected
                && mode != ComparisonMode::Snapshot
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
                &display_bytes(
                    rect,
                    self.exposure,
                    pipeline.target_is_srgb,
                    marker,
                    [
                        mode.shader_id(),
                        self.comparison.wipe,
                        self.comparison.gain,
                        scale,
                    ],
                ),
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
        if self.raster_frame().is_some()
            && let Some(bindings) = &pipeline.texture_bindings
        {
            pass.set_pipeline(&pipeline.pipeline);
            pass.set_bind_group(0, &pipeline.uniform_bindings, &[]);
            pass.set_bind_group(1, &bindings.group, &[]);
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
    fn split_divider_drags_at_hidpi_without_picking_a_pixel() {
        let bounds = Rectangle::new(Point::new(10.5, 5.5), Size::new(200.0, 180.0));
        for scale in [1.0_f32, 1.25, 2.0] {
            let canvas = RenderCanvas {
                frame: Some(test_frame(4, 1, [[0.0; 3]; 4])),
                comparison: CanvasComparison {
                    snapshot: Some(test_frame(2, 1, [[0.0; 3]; 2])),
                    mode: ComparisonMode::Wipe,
                    wipe: 0.5,
                    gain: 1.0,
                },
                exposure: 0.0,
                transform: ViewportTransform::default(),
                mode: InteractionMode::Camera,
                selected: None,
                glass: None,
                standalone: false,
            };
            let mut state = CanvasState {
                scale_factor: Arc::new(AtomicU32::new(scale.to_bits())),
                ..Default::default()
            };
            let press = Event::Mouse(mouse::Event::ButtonPressed(mouse::Button::Left));
            let release = Event::Mouse(mouse::Event::ButtonReleased(mouse::Button::Left));
            let divider = Point::new(bounds.x + 102.0, bounds.y + 90.0);
            let mut send = |event, position| {
                let (message, _, status) = shader::Program::update(
                    &canvas,
                    &mut state,
                    &event,
                    bounds,
                    mouse::Cursor::Available(position),
                )
                .unwrap()
                .into_inner();
                assert_eq!(status, iced::event::Status::Captured);
                message
            };
            assert!(send(press.clone(), divider).is_none());
            assert!(send(release.clone(), divider).is_none());
            assert!(send(press.clone(), divider).is_none());
            for (dx, expected) in [(50.0, 0.75), (220.0, 1.0), (-220.0, 0.0)] {
                let position = divider + Vector::new(dx, 0.0);
                let message = send(
                    Event::Mouse(mouse::Event::CursorMoved { position }),
                    position,
                );
                assert!(
                    matches!(message, Some(Message::WipePosition(value)) if (value - expected).abs() < 1e-6)
                );
            }
            assert!(send(release.clone(), divider).is_none());
            let pixel = Point::new(bounds.x + 20.0, bounds.y + 90.0);
            assert!(send(press.clone(), pixel).is_none());
            assert!(matches!(
                send(release.clone(), pixel),
                Some(Message::InspectPixel {
                    pixel: [0, 0],
                    generation: 1
                })
            ));
        }
    }

    #[test]
    fn display_uniform_has_little_endian_floats_at_wgsl_offsets() {
        let rect = Rectangle::new(Point::new(1.0, -2.0), Size::new(3.0, 4.0));
        let bytes = display_bytes(
            rect,
            -3.5,
            true,
            [5.0, 6.0, 2.0, 1.0],
            [3.0, 0.25, 16.0, 2.0],
        );
        let floats: [f32; 16] =
            std::array::from_fn(|i| f32::from_le_bytes(bytes.as_chunks::<4>().0[i]));
        assert_eq!(
            floats,
            [
                1.0, -2.0, 3.0, 4.0, -3.5, 1.0, 0.0, 0.0, 5.0, 6.0, 2.0, 1.0, 3.0, 0.25, 16.0, 2.0
            ]
        );
        let module = wgpu::naga::front::wgsl::parse_str(WGSL).unwrap();
        let display = module
            .types
            .iter()
            .find(|(_, ty)| ty.name.as_deref() == Some("Display"))
            .unwrap()
            .1;
        let wgpu::naga::TypeInner::Struct { members, span } = &display.inner else {
            panic!("Display must be a struct");
        };
        assert_eq!(*span as usize, DISPLAY_SIZE);
        assert!(
            members
                .iter()
                .map(|member| member.offset)
                .eq([0, 16, 32, 48])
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
                assert!(
                    std::env::var_os("PHYSALIS_REQUIRE_GPU").is_none(),
                    "PHYSALIS_REQUIRE_GPU is set but no wgpu adapter is available"
                );
                eprintln!("Skipping HDR readback: no wgpu adapter available");
                return;
            }
            Err(error) => panic!("requesting a wgpu adapter: {error}"),
        };

        let (device, queue) = runtime
            .block_on(adapter.request_device(&wgpu::DeviceDescriptor {
                required_limits: wgpu::Limits {
                    max_bind_groups: 2,
                    ..wgpu::Limits::downlevel_webgl2_defaults().using_resolution(adapter.limits())
                },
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
            comparison_modes_match_hdr_reference(&device, &queue, &mut pipeline, format);
            eprintln!("HDR, Glass-Box and all A/B modes passed on {format:?}");
        }
        eprintln!("Offscreen adapter: {:?}", adapter.get_info());
    }

    fn render_offscreen(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        pipeline: &mut CanvasPipeline,
        format: wgpu::TextureFormat,
        pixels: [[f32; 3]; 4],
        exposure: f32,
    ) -> Vec<u8> {
        let frame = test_frame(pixels.len() as u32, 1, pixels);
        let size = Size::new(frame.width, frame.height);
        let primitive = CanvasPrimitive {
            frame: Some(frame),
            comparison: CanvasComparison::default(),
            exposure,
            transform: ViewportTransform::default(),
            scale_factor: Arc::default(),
            glass: None,
            standalone: false,
            selected: None,
        };
        readback_canvas(device, queue, pipeline, format, size, &primitive)
    }

    fn test_frame(
        width: u32,
        height: u32,
        pixels: impl IntoIterator<Item = [f32; 3]>,
    ) -> Arc<FrameSnapshot> {
        Arc::new(FrameSnapshot {
            generation: 1,
            version: 1,
            width,
            height,
            spp: 1,
            samples_per_second: 0.0,
            rgba: pixels
                .into_iter()
                .flat_map(|[r, g, b]| [r, g, b, 1.0])
                .collect(),
        })
    }

    fn comparison_modes_match_hdr_reference(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        pipeline: &mut CanvasPipeline,
        format: wgpu::TextureFormat,
    ) {
        let a = [[0.25, 0.5, 2.0], [3.0, 0.25, 0.0]];
        let b = [
            [0.25, 0.5, 2.0],
            [1.0, 0.25, 0.5],
            [0.5, 1.0, 0.0],
            [1.0, 4.0, 0.25],
        ];
        let mut primitive = CanvasPrimitive {
            frame: Some(test_frame(4, 1, b)),
            comparison: CanvasComparison {
                snapshot: Some(test_frame(2, 1, a)),
                mode: ComparisonMode::Live,
                wipe: 0.5,
                gain: 4.0,
            },
            exposure: -0.75,
            transform: ViewportTransform::default(),
            scale_factor: Arc::default(),
            glass: None,
            standalone: false,
            selected: None,
        };
        let dimensions = Size::new(64, 16);
        let read = |pipeline: &mut CanvasPipeline, primitive: &CanvasPrimitive| {
            readback_canvas(device, queue, pipeline, format, dimensions, primitive)
        };
        let check = |bytes: &[u8], x: usize, expected: [f32; 3]| {
            let offset = (8 * 64 + x) * 4;
            let pixel = &bytes[offset..offset + 4];
            for (&actual, expected) in pixel.iter().zip(expected) {
                assert!(
                    actual.abs_diff((expected * 255.0).round() as u8) <= 1,
                    "{format:?}, x={x}, {pixel:?} differs from the reference"
                );
            }
            assert_eq!(pixel[3], 255);
        };
        let preview = |rgb| preview_srgb(Rgb::from_array(rgb), -0.75);
        let difference = |a: [f32; 3], b: [f32; 3]| {
            preview(std::array::from_fn(|channel| {
                (a[channel] - b[channel]).abs() * 4.0
            }))
        };
        let live = read(pipeline, &primitive);
        check(&live, 8, preview(b[0]));
        check(&live, 56, preview(b[3]));

        primitive.comparison.mode = ComparisonMode::Snapshot;
        let snapshot = read(pipeline, &primitive);
        check(&snapshot, 24, preview(a[0]));
        check(&snapshot, 40, preview(a[1]));
        assert_eq!(&snapshot[..4], &[0; 4], "A preserves its own aspect ratio");

        primitive.comparison.mode = ComparisonMode::Wipe;
        let wipe = read(pipeline, &primitive);
        check(&wipe, 24, preview(a[0]));
        check(&wipe, 32, [0.85, 0.96, 0.93]);
        check(&wipe, 34, preview(b[2]));
        check(&wipe, 63, preview(b[3]));
        primitive.comparison.wipe = 0.0;
        check(&read(pipeline, &primitive), 8, preview(b[0]));
        primitive.comparison.wipe = 1.0;
        check(&read(pipeline, &primitive), 56, preview(a[1]));

        primitive.comparison.mode = ComparisonMode::Difference;
        let diff = read(pipeline, &primitive);
        for (i, rgb) in b.into_iter().enumerate() {
            check(&diff, i * 16 + 8, difference(a[i / 2], rgb));
        }
        primitive.comparison.snapshot = Some(test_frame(2, 1, [[0.0; 3]; 2]));
        check(&read(pipeline, &primitive), 8, difference([0.0; 3], b[0]));
        primitive.comparison.snapshot = None;
        assert_eq!(
            read(pipeline, &primitive),
            live,
            "missing A falls back to B"
        );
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
            comparison: CanvasComparison::default(),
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
