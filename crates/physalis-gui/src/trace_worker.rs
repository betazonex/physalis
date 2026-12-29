//! Asynchronous pixel tracing for the desktop inspector.

use std::hash::{Hash, Hasher};
use std::sync::Arc;
use std::thread::{self, JoinHandle};

use iced::Subscription;
use iced::futures::{Stream, stream};
use physalis_render::{CompiledScene, PixelTrace, RenderConfig, RenderError, render_pixel_trace};
use physalis_scene::Camera;
use tokio::sync::watch;

/// Supported sample counts for the pixel inspector.
pub const INSPECT_SPP: std::ops::RangeInclusive<u32> = 1..=64;

#[derive(Clone)]
/// A request to trace one pixel using the active render settings.
pub struct TraceRequest {
    /// Request identifier used to discard stale results.
    pub id: u64,
    /// Compiled source scene.
    pub scene: Arc<CompiledScene>,
    /// Current render camera.
    pub camera: Camera,
    /// Active render settings.
    pub config: RenderConfig,
    /// Zero-based raster coordinates, counted from the top left.
    pub pixel: [u32; 2],
    /// Inspector sample count, independent of the render sample budget.
    pub spp: u32,
}

impl TraceRequest {
    fn run(&self) -> Result<PixelTrace, RenderError> {
        let mut scene = (*self.scene).clone();
        scene.set_camera(self.camera)?;
        let [x, y] = self.pixel;
        let config = RenderConfig {
            spp: self.spp.clamp(*INSPECT_SPP.start(), *INSPECT_SPP.end()),
            ..self.config
        };
        render_pixel_trace(&scene, x, y, &config)
    }
}

#[derive(Clone)]
/// The completed result for a pixel trace request.
pub struct TraceUpdate {
    /// Request identifier used to discard stale results.
    pub id: u64,
    /// Trace data or an error from the renderer.
    pub result: Result<Arc<PixelTrace>, Arc<RenderError>>,
}

// A separate lane keeps click latency independent of material diagnostic sweeps.
/// A background pixel tracer with a latest-wins request mailbox.
pub struct TraceWorker {
    requests: Option<watch::Sender<Option<TraceRequest>>>,
    updates: watch::Receiver<Option<TraceUpdate>>,
    identity: Arc<()>,
    thread: Option<JoinHandle<()>>,
}

impl TraceWorker {
    /// Starts the background tracing thread.
    pub fn spawn() -> std::io::Result<Self> {
        let (requests, mut jobs) = watch::channel::<Option<TraceRequest>>(None);
        let (results, updates) = watch::channel(None);
        let runtime = tokio::runtime::Builder::new_current_thread().build()?;
        let thread = thread::Builder::new()
            .name("physalis-pixel-inspector".into())
            .spawn(move || {
                while runtime.block_on(jobs.changed()).is_ok() {
                    let request = jobs.borrow_and_update().clone();
                    if let Some(job) = request {
                        let id = job.id;
                        let result = job.run();
                        // A newer request supersedes both queued and completed work.
                        if matches!(jobs.has_changed(), Ok(false)) {
                            results.send_replace(Some(TraceUpdate {
                                id,
                                result: result.map(Arc::new).map_err(Arc::new),
                            }));
                        }
                    }
                }
            })?;
        Ok(Self {
            requests: Some(requests),
            updates,
            identity: Arc::new(()),
            thread: Some(thread),
        })
    }

    /// Replaces the pending request, or clears it when passed `None`.
    pub fn request(&self, request: Option<TraceRequest>) {
        if let Some(requests) = &self.requests {
            requests.send_replace(request);
        }
    }

    /// Subscribes to the latest request result for headless consumers.
    pub fn updates(&self) -> watch::Receiver<Option<TraceUpdate>> {
        let mut updates = self.updates.clone();
        updates.mark_changed();
        updates
    }

    /// Subscribes to trace updates in the desktop event loop.
    pub fn subscription(&self) -> Subscription<TraceUpdate> {
        let updates = self.updates();
        Subscription::run_with(Feed(updates, Arc::clone(&self.identity)), update_stream)
    }
}

impl Drop for TraceWorker {
    fn drop(&mut self) {
        self.requests.take();
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

struct Feed(watch::Receiver<Option<TraceUpdate>>, Arc<()>);

impl Hash for Feed {
    fn hash<H: Hasher>(&self, state: &mut H) {
        Arc::as_ptr(&self.1).hash(state);
    }
}

fn update_stream(feed: &Feed) -> impl Stream<Item = TraceUpdate> + use<> {
    stream::unfold(feed.0.clone(), |mut receiver| async move {
        while receiver.changed().await.is_ok() {
            let update = receiver.borrow_and_update().clone();
            if let Some(update) = update {
                return Some((update, receiver));
            }
        }
        None
    })
}

#[cfg(test)]
mod tests {
    use physalis_render::SamplerKind;
    use physalis_scene::presets::{Preset, scene};

    use super::*;

    #[test]
    fn worker_matches_cli_core_trace_field_for_field() {
        let worker = TraceWorker::spawn().unwrap();
        let mut updates = worker.updates.clone();
        let source = scene(Preset::MaterialBall, 1.5).unwrap();
        let camera = Camera {
            aspect_ratio: 1.5,
            ..source.camera
        };
        let compiled = Arc::new(CompiledScene::new(source).unwrap());
        let mut reference_scene = (*compiled).clone();
        reference_scene.set_camera(camera).unwrap();

        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_time()
            .build()
            .unwrap();
        for (id, sampler_kind) in [(1, SamplerKind::Sobol), (2, SamplerKind::Independent)] {
            let config = RenderConfig {
                width: 48,
                height: 32,
                spp: 256,
                seed: 43,
                max_bounces: 6,
                enable_nee: true,
                enable_mis: id == 1,
                sampler_kind,
                ..RenderConfig::default()
            };
            worker.request(Some(TraceRequest {
                id,
                scene: Arc::clone(&compiled),
                camera,
                config,
                pixel: [24, 16],
                spp: 8,
            }));
            let update = runtime.block_on(async {
                tokio::time::timeout(std::time::Duration::from_secs(5), updates.changed())
                    .await
                    .unwrap()
                    .unwrap();
                updates.borrow_and_update().clone().unwrap()
            });
            assert_eq!(update.id, id);
            let reference =
                render_pixel_trace(&reference_scene, 24, 16, &RenderConfig { spp: 8, ..config })
                    .unwrap();
            assert!(
                reference
                    .samples
                    .iter()
                    .flat_map(|sample| &sample.hits)
                    .any(|bounce| bounce.nee.is_some() && bounce.scatter.is_some())
            );
            assert_eq!(
                serde_json::to_value(update.result.unwrap().as_ref()).unwrap(),
                serde_json::to_value(reference).unwrap(),
            );
        }
    }
}
