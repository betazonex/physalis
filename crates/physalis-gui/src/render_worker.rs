//! Background progressive rendering and its latest-frame feed.

use std::hash::{Hash, Hasher};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Instant;

use iced::Subscription;
use iced::futures::{Stream, stream};
use physalis_render::{
    CompiledScene, ProgressiveFramebuffer, RenderConfig, RenderError,
    render_tile_samples_with_cancel_check,
};
use physalis_scene::{Camera, Scene};
use tokio::sync::watch;

/// An immutable linear HDR preview of a completed progressive pass.
#[derive(Debug)]
pub struct FrameSnapshot {
    /// Render request that produced this frame.
    pub generation: u64,
    /// Upload identity, increasing across all render requests of the worker.
    pub version: u64,
    /// Width in render pixels.
    pub width: u32,
    /// Height in render pixels.
    pub height: u32,
    /// Completed samples per pixel.
    pub spp: u32,
    /// Total pixel samples per second during the last pass.
    pub samples_per_second: f64,
    /// Row-major linear RGBA pixels with opaque alpha.
    pub rgba: Vec<f32>,
}

/// An update for the current render generation.
#[derive(Debug, Clone)]
pub enum RenderUpdate {
    /// The worker has prepared the requested camera and buffers and is starting its first pass.
    Started(u64),
    /// A completed pass.
    Frame(Arc<FrameSnapshot>),
    /// The current request failed.
    Failed {
        /// Render request that failed.
        generation: u64,
        /// Error from scene setup or rendering.
        error: Arc<RenderError>,
    },
}

#[derive(Clone)]
struct Request {
    generation: u64,
    camera: Camera,
    config: RenderConfig,
    scene: Option<Arc<CompiledScene>>,
}

#[derive(Default)]
struct Commands {
    latest: Option<Request>,
    scene: Option<Arc<CompiledScene>>,
    cancel: Arc<AtomicBool>,
    paused: bool,
    shutdown: bool,
}

struct Mailbox {
    commands: Mutex<Commands>,
    ready: Condvar,
    generation: Arc<AtomicU64>,
    updates: watch::Sender<Option<RenderUpdate>>,
    #[cfg(test)]
    probe: Option<tests::PassProbe>,
}

/// Owns a render thread. Dropping this handle cancels active work and joins the thread.
pub struct RenderWorker {
    mailbox: Arc<Mailbox>,
    thread: Option<JoinHandle<()>>,
}

impl RenderWorker {
    /// Starts a thread that compiles and owns the supplied scene.
    ///
    /// # Errors
    ///
    /// Returns a system error if the thread cannot be started.
    pub fn spawn(scene: Scene) -> std::io::Result<Self> {
        Self::start(
            Some(scene),
            #[cfg(test)]
            None,
        )
    }

    /// Starts a worker that waits for a prepared scene.
    ///
    /// # Errors
    ///
    /// Returns a system error if the thread cannot be started.
    pub fn spawn_empty() -> std::io::Result<Self> {
        Self::start(
            None,
            #[cfg(test)]
            None,
        )
    }

    fn start(
        scene: Option<Scene>,
        #[cfg(test)] probe: Option<tests::PassProbe>,
    ) -> std::io::Result<Self> {
        let (updates, _) = watch::channel(None);
        let mailbox = Arc::new(Mailbox {
            commands: Mutex::default(),
            ready: Condvar::new(),
            generation: Arc::new(AtomicU64::new(0)),
            updates,
            #[cfg(test)]
            probe,
        });
        let worker_mailbox = Arc::clone(&mailbox);
        let thread = thread::Builder::new()
            .name("physalis-render".into())
            .spawn(move || run(scene, &worker_mailbox))?;
        Ok(Self {
            mailbox,
            thread: Some(thread),
        })
    }

    /// Replaces any queued request and cancels any in-flight pass.
    ///
    /// Returns the new generation. Consumers should drop older messages already
    /// delivered before this call. New requests preserve the pause setting.
    pub fn request(&self, camera: Camera, config: RenderConfig) -> u64 {
        let mut commands = self.mailbox.commands.lock().unwrap();
        self.enqueue(&mut commands, camera, config)
    }

    /// Installs a prepared scene and starts a new generation without rebuilding its BSDFs.
    ///
    /// Later camera or configuration requests retain this scene even if they supersede
    /// this request before the worker receives it.
    pub fn request_scene(
        &self,
        scene: Arc<CompiledScene>,
        camera: Camera,
        config: RenderConfig,
    ) -> u64 {
        let mut commands = self.mailbox.commands.lock().unwrap();
        commands.scene = Some(scene);
        self.enqueue(&mut commands, camera, config)
    }

    fn enqueue(&self, commands: &mut Commands, camera: Camera, config: RenderConfig) -> u64 {
        let generation = self.mailbox.generation.fetch_add(1, Ordering::Relaxed) + 1;
        commands.cancel.store(true, Ordering::Relaxed);
        commands.cancel = Arc::default();
        commands.latest = Some(Request {
            generation,
            camera,
            config,
            scene: commands.scene.clone(),
        });
        self.mailbox.updates.send_replace(None);
        self.mailbox.ready.notify_one();
        generation
    }

    /// Pauses at the next tile boundary or resumes the current accumulation.
    pub fn set_paused(&self, paused: bool) {
        let mut commands = self.mailbox.commands.lock().unwrap();
        if commands.paused != paused {
            commands.paused = paused;
            if paused {
                commands.cancel.store(true, Ordering::Relaxed);
            } else {
                // A thread still returning from a cancelled pass keeps its old flag.
                commands.cancel = Arc::default();
                self.mailbox.ready.notify_one();
            }
        }
    }

    /// Receives updates through a one-slot channel that retains only the latest value.
    pub fn updates(&self) -> RenderUpdates {
        let mut receiver = self.mailbox.updates.subscribe();
        receiver.mark_changed();
        RenderUpdates(receiver)
    }

    /// Streams the latest render updates into Iced.
    pub fn subscription(&self) -> Subscription<RenderUpdate> {
        Subscription::run_with(
            Feed(self.updates(), Arc::clone(&self.mailbox.generation)),
            frame_stream,
        )
    }
}

impl Drop for RenderWorker {
    fn drop(&mut self) {
        {
            let mut commands = self.mailbox.commands.lock().unwrap();
            commands.shutdown = true;
            commands.cancel.store(true, Ordering::Relaxed);
            self.mailbox.ready.notify_one();
        }
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

/// Receiver for the latest update from a render worker.
#[derive(Clone)]
pub struct RenderUpdates(watch::Receiver<Option<RenderUpdate>>);

impl RenderUpdates {
    /// Waits for an update, or returns `None` when the worker has shut down.
    pub async fn next(&mut self) -> Option<RenderUpdate> {
        while self.0.changed().await.is_ok() {
            if let Some(update) = self.0.borrow_and_update().clone() {
                return Some(update);
            }
        }
        None
    }
}

struct Feed(RenderUpdates, Arc<AtomicU64>);

impl Hash for Feed {
    fn hash<H: Hasher>(&self, state: &mut H) {
        Arc::as_ptr(&self.1).hash(state);
    }
}

fn frame_stream(feed: &Feed) -> impl Stream<Item = RenderUpdate> + use<> {
    stream::unfold(feed.0.clone(), |mut receiver| async move {
        receiver.next().await.map(|update| (update, receiver))
    })
}

impl Mailbox {
    fn next_pass(&self, generation: u64, finished: bool) -> Option<(Request, Arc<AtomicBool>)> {
        let mut commands = self.commands.lock().unwrap();
        loop {
            if commands.shutdown {
                return None;
            }
            if !commands.paused
                && let Some(request) = &commands.latest
                && (request.generation != generation || !finished)
            {
                return Some((request.clone(), Arc::clone(&commands.cancel)));
            }
            commands = self.ready.wait(commands).unwrap();
        }
    }

    fn publish(&self, generation: u64, update: RenderUpdate) {
        // Serialize publication with command replacement and channel invalidation.
        let commands = self.commands.lock().unwrap();
        if !commands.shutdown && self.generation.load(Ordering::Relaxed) == generation {
            self.updates.send_replace(Some(update));
        }
    }
}

struct Buffers {
    accum: ProgressiveFramebuffer,
    rgba: Vec<f32>,
}

fn prepare(
    scene: &mut CompiledScene,
    buffers: &mut Option<Buffers>,
    request: &Request,
) -> Result<(), RenderError> {
    let RenderConfig {
        width, height, spp, ..
    } = request.config;
    if spp == 0 {
        return Err(RenderError::Invalid("samples per pixel must be positive"));
    }
    scene.set_camera(request.camera)?;
    if let Some(buffers) = buffers
        && (buffers.accum.width(), buffers.accum.height()) == (width, height)
    {
        buffers.accum.clear();
        return Ok(());
    }

    let accum = ProgressiveFramebuffer::new(width, height)?;
    let len = (width as usize)
        .checked_mul(height as usize)
        .and_then(|pixels| pixels.checked_mul(4))
        .ok_or(RenderError::Invalid("RGBA buffer size overflowed"))?;
    let mut rgba = Vec::new();
    rgba.try_reserve_exact(len)
        .map_err(|_| RenderError::Invalid("unable to allocate HDR staging buffer"))?;
    rgba.resize(len, 0.0);
    *buffers = Some(Buffers { accum, rgba });
    Ok(())
}

fn run(scene: Option<Scene>, mailbox: &Mailbox) {
    let mut scene = scene
        .map(CompiledScene::new)
        .unwrap_or(Err(RenderError::Invalid("no scene has been prepared")))
        .map_err(Arc::new);
    let mut active_scene = None;
    let mut buffers = None;
    let mut generation = 0;
    let mut version = 0;
    let mut spp = 0_u32;
    let mut batch = 1;
    let mut finished = true;

    while let Some((request, cancel)) = mailbox.next_pass(generation, finished) {
        let new_request = generation != request.generation;
        if new_request {
            generation = request.generation;
            spp = 0;
            batch = 1;
            finished = false;
        }
        if let Some(replacement) = &request.scene
            && active_scene
                .as_ref()
                .is_none_or(|active| !Arc::ptr_eq(active, replacement))
        {
            scene = Ok((**replacement).clone());
            active_scene = Some(Arc::clone(replacement));
        }
        let result = (|| {
            let scene = scene.as_mut().map_err(|error| Arc::clone(error))?;
            if new_request {
                prepare(scene, &mut buffers, &request)?;
                mailbox.publish(generation, RenderUpdate::Started(generation));
            }
            let Buffers { accum, rgba } = buffers.as_mut().expect("prepared render buffers");
            let config = &request.config;
            let end = spp.saturating_add(batch).min(config.spp);
            let started = Instant::now();
            let pass = || {
                render_tile_samples_with_cancel_check(
                    scene,
                    config,
                    [0..config.width, 0..config.height],
                    spp..end,
                    accum,
                    || {
                        #[cfg(test)]
                        if let Some(probe) = &mailbox.probe {
                            probe.before_cancel_check(generation);
                        }
                        cancel.load(Ordering::Relaxed)
                    },
                )
            };
            #[cfg(not(test))]
            let completed = {
                let mut pass = pass;
                pass()?
            };
            #[cfg(test)]
            let completed = if let Some(probe) = &mailbox.probe {
                probe.pool.install(pass)?
            } else {
                let mut pass = pass;
                pass()?
            };
            if !completed {
                #[cfg(test)]
                if let Some(probe) = &mailbox.probe {
                    probe.cancelled.send(generation).unwrap();
                }
                return Ok(());
            }
            let seconds = started.elapsed().as_secs_f64().max(f64::EPSILON);
            let samples_per_second =
                f64::from(config.width) * f64::from(config.height) * f64::from(end - spp) / seconds;
            let timed_batch = (0.15 * f64::from(end - spp) / seconds) as u32;
            spp = end;
            batch = timed_batch.clamp(1, spp.min(16));
            finished = spp == config.spp;

            if mailbox.generation.load(Ordering::Relaxed) == generation {
                accum.resolve_rgba32f_into(rgba)?;
                version += 1;
                mailbox.publish(
                    generation,
                    RenderUpdate::Frame(Arc::new(FrameSnapshot {
                        generation,
                        version,
                        width: config.width,
                        height: config.height,
                        spp,
                        samples_per_second,
                        rgba: rgba.clone(),
                    })),
                );
            }
            Ok::<(), Arc<RenderError>>(())
        })();

        if let Err(error) = result {
            finished = true;
            mailbox.publish(generation, RenderUpdate::Failed { generation, error });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;
    use std::sync::mpsc::{self, Receiver, Sender};
    use std::time::Duration;

    use physalis_render::render;
    use physalis_scene::presets;

    const TIMEOUT: Duration = Duration::from_secs(5);

    pub(super) struct PassProbe {
        pub(super) pool: rayon::ThreadPool,
        pub(super) cancelled: Sender<u64>,
        checks: AtomicUsize,
        tile_finished: Sender<()>,
        continue_pass: Mutex<Receiver<()>>,
    }

    impl PassProbe {
        pub(super) fn before_cancel_check(&self, generation: u64) {
            if generation == 1 && self.checks.fetch_add(1, Ordering::Relaxed) == 1 {
                // The pool has one thread, so the second tile can only reach
                // this checkpoint after the first tile has finished tracing.
                self.tile_finished.send(()).unwrap();
                self.continue_pass
                    .lock()
                    .unwrap()
                    .recv_timeout(TIMEOUT)
                    .expect("test releases the second tile");
            }
        }
    }

    #[test]
    fn superseding_an_active_generation_cancels_the_pass_and_delivers_only_the_replacement() {
        let config = RenderConfig {
            width: 35,
            height: 19,
            spp: 1,
            seed: 19,
            ..RenderConfig::default()
        };
        let mut scene = presets::scene(
            presets::Preset::MaterialBall,
            config.width as f32 / config.height as f32,
        )
        .unwrap();
        let (tile_finished, finished_tile) = mpsc::channel();
        let (continue_pass, release_tile) = mpsc::channel();
        let (cancelled, cancelled_pass) = mpsc::channel();
        let worker = RenderWorker::start(
            Some(scene.clone()),
            Some(PassProbe {
                pool: rayon::ThreadPoolBuilder::new()
                    .num_threads(1)
                    .build()
                    .unwrap(),
                checks: AtomicUsize::new(0),
                tile_finished,
                continue_pass: Mutex::new(release_tile),
                cancelled,
            }),
        )
        .unwrap();
        let mut updates = worker.updates();
        let first = worker.request(scene.camera, config);
        finished_tile
            .recv_timeout(TIMEOUT)
            .expect("first tile finished");

        scene.camera.position += physalis_math::Vec3::X;
        let replacement = RenderConfig { seed: 73, ..config };
        let next = worker.request(scene.camera, replacement);
        assert!(next > first);
        continue_pass.send(()).unwrap();
        assert_eq!(cancelled_pass.recv_timeout(TIMEOUT).unwrap(), first);

        let frame = tokio::runtime::Builder::new_current_thread()
            .enable_time()
            .build()
            .unwrap()
            .block_on(async {
                tokio::time::timeout(TIMEOUT, async {
                    loop {
                        match updates.next().await.unwrap() {
                            RenderUpdate::Started(generation) => assert_eq!(generation, next),
                            RenderUpdate::Frame(frame) => break frame,
                            RenderUpdate::Failed { error, .. } => panic!("render failed: {error}"),
                        }
                    }
                })
                .await
                .expect("replacement render completes")
            });
        assert_eq!((frame.generation, frame.version, frame.spp), (next, 1, 1));
        let reference = render(&CompiledScene::new(scene).unwrap(), &replacement).unwrap();
        assert_eq!(frame.rgba.len(), reference.pixels.len() * 4);
        for (actual, expected) in frame.rgba.as_chunks::<4>().0.iter().zip(reference.pixels) {
            let [r, g, b] = expected.to_array();
            for (&channel, expected) in actual.iter().zip([r, g, b, 1.0]) {
                assert_eq!(channel.to_bits(), expected.to_bits());
            }
        }
    }
}
