use std::hash::{Hash, Hasher};
use std::io;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, Weak};
use std::thread::{self, JoinHandle};

use iced::Subscription;
use iced::futures::{Stream, stream};
use physalis_bsdf::OpenPbrBsdf;
use physalis_bsdf::diagnostics::{
    DeltaEvent, FURNACE_ANGLES_DEGREES, FURNACE_SEED, FURNACE_SPP, FurnaceSweep, LobeSlice,
    adaptive_lobe_cross_section, delta_events, white_furnace_with_cancel_check,
};
use tokio::sync::watch;

pub(crate) const PREVIEW_SPP: u32 = 256;
pub(crate) const TOLERANCE: f32 = 0.01;
const POLAR_SAMPLES: u32 = 720;

#[derive(Debug)]
pub(crate) struct PolarData {
    pub(crate) theta_degrees: f32,
    pub(crate) slice: Option<LobeSlice>,
    pub(crate) events: Vec<DeltaEvent>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Stage {
    Preview,
    Refined,
}

#[derive(Debug)]
pub(crate) struct FurnaceData {
    pub(crate) stage: Stage,
    pub(crate) sweep: FurnaceSweep,
}

#[derive(Debug, Clone)]
pub(crate) struct DiagnosticsUpdate {
    pub(crate) generation: u64,
    pub(crate) polar: Arc<PolarData>,
    pub(crate) furnace: Option<Arc<FurnaceData>>,
}

struct Request {
    generation: u64,
    bsdf: Arc<OpenPbrBsdf>,
    theta_degrees: f32,
}

#[derive(Default)]
struct Commands {
    pending: Option<Request>,
    shutdown: bool,
}

struct Mailbox {
    generation: AtomicU64,
    commands: Mutex<Commands>,
    ready: Condvar,
    updates: watch::Sender<Option<DiagnosticsUpdate>>,
}

pub(crate) struct DiagnosticsWorker {
    mailbox: Arc<Mailbox>,
    thread: Option<JoinHandle<()>>,
}

impl DiagnosticsWorker {
    pub(crate) fn spawn() -> io::Result<Self> {
        Self::start(|_, _, _| {})
    }

    fn start(
        checkpoint: impl FnMut(u64, Stage, &Arc<OpenPbrBsdf>) + Send + 'static,
    ) -> io::Result<Self> {
        let mailbox = Arc::new(Mailbox {
            generation: AtomicU64::new(0),
            commands: Mutex::default(),
            ready: Condvar::new(),
            updates: watch::Sender::new(None),
        });
        let worker_mailbox = Arc::clone(&mailbox);
        let thread = thread::Builder::new()
            .name("physalis-diagnostics".into())
            .spawn(move || run(&worker_mailbox, checkpoint))?;
        Ok(Self {
            mailbox,
            thread: Some(thread),
        })
    }

    pub(crate) fn request(&self, bsdf: Option<Arc<OpenPbrBsdf>>, theta_degrees: f32) -> u64 {
        let mut commands = self.mailbox.commands.lock().unwrap();
        let generation = self.mailbox.advance();
        commands.pending = bsdf.map(|bsdf| Request {
            generation,
            bsdf,
            theta_degrees,
        });
        self.mailbox.updates.send_replace(None);
        self.mailbox.ready.notify_one();
        generation
    }

    pub(crate) fn subscription(&self) -> Subscription<DiagnosticsUpdate> {
        Subscription::run_with(
            Feed(self.updates(), Arc::downgrade(&self.mailbox)),
            update_stream,
        )
    }

    pub(crate) fn updates(&self) -> watch::Receiver<Option<DiagnosticsUpdate>> {
        let mut receiver = self.mailbox.updates.subscribe();
        receiver.mark_changed();
        receiver
    }
}

impl Drop for DiagnosticsWorker {
    fn drop(&mut self) {
        {
            let mut commands = self.mailbox.commands.lock().unwrap();
            commands.shutdown = true;
            self.mailbox.advance();
            self.mailbox.ready.notify_one();
        }
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

// Keep subscription identity stable across renders without keeping the sender alive.
struct Feed(watch::Receiver<Option<DiagnosticsUpdate>>, Weak<Mailbox>);

impl Hash for Feed {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.1.as_ptr().hash(state);
    }
}

#[cfg(test)]
#[path = "diagnostics_worker_tests.rs"]
pub(crate) mod tests;

fn update_stream(feed: &Feed) -> impl Stream<Item = DiagnosticsUpdate> + use<> {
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

impl Mailbox {
    fn advance(&self) -> u64 {
        self.generation.fetch_add(1, Ordering::Relaxed) + 1
    }

    fn superseded(&self, generation: u64) -> bool {
        generation != self.generation.load(Ordering::Relaxed)
    }

    fn next(&self) -> Option<Request> {
        let mut commands = self.commands.lock().unwrap();
        loop {
            if commands.shutdown {
                return None;
            }
            if let Some(request) = commands.pending.take() {
                return Some(request);
            }
            commands = self.ready.wait(commands).unwrap();
        }
    }

    fn publish(&self, update: DiagnosticsUpdate) {
        // Serialize publication with replacement and invalidation of the latest update.
        let commands = self.commands.lock().unwrap();
        if !commands.shutdown && !self.superseded(update.generation) {
            self.updates.send_replace(Some(update));
        }
    }
}

fn run(mailbox: &Mailbox, mut checkpoint: impl FnMut(u64, Stage, &Arc<OpenPbrBsdf>)) {
    let angles = FURNACE_ANGLES_DEGREES.map(f32::to_radians);
    let mut refined = None::<(Weak<OpenPbrBsdf>, Arc<FurnaceData>)>;
    while let Some(request) = mailbox.next() {
        let Request {
            generation,
            bsdf,
            theta_degrees,
        } = request;
        let theta = theta_degrees.to_radians();
        let polar = Arc::new(PolarData {
            theta_degrees,
            slice: adaptive_lobe_cross_section(&bsdf, theta, POLAR_SAMPLES),
            events: delta_events(&bsdf, theta),
        });
        let publish = |furnace| {
            mailbox.publish(DiagnosticsUpdate {
                generation,
                polar: Arc::clone(&polar),
                furnace,
            })
        };
        if let Some((compiled, data)) = &refined
            && compiled.as_ptr() == Arc::as_ptr(&bsdf)
        {
            publish(Some(Arc::clone(data)));
            continue;
        }

        publish(None);
        for (stage, spp) in [(Stage::Preview, PREVIEW_SPP), (Stage::Refined, FURNACE_SPP)] {
            let Some(sweep) =
                white_furnace_with_cancel_check(&bsdf, &angles, spp, FURNACE_SEED, || {
                    checkpoint(generation, stage, &bsdf);
                    mailbox.superseded(generation)
                })
            else {
                break;
            };
            let data = Arc::new(FurnaceData { stage, sweep });
            if stage == Stage::Refined {
                refined = Some((Arc::downgrade(&bsdf), Arc::clone(&data)));
            }
            publish(Some(data));
        }
    }
}
