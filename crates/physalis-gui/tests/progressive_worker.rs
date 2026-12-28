//! Headless checks for the render thread and its latest-frame feed.

use std::sync::Arc;
use std::time::{Duration, Instant};

use physalis_gui::render_worker::{FrameSnapshot, RenderUpdate, RenderUpdates, RenderWorker};
use physalis_render::{CompiledScene, RenderConfig, render};
use physalis_scene::{Camera, Scene, presets};
use tokio::runtime::{Builder, Runtime};
use tokio::time::timeout;

fn runtime() -> Runtime {
    Builder::new_current_thread().enable_time().build().unwrap()
}

fn preview(config: RenderConfig) -> Scene {
    presets::scene(
        presets::Preset::MaterialBall,
        config.width as f32 / config.height as f32,
    )
    .unwrap()
}

async fn final_frame(
    updates: &mut RenderUpdates,
    generation: u64,
    target_spp: u32,
) -> Arc<FrameSnapshot> {
    let mut previous = None;
    loop {
        match updates.next().await.expect("worker still running") {
            RenderUpdate::Started(started) => assert_eq!(started, generation),
            RenderUpdate::Frame(frame) => {
                assert_eq!(
                    frame.generation, generation,
                    "stale frame reached the receiver"
                );
                if let Some((version, spp)) = previous {
                    assert!(frame.version > version && frame.spp > spp);
                }
                assert!(frame.samples_per_second.is_finite() && frame.samples_per_second > 0.0);
                assert!(frame.spp <= target_spp);
                if frame.spp == target_spp {
                    return frame;
                }
                previous = Some((frame.version, frame.spp));
            }
            RenderUpdate::Failed { error, .. } => panic!("render failed: {error}"),
        }
    }
}

fn assert_bitwise_frame(frame: &FrameSnapshot, scene: Scene, config: RenderConfig) {
    let reference = render(&CompiledScene::new(scene).unwrap(), &config).unwrap();
    assert_eq!(
        (frame.width, frame.height),
        (reference.width, reference.height)
    );
    assert_eq!(frame.rgba.len(), reference.pixels.len() * 4);
    for (index, (actual, expected)) in frame
        .rgba
        .as_chunks::<4>()
        .0
        .iter()
        .zip(reference.pixels)
        .enumerate()
    {
        let [red, green, blue] = expected.to_array();
        for (&actual, expected) in actual.iter().zip([red, green, blue, 1.0]) {
            assert_eq!(actual.to_bits(), expected.to_bits(), "pixel {index}");
        }
    }
}

#[test]
fn progressive_output_is_bitwise_identical_to_one_shot_render() {
    let config = RenderConfig {
        width: 35,
        height: 23,
        spp: 13,
        seed: 42,
        ..RenderConfig::default()
    };
    let scene = preview(config);
    let worker = RenderWorker::spawn(scene.clone()).unwrap();
    let mut updates = worker.updates();
    let generation = worker.request(scene.camera, config);
    let frame = runtime().block_on(async {
        timeout(
            Duration::from_secs(10),
            final_frame(&mut updates, generation, config.spp),
        )
        .await
        .expect("progressive render completes")
    });
    assert_bitwise_frame(&frame, scene, config);
}

#[test]
fn dropping_a_worker_with_a_live_receiver_stops_promptly() {
    let config = RenderConfig {
        width: 1920,
        height: 1080,
        spp: 256,
        ..RenderConfig::default()
    };
    let scene = preview(config);
    let worker = RenderWorker::spawn(scene.clone()).unwrap();
    let mut updates = worker.updates();
    let generation = worker.request(scene.camera, config);
    runtime().block_on(async {
        let update = timeout(Duration::from_secs(10), updates.next())
            .await
            .unwrap();
        assert!(matches!(update, Some(RenderUpdate::Started(started)) if started == generation));
    });
    let start = Instant::now();
    drop(worker);
    assert!(start.elapsed() < Duration::from_secs(5));
}

#[test]
fn paused_requests_coalesce_and_resume_runs_the_latest_request() {
    let config = RenderConfig {
        width: 19,
        height: 11,
        spp: 5,
        seed: 11,
        ..RenderConfig::default()
    };
    let scene = preview(config);
    let worker = RenderWorker::spawn(scene.clone()).unwrap();
    let mut updates = worker.updates();
    worker.set_paused(true);
    let discarded = worker.request(
        Camera::default(),
        RenderConfig {
            seed: 111,
            ..config
        },
    );
    let latest = worker.request(scene.camera, config);
    assert!(latest > discarded);
    let frame = runtime().block_on(async {
        assert!(
            timeout(Duration::from_millis(30), updates.next())
                .await
                .is_err()
        );
        worker.set_paused(false);
        timeout(
            Duration::from_secs(10),
            final_frame(&mut updates, latest, config.spp),
        )
        .await
        .unwrap()
    });
    assert_bitwise_frame(&frame, scene, config);
}
