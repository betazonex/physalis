//! End-to-end pixel trace parity between the CLI and desktop worker.

use std::process::Command;
use std::sync::Arc;
use std::time::Duration;

use physalis_gui::trace_worker::{TraceRequest, TraceWorker};
use physalis_render::{CompiledScene, RenderConfig};
use physalis_scene::presets::{Preset, scene};
use serde_json::Value;

#[test]
fn inspect_pixel_matches_gui_trace_worker_json() {
    let worker = TraceWorker::spawn().unwrap();
    let mut updates = worker.updates();
    let config = RenderConfig {
        width: 48,
        height: 32,
        spp: 256,
        seed: 43,
        max_bounces: 6,
        enable_nee: true,
        enable_mis: false,
        ..RenderConfig::default()
    };
    let scene = scene(
        Preset::MaterialBall,
        config.width as f32 / config.height as f32,
    )
    .unwrap();
    worker.request(Some(TraceRequest {
        id: 1,
        camera: scene.camera,
        scene: Arc::new(CompiledScene::new(scene).unwrap()),
        config,
        pixel: [24, 16],
        spp: 8,
    }));

    let output = Command::new(env!("CARGO_BIN_EXE_physalis-cli"))
        .args([
            "inspect-pixel",
            "--builtin",
            "material-ball",
            "--width",
            "48",
            "--height",
            "32",
            "--x",
            "24",
            "--y",
            "16",
            "--spp",
            "8",
            "--seed",
            "43",
            "--max-bounces",
            "6",
            "--no-mis",
        ])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );

    let update = tokio::runtime::Builder::new_current_thread()
        .enable_time()
        .build()
        .unwrap()
        .block_on(async {
            tokio::time::timeout(Duration::from_secs(5), updates.wait_for(Option::is_some))
                .await
                .unwrap()
                .unwrap()
                .clone()
                .unwrap()
        });
    assert_eq!(update.id, 1);
    let trace = update.result.unwrap();
    assert_eq!(trace.samples.len(), 8);
    assert!(
        trace
            .samples
            .iter()
            .flat_map(|sample| &sample.hits)
            .any(|hit| hit.nee.is_some() && hit.scatter.is_some())
    );
    let worker_json = serde_json::to_vec(trace.as_ref()).unwrap();
    assert_eq!(
        serde_json::from_slice::<Value>(&output.stdout).unwrap(),
        serde_json::from_slice::<Value>(&worker_json).unwrap()
    );
}
