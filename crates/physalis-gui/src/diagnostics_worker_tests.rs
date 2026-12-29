use std::sync::mpsc;
use std::time::Duration;

use physalis_bsdf::{BsdfOptions, diagnostics::white_furnace};
use physalis_scene::presets::Preset;

use super::*;
use crate::diagnostics_plots::furnace_verdict;

const TIMEOUT: Duration = Duration::from_secs(10);

pub(crate) fn next(
    receiver: &mut watch::Receiver<Option<DiagnosticsUpdate>>,
    generation: u64,
    stage: Stage,
) -> DiagnosticsUpdate {
    tokio::runtime::Builder::new_current_thread()
        .enable_time()
        .build()
        .unwrap()
        .block_on(async {
            tokio::time::timeout(TIMEOUT, async {
                loop {
                    receiver.changed().await.unwrap();
                    if let Some(update) = receiver.borrow_and_update().clone() {
                        assert_eq!(update.generation, generation, "received stale diagnostics");
                        if update
                            .furnace
                            .as_ref()
                            .is_some_and(|data| data.stage == stage)
                        {
                            return update;
                        }
                    }
                }
            })
            .await
            .expect("diagnostics stage timed out")
        })
}

#[test]
fn stages_share_the_compiled_bsdf_and_cancel_a_superseded_refinement() {
    let params = Preset::FurnaceConductor.material();
    let full = Arc::new(OpenPbrBsdf::new(&params).unwrap());
    let single = Arc::new(
        OpenPbrBsdf::new_with_options(
            &params,
            BsdfOptions {
                multiscatter: false,
            },
        )
        .unwrap(),
    );
    let (entered, checkpoint) = mpsc::channel();
    let (resume_tx, resume_rx) = mpsc::channel();
    let mut refined_checks = 0;
    let worker = DiagnosticsWorker::start(move |generation, stage, bsdf| {
        if generation == 1 && stage == Stage::Refined {
            refined_checks += 1;
            if refined_checks == 33 {
                entered.send(Arc::clone(bsdf)).unwrap();
                resume_rx
                    .recv_timeout(TIMEOUT)
                    .expect("test releases the refinement");
            }
            assert!(refined_checks <= 33, "superseded sampling continued");
        }
    })
    .unwrap();
    let mut updates = worker.updates();
    let first = worker.request(Some(Arc::clone(&full)), 31.0);
    assert!(Arc::ptr_eq(
        &checkpoint.recv_timeout(TIMEOUT).unwrap(),
        &full
    ));
    let preview = next(&mut updates, first, Stage::Preview);
    let preview = preview.furnace.unwrap();
    assert_eq!(preview.sweep.report.samples[0].sample_count, PREVIEW_SPP);

    let middle = worker.request(Some(Arc::clone(&full)), 90.0);
    let latest = worker.request(Some(Arc::clone(&single)), 120.0);
    assert!(first < middle && middle < latest);
    resume_tx.send(()).unwrap();
    let update = next(&mut updates, latest, Stage::Refined);
    assert_eq!(update.polar.theta_degrees, 120.0);
    assert!(update.polar.slice.as_ref().unwrap().incident.z < 0.0);
    let refined = update.furnace.unwrap();

    let angles = FURNACE_ANGLES_DEGREES.map(f32::to_radians);
    let reference = white_furnace(&single, &angles, FURNACE_SPP, FURNACE_SEED).unwrap();
    assert_eq!(refined.sweep.report, reference);
    assert_eq!(
        refined.sweep.report.max_excess.to_bits(),
        reference.max_excess.to_bits()
    );
    assert_eq!(
        furnace_verdict(&refined),
        f64::from(reference.max_excess) <= 0.01_f64
    );
    let angle_only = worker.request(Some(single), 90.0);
    let update = next(&mut updates, angle_only, Stage::Refined);
    assert!(update.polar.slice.is_none());
    assert!(Arc::ptr_eq(&refined, &update.furnace.unwrap()));
    drop(worker);
    assert!(updates.has_changed().is_err());
}

#[test]
fn refined_default_material_is_identical_to_cli_sweep() {
    let bsdf = Arc::new(OpenPbrBsdf::new(&Preset::FurnaceGlass.material()).unwrap());
    let worker = DiagnosticsWorker::spawn().unwrap();
    let mut updates = worker.updates();
    let generation = worker.request(Some(Arc::clone(&bsdf)), 42.0);
    let refined = next(&mut updates, generation, Stage::Refined)
        .furnace
        .unwrap();
    let angles = [0.0_f32, 30.0, 60.0, 80.0, 100.0, 120.0, 150.0, 180.0].map(f32::to_radians);
    let cli = white_furnace(&bsdf, &angles, 8192, 0).unwrap();
    assert_eq!(refined.sweep.report, cli);
    assert_eq!(
        furnace_verdict(&refined),
        f64::from(cli.max_excess) <= 0.01_f64
    );
}
