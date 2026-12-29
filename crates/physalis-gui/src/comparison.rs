use std::{fmt, ops::RangeInclusive, sync::Arc};

use physalis_gui::render_worker::FrameSnapshot;

pub(crate) const WIPE_RANGE: RangeInclusive<f32> = 0.0..=1.0;
pub(crate) const GAIN_RANGE: RangeInclusive<f32> = 1.0..=16.0;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) enum ComparisonMode {
    #[default]
    Live,
    Snapshot,
    Wipe,
    Difference,
}

impl ComparisonMode {
    pub(crate) const ALL: [Self; 4] = [Self::Live, Self::Snapshot, Self::Wipe, Self::Difference];

    pub(crate) const fn shader_id(self) -> f32 {
        match self {
            Self::Live => 0.0,
            Self::Snapshot => 1.0,
            Self::Wipe => 2.0,
            Self::Difference => 3.0,
        }
    }
}

impl fmt::Display for ComparisonMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Live => "Live (B)",
            Self::Snapshot => "Snapshot (A)",
            Self::Wipe => "Split Wipe (A | B)",
            Self::Difference => "Abs Difference",
        })
    }
}

#[derive(Debug)]
pub(crate) struct Snapshot {
    pub(crate) frame: Arc<FrameSnapshot>,
    pub(crate) metadata: SnapshotMetadata,
}

#[derive(Debug)]
pub(crate) struct SnapshotMetadata {
    pub(crate) scene: String,
    pub(crate) exposure: f32,
    pub(crate) mis: bool,
    pub(crate) nee: bool,
    pub(crate) multiscatter: bool,
}

pub(crate) struct Comparison {
    snapshot: Option<Snapshot>,
    mode: ComparisonMode,
    wipe: f32,
    gain: f32,
}

impl Default for Comparison {
    fn default() -> Self {
        Self {
            snapshot: None,
            mode: ComparisonMode::Live,
            wipe: 0.5,
            gain: 1.0,
        }
    }
}

impl Comparison {
    pub(crate) fn snapshot(&self) -> Option<&Snapshot> {
        self.snapshot.as_ref()
    }

    pub(crate) fn capture(&mut self, frame: Arc<FrameSnapshot>, metadata: SnapshotMetadata) {
        // Completed frames are immutable. Holding the Arc freezes the HDR buffer.
        self.snapshot = Some(Snapshot { frame, metadata });
    }

    pub(crate) fn clear(&mut self) {
        self.snapshot = None;
        self.mode = ComparisonMode::Live;
    }

    pub(crate) fn select(&mut self, mode: ComparisonMode) {
        self.mode = if self.snapshot.is_some() {
            mode
        } else {
            ComparisonMode::Live
        };
    }

    pub(crate) fn toggle(&mut self) {
        self.select(if self.mode == ComparisonMode::Snapshot {
            ComparisonMode::Live
        } else {
            ComparisonMode::Snapshot
        });
    }

    pub(crate) fn mode(&self) -> ComparisonMode {
        self.mode
    }

    pub(crate) fn dimensions_differ(&self, live: Option<&FrameSnapshot>) -> bool {
        self.snapshot
            .as_ref()
            .zip(live)
            .is_some_and(|(a, b)| (a.frame.width, a.frame.height) != (b.width, b.height))
    }

    pub(crate) fn wipe(&self) -> f32 {
        self.wipe
    }

    pub(crate) fn set_wipe(&mut self, value: f32) {
        if !value.is_nan() {
            self.wipe = value.clamp(*WIPE_RANGE.start(), *WIPE_RANGE.end());
        }
    }

    pub(crate) fn gain(&self) -> f32 {
        self.gain
    }

    pub(crate) fn set_gain(&mut self, value: f32) {
        if !value.is_nan() {
            self.gain = value.clamp(*GAIN_RANGE.start(), *GAIN_RANGE.end());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn comparison_sliders_clamp_and_ignore_nan() {
        let mut comparison = Comparison::default();
        assert_eq!((comparison.wipe(), comparison.gain()), (0.5, 1.0));
        for (input, wipe, gain) in [
            (-2.0, 0.0, 1.0),
            (0.25, 0.25, 1.0),
            (3.5, 1.0, 3.5),
            (20.0, 1.0, 16.0),
            (f32::NEG_INFINITY, 0.0, 1.0),
            (f32::INFINITY, 1.0, 16.0),
            (f32::NAN, 1.0, 16.0),
        ] {
            comparison.set_wipe(input);
            comparison.set_gain(input);
            assert_eq!((comparison.wipe(), comparison.gain()), (wipe, gain));
        }
    }
}
