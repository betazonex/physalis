use physalis_render::RenderConfig;
use serde::{Deserialize, Serialize};

use crate::render_canvas::EXPOSURE_RANGE;

pub(crate) const MAX_DIMENSION: u32 = 2048;
pub(crate) const MAX_SPP: u32 = 65_536;
pub(crate) const MAX_BOUNCES: u32 = 128;
pub(crate) const MAX_VOLUME_SCATTERS: u32 = 65_536;

/// Optional desktop settings stored beside the native scene fields.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub(crate) struct Settings {
    pub(crate) config: RenderConfig,
    pub(crate) multiscatter: bool,
    pub(crate) exposure: f32,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            config: RenderConfig {
                width: 480,
                height: 320,
                ..RenderConfig::default()
            },
            multiscatter: true,
            exposure: 0.0,
        }
    }
}

impl Settings {
    pub(crate) fn validate(self) -> Result<(), &'static str> {
        let config = self.config;
        if !(1..=MAX_DIMENSION).contains(&config.width)
            || !(1..=MAX_DIMENSION).contains(&config.height)
            || !(1..=MAX_SPP).contains(&config.spp)
            || config.max_bounces > MAX_BOUNCES
            || config.max_volume_scatters > MAX_VOLUME_SCATTERS
        {
            return Err("render dimensions, samples, bounces, or volume scatters are out of range");
        }
        if !EXPOSURE_RANGE.contains(&self.exposure) {
            return Err("exposure is out of range");
        }
        if config
            .firefly_clamp
            .is_some_and(|value| !value.is_finite() || value <= 0.0)
        {
            return Err("firefly clamp must be finite and positive");
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum Number {
    Width,
    Height,
    Samples,
    Bounces,
    VolumeScatters,
    Seed,
}

impl Number {
    pub(crate) const ALL: [Self; 6] = [
        Self::Width,
        Self::Height,
        Self::Samples,
        Self::Bounces,
        Self::VolumeScatters,
        Self::Seed,
    ];

    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::Width => "Width",
            Self::Height => "Height",
            Self::Samples => "Target SPP",
            Self::Bounces => "Max bounces",
            Self::VolumeScatters => "Max volume scatters",
            Self::Seed => "Seed",
        }
    }

    fn value(self, config: RenderConfig) -> u64 {
        match self {
            Self::Width => config.width.into(),
            Self::Height => config.height.into(),
            Self::Samples => config.spp.into(),
            Self::Bounces => config.max_bounces.into(),
            Self::VolumeScatters => config.max_volume_scatters.into(),
            Self::Seed => config.seed,
        }
    }

    fn write(self, config: &mut RenderConfig, value: u64) {
        match self {
            Self::Width => config.width = value.clamp(1, MAX_DIMENSION.into()) as u32,
            Self::Height => config.height = value.clamp(1, MAX_DIMENSION.into()) as u32,
            Self::Samples => config.spp = value.clamp(1, MAX_SPP.into()) as u32,
            Self::Bounces => config.max_bounces = value.min(MAX_BOUNCES.into()) as u32,
            Self::VolumeScatters => {
                config.max_volume_scatters = value.min(MAX_VOLUME_SCATTERS.into()) as u32
            }
            Self::Seed => config.seed = value,
        }
    }
}

#[derive(Default)]
pub(crate) struct NumberInputs([Option<String>; 6]);

impl NumberInputs {
    pub(crate) fn edit(&mut self, number: Number, text: String) {
        self.0[number as usize] = Some(text);
    }

    pub(crate) fn value(&self, number: Number, config: RenderConfig) -> String {
        self.0[number as usize]
            .clone()
            .unwrap_or_else(|| number.value(config).to_string())
    }

    pub(crate) fn apply(&mut self, mut config: RenderConfig) -> Result<RenderConfig, String> {
        for (number, text) in Number::ALL.into_iter().zip(&self.0) {
            if let Some(text) = text {
                let value = text.trim().parse().map_err(|_| {
                    format!(
                        "{} needs a whole number of zero or greater.",
                        number.label()
                    )
                })?;
                number.write(&mut config, value);
            }
        }
        *self = Self::default();
        Ok(config)
    }
}
