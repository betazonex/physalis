use std::fmt;
use std::ops::RangeInclusive;
use std::sync::Arc;

use physalis_bsdf::{BsdfOptions, OpenPbrParams};
use physalis_render::{CompiledScene, RenderError};
use physalis_scene::Scene;

#[derive(Debug, Clone, Copy)]
pub(crate) enum Parameter {
    BaseWeight,
    BaseColor(usize),
    DiffuseRoughness,
    Metalness,
    SpecularWeight,
    SpecularColor(usize),
    SpecularRoughness,
    Ior,
    SpecularAnisotropy,
    TransmissionWeight,
    TransmissionColor(usize),
}

impl Parameter {
    pub(crate) fn range(self) -> RangeInclusive<f32> {
        if matches!(self, Self::Ior) {
            0.01..=4.0
        } else if matches!(self, Self::SpecularWeight) {
            0.0..=2.0
        } else {
            0.0..=1.0
        }
    }

    pub(crate) fn value(self, params: &OpenPbrParams) -> f32 {
        *self.field(&mut params.clone())
    }

    pub(crate) fn set(self, params: &mut OpenPbrParams, value: f32) {
        let field = self.field(params);
        if value.is_finite() {
            let range = self.range();
            *field = value.clamp(*range.start(), *range.end());
        }
    }

    fn field(self, params: &mut OpenPbrParams) -> &mut f32 {
        match self {
            Self::BaseWeight => &mut params.base_weight,
            Self::BaseColor(channel) => &mut params.base_color[channel],
            Self::DiffuseRoughness => &mut params.base_diffuse_roughness,
            Self::Metalness => &mut params.base_metalness,
            Self::SpecularWeight => &mut params.specular_weight,
            Self::SpecularColor(channel) => &mut params.specular_color[channel],
            Self::SpecularRoughness => &mut params.specular_roughness,
            Self::Ior => &mut params.specular_ior,
            Self::SpecularAnisotropy => &mut params.specular_roughness_anisotropy,
            Self::TransmissionWeight => &mut params.transmission_weight,
            Self::TransmissionColor(channel) => &mut params.transmission_color[channel],
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum QuickPreset {
    Matte,
    Plastic,
    Gold,
    RoughMetal,
    ClearGlass,
    FrostedGlass,
}

impl QuickPreset {
    pub(crate) const ALL: [Self; 6] = [
        Self::Matte,
        Self::Plastic,
        Self::Gold,
        Self::RoughMetal,
        Self::ClearGlass,
        Self::FrostedGlass,
    ];

    pub(crate) fn params(self) -> OpenPbrParams {
        let mut params = OpenPbrParams::default();
        match self {
            Self::Matte => {
                params.base_diffuse_roughness = 0.55;
                params.specular_weight = 0.0;
            }
            Self::Plastic => {
                params.base_color = [0.07, 0.27, 0.55];
                params.specular_roughness = 0.22;
            }
            Self::Gold => {
                params.base_color = [1.0, 0.71, 0.29];
                params.base_metalness = 1.0;
                params.specular_roughness = 0.08;
            }
            Self::RoughMetal => {
                params.base_color = [0.65, 0.68, 0.72];
                params.base_metalness = 1.0;
                params.specular_roughness = 0.48;
            }
            Self::ClearGlass | Self::FrostedGlass => {
                params.base_color = [1.0; 3];
                params.transmission_weight = 1.0;
                params.specular_roughness = if self == Self::ClearGlass { 0.0 } else { 0.35 };
            }
        }
        params
    }
}

impl fmt::Display for QuickPreset {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Matte => "Matte Diffuse",
            Self::Plastic => "Dielectric Plastic",
            Self::Gold => "Polished Gold",
            Self::RoughMetal => "Rough Metal",
            Self::ClearGlass => "Clear Glass",
            Self::FrostedGlass => "Frosted Glass",
        })
    }
}

#[derive(Clone)]
pub(crate) struct Prepared {
    pub(crate) scene: Arc<CompiledScene>,
    params: Vec<OpenPbrParams>,
    multiscatter: bool,
}

impl Prepared {
    pub(crate) fn compile(
        source: &Scene,
        params: Vec<OpenPbrParams>,
        multiscatter: bool,
        previous: Option<Self>,
    ) -> Result<Self, RenderError> {
        let options = BsdfOptions { multiscatter };
        let scene = if let Some(previous) = previous {
            let mut updated = (*previous.scene).clone();
            for (index, params) in params.iter().enumerate() {
                if previous.multiscatter != multiscatter || *params != previous.params[index] {
                    updated.update_material_with_options(index, params, options)?;
                }
            }
            updated
        } else {
            let mut source = source.clone();
            source.materials.clone_from(&params);
            CompiledScene::new_with_options(source, options)?
        };
        Ok(Self {
            scene: Arc::new(scene),
            params,
            multiscatter,
        })
    }
}

pub(crate) struct CompileJob {
    pub(crate) revision: u64,
    source: Arc<Scene>,
    params: Vec<OpenPbrParams>,
    multiscatter: bool,
    previous: Option<Prepared>,
}

impl CompileJob {
    pub(crate) fn run(self) -> Result<Prepared, String> {
        Prepared::compile(&self.source, self.params, self.multiscatter, self.previous)
            .map_err(|error| error.to_string())
    }
}

/// At most one edit compilation runs at a time. While it runs, edits only update
/// the desired revision. Its completion starts a job for the latest snapshot.
#[derive(Default)]
pub(crate) struct Compiler {
    revision: u64,
    running: Option<u64>,
    pub(crate) pending: bool,
    pub(crate) prepared: Option<Prepared>,
}

impl Compiler {
    pub(crate) fn invalidate(&mut self) {
        self.revision += 1;
        self.pending = true;
    }

    pub(crate) fn replace_scene(&mut self, prepared: Option<Prepared>) {
        self.invalidate();
        self.pending = prepared.is_none();
        self.prepared = prepared;
    }

    pub(crate) fn next(
        &mut self,
        source: &Arc<Scene>,
        params: &[OpenPbrParams],
        multiscatter: bool,
    ) -> Option<CompileJob> {
        if !self.pending || self.running.is_some() {
            return None;
        }
        self.running = Some(self.revision);
        Some(CompileJob {
            revision: self.revision,
            source: Arc::clone(source),
            params: params.to_vec(),
            multiscatter,
            previous: self.prepared.clone(),
        })
    }

    pub(crate) fn complete(
        &mut self,
        revision: u64,
        result: Result<Prepared, String>,
    ) -> Option<Result<(), String>> {
        if self.running != Some(revision) {
            return None;
        }
        self.running = None;
        if revision != self.revision {
            return None;
        }
        self.pending = false;
        Some(match result {
            Ok(prepared) => {
                self.prepared = Some(prepared);
                Ok(())
            }
            Err(error) => {
                self.prepared = None;
                Err(error)
            }
        })
    }
}
