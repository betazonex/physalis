use std::{error::Error, fmt};

/// An invalid render input, scene, or image operation.
#[derive(Debug)]
pub enum RenderError {
    /// Invalid configuration, dimensions, coordinates, or pixel data.
    Invalid(&'static str),
    /// Failure compiling geometry.
    Mesh(physalis_scene::MeshError),
    /// Failure compiling a material.
    Material(physalis_bsdf::InvalidMaterial),
    /// Failure reading or writing an EXR image.
    Exr(exr::error::Error),
    /// Failure encoding a PNG preview.
    Png(image::ImageError),
}

impl fmt::Display for RenderError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(message) => formatter.write_str(message),
            Self::Mesh(error) => write!(formatter, "scene geometry: {error}"),
            Self::Material(error) => write!(formatter, "scene material: {error}"),
            Self::Exr(error) => write!(formatter, "EXR: {error}"),
            Self::Png(error) => write!(formatter, "PNG: {error}"),
        }
    }
}

impl Error for RenderError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Invalid(_) => None,
            Self::Mesh(error) => Some(error),
            Self::Material(error) => Some(error),
            Self::Exr(error) => Some(error),
            Self::Png(error) => Some(error),
        }
    }
}

macro_rules! conversion {
    ($variant:ident, $source:path) => {
        impl From<$source> for RenderError {
            fn from(error: $source) -> Self {
                Self::$variant(error)
            }
        }
    };
}

conversion!(Mesh, physalis_scene::MeshError);
conversion!(Material, physalis_bsdf::InvalidMaterial);
conversion!(Exr, exr::error::Error);
conversion!(Png, image::ImageError);
