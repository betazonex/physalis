use std::io::{Seek, Write};
use std::path::Path;

use exr::prelude::{
    Image, ReadChannels, ReadLayers, SpecificChannels, Vec2, WritableImage, read, write_rgb_file,
};
use image::ImageEncoder;
use physalis_math::{DVec3, Rgb};
use serde::Serialize;

use crate::RenderError;

/// Row-major linear RGB pixels with a top-left origin.
#[derive(Debug, Clone, PartialEq)]
pub struct Framebuffer {
    /// Image width in pixels.
    pub width: u32,
    /// Image height in pixels.
    pub height: u32,
    /// Linear RGB pixels, ordered left to right and then top to bottom.
    pub pixels: Vec<Rgb>,
}

/// Linear per-pixel sums and sample counts for progressive rendering.
#[derive(Debug, Clone)]
pub struct ProgressiveFramebuffer {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) pixels: Vec<AccumulatedPixel>,
}

#[derive(Debug, Default, Clone, Copy)]
pub(crate) struct AccumulatedPixel {
    pub(crate) sum: DVec3,
    pub(crate) count: u32,
    pub(crate) next_sample: u32,
}

impl AccumulatedPixel {
    pub(crate) fn resolve(self) -> Rgb {
        Rgb::from_array(
            (self.sum / f64::from(self.count.max(1)))
                .as_vec3()
                .to_array(),
        )
    }
}

impl ProgressiveFramebuffer {
    /// Creates an accumulation buffer with zero samples per pixel.
    ///
    /// # Errors
    ///
    /// Returns an error if the dimensions are invalid or allocation fails.
    pub fn new(width: u32, height: u32) -> Result<Self, RenderError> {
        let count = pixel_count(width, height)?;
        let mut pixels = Vec::new();
        pixels
            .try_reserve_exact(count)
            .map_err(|_| RenderError::Invalid("unable to allocate progressive framebuffer"))?;
        pixels.resize(count, AccumulatedPixel::default());
        Ok(Self {
            width,
            height,
            pixels,
        })
    }

    /// Returns the image width in pixels.
    #[must_use]
    pub fn width(&self) -> u32 {
        self.width
    }

    /// Returns the image height in pixels.
    #[must_use]
    pub fn height(&self) -> u32 {
        self.height
    }

    /// Drops accumulated samples and resets sample indices while retaining storage.
    pub fn clear(&mut self) {
        self.pixels.fill(AccumulatedPixel::default());
    }

    /// Resolves samples into row-major linear RGBA with alpha set to one.
    ///
    /// # Errors
    ///
    /// Returns an error unless the destination has four elements per pixel.
    pub fn resolve_rgba32f_into(&self, dst: &mut [f32]) -> Result<(), RenderError> {
        self.validate_rgba_len(dst.len())?;
        for (output, accumulated) in dst.as_chunks_mut::<4>().0.iter_mut().zip(&self.pixels) {
            let [r, g, b] = accumulated.resolve().to_array();
            *output = [r, g, b, 1.0];
        }
        Ok(())
    }

    /// Resolves samples with [preview_srgb] into row-major RGBA8 with opaque alpha.
    ///
    /// # Errors
    ///
    /// Returns an error for non-finite exposure or unless the destination has
    /// four elements per pixel.
    pub fn resolve_rgba8_into(&self, exposure_ev: f32, dst: &mut [u8]) -> Result<(), RenderError> {
        self.validate_rgba_len(dst.len())?;
        if !exposure_ev.is_finite() {
            return Err(RenderError::Invalid("preview exposure must be finite"));
        }
        for (output, accumulated) in dst.as_chunks_mut::<4>().0.iter_mut().zip(&self.pixels) {
            let [r, g, b] = preview_rgb8(accumulated.resolve(), exposure_ev);
            *output = [r, g, b, 255];
        }
        Ok(())
    }

    fn validate_rgba_len(&self, len: usize) -> Result<(), RenderError> {
        if self.pixels.len().checked_mul(4) != Some(len) {
            return Err(RenderError::Invalid(
                "RGBA buffer length does not match image dimensions",
            ));
        }
        Ok(())
    }

    /// Returns the number of samples accumulated at a pixel, if it is in bounds.
    #[must_use]
    pub fn sample_count(&self, x: u32, y: u32) -> Option<u32> {
        if x >= self.width || y >= self.height {
            return None;
        }
        Some(self.pixels[y as usize * self.width as usize + x as usize].count)
    }

    /// Averages accumulated samples into a linear image. Unsampled pixels are black.
    ///
    /// # Panics
    ///
    /// Panics if the output image cannot be allocated.
    #[must_use]
    pub fn resolve(&self) -> Framebuffer {
        self.try_resolve()
            .expect("unable to allocate resolved framebuffer")
    }

    pub(crate) fn try_resolve(&self) -> Result<Framebuffer, RenderError> {
        let mut frame = Framebuffer::empty(self.width, self.height)?;
        for (output, accumulated) in frame.pixels.iter_mut().zip(&self.pixels) {
            *output = accumulated.resolve();
        }
        Ok(frame)
    }
}

impl Framebuffer {
    /// Creates an image from linear RGB pixels.
    ///
    /// # Errors
    ///
    /// Returns an error for zero dimensions, a mismatched pixel count, or non-finite pixels.
    pub fn new(width: u32, height: u32, pixels: Vec<Rgb>) -> Result<Self, RenderError> {
        let frame = Self {
            width,
            height,
            pixels,
        };
        frame.validate()?;
        Ok(frame)
    }

    /// Returns the pixel at the given coordinate.
    pub fn pixel(&self, x: u32, y: u32) -> Option<Rgb> {
        if x >= self.width || y >= self.height {
            return None;
        }
        let index = (y as usize)
            .checked_mul(self.width as usize)?
            .checked_add(x as usize)?;
        self.pixels.get(index).copied()
    }

    pub(crate) fn empty(width: u32, height: u32) -> Result<Self, RenderError> {
        let count = pixel_count(width, height)?;
        let mut pixels = Vec::new();
        pixels
            .try_reserve_exact(count)
            .map_err(|_| RenderError::Invalid("unable to allocate framebuffer"))?;
        pixels.resize(count, Rgb::ZERO);
        Ok(Self {
            width,
            height,
            pixels,
        })
    }

    fn validate(&self) -> Result<(), RenderError> {
        if self.pixels.len() != pixel_count(self.width, self.height)? {
            return Err(RenderError::Invalid(
                "pixel count does not match image dimensions",
            ));
        }
        if !self.pixels.iter().all(|pixel| pixel.is_finite()) {
            return Err(RenderError::Invalid("image contains non-finite pixels"));
        }
        Ok(())
    }

    /// Writes lossless OpenEXR with three 32-bit linear channels named R, G, and B.
    ///
    /// # Errors
    ///
    /// Returns an error for invalid image data or failed encoding or I/O.
    pub fn write_exr(&self, path: impl AsRef<Path>) -> Result<(), RenderError> {
        self.validate()?;
        let width = self.width as usize;
        write_rgb_file(path, width, self.height as usize, |x, y| {
            let [r, g, b] = self.pixels[y * width + x].to_array();
            (r, g, b)
        })?;
        Ok(())
    }

    /// Encodes linear RGB as OpenEXR into a caller-owned seekable writer at position zero.
    ///
    /// # Errors
    ///
    /// Returns an error for invalid image data or failed encoding or I/O.
    pub fn write_exr_to(&self, mut writer: impl Write + Seek) -> Result<(), RenderError> {
        if writer.stream_position().map_err(exr::error::Error::from)? != 0 {
            return Err(RenderError::Invalid(
                "EXR writer must start at position zero",
            ));
        }
        self.validate()?;
        let width = self.width as usize;
        let channels = SpecificChannels::rgb(|Vec2(x, y): Vec2<usize>| {
            let [r, g, b] = self.pixels[y * width + x].to_array();
            (r, g, b)
        });
        Image::from_channels((width, self.height as usize), channels)
            .write()
            .to_buffered(writer)?;
        Ok(())
    }

    /// Reads the first flat RGB layer of an OpenEXR file at its largest resolution.
    ///
    /// # Errors
    ///
    /// Returns an error for failed decoding or I/O, invalid image dimensions, or non-finite pixels.
    pub fn read_exr(path: impl AsRef<Path>) -> Result<Self, RenderError> {
        let image = read()
            .no_deep_data()
            .largest_resolution_level()
            .rgb_channels(
                |size, _| {
                    let width = u32::try_from(size.width())
                        .map_err(|_| RenderError::Invalid("EXR width does not fit in u32"))?;
                    let height = u32::try_from(size.height())
                        .map_err(|_| RenderError::Invalid("EXR height does not fit in u32"))?;
                    Self::empty(width, height)
                },
                |frame: &mut Result<Self, RenderError>, position, (r, g, b): (f32, f32, f32)| {
                    if let Ok(frame) = frame {
                        frame.pixels[position.y() * frame.width as usize + position.x()] =
                            Rgb::new(r, g, b);
                    }
                },
            )
            .first_valid_layer()
            .all_attributes()
            .pedantic()
            .from_file(path)?;
        let frame = image.layer_data.channel_data.pixels?;
        frame.validate()?;
        Ok(frame)
    }

    /// Writes an 8-bit sRGB PNG preview with exposure and Reinhard tonemapping.
    ///
    /// # Errors
    ///
    /// Returns an error for invalid image data, a non-finite exposure, or failed encoding or I/O.
    pub fn write_png(&self, path: impl AsRef<Path>, exposure_ev: f32) -> Result<(), RenderError> {
        let bytes = self.encode_png(exposure_ev)?;
        std::fs::write(path, bytes).map_err(image::ImageError::IoError)?;
        Ok(())
    }

    /// Encodes an 8-bit sRGB PNG preview with exposure and Reinhard tonemapping.
    ///
    /// # Errors
    ///
    /// Returns an error for invalid image data, a non-finite exposure, or failed encoding.
    pub fn encode_png(&self, exposure_ev: f32) -> Result<Vec<u8>, RenderError> {
        self.validate()?;
        if !exposure_ev.is_finite() {
            return Err(RenderError::Invalid("preview exposure must be finite"));
        }
        let preview: Vec<_> = self
            .pixels
            .iter()
            .flat_map(|pixel| preview_rgb8(*pixel, exposure_ev))
            .collect();
        let mut bytes = Vec::new();
        image::codecs::png::PngEncoder::new(&mut bytes).write_image(
            &preview,
            self.width,
            self.height,
            image::ExtendedColorType::Rgb8,
        )?;
        Ok(bytes)
    }
}

pub(crate) fn pixel_count(width: u32, height: u32) -> Result<usize, RenderError> {
    (width as usize)
        .checked_mul(height as usize)
        .filter(|&count| count > 0 && count <= isize::MAX as usize / std::mem::size_of::<Rgb>())
        .ok_or(RenderError::Invalid(
            "image dimensions are zero or too large",
        ))
}

fn preview_rgb8(color: Rgb, exposure_ev: f32) -> [u8; 3] {
    preview_srgb(color, exposure_ev).map(|channel| (channel * 255.0).round() as u8)
}

/// Applies exposure in stops, Reinhard tonemapping, and the sRGB transfer curve.
///
/// The input color and exposure must be finite. Negative linear components are
/// mapped to zero. The returned components are in `[0, 1]`.
pub fn preview_srgb(color: Rgb, exposure_ev: f32) -> [f32; 3] {
    let exposure = f64::from(exposure_ev).clamp(-1023.0, 1023.0).exp2();
    color.to_array().map(|channel| {
        let exposed = f64::from(channel.max(0.0)) * exposure;
        let linear = if exposed <= 1.0 {
            exposed / (1.0 + exposed)
        } else {
            1.0 - (1.0 + exposed).recip()
        };
        let srgb = if linear <= 0.0031308 {
            12.92 * linear
        } else {
            1.055 * linear.powf(1.0 / 2.4) - 0.055
        };
        srgb as f32
    })
}

/// Absolute error statistics for a single channel.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize)]
pub struct ChannelMetrics {
    /// Root mean square error.
    pub rmse: f64,
    /// Mean absolute error.
    pub mae: f64,
    /// Largest absolute error.
    pub max_abs_error: f64,
}

/// Absolute error statistics between two linear RGB framebuffers.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct ImageDiff {
    /// Root mean square error over all samples and channels.
    pub rmse: f64,
    /// Mean absolute error over all samples and channels.
    pub mae: f64,
    /// Largest absolute error in any pixel or channel.
    pub max_abs_error: f64,
    /// Separate red, green, and blue channel statistics, in that order.
    pub per_channel: [ChannelMetrics; 3],
}

impl ImageDiff {
    /// Compares two linear images with matching dimensions.
    ///
    /// # Errors
    ///
    /// Returns an error if either image is invalid or their dimensions differ.
    pub fn compare(a: &Framebuffer, b: &Framebuffer) -> Result<Self, RenderError> {
        if (a.width, a.height) != (b.width, b.height) {
            return Err(RenderError::Invalid("image dimensions differ"));
        }
        a.validate()?;
        b.validate()?;
        let mut sums = [ChannelMetrics::default(); 3];
        for (a, b) in a.pixels.iter().zip(&b.pixels) {
            let a = a.to_array();
            let b = b.to_array();
            for (channel, sums) in sums.iter_mut().enumerate() {
                let error = (f64::from(a[channel]) - f64::from(b[channel])).abs();
                sums.rmse += error * error;
                sums.mae += error;
                sums.max_abs_error = sums.max_abs_error.max(error);
            }
        }
        let count = a.pixels.len() as f64;
        Ok(Self {
            rmse: (sums.iter().map(|m| m.rmse).sum::<f64>() / (3.0 * count)).sqrt(),
            mae: sums.iter().map(|m| m.mae).sum::<f64>() / (3.0 * count),
            max_abs_error: sums.iter().map(|m| m.max_abs_error).fold(0.0, f64::max),
            per_channel: sums.map(|m| ChannelMetrics {
                rmse: (m.rmse / count).sqrt(),
                mae: m.mae / count,
                max_abs_error: m.max_abs_error,
            }),
        })
    }

    /// Loads and compares two OpenEXR images.
    ///
    /// # Errors
    ///
    /// Returns an error on decoding or I/O failure, invalid pixel data, or mismatched dimensions.
    pub fn compare_exr(a: impl AsRef<Path>, b: impl AsRef<Path>) -> Result<Self, RenderError> {
        Self::compare(&Framebuffer::read_exr(a)?, &Framebuffer::read_exr(b)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exr_writer_rejects_a_nonzero_position_without_overwriting_the_prefix() {
        let image = Framebuffer::new(1, 1, vec![Rgb::new(1.0, 2.0, 3.0)]).unwrap();
        let prefix = b"existing prefix";
        let mut writer = std::io::Cursor::new(prefix.to_vec());
        writer.seek(std::io::SeekFrom::End(0)).unwrap();
        let error = image.write_exr_to(&mut writer).unwrap_err();
        assert!(matches!(
            error,
            RenderError::Invalid("EXR writer must start at position zero")
        ));
        assert_eq!(writer.position(), prefix.len() as u64);
        assert_eq!(writer.into_inner(), prefix);
    }

    #[test]
    fn progressive_rgba_resolve_and_clear_reuse_the_buffers() {
        let mut accum = ProgressiveFramebuffer::new(2, 1).unwrap();
        assert_eq!((accum.width(), accum.height()), (2, 1));
        accum.pixels[0] = AccumulatedPixel {
            sum: DVec3::new(1.0, 2.0, 8.0),
            count: 2,
            next_sample: 12,
        };

        let mut linear = [0.0; 8];
        accum.resolve_rgba32f_into(&mut linear).unwrap();
        assert_eq!(linear, [0.5, 1.0, 4.0, 1.0, 0.0, 0.0, 0.0, 1.0]);
        let mut preview = [0; 8];
        for exposure in [-2.0, 0.0, 1.5] {
            accum.resolve_rgba8_into(exposure, &mut preview).unwrap();
            let rgb = preview_srgb(accum.resolve().pixels[0], exposure)
                .map(|channel| (255.0 * channel).round() as u8);
            assert_eq!(preview, [rgb[0], rgb[1], rgb[2], 255, 0, 0, 0, 255]);
        }
        assert!(accum.resolve_rgba8_into(f32::NAN, &mut preview).is_err());
        assert!(accum.resolve_rgba32f_into(&mut linear[..7]).is_err());
        assert!(accum.resolve_rgba8_into(0.0, &mut preview[..7]).is_err());

        let allocation = accum.pixels.as_ptr();
        accum.clear();
        assert_eq!(accum.pixels.as_ptr(), allocation);
        assert_eq!(accum.sample_count(0, 0), Some(0));
        assert_eq!(accum.pixels[0].next_sample, 0);
        accum.resolve_rgba32f_into(&mut linear).unwrap();
        accum.resolve_rgba8_into(0.0, &mut preview).unwrap();
        assert_eq!(linear, [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]);
        assert_eq!(preview, [0, 0, 0, 255, 0, 0, 0, 255]);
    }
}
