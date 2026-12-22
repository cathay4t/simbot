//! Image view metadata and uniform JPEG encoding for DeepSeek transport.

use sha2::{Digest, Sha256};
use thiserror::Error;

use crate::config::DeepSeekImageConfig;

/// One captured camera image plus the metadata allowed in a request.
#[derive(Debug, Clone, PartialEq)]
pub struct ImageView {
    /// Stable view identifier used in prompts and reports.
    pub view_id: String,
    /// Camera name (`eye_left` or `eye_right` in the runtime robot).
    pub camera_name: String,
    /// Measured head pan angle in radians.
    pub head_pan_rad: f64,
    /// Measured head tilt angle in radians.
    pub head_tilt_rad: f64,
    /// Simulation time of the capture in seconds.
    pub sim_time_s: f64,
    /// Source image width in pixels.
    pub width: u32,
    /// Source image height in pixels.
    pub height: u32,
    /// Row-major RGB8 pixels, top row first.
    pub rgb8: Vec<u8>,
}

impl ImageView {
    /// Build a validated image view.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        view_id: impl Into<String>,
        camera_name: impl Into<String>,
        head_pan_rad: f64,
        head_tilt_rad: f64,
        sim_time_s: f64,
        width: u32,
        height: u32,
        rgb8: Vec<u8>,
    ) -> Result<Self, ImageError> {
        let view = Self {
            view_id: view_id.into(),
            camera_name: camera_name.into(),
            head_pan_rad,
            head_tilt_rad,
            sim_time_s,
            width,
            height,
            rgb8,
        };
        view.validate()?;
        Ok(view)
    }

    /// Validate metadata and RGB buffer shape.
    pub fn validate(&self) -> Result<(), ImageError> {
        if self.view_id.trim().is_empty() {
            return Err(ImageError::EmptyViewId);
        }
        if self.camera_name.trim().is_empty() {
            return Err(ImageError::EmptyCameraName);
        }
        if !self.head_pan_rad.is_finite() || !self.head_tilt_rad.is_finite() {
            return Err(ImageError::NonFiniteMetadata);
        }
        if !self.sim_time_s.is_finite() {
            return Err(ImageError::NonFiniteMetadata);
        }
        if self.width == 0 || self.height == 0 {
            return Err(ImageError::InvalidDimensions {
                width: self.width,
                height: self.height,
            });
        }
        let expected = self.width as usize * self.height as usize * 3;
        if self.rgb8.len() != expected {
            return Err(ImageError::PixelLength {
                width: self.width,
                height: self.height,
                expected,
                actual: self.rgb8.len(),
            });
        }
        Ok(())
    }
}

/// JPEG-encoded image ready for a data URL.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EncodedImage {
    /// Encoded width in pixels.
    pub width: u32,
    /// Encoded height in pixels.
    pub height: u32,
    /// JPEG bytes.
    pub jpeg: Vec<u8>,
    /// Lowercase SHA-256 hex digest of `jpeg`.
    pub sha256: String,
}

/// Image validation or JPEG encoding failure.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum ImageError {
    /// View id was empty.
    #[error("view_id must not be empty")]
    EmptyViewId,
    /// Camera name was empty.
    #[error("camera_name must not be empty")]
    EmptyCameraName,
    /// Capture metadata contained NaN or infinity.
    #[error("image metadata contains a non-finite value")]
    NonFiniteMetadata,
    /// Width or height was zero.
    #[error("invalid image dimensions {width}x{height}")]
    InvalidDimensions {
        /// Image width.
        width: u32,
        /// Image height.
        height: u32,
    },
    /// RGB buffer length did not match width * height * 3.
    #[error(
        "image buffer for {width}x{height} has {actual} bytes; expected {expected}"
    )]
    PixelLength {
        /// Image width.
        width: u32,
        /// Image height.
        height: u32,
        /// Expected byte count.
        expected: usize,
        /// Actual byte count.
        actual: usize,
    },
    /// JPEG encoding failed.
    #[error("JPEG encoding failed: {0}")]
    Encode(String),
}

/// Resize uniformly within the configured bounds and encode as JPEG.
///
/// Images are never upscaled. Aspect ratio is preserved and the configured
/// JPEG quality is applied directly.
pub fn encode_view_jpeg(
    view: &ImageView,
    config: &DeepSeekImageConfig,
) -> Result<EncodedImage, ImageError> {
    view.validate()?;
    let scale = (f64::from(config.max_width_px) / f64::from(view.width))
        .min(f64::from(config.max_height_px) / f64::from(view.height))
        .min(1.0);
    let target_width = ((f64::from(view.width) * scale).round() as u32).max(1);
    let target_height =
        ((f64::from(view.height) * scale).round() as u32).max(1);

    let buffer =
        image::RgbImage::from_raw(view.width, view.height, view.rgb8.clone())
            .ok_or(ImageError::PixelLength {
            width: view.width,
            height: view.height,
            expected: view.width as usize * view.height as usize * 3,
            actual: view.rgb8.len(),
        })?;
    let buffer = if target_width != view.width || target_height != view.height {
        image::imageops::resize(
            &buffer,
            target_width,
            target_height,
            image::imageops::FilterType::Triangle,
        )
    } else {
        buffer
    };

    let mut jpeg = Vec::new();
    let mut encoder = image::codecs::jpeg::JpegEncoder::new_with_quality(
        &mut jpeg,
        config.jpeg_quality,
    );
    encoder
        .encode_image(&buffer)
        .map_err(|error| ImageError::Encode(error.to_string()))?;
    if !jpeg.starts_with(&[0xFF, 0xD8]) {
        return Err(ImageError::Encode(
            "encoder did not produce a JPEG SOI marker".to_owned(),
        ));
    }
    let sha256 = sha256_hex(&jpeg);
    Ok(EncodedImage {
        width: target_width,
        height: target_height,
        jpeg,
        sha256,
    })
}

/// Lowercase SHA-256 hex digest.
pub(crate) fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut output = String::with_capacity(digest.len() * 2);
    for byte in digest {
        use std::fmt::Write as _;
        let _ = write!(output, "{byte:02x}");
    }
    output
}

#[cfg(test)]
mod tests {
    use super::*;

    fn image_config() -> DeepSeekImageConfig {
        DeepSeekImageConfig {
            min_per_observation: 3,
            max_per_observation: 6,
            max_width_px: 640,
            max_height_px: 480,
            jpeg_quality: 85,
        }
    }

    fn checker_view(width: u32, height: u32) -> ImageView {
        let mut rgb8 = Vec::with_capacity(width as usize * height as usize * 3);
        for y in 0..height {
            for x in 0..width {
                let c = if (x / 8 + y / 8) % 2 == 0 {
                    [220, 30, 30]
                } else {
                    [20, 60, 220]
                };
                rgb8.extend_from_slice(&c);
            }
        }
        ImageView::new(
            "view_01", "eye_left", 0.1, 1.1, 0.25, width, height, rgb8,
        )
        .expect("view")
    }

    #[test]
    fn encodes_valid_jpeg_without_upscaling() {
        let view = checker_view(320, 240);
        let encoded = encode_view_jpeg(&view, &image_config()).expect("encode");

        assert_eq!((encoded.width, encoded.height), (320, 240));
        assert_eq!(&encoded.jpeg[..2], &[0xFF, 0xD8]);
        assert_eq!(encoded.sha256.len(), 64);
        let decoded = image::load_from_memory(&encoded.jpeg)
            .expect("decode JPEG")
            .to_rgb8();
        assert_eq!(decoded.dimensions(), (320, 240));
    }

    #[test]
    fn downscales_uniformly_to_fit_limits() {
        let view = checker_view(1280, 640);
        let mut config = image_config();
        config.max_width_px = 640;
        config.max_height_px = 480;
        let encoded = encode_view_jpeg(&view, &config).expect("encode");

        assert_eq!((encoded.width, encoded.height), (640, 320));
        let view = checker_view(1000, 1000);
        let encoded = encode_view_jpeg(&view, &config).expect("encode");
        assert_eq!((encoded.width, encoded.height), (480, 480));
    }

    #[test]
    fn rejects_invalid_view_metadata_and_buffers() {
        let mut view = checker_view(16, 16);
        view.view_id.clear();
        assert_eq!(view.validate(), Err(ImageError::EmptyViewId));

        let mut view = checker_view(16, 16);
        view.head_pan_rad = f64::NAN;
        assert_eq!(view.validate(), Err(ImageError::NonFiniteMetadata));

        let mut view = checker_view(16, 16);
        view.rgb8.pop();
        assert!(matches!(
            view.validate(),
            Err(ImageError::PixelLength { .. })
        ));
    }
}
