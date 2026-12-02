// SPDX-License-Identifier: BSD-3-Clause
// Algorithm ported from NVIDIA FLIP (`src/cpp/FLIP.h`); see `LICENSE-FLIP`.
//! Full-resolution LDR FLIP difference maps for sRGB images.
//!
//! Compare tightly packed, same-size sRGB images using NVIDIA's LDR FLIP metric.
//! Alpha is ignored. The default viewing geometry is about 67 pixels per degree.
//!
//! ```
//! use ldr_flip::compare_rgba8;
//!
//! let map = compare_rgba8(1, 1, &[40, 80, 120, 255], &[44, 80, 120, 255])?;
//! assert!(map.summary().mean > 0.0);
//! assert_eq!(map.to_magma_rgb8().len(), 3);
//! # Ok::<(), ldr_flip::Error>(())
//! ```

#![forbid(unsafe_code)]

mod magma;
mod map;

use std::f32::consts::PI;
use std::ops::Range;
use std::sync::OnceLock;

pub use map::{ErrorMap, Summary};

/// The largest accepted image area, sufficient for DCI 4K.
///
/// FLIP needs several floating-point images; this bound limits the memory
/// required when image dimensions are supplied by an untrusted caller.
pub const MAX_IMAGE_PIXELS: usize = 4096 * 2160;

const DEFAULT_PPD: f32 = 0.7_f32 * (3840.0 / 0.7) * (PI / 180.0);
const MIN_PPD: f32 = 2.0;
const MAX_PPD: f32 = 512.0;
// The wider of the two kernels has radius 70 at MAX_PPD.
const MAX_FILTER_TAPS: usize = 141;
const MAX_WORKERS: usize = 8;
const MIN_PIXELS_PER_WORKER: usize = 32 * 1024;
const ILLUMINANT: [f32; 3] = [0.950_428_55, 1.0, 1.088_900_3];
const INVERSE_ILLUMINANT: [f32; 3] = [1.052_156_9, 1.0, 0.918_357_7];

/// Failure to evaluate an image pair.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Error {
    /// An image dimension is zero.
    EmptyImage,
    /// The image dimensions overflow, or exceed [`MAX_IMAGE_PIXELS`].
    ImageTooLarge,
    /// A buffer length does not match the dimensions and pixel format.
    InvalidLength {
        /// Required length of each buffer.
        expected: usize,
        /// Length of the reference buffer.
        reference: usize,
        /// Length of the candidate buffer.
        candidate: usize,
    },
    /// Pixels per degree is outside the supported range or is not finite.
    InvalidPixelsPerDegree,
    /// An explicit worker count is outside the range `1..=8`.
    InvalidWorkerCount,
    /// The buffers needed for evaluation could not be reserved.
    Allocation,
    /// A worker thread could not be started.
    WorkerStart,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::EmptyImage => f.write_str("image dimensions must be nonzero"),
            Self::ImageTooLarge => f.write_str("image exceeds the supported pixel count"),
            Self::InvalidLength {
                expected,
                reference,
                candidate,
            } => write!(
                f,
                "image buffers must each contain {expected} bytes (reference {reference}, candidate {candidate})"
            ),
            Self::InvalidPixelsPerDegree => write!(
                f,
                "pixels per degree must be finite and within {MIN_PPD}..={MAX_PPD}"
            ),
            Self::InvalidWorkerCount => write!(f, "worker count must be within 1..={MAX_WORKERS}"),
            Self::Allocation => f.write_str("could not allocate FLIP working buffers"),
            Self::WorkerStart => f.write_str("could not start a FLIP worker thread"),
        }
    }
}

impl std::error::Error for Error {}

/// Viewing geometry and worker selection for a comparison.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CompareOptions {
    /// Pixels per degree of visual angle, in `2.0..=512.0`.
    ///
    /// The default is about 67. The lower bound keeps the feature filter
    /// coefficients representable, and the upper bound limits kernel size.
    pub pixels_per_degree: f32,
    /// Explicit worker count in `1..=8`, capped by the number of image rows.
    ///
    /// `None` selects up to eight workers based on image size and available
    /// parallelism. The error map is independent of the worker count.
    pub workers: Option<usize>,
}

impl Default for CompareOptions {
    fn default() -> Self {
        Self {
            pixels_per_degree: DEFAULT_PPD,
            workers: None,
        }
    }
}

/// Compare tightly packed sRGB RGBA8 images using LDR FLIP.
///
/// Alpha is ignored. Both images must have the same nonzero dimensions and
/// exactly four bytes per pixel. The reference default of about 67 pixels per
/// degree is used. Values in the returned map are full resolution.
pub fn compare_rgba8(
    width: usize,
    height: usize,
    reference: &[u8],
    candidate: &[u8],
) -> Result<ErrorMap, Error> {
    compare_rgba8_with(
        width,
        height,
        reference,
        candidate,
        CompareOptions::default(),
    )
}

/// Compare tightly packed sRGB RGB8 images using the default viewing geometry.
///
/// Both images must have the same nonzero dimensions and three bytes per pixel.
pub fn compare_rgb8(
    width: usize,
    height: usize,
    reference: &[u8],
    candidate: &[u8],
) -> Result<ErrorMap, Error> {
    compare_rgb8_with(
        width,
        height,
        reference,
        candidate,
        CompareOptions::default(),
    )
}

/// Compare tightly packed sRGB RGBA8 images with the given options.
///
/// Alpha is ignored. See [`compare_rgba8`] for the buffer requirements.
pub fn compare_rgba8_with(
    width: usize,
    height: usize,
    reference: &[u8],
    candidate: &[u8],
    options: CompareOptions,
) -> Result<ErrorMap, Error> {
    compare::<4>(width, height, reference, candidate, options)
}

/// Compare tightly packed sRGB RGB8 images with the given options.
///
/// See [`compare_rgb8`] for the buffer requirements.
pub fn compare_rgb8_with(
    width: usize,
    height: usize,
    reference: &[u8],
    candidate: &[u8],
    options: CompareOptions,
) -> Result<ErrorMap, Error> {
    compare::<3>(width, height, reference, candidate, options)
}

fn compare<const CHANNELS: usize>(
    width: usize,
    height: usize,
    reference: &[u8],
    candidate: &[u8],
    options: CompareOptions,
) -> Result<ErrorMap, Error> {
    if width == 0 || height == 0 {
        return Err(Error::EmptyImage);
    }
    let count = width.checked_mul(height).ok_or(Error::ImageTooLarge)?;
    if count > MAX_IMAGE_PIXELS {
        return Err(Error::ImageTooLarge);
    }
    let len = count.checked_mul(CHANNELS).ok_or(Error::ImageTooLarge)?;
    if reference.len() != len || candidate.len() != len {
        return Err(Error::InvalidLength {
            expected: len,
            reference: reference.len(),
            candidate: candidate.len(),
        });
    }
    let ppd = options.pixels_per_degree;
    if !(MIN_PPD..=MAX_PPD).contains(&ppd) {
        return Err(Error::InvalidPixelsPerDegree);
    }
    let workers = match options.workers {
        Some(n @ 1..=MAX_WORKERS) => n,
        Some(_) => return Err(Error::InvalidWorkerCount),
        None => std::thread::available_parallelism()
            .map_or(1, usize::from)
            .min(MAX_WORKERS)
            .min((count / MIN_PIXELS_PER_WORKER).max(1)),
    }
    .min(height);

    let reference = reference.as_chunks::<CHANNELS>().0;
    let candidate = candidate.as_chunks::<CHANNELS>().0;
    let Some((columns, rows)) = changed_region(width, height, reference, candidate, ppd) else {
        return Ok(ErrorMap {
            width,
            height,
            pixels: zeroed(count)?,
        });
    };
    let region_workers = if options.workers.is_none() {
        workers.min((columns.len() * rows.len() / MIN_PIXELS_PER_WORKER).max(1))
    } else {
        workers
    };
    let mut errors = compare_region(
        width,
        columns.clone(),
        rows.clone(),
        reference,
        candidate,
        ppd,
        region_workers,
    )?;
    if errors.len() != count {
        let mut full = zeroed(count)?;
        for (y, row) in rows.zip(errors.chunks_exact(columns.len())) {
            full[y * width..][columns.clone()].copy_from_slice(row);
        }
        errors = full;
    }
    Ok(ErrorMap {
        width,
        height,
        pixels: errors,
    })
}

fn changed_region<const CHANNELS: usize>(
    width: usize,
    height: usize,
    reference: &[[u8; CHANNELS]],
    candidate: &[[u8; CHANNELS]],
    ppd: f32,
) -> Option<(Range<usize>, Range<usize>)> {
    let differs = |(a, b): (&[u8; CHANNELS], &[u8; CHANNELS])| a[..3] != b[..3];
    let mut columns = width..0;
    let mut rows = height..0;
    for (y, (a, b)) in reference
        .chunks_exact(width)
        .zip(candidate.chunks_exact(width))
        .enumerate()
    {
        if a == b {
            continue;
        }
        let mut pairs = a.iter().zip(b);
        if let Some(left) = pairs.position(differs) {
            let right = pairs
                .rposition(differs)
                .map_or(left + 1, |last| left + 2 + last);
            columns.start = columns.start.min(left);
            columns.end = columns.end.max(right);
            rows.start = rows.start.min(y);
            rows.end = y + 1;
        }
    }
    if rows.is_empty() {
        return None;
    }

    // The spatial filter is wider than the feature filter. One radius covers
    // affected pixels; another supplies their original convolution inputs.
    let context = 2 * spatial_radius(ppd);
    let expand = |range: Range<usize>, limit| {
        range.start.saturating_sub(context)..(range.end + context).min(limit)
    };
    Some((expand(columns, width), expand(rows, height)))
}

fn compare_region<const CHANNELS: usize>(
    stride: usize,
    columns: Range<usize>,
    rows: Range<usize>,
    reference: &[[u8; CHANNELS]],
    candidate: &[[u8; CHANNELS]],
    ppd: f32,
    workers: usize,
) -> Result<Vec<f32>, Error> {
    let width = columns.len();
    let height = rows.len();
    let count = width * height;
    let mut errors = zeroed(count)?;
    let lut = srgb_lut();
    let mut images = zeroed::<[[f32; 3]; 2]>(count)?;
    for_each_row_mut(&mut images, width, workers, |y, row| {
        let start = (rows.start + y) * stride;
        let reference = &reference[start..][columns.clone()];
        let candidate = &candidate[start..][columns.clone()];
        let convert = |pixel: &[u8; CHANNELS]| {
            rgb_to_ycxcz([
                lut[usize::from(pixel[0])],
                lut[usize::from(pixel[1])],
                lut[usize::from(pixel[2])],
            ])
        };
        for ((dst, a), b) in row.iter_mut().zip(reference).zip(candidate) {
            let first = convert(a);
            let second = if a[..3] == b[..3] { first } else { convert(b) };
            *dst = [first, second];
        }
    })?;
    color_difference(width, height, &images, &mut errors, ppd, workers)?;
    feature_difference(width, height, &mut images, &mut errors, ppd, workers)?;
    Ok(errors)
}

fn color_difference(
    width: usize,
    height: usize,
    images: &[[[f32; 3]; 2]],
    errors: &mut [f32],
    ppd: f32,
    workers: usize,
) -> Result<(), Error> {
    let mut weights = [[0.0; 4]; MAX_FILTER_TAPS];
    let spatial = spatial_filter(ppd, &mut weights);
    let mut horizontal = zeroed::<[[f32; 4]; 2]>(images.len())?;
    for_each_row_mut(&mut horizontal, width, workers, |y, row| {
        convolve_horizontal(
            &images[y * width..][..width],
            row,
            spatial,
            |value, pixel, weight| {
                for (value, pixel) in value.iter_mut().zip(pixel) {
                    value[0] += weight[0] * pixel[0];
                    value[1] += weight[1] * pixel[1];
                    value[2] += weight[2] * pixel[2];
                    value[3] += weight[3] * pixel[2];
                }
            },
        );
    })?;

    let cmax = max_color_distance();
    let pivot = 0.4 * cmax;
    for_each_row_mut(errors, width, workers, |y, row| {
        convolve_vertical(
            &horizontal,
            height,
            y,
            row,
            spatial,
            |value, pixel, weight| {
                for (value, pixel) in value.iter_mut().zip(pixel) {
                    for channel in 0..4 {
                        value[channel] += weight[channel] * pixel[channel];
                    }
                }
            },
            |dst, value| {
                let a = filtered_to_hunt_lab(value[0]);
                let b = filtered_to_hunt_lab(value[1]);
                let distance = hyab(a, b).powf(0.7);
                *dst = if distance < pivot {
                    distance * (0.95 / pivot)
                } else {
                    0.95 + ((distance - pivot) / (cmax - pivot)) * (1.0 - 0.95)
                };
            },
        );
    })
}

fn feature_difference(
    width: usize,
    height: usize,
    images: &mut [[[f32; 3]; 2]],
    errors: &mut [f32],
    ppd: f32,
    workers: usize,
) -> Result<(), Error> {
    let mut weights = [[0.0; 3]; MAX_FILTER_TAPS];
    let feature = feature_filter(ppd, &mut weights);
    // Normalize luminance once per pixel before accumulating feature taps.
    for [reference, candidate] in &mut *images {
        reference[0] = reference[0] * (1.0 / 116.0) + (16.0 / 116.0);
        candidate[0] = candidate[0] * (1.0 / 116.0) + (16.0 / 116.0);
    }
    let mut horizontal = zeroed::<[[f32; 3]; 2]>(images.len())?;
    for_each_row_mut(&mut horizontal, width, workers, |y, row| {
        convolve_horizontal(
            &images[y * width..][..width],
            row,
            feature,
            |value, pixel, weight| {
                for (value, pixel) in value.iter_mut().zip(pixel) {
                    let luminance = pixel[0];
                    value[0] += weight[1] * luminance;
                    value[1] += weight[2] * luminance;
                    value[2] += weight[0] * luminance;
                }
            },
        );
    })?;
    for_each_row_mut(errors, width, workers, |y, row| {
        convolve_vertical(
            &horizontal,
            height,
            y,
            row,
            feature,
            |value, pixel, weight| {
                for (value, pixel) in value.iter_mut().zip(pixel) {
                    value[0] += weight[0] * pixel[0];
                    value[1] += weight[0] * pixel[1];
                    value[2] += weight[1] * pixel[2];
                    value[3] += weight[2] * pixel[2];
                }
            },
            |dst, value| {
                let edge_a = (value[0][0] * value[0][0] + value[0][2] * value[0][2]).sqrt();
                let edge_b = (value[1][0] * value[1][0] + value[1][2] * value[1][2]).sqrt();
                let point_a = (value[0][1] * value[0][1] + value[0][3] * value[0][3]).sqrt();
                let point_b = (value[1][1] * value[1][1] + value[1][3] * value[1][3]).sqrt();
                let difference = (edge_a - edge_b).abs().max((point_a - point_b).abs());
                let feature_error = ((1.0 / 2.0_f32.sqrt()) * difference).sqrt();
                *dst = dst.powf(1.0 - feature_error).clamp(0.0, 1.0);
            },
        );
    })
}

#[inline]
fn convolve_horizontal<T: Copy, U: Default, W>(
    input: &[T],
    output: &mut [U],
    weights: &[W],
    accumulate: impl Fn(&mut U, T, &W),
) {
    let radius = weights.len() / 2;
    let left = radius.min(input.len());
    let interior = input.len().saturating_sub(2 * radius);
    let (left_edge, remaining) = output.split_at_mut(left);
    let (middle, right_edge) = remaining.split_at_mut(interior);
    let border = |x, dst: &mut U| {
        let mut value = U::default();
        for (tap, weight) in weights.iter().enumerate() {
            accumulate(
                &mut value,
                input[edge_coordinate(x, tap, radius, input.len())],
                weight,
            );
        }
        *dst = value;
    };
    for (x, dst) in left_edge.iter_mut().enumerate() {
        border(x, dst);
    }
    for (dst, window) in middle.iter_mut().zip(input.windows(weights.len())) {
        let mut value = U::default();
        for (&pixel, weight) in window.iter().zip(weights) {
            accumulate(&mut value, pixel, weight);
        }
        *dst = value;
    }
    for (x, dst) in right_edge.iter_mut().enumerate() {
        border(left + interior + x, dst);
    }
}

#[inline]
fn convolve_vertical<T: Copy, W>(
    input: &[T],
    height: usize,
    y: usize,
    output: &mut [f32],
    weights: &[W],
    accumulate: impl Fn(&mut [[f32; 4]; 2], T, &W),
    finish: impl Fn(&mut f32, [[f32; 4]; 2]),
) {
    // Read contiguous spans while keeping a tile of accumulators in L1.
    // Taps still contribute to each pixel in the original order.
    const TILE_WIDTH: usize = 128;
    let width = output.len();
    let radius = weights.len() / 2;
    let mut offsets = [0; MAX_FILTER_TAPS];
    let offsets = &mut offsets[..weights.len()];
    for (tap, start) in offsets.iter_mut().enumerate() {
        *start = edge_coordinate(y, tap, radius, height) * width;
    }
    for (tile_index, tile) in output.chunks_mut(TILE_WIDTH).enumerate() {
        let x = tile_index * TILE_WIDTH;
        let mut values = [[[0.0_f32; 4]; 2]; TILE_WIDTH];
        let values = &mut values[..tile.len()];
        for (&offset, weight) in offsets.iter().zip(weights) {
            let start = offset + x;
            for (value, &pixel) in values.iter_mut().zip(&input[start..][..tile.len()]) {
                accumulate(value, pixel, weight);
            }
        }
        for (dst, &value) in tile.iter_mut().zip(values.iter()) {
            finish(dst, value);
        }
    }
}
// Each worker owns complete output rows; all inputs are immutable. The pixel
// and tap order within a row is the same as in the serial calculation.
fn for_each_row_mut<T: Send, F: Fn(usize, &mut [T]) + Sync>(
    output: &mut [T],
    width: usize,
    workers: usize,
    process: F,
) -> Result<(), Error> {
    let height = output.len() / width;
    let workers = workers.min(height);
    if workers <= 1 {
        for (y, row) in output.chunks_mut(width).enumerate() {
            process(y, row);
        }
        return Ok(());
    }

    std::thread::scope(|scope| {
        let mut output = output;
        for worker in 0..workers {
            let start = worker * height / workers;
            let end = (worker + 1) * height / workers;
            let (chunk, remaining) = output.split_at_mut((end - start) * width);
            output = remaining;
            let process = &process;
            std::thread::Builder::new()
                .spawn_scoped(scope, move || {
                    for (index, row) in chunk.chunks_mut(width).enumerate() {
                        process(start + index, row);
                    }
                })
                .map_err(|_| Error::WorkerStart)?;
        }
        Ok(())
    })
}

fn zeroed<T: Clone + Default>(count: usize) -> Result<Vec<T>, Error> {
    let mut v = Vec::new();
    v.try_reserve_exact(count).map_err(|_| Error::Allocation)?;
    v.resize(count, T::default());
    Ok(v)
}

fn edge_coordinate(position: usize, tap: usize, radius: usize, size: usize) -> usize {
    if tap < radius {
        position.saturating_sub(radius - tap)
    } else {
        position.saturating_add(tap - radius).min(size - 1)
    }
}

fn srgb_lut() -> &'static [f32; 256] {
    static LUT: OnceLock<[f32; 256]> = OnceLock::new();
    LUT.get_or_init(|| {
        let mut table = [0.0; 256];
        for (index, result) in (0_u8..=255).zip(&mut table) {
            let s = f32::from(index) / 255.0;
            *result = if s <= 0.040_45 {
                s / 12.92
            } else {
                ((s + 0.055) / 1.055).powf(2.4)
            };
        }
        table
    })
}

fn rgb_to_xyz(rgb: [f32; 3]) -> [f32; 3] {
    [
        (10_135_552.0 / 24_577_794.0) * rgb[0]
            + (8_788_810.0 / 24_577_794.0) * rgb[1]
            + (4_435_075.0 / 24_577_794.0) * rgb[2],
        (2_613_072.0 / 12_288_897.0) * rgb[0]
            + (8_788_810.0 / 12_288_897.0) * rgb[1]
            + (887_015.0 / 12_288_897.0) * rgb[2],
        (1_425_312.0 / 73_733_382.0) * rgb[0]
            + (8_788_810.0 / 73_733_382.0) * rgb[1]
            + (70_074_185.0 / 73_733_382.0) * rgb[2],
    ]
}

fn rgb_to_ycxcz(rgb: [f32; 3]) -> [f32; 3] {
    let xyz = rgb_to_xyz(rgb);
    let x = xyz[0] * INVERSE_ILLUMINANT[0];
    let y = xyz[1] * INVERSE_ILLUMINANT[1];
    let z = xyz[2] * INVERSE_ILLUMINANT[2];
    [116.0 * y - 16.0, 500.0 * (x - y), 200.0 * (y - z)]
}

fn xyz_to_lab(xyz: [f32; 3]) -> [f32; 3] {
    let delta = 6.0_f32 / 29.0;
    let square = delta * delta;
    let cube = delta * square;
    let factor = 1.0 / (3.0 * square);
    let term = 4.0 / 29.0;
    let transform = |v: f32| {
        if v > cube {
            v.powf(1.0 / 3.0)
        } else {
            factor * v + term
        }
    };
    let x = transform(xyz[0] * INVERSE_ILLUMINANT[0]);
    let y = transform(xyz[1] * INVERSE_ILLUMINANT[1]);
    let z = transform(xyz[2] * INVERSE_ILLUMINANT[2]);
    [116.0 * y - 16.0, 500.0 * (x - y), 200.0 * (y - z)]
}

fn hunt(mut lab: [f32; 3]) -> [f32; 3] {
    lab[1] *= 0.01 * lab[0];
    lab[2] *= 0.01 * lab[0];
    lab
}

fn filtered_to_hunt_lab(filtered: [f32; 4]) -> [f32; 3] {
    let y = (filtered[0] + 16.0) / 116.0;
    let xyz = [
        (y + filtered[1] / 500.0) * ILLUMINANT[0],
        y * ILLUMINANT[1],
        (y - (filtered[2] + filtered[3]) / 200.0) * ILLUMINANT[2],
    ];
    let rgb = [
        (3.241_003_3 * xyz[0] - 1.537_398_9 * xyz[1] - 0.498_615_86 * xyz[2]).clamp(0.0, 1.0),
        (-0.969_224_33 * xyz[0] + 1.875_930_1 * xyz[1] + 0.041_554_224 * xyz[2]).clamp(0.0, 1.0),
        (0.055_639_423 * xyz[0] - 0.204_011_2 * xyz[1] + 1.057_148_9 * xyz[2]).clamp(0.0, 1.0),
    ];
    hunt(xyz_to_lab(rgb_to_xyz(rgb)))
}

fn hyab(a: [f32; 3], b: [f32; 3]) -> f32 {
    let da = a[1] - b[1];
    let db = a[2] - b[2];
    (a[0] - b[0]).abs() + (da * da + db * db).sqrt()
}

fn max_color_distance() -> f32 {
    static MAX_DISTANCE: OnceLock<f32> = OnceLock::new();
    *MAX_DISTANCE.get_or_init(|| {
        let green = hunt(xyz_to_lab(rgb_to_xyz([0.0, 1.0, 0.0])));
        let blue = hunt(xyz_to_lab(rgb_to_xyz([0.0, 0.0, 1.0])));
        hyab(green, blue).powf(0.7)
    })
}

#[allow(clippy::cast_precision_loss)]
fn spatial_filter(ppd: f32, storage: &mut [[f32; 4]; MAX_FILTER_TAPS]) -> &[[f32; 4]] {
    let radius = spatial_radius(ppd);
    let weights = &mut storage[..=2 * radius];
    let inverse_ppd = 1.0 / ppd;
    let mut sums = [0.0_f32; 4];
    for (tap, weight) in weights.iter_mut().enumerate() {
        let x = (tap as f32 - radius as f32) * inverse_ppd;
        let x2 = x * x;
        let gauss = |a: f32, b: f32| a * (PI / b).sqrt() * (-(PI * PI) * x2 / b).exp();
        let gauss_sqrt =
            |a: f32, b: f32| (a * (PI / b).sqrt()).sqrt() * (-(PI * PI) * x2 / b).exp();
        *weight = [
            gauss(1.0, 0.0047),
            gauss(1.0, 0.0053),
            gauss_sqrt(34.1, 0.04),
            gauss_sqrt(13.5, 0.025),
        ];
        for channel in 0..4 {
            sums[channel] += weight[channel];
        }
    }
    let cz_scale = 1.0 / (sums[2] * sums[2] + sums[3] * sums[3]).sqrt();
    let scales = [1.0 / sums[0], 1.0 / sums[1], cz_scale, cz_scale];
    for weight in weights.iter_mut() {
        for (channel, scale) in weight.iter_mut().zip(scales) {
            *channel *= scale;
        }
    }
    weights
}

fn spatial_radius(ppd: f32) -> usize {
    filter_radius(3.0 * (0.04 / (2.0 * (PI * PI))).sqrt() * ppd)
}

#[allow(clippy::cast_precision_loss)]
fn feature_filter(ppd: f32, storage: &mut [[f32; 3]; MAX_FILTER_TAPS]) -> &[[f32; 3]] {
    let sigma = 0.5 * 0.082 * ppd;
    let radius = filter_radius(3.0 * sigma);
    let weights = &mut storage[..=2 * radius];
    let sigma_squared = sigma * sigma;
    let gaussian_denominator = 2.0 * sigma * sigma;
    let mut gaussian_sum = 0.0;
    let mut first = [0.0, 0.0];
    let mut second = [0.0, 0.0];
    for (tap, weight) in weights.iter_mut().enumerate() {
        let x = tap as f32 - radius as f32;
        let square = x * x;
        let g = (-square / gaussian_denominator).exp();
        let dg = -x * g;
        let ddg = (square / sigma_squared - 1.0) * g;
        gaussian_sum += g;
        if dg > 0.0 {
            first[0] += dg;
        } else {
            first[1] -= dg;
        }
        if ddg > 0.0 {
            second[0] += ddg;
        } else {
            second[1] -= ddg;
        }
        *weight = [g, dg, ddg];
    }
    for weight in weights.iter_mut() {
        weight[0] /= gaussian_sum;
        weight[1] /= if weight[1] > 0.0 { first[0] } else { first[1] };
        weight[2] /= if weight[2] > 0.0 {
            second[0]
        } else {
            second[1]
        };
    }
    weights
}

#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn filter_radius(radius: f32) -> usize {
    radius.ceil() as usize
}

#[cfg(test)]
mod tests;
