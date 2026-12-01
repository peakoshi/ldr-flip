use crate::magma::MAGMA;

/// The FLIP error for every pixel, in row-major order, in the range `0.0..=1.0`.
#[derive(Clone, Debug, PartialEq)]
pub struct ErrorMap {
    /// Image width in pixels.
    pub width: usize,
    /// Image height in pixels.
    pub height: usize,
    /// Per-pixel FLIP errors, with zero indicating no difference.
    pub pixels: Vec<f32>,
}

/// Statistics over an [`ErrorMap`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Summary {
    /// Arithmetic mean, accumulated in `f64`.
    pub mean: f64,
    /// Smallest per-pixel error.
    pub min: f32,
    /// Largest per-pixel error.
    pub max: f32,
    /// Smallest error at which the cumulative sum exceeds half of the total.
    ///
    /// Each pixel's weight is its own error, matching NVIDIA FLIP's strict-exceed
    /// tie rule with `f64` accumulation (the reference CLI accumulates in `f32`).
    /// Returns zero when all errors are zero. This uses the individual values,
    /// without histogram bins.
    pub weighted_median: f32,
}

impl ErrorMap {
    /// Compute the mean, extrema, and weighted median. Empty maps return zeros.
    ///
    /// Values are clamped to `0.0..=1.0`, with NaN treated as zero. This
    /// method sorts a copy of the pixels and leaves their order intact.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn summary(&self) -> Summary {
        let mut errors: Vec<_> = self.pixels.iter().copied().map(clamp_error).collect();
        if errors.is_empty() {
            return Summary::default();
        }
        errors.sort_unstable_by(f32::total_cmp);
        let sum = errors.iter().map(|&value| f64::from(value)).sum::<f64>();
        let mut cumulative = 0.0;
        let weighted_median = errors
            .iter()
            .copied()
            .find(|&value| {
                cumulative += f64::from(value);
                cumulative > sum / 2.0
            })
            .unwrap_or(0.0);
        Summary {
            mean: sum / errors.len() as f64,
            min: errors[0],
            max: errors[errors.len() - 1],
            weighted_median,
        }
    }

    /// Return the unweighted percentile on the scale `0.0..=100.0`.
    ///
    /// The fractional rank is `p / 100 * (n - 1)`. The result is linearly
    /// interpolated between the two adjacent sorted errors. The percentile
    /// and errors are clamped to their respective ranges, with NaN treated
    /// as zero. Empty maps return zero. This method copies the pixels.
    #[must_use]
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss
    )]
    pub fn percentile(&self, p: f64) -> f32 {
        if self.pixels.is_empty() {
            return 0.0;
        }
        let mut errors: Vec<_> = self.pixels.iter().copied().map(clamp_error).collect();
        let p = if p.is_nan() { 0.0 } else { p.clamp(0.0, 100.0) };
        let rank = (p / 100.0) * (errors.len() - 1) as f64;
        let (lower, value, _) = errors.select_nth_unstable_by(rank.ceil() as usize, f32::total_cmp);
        if rank.fract() == 0.0 {
            return *value;
        }
        let high = f64::from(*value);
        let low = f64::from(lower.iter().copied().fold(0.0, f32::max));
        (low + rank.fract() * (high - low)) as f32
    }

    /// Render a tightly packed RGB8 heatmap using FLIP's 256-color Magma palette.
    ///
    /// Errors are clamped to `0.0..=1.0`, with NaN treated as zero.
    /// The nearest palette index is used, with ties rounded up.
    #[must_use]
    pub fn to_magma_rgb8(&self) -> Vec<u8> {
        self.pixels.iter().flat_map(|&value| magma(value)).collect()
    }

    /// Render a tightly packed Magma heatmap with alpha set to 255.
    ///
    /// Uses the same mapping as [`Self::to_magma_rgb8`].
    #[must_use]
    pub fn to_magma_rgba8(&self) -> Vec<u8> {
        self.pixels
            .iter()
            .flat_map(|&value| {
                let [r, g, b] = magma(value);
                [r, g, b, 255]
            })
            .collect()
    }
}

fn clamp_error(value: f32) -> f32 {
    if value.is_nan() {
        0.0
    } else {
        value.clamp(0.0, 1.0)
    }
}

#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn magma(value: f32) -> [u8; 3] {
    MAGMA[(f64::from(clamp_error(value)) * 255.0 + 0.5) as usize]
}
