#![allow(clippy::float_cmp)]

use proptest::prelude::*;

use super::{
    CompareOptions, Error, ErrorMap, MAX_IMAGE_PIXELS, Summary, compare_rgb8, compare_rgb8_with,
    compare_rgba8, compare_rgba8_with, feature_filter, for_each_row_mut, spatial_filter,
};

#[test]
fn identical_rgb_is_zero_and_alpha_is_ignored() -> Result<(), Error> {
    let a = [1, 30, 254, 0, 40, 80, 120, 255];
    let b = [1, 30, 254, 255, 40, 80, 120, 0];
    let map = compare_rgba8(2, 1, &a, &b)?;
    assert_eq!(map.pixels, [0.0, 0.0]);
    Ok(())
}

#[test]
fn rejects_invalid_dimensions_and_lengths() {
    assert_eq!(compare_rgba8(0, 2, &[], &[]), Err(Error::EmptyImage));
    assert_eq!(
        compare_rgba8(usize::MAX, 2, &[], &[]),
        Err(Error::ImageTooLarge)
    );
    assert_eq!(
        compare_rgba8(MAX_IMAGE_PIXELS + 1, 1, &[], &[]),
        Err(Error::ImageTooLarge)
    );
    assert_eq!(
        compare_rgba8(2, 1, &[0; 7], &[0; 8]),
        Err(Error::InvalidLength {
            expected: 8,
            reference: 7,
            candidate: 8
        })
    );
}

#[test]
fn detects_a_small_dot_and_is_symmetric() -> Result<(), Error> {
    let width = 17;
    let height = 15;
    let mut reference = vec![0; width * height * 4];
    for (i, px) in reference.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        let color = u8::try_from((i * 13) % 180).unwrap_or(0);
        px.copy_from_slice(&[color, color / 2, 64, 255]);
    }
    let mut candidate = reference.clone();
    candidate[(7 * width + 8) * 4] = 255;
    let a = compare_rgba8(width, height, &reference, &candidate)?;
    let b = compare_rgba8(width, height, &candidate, &reference)?;
    assert_eq!(a.pixels, b.pixels);
    assert!(
        a.pixels
            .iter()
            .all(|v| v.is_finite() && (0.0..=1.0).contains(v))
    );
    assert!(a.pixels.iter().any(|v| *v > 0.01));
    Ok(())
}

#[test]
fn parallel_rows_preserve_the_complete_serial_map() -> Result<(), Error> {
    // Cross worker boundaries and the short final chunk with varied edges,
    // texture and local differences. Compare every f32 bit, not a summary.
    let (width, height) = (401_usize, 331_usize);
    let mut reference = Vec::with_capacity(width * height * 4);
    let mut candidate = Vec::with_capacity(width * height * 4);
    for y in 0..height {
        for x in 0..width {
            let r = u8::try_from((x * 7 + y * 3) % 256).unwrap_or(0);
            let g = u8::try_from((x * 2 + y * 17) % 256).unwrap_or(0);
            let b = u8::try_from((x * 11 + y * 5) % 256).unwrap_or(0);
            reference.extend_from_slice(&[r, g, b, 255]);
            candidate.extend_from_slice(&[
                if (x + 3 * y) % 17 == 0 { r ^ 31 } else { r },
                g,
                if x < 3 || y + 2 >= height { b ^ 7 } else { b },
                255,
            ]);
        }
    }
    let compare = |n| {
        compare_rgba8_with(
            width,
            height,
            &reference,
            &candidate,
            CompareOptions {
                workers: Some(n),
                ..CompareOptions::default()
            },
        )
    };
    let serial = compare(1)?;
    for workers in [2, 3, 8] {
        let parallel = compare(workers)?;
        assert_eq!(parallel.width, serial.width);
        assert_eq!(parallel.height, serial.height);
        for (index, (&actual, &expected)) in parallel.pixels.iter().zip(&serial.pixels).enumerate()
        {
            assert_eq!(
                actual.to_bits(),
                expected.to_bits(),
                "workers {workers}, pixel {index}"
            );
        }
    }
    Ok(())
}

#[test]
fn row_workers_cover_uneven_and_short_images() -> Result<(), Error> {
    for height in [1, 2, 7, 9] {
        for workers in 1..=8 {
            let mut rows = vec![0; height * 3];
            for_each_row_mut(&mut rows, 3, workers, |y, row| {
                row.fill(y + 1);
            })?;
            for (y, row) in rows.chunks(3).enumerate() {
                assert_eq!(row, [y + 1; 3]);
            }
        }
    }
    Ok(())
}

/// Independent values from the pinned FLIP C++ CLI, default viewing geometry.
/// Its printed means have six decimal places. Pixel values came from its
/// rounded 8-bit grayscale map. Tolerances account for f32 arithmetic and
/// quantization, respectively (see `misc/precision.md` in the reference).
#[test]
fn synthetic_images_match_the_reference() -> Result<(), Error> {
    for (kind, width, height, mean, samples) in [
        (0, 1, 1, 0.956_968, [244_u8, 244, 244, 244]),
        (1, 19, 13, 0.408_517, [247, 6, 29, 222]),
        (2, 64, 48, 0.023_748, [12, 13, 12, 2]),
        (3, 47, 29, 0.278_191, [30, 82, 49, 27]),
    ] {
        let mut reference = Vec::with_capacity(width * height * 4);
        let mut candidate = Vec::with_capacity(width * height * 4);
        for y in 0..height {
            for x in 0..width {
                let rgb = [
                    u8::try_from((x * 17 + y * 3 + 41) % 256).unwrap_or(0),
                    u8::try_from((x * 5 + y * 19 + 53) % 256).unwrap_or(0),
                    u8::try_from((x * 11 + y * 7 + 67) % 256).unwrap_or(0),
                    255,
                ];
                let changed = match kind {
                    0 => [223, 44, 170, 255],
                    1 if x < 3 || y + 2 >= height => [250, 31, 9, 255],
                    2 if x % 6 == 1 && y % 6 == 1 => [
                        rgb[0].saturating_add(18),
                        rgb[1].saturating_add(18),
                        rgb[2].saturating_add(18),
                        255,
                    ],
                    3 if (x + y) % 7 == 0 => [rgb[2], rgb[0], rgb[1], 255],
                    _ => rgb,
                };
                reference.extend_from_slice(&rgb);
                candidate.extend_from_slice(&changed);
            }
        }
        let map = compare_rgba8(width, height, &reference, &candidate)?;
        let actual_mean = map.pixels.iter().map(|&p| f64::from(p)).sum::<f64>()
            / f64::from(u32::try_from(map.pixels.len()).unwrap_or(1));
        assert!(
            (actual_mean - mean).abs() < 0.000_005,
            "fixture {kind}: {actual_mean}"
        );
        for (index, expected) in [
            0,
            width / 2,
            width * (height / 2) + width / 2,
            width * height - 1,
        ]
        .into_iter()
        .zip(samples)
        {
            let expected = f32::from(expected) / 255.0;
            assert!(
                (map.pixels[index] - expected).abs() < 0.002_1,
                "fixture {kind}, pixel {index}: {} vs {expected}",
                map.pixels[index]
            );
        }
    }
    Ok(())
}

#[test]
fn rgb_length_validation_covers_the_image_limit() {
    assert_eq!(compare_rgb8(0, 0, &[], &[]), Err(Error::EmptyImage));
    assert_eq!(
        compare_rgb8(MAX_IMAGE_PIXELS, 1, &[], &[]),
        Err(Error::InvalidLength {
            expected: MAX_IMAGE_PIXELS * 3,
            reference: 0,
            candidate: 0,
        })
    );
}

#[test]
fn narrow_images_match_across_formats_and_ignore_alpha() -> Result<(), Error> {
    for (width, height) in [(1, 1), (1, 17), (17, 1), (3, 5)] {
        let reference = [31, 209, 75, 32].repeat(width * height);
        let mut candidate = [31, 209, 75, 200].repeat(width * height);
        candidate[0] = 255;
        let to_rgb = |pixels: &[u8]| -> Vec<u8> {
            pixels
                .as_chunks::<4>()
                .0
                .iter()
                .flat_map(|&[r, g, b, _]| [r, g, b])
                .collect()
        };
        let a = compare_rgba8(width, height, &reference, &candidate)?;
        let b = compare_rgb8(width, height, &to_rgb(&reference), &to_rgb(&candidate))?;
        assert_eq!((a.width, a.height), (b.width, b.height));
        assert_eq!(a.pixels.len(), width * height);
        assert!(
            a.pixels
                .iter()
                .zip(&b.pixels)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
        assert!(a.pixels[0] > 0.0);
        assert_eq!(a, compare_rgba8(width, height, &candidate, &reference)?);
    }
    Ok(())
}

#[test]
fn validates_options_even_for_identical_images() {
    for pixels_per_degree in [f32::NAN, f32::INFINITY, 0.0, -2.0, 1.99, 10_000.0] {
        let options = CompareOptions {
            pixels_per_degree,
            ..CompareOptions::default()
        };
        assert_eq!(
            compare_rgb8_with(1, 1, &[0; 3], &[0; 3], options),
            Err(Error::InvalidPixelsPerDegree)
        );
    }
    for workers in [Some(0), Some(9), Some(usize::MAX)] {
        let options = CompareOptions {
            workers,
            ..CompareOptions::default()
        };
        assert_eq!(
            compare_rgba8_with(1, 1, &[0; 4], &[0; 4], options),
            Err(Error::InvalidWorkerCount)
        );
    }
}

#[test]
fn custom_viewing_geometry_matches_pinned_cpp_reference() -> Result<(), Error> {
    let (width, height) = (19, 13);
    let mut reference = Vec::new();
    let mut candidate = Vec::new();
    for y in 0..height {
        for x in 0..width {
            let rgb = [
                u8::try_from((x * 17 + y * 3 + 41) % 256).unwrap_or(0),
                u8::try_from((x * 5 + y * 19 + 53) % 256).unwrap_or(0),
                u8::try_from((x * 11 + y * 7 + 67) % 256).unwrap_or(0),
            ];
            reference.extend(rgb);
            candidate.extend(if x < 3 || y + 2 >= height {
                [250, 31, 9]
            } else {
                rgb
            });
        }
    }
    for (ppd, radii, mean, samples) in [
        (
            2.0,
            [1, 1],
            0.276_768_060_469,
            [0.967_306_44, 0.0, 0.0, 0.938_964],
        ),
        (
            32.0,
            [5, 4],
            0.340_960_851_361,
            [0.967_121_54, 0.0, 0.004_316_53, 0.904_661_54],
        ),
        (
            96.0,
            [13, 12],
            0.453_931_378_668,
            [0.970_889_7, 0.084_899_83, 0.208_735_17, 0.844_672_2],
        ),
        (
            512.0,
            [70, 63],
            0.700_866_266_180,
            [0.856_742, 0.618_468_46, 0.673_895, 0.742_924_9],
        ),
    ] {
        assert_eq!(
            [
                spatial_filter(ppd, &mut [[0.0; 4]; super::MAX_FILTER_TAPS]).len() / 2,
                feature_filter(ppd, &mut [[0.0; 3]; super::MAX_FILTER_TAPS]).len() / 2
            ],
            radii
        );
        let compare = |workers| {
            compare_rgb8_with(
                width,
                height,
                &reference,
                &candidate,
                CompareOptions {
                    pixels_per_degree: ppd,
                    workers: Some(workers),
                },
            )
        };
        let map = compare(1)?;
        assert!((map.summary().mean - mean).abs() < 0.000_005, "PPD {ppd}");
        for (i, expected) in [0, 9, 123, 246].into_iter().zip(samples) {
            assert!(
                (map.pixels[i] - expected).abs() < 0.002_1,
                "PPD {ppd}, pixel {i}"
            );
        }
        for n in [2, 3, 8] {
            assert!(
                compare(n)?
                    .pixels
                    .iter()
                    .zip(&map.pixels)
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
        }
    }
    Ok(())
}

#[test]
fn summary_and_percentile_edge_cases() {
    let make_map = |pixels: Vec<f32>| ErrorMap {
        width: pixels.len(),
        height: 1,
        pixels,
    };
    let empty = make_map(vec![]);
    assert_eq!(empty.summary(), Summary::default());
    assert_eq!(empty.percentile(50.0), 0.0);
    assert_eq!(empty.to_magma_rgb8(), [] as [u8; 0]);
    assert_eq!(empty.to_magma_rgba8(), [] as [u8; 0]);
    assert_eq!(make_map(vec![0.0; 4]).summary(), Summary::default());
    assert_eq!(make_map(vec![0.5]).percentile(99.0), 0.5);
    assert_eq!(make_map(vec![0.5]).summary().weighted_median, 0.5);
    let map = make_map(vec![1.0, 0.0, 0.5, 0.25]);
    assert_eq!(
        map.summary(),
        Summary {
            mean: 0.4375,
            min: 0.0,
            max: 1.0,
            weighted_median: 1.0
        }
    );
    assert_eq!(map.percentile(50.0), 0.375);
    assert_eq!(map.percentile(-1.0), 0.0);
    assert_eq!(map.percentile(f64::NAN), 0.0);
    assert_eq!(map.percentile(f64::INFINITY), 1.0);
    assert_eq!(map.pixels, [1.0, 0.0, 0.5, 0.25]);
    assert_eq!(
        make_map(vec![0.75, 0.25, 0.5]).summary().weighted_median,
        0.75
    );
    assert_eq!(
        make_map(vec![0.25, 0.25, 0.5]).summary().weighted_median,
        0.5
    );
}

#[test]
fn magma_rounds_and_clamps_errors() {
    let map = ErrorMap {
        width: 8,
        height: 1,
        pixels: vec![
            0.0,
            0.5,
            1.0,
            -0.1,
            1.1,
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
        ],
    };
    let low = [0, 0, 4];
    let mid = [183, 55, 121];
    let high = [252, 253, 191];
    let colors = [low, mid, high, low, high, low, high, low];
    assert_eq!(map.to_magma_rgb8(), colors.concat());
    assert_eq!(
        map.to_magma_rgba8(),
        colors.map(|[r, g, b]| [r, g, b, 255]).concat()
    );
}

#[test]
fn alpha_only_and_sparse_changes_at_both_viewing_limits() -> Result<(), Error> {
    let (width, height) = (131, 3);
    let reference = [12, 190, 44, 0].repeat(width * height);
    let alpha_only = [12, 190, 44, 255].repeat(width * height);
    let mut changed = alpha_only.clone();
    changed[0] = 244;
    for pixels_per_degree in [super::MIN_PPD, super::MAX_PPD] {
        let options = CompareOptions {
            pixels_per_degree,
            workers: Some(3),
        };
        let compare = |a, b| compare_rgba8_with(width, height, a, b, options);
        let identity = compare(&reference, &alpha_only)?;
        assert!(identity.pixels.iter().all(|&value| value.to_bits() == 0));
        let sparse = compare(&reference, &changed)?;
        assert_eq!(sparse, compare(&changed, &reference)?);
        assert!(
            sparse
                .pixels
                .iter()
                .all(|value| (0.0..=1.0).contains(value))
        );
        assert!(sparse.pixels[0] > 0.05);
    }
    Ok(())
}

#[test]
fn magma_distinguishes_the_first_half_step_from_just_below_it() {
    let half_step = 0.5_f32 / 255.0;
    let map = ErrorMap {
        width: 2,
        height: 1,
        pixels: vec![half_step.next_down(), half_step],
    };
    assert_eq!(
        map.to_magma_rgb8(),
        [crate::magma::MAGMA[0], crate::magma::MAGMA[1]].concat()
    );
}

#[test]
fn tiled_vertical_filter_preserves_clamping_and_tap_order() {
    let (width, height) = (259, 3);
    let input: Vec<f32> = (0_u16..777).map(|n| f32::from(n % 23) / 21.0).collect();
    let weights = [0.34, -0.02, 0.11, 0.81, -0.15, 0.06, 0.43];
    for (y, expected_source_rows) in [
        [0, 0, 0, 0, 1, 2, 2],
        [0, 0, 0, 1, 2, 2, 2],
        [0, 0, 1, 2, 2, 2, 2],
    ]
    .into_iter()
    .enumerate()
    {
        let mut output = vec![0.0; width];
        crate::convolve_vertical(
            &input,
            height,
            y,
            &mut output,
            &weights,
            |value, pixel, weight| value[0][0] += pixel * weight,
            |dst, value| *dst = value[0][0],
        );
        for (x, actual) in output.into_iter().enumerate() {
            let mut expected = 0.0;
            for (row, weight) in expected_source_rows.into_iter().zip(weights) {
                expected += input[row * width + x] * weight;
            }
            assert_eq!(actual.to_bits(), expected.to_bits(), "row {y}, pixel {x}");
        }
    }
}

proptest! {
    #![proptest_config(ProptestConfig {
        rng_seed: proptest::test_runner::RngSeed::Fixed(0x464c_4950),
        ..ProptestConfig::default()
    })]

    #[test]
    fn localized_changes_match_full_frame_filtering(
        (width, height) in ((35_usize..=49), (35_usize..=49)),
        changes in prop::collection::vec((0_usize..49, 0_usize..49, 0_usize..3), 1..=3),
        pixels_per_degree in prop::sample::select(vec![super::MIN_PPD, super::DEFAULT_PPD, super::MAX_PPD]),
    ) {
        let mut reference = vec![[0; 4]; width * height];
        for (i, pixel) in (0_u8..=255).cycle().zip(&mut reference) {
            *pixel = [i, i.wrapping_mul(97), i.wrapping_mul(211), 255];
        }
        let mut candidate = reference.clone();
        for (x, y, channel) in changes {
            candidate[y % height * width + x % width][channel] ^= 0x80;
        }
        candidate[0][3] = 0;
        let options = CompareOptions { pixels_per_degree, workers: Some(1) };
        let map = super::compare::<4>(width, height, reference.as_flattened(), candidate.as_flattened(), options)
            .map_err(|e| TestCaseError::fail(e.to_string()))?;
        let full = super::compare_region(width, 0..width, 0..height, &reference, &candidate, pixels_per_degree, 1)
            .map_err(|e| TestCaseError::fail(e.to_string()))?;
        prop_assert!(map.pixels.iter().zip(full).all(|(a, b)| a.to_bits() == b.to_bits()));
    }

    #[test]
    fn random_pairs_have_finite_bounded_symmetric_errors(
        (width, height, a, b) in (1_usize..=18, 1_usize..=18).prop_flat_map(|(w, h)| {
            let image = || prop::collection::vec(any::<u8>(), w * h * 3);
            (Just(w), Just(h), image(), image())
        }),
        pixels_per_degree in super::MIN_PPD..=super::MAX_PPD,
    ) {
        let options = CompareOptions { pixels_per_degree, workers: Some(1) };
        let map = compare_rgb8_with(width, height, &a, &b, options)
            .map_err(|e| TestCaseError::fail(e.to_string()))?;
        let reverse = compare_rgb8_with(width, height, &b, &a, options)
            .map_err(|e| TestCaseError::fail(e.to_string()))?;
        prop_assert_eq!(map.pixels.len(), width * height);
        prop_assert!(map.pixels.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)));
        prop_assert_eq!(map, reverse);
    }
}
