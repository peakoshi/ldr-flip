# ldr-flip

[![crates.io](https://img.shields.io/crates/v/ldr-flip.svg)](https://crates.io/crates/ldr-flip)
[![docs.rs](https://img.shields.io/docsrs/ldr-flip)](https://docs.rs/ldr-flip)
[![CI](https://github.com/peakoshi/ldr-flip/actions/workflows/ci.yml/badge.svg)](https://github.com/peakoshi/ldr-flip/actions/workflows/ci.yml)

A pure Rust implementation of NVIDIA's LDR FLIP perceptual image metric. It
returns one error in `0.0..=1.0` per pixel, with zero indicating no difference.
The crate forbids unsafe code and has no runtime dependencies.

## Usage

```toml
[dependencies]
ldr-flip = "0.1"
```

```rust
use ldr_flip::{Summary, compare_rgba8};

fn main() -> Result<(), ldr_flip::Error> {
    let reference = [40, 80, 120, 255];
    let candidate = [44, 80, 120, 255];
    let map = compare_rgba8(1, 1, &reference, &candidate)?;
    let Summary { mean, weighted_median, .. } = map.summary();
    let p95 = map.percentile(95.0);
    println!("Mean {mean:.4}, weighted median {weighted_median:.4}, p95 {p95:.4}");

    let heatmap = map.to_magma_rgb8();
    assert_eq!(heatmap.len(), 3);
    Ok(())
}
```

Pass equally sized, tightly packed sRGB buffers. `compare_rgba8` ignores alpha.
Use `compare_rgb8` for three-byte pixels. Both default to about 67 pixels per
degree. The `_with` variants take `CompareOptions` for 2 to 512 pixels per
degree and an optional worker count. Output is bit-exact across worker counts.
The maximum image area is 4096 × 2160 pixels.

Run `cargo run --example heatmap_ppm -- heatmap.ppm` to write a Magma heatmap
as a binary PPM image.

## Benchmark

Run `cargo bench --bench flip` to measure a 1920 × 1080 RGBA8 pair with
sparse changes on a textured background.

On Linux x86-64 with Rust 1.100.0 and eight workers, five Criterion runs gave
a median of 79.226 ms (26.173 Mpx/s).

## License

BSD 3-Clause. The algorithm and Magma palette follow [NVIDIA FLIP] at
revision `d3ab02a4425eb167d8a4021b382a2bafc6e6c838`. See `LICENSE` and
`LICENSE-FLIP` for the copyright notices.

[NVIDIA FLIP]: https://github.com/NVlabs/FLIP/tree/d3ab02a4425eb167d8a4021b382a2bafc6e6c838
