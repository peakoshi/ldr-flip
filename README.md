# ldr-flip

[![crates.io](https://img.shields.io/crates/v/ldr-flip.svg)](https://crates.io/crates/ldr-flip)
[![docs.rs](https://img.shields.io/docsrs/ldr-flip)](https://docs.rs/ldr-flip)
[![CI](https://github.com/peakoshi/ldr-flip/actions/workflows/ci.yml/badge.svg)](https://github.com/peakoshi/ldr-flip/actions/workflows/ci.yml)

Pure Rust port of [NVIDIA FLIP] (LDR) for perceptual image comparison in automated visual tests. It returns one error value in `0.0..=1.0` per pixel (`0.0` means identical), forbids unsafe code, and has zero runtime dependencies.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/peakoshi/ldr-flip/main/docs/flip-demo-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/peakoshi/ldr-flip/main/docs/flip-demo-light.png">
  <img alt="Reference frame, candidate frame with missing shadow and 2px line shift, and LDR FLIP Magma heatmap" src="https://raw.githubusercontent.com/peakoshi/ldr-flip/main/docs/flip-demo-light.png" width="100%">
</picture>

## Visual demo

Generate the synthetic card scene above (with a missing elevation shadow and a 2px shifted accent rule), compare the reference against itself (unchanged control) and against the modified candidate, and write `reference.ppm`, `candidate.ppm`, and `heatmap.ppm`:

```sh
cargo run --example scene_diff -- out
```

```text
Unchanged control: mean 0.0000, max 0.0000
Missing shadow + 2px line shift: mean 0.0278, weighted median 0.3374, p95 0.2799
```

For a minimal 64 x 64 synthetic square, run `cargo run --example heatmap_ppm -- heatmap.ppm`.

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

Pass equally sized, tightly packed sRGB buffers. **`compare_rgba8` ignores alpha**; composite transparent UI captures onto the same opaque background before comparing. Use `compare_rgb8` for three-byte pixels. Both default to about 67 pixels per degree. The `_with` variants take `CompareOptions` to tune viewing geometry from 2 to 512 pixels per degree and set an optional worker count. Output is bit-exact across worker counts. The maximum image area is 4096 x 2160 pixels.

## Benchmark

Run `cargo bench --bench flip` to measure a 1920 x 1080 RGBA8 pair with sparse changes on a textured background.

On Linux x86-64 with Rust 1.100.0 and eight workers, five Criterion runs gave a median of 79.226 ms (26.173 Mpx/s).

## License

BSD 3-Clause. The algorithm and Magma palette follow [NVIDIA FLIP] at revision `d3ab02a4425eb167d8a4021b382a2bafc6e6c838`. See `LICENSE` and `LICENSE-FLIP` for the copyright notices.

[NVIDIA FLIP]: https://github.com/NVlabs/FLIP/tree/d3ab02a4425eb167d8a4021b382a2bafc6e6c838
