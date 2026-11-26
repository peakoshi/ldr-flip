use std::hint::black_box;
use std::time::Duration;

use criterion::{Criterion, Throughput, criterion_group, criterion_main};
use ldr_flip::compare_rgba8;

fn full_hd(c: &mut Criterion) {
    let width = 1920_usize;
    let height = 1080_usize;
    let mut reference = vec![0_u8; width * height * 4];
    let mut candidate = vec![0_u8; reference.len()];
    for y in 0..height {
        for x in 0..width {
            let index = (y * width + x) * 4;
            // A deterministic coloured texture with sparse one-pixel differences.
            let value = u8::try_from((x * 3 + y * 7) % 192).unwrap_or(0);
            reference[index..index + 4].copy_from_slice(&[value, value / 2, value / 3, 255]);
            let changed = if x % 16 == 0 && y % 16 == 0 {
                value.saturating_add(16)
            } else {
                value
            };
            candidate[index..index + 4].copy_from_slice(&[changed, value / 2, value / 3, 255]);
        }
    }
    let mut group = c.benchmark_group("ldr_flip");
    group.sample_size(10);
    group.measurement_time(Duration::from_secs(20));
    group.throughput(Throughput::Elements(1920 * 1080));
    group.bench_function("1920x1080_rgba8", |b| {
        b.iter(|| compare_rgba8(width, height, black_box(&reference), black_box(&candidate)));
    });
    group.finish();
}

criterion_group!(benches, full_hd);
criterion_main!(benches);
