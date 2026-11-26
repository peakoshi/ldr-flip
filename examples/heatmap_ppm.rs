use std::fs::File;
use std::io::{BufWriter, Write};

use ldr_flip::{Summary, compare_rgba8};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let (width, height) = (64, 64);
    let reference = [24, 110, 160, 255].repeat(width * height);
    let mut candidate = reference.clone();
    for y in 24..40 {
        for x in 24..40 {
            candidate[(y * width + x) * 4] = 200;
        }
    }

    let map = compare_rgba8(width, height, &reference, &candidate)?;
    let Summary {
        mean,
        weighted_median,
        ..
    } = map.summary();
    println!("Mean {mean:.4}, weighted median {weighted_median:.4}");

    let path = std::env::args_os()
        .nth(1)
        .unwrap_or_else(|| "heatmap.ppm".into());
    let mut file = BufWriter::new(File::create(path)?);
    write!(file, "P6\n{width} {height}\n255\n")?;
    file.write_all(&map.to_magma_rgb8())?;
    file.flush()?;
    Ok(())
}
