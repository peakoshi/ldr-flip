#![forbid(unsafe_code)]

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use ldr_flip::{Summary, compare_rgb8};

const WIDTH: usize = 320;
const HEIGHT: usize = 200;

fn lerp_u8(a: u8, b: u8, num: usize, den: usize) -> u8 {
    let a_u = usize::from(a);
    let b_u = usize::from(b);
    let mixed = if b_u >= a_u {
        a_u + ((b_u - a_u) * num) / den
    } else {
        a_u - ((a_u - b_u) * num) / den
    };
    u8::try_from(mixed).unwrap_or(255)
}

fn blend_pixel(buf: &mut [u8], x: usize, y: usize, rgb: [u8; 3], alpha_255: usize) {
    if x >= WIDTH || y >= HEIGHT {
        return;
    }
    let idx = (y * WIDTH + x) * 3;
    let inv = 255 - alpha_255;
    for c in 0..3 {
        let base = usize::from(buf[idx + c]);
        let src = usize::from(rgb[c]);
        let out = (base * inv + src * alpha_255) / 255;
        buf[idx + c] = u8::try_from(out).unwrap_or(255);
    }
}

fn render_scene(include_shadow: bool, line_offset_y: usize) -> Vec<u8> {
    let mut rgb = vec![0_u8; WIDTH * HEIGHT * 3];

    // Painterly light sky wash dissolving into quiet mist ground.
    for y in 0..HEIGHT {
        let r = lerp_u8(178, 244, y, HEIGHT);
        let g = lerp_u8(224, 248, y, HEIGHT);
        let b = lerp_u8(248, 252, y, HEIGHT);
        for x in 0..WIDTH {
            let idx = (y * WIDTH + x) * 3;
            rgb[idx] = r;
            rgb[idx + 1] = g;
            rgb[idx + 2] = b;
        }
    }

    // Distant double-peak geometric ridge silhouette.
    for x in 0..WIDTH {
        let d1 = x.abs_diff(210);
        let d2 = x.abs_diff(268);
        let ridge1 = 96_usize.saturating_sub((d1 * 7) / 10);
        let ridge2 = 74_usize.saturating_sub((d2 * 6) / 10);
        let peak_h = ridge1.max(ridge2);
        let top = 148_usize.saturating_sub(peak_h);
        for y in top..148 {
            blend_pixel(&mut rgb, x, y, [120, 178, 218], 56);
        }
    }

    // Horizon ground plane.
    for y in 148..HEIGHT {
        for x in 0..WIDTH {
            let idx = (y * WIDTH + x) * 3;
            rgb[idx] = 237;
            rgb[idx + 1] = 242;
            rgb[idx + 2] = 246;
        }
    }

    let card_left = 42_usize;
    let card_right = 224_usize;
    let card_top = 42_usize;
    let card_bottom = 158_usize;

    // Optional soft elevation shadow beneath the elevated card.
    if include_shadow {
        for dy in 0..16_usize {
            let y = card_bottom + dy;
            let alpha = (44 * (16 - dy)) / 16;
            let inset = dy / 3;
            for x in (card_left + 4 + inset)..(card_right + 6 - inset) {
                blend_pixel(&mut rgb, x, y, [22, 33, 43], alpha);
            }
        }
        for dx in 0..8_usize {
            let x = card_right + dx;
            let alpha = (28 * (8 - dx)) / 8;
            for y in (card_top + 6)..(card_bottom + 4) {
                blend_pixel(&mut rgb, x, y, [22, 33, 43], alpha);
            }
        }
    }

    // Crisp elevated card surface and 1px hairline border.
    for y in card_top..card_bottom {
        for x in card_left..card_right {
            let is_border =
                x == card_left || x + 1 == card_right || y == card_top || y + 1 == card_bottom;
            let color = if is_border {
                [198, 209, 219]
            } else {
                [252, 253, 254]
            };
            blend_pixel(&mut rgb, x, y, color, 255);
        }
    }

    // Accent diamond mark inside the card header.
    let (cx, cy) = (64_usize, 66_usize);
    for y in (cy - 7)..=(cy + 7) {
        for x in (cx - 7)..=(cx + 7) {
            if x.abs_diff(cx) + y.abs_diff(cy) <= 7 {
                blend_pixel(&mut rgb, x, y, [10, 105, 182], 255);
            }
        }
    }

    // Structural header bars (simulating heading and metadata rows).
    for y in 61..67 {
        for x in 80..176 {
            blend_pixel(&mut rgb, x, y, [28, 36, 44], 255);
        }
    }
    for y in 72..76 {
        for x in 80..146 {
            blend_pixel(&mut rgb, x, y, [110, 127, 144], 255);
        }
    }

    // Thin 1px structural divider (shifted in candidate).
    let divider_y = 92 + line_offset_y;
    for x in (card_left + 16)..(card_right - 16) {
        blend_pixel(&mut rgb, x, divider_y, [10, 105, 182], 220);
    }

    // Three tabular metric bars below the divider.
    for (row, width) in [(108_usize, 128_usize), (122, 92), (136, 110)] {
        for y in row..(row + 6) {
            for x in (card_left + 16)..(card_left + 16 + width) {
                blend_pixel(&mut rgb, x, y, [42, 53, 64], 230);
            }
        }
    }

    rgb
}

fn write_ppm(path: &Path, rgb: &[u8]) -> Result<(), std::io::Error> {
    let mut file = BufWriter::new(File::create(path)?);
    write!(file, "P6\n{WIDTH} {HEIGHT}\n255\n")?;
    file.write_all(rgb)?;
    file.flush()
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let reference = render_scene(true, 0);
    let candidate = render_scene(false, 2);

    let unchanged = compare_rgb8(WIDTH, HEIGHT, &reference, &reference)?;
    let diff = compare_rgb8(WIDTH, HEIGHT, &reference, &candidate)?;
    let Summary {
        mean,
        weighted_median,
        ..
    } = diff.summary();
    let p95 = diff.percentile(95.0);

    println!(
        "Unchanged control: mean {:.4}, max {:.4}",
        unchanged.summary().mean,
        unchanged.summary().max
    );
    println!(
        "Missing shadow + 2px line shift: mean {mean:.4}, weighted median {weighted_median:.4}, p95 {p95:.4}"
    );

    if let Some(out_dir) = std::env::args_os().nth(1) {
        let dir = Path::new(&out_dir);
        std::fs::create_dir_all(dir)?;
        write_ppm(&dir.join("reference.ppm"), &reference)?;
        write_ppm(&dir.join("candidate.ppm"), &candidate)?;
        write_ppm(&dir.join("heatmap.ppm"), &diff.to_magma_rgb8())?;
    }
    Ok(())
}
