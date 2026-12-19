use std::{
    fs::File,
    io::{BufRead, BufReader, Cursor, Seek},
    path::Path,
};

use anyhow::{Result, ensure};
use image::{
    DynamicImage, ImageDecoder, Rgb, RgbImage, codecs::png::PngDecoder, imageops,
    metadata::Orientation,
};
use serde::Serialize;

pub const SIZE: usize = 2048;
const BITS: u32 = 22;

#[derive(Clone, Copy, Serialize)]
pub struct Placement {
    pub width: u32,
    pub height: u32,
    pub x: u32,
    pub y: u32,
}

fn cubic(x: f64) -> f64 {
    let x = x.abs();
    if x < 1.0 {
        (1.5 * x - 2.5) * x * x + 1.0
    } else if x < 2.0 {
        (((x - 5.0) * x + 8.0) * x - 4.0) * -0.5
    } else {
        0.0
    }
}

// Pillow's RGB bicubic resampler rounds to 8 bits after each separable pass.
// Reference: https://github.com/python-pillow/Pillow/blob/main/src/libImaging/Resample.c
fn coefficients(input: u32, output: u32) -> Vec<(u32, Vec<i32>)> {
    let scale = f64::from(input) / f64::from(output);
    let support = 2.0 * scale.max(1.0);
    let inverse = 1.0 / scale.max(1.0);
    (0..output)
        .map(|pixel| {
            let center = (f64::from(pixel) + 0.5) * scale;
            let start = (center - support + 0.5) as u32;
            let end = ((center + support + 0.5) as u32).min(input);
            let weights: Vec<_> = (start..end)
                .map(|sample| cubic((f64::from(sample) - center + 0.5) * inverse))
                .collect();
            let sum: f64 = weights.iter().sum();
            let fixed = weights
                .into_iter()
                .map(|v| (v / sum * f64::from(1u32 << BITS)).round() as i32)
                .collect();
            (start, fixed)
        })
        .collect()
}

fn resize_axis(input: RgbImage, target: u32, horizontal: bool) -> RgbImage {
    let current = if horizontal {
        input.width()
    } else {
        input.height()
    };
    if current == target {
        return input;
    }
    let (width, height) = if horizontal {
        (target, input.height())
    } else {
        (input.width(), target)
    };
    let coeffs = coefficients(current, target);
    RgbImage::from_fn(width, height, |x, y| {
        let (start, weights) = &coeffs[if horizontal { x } else { y } as usize];
        let mut sum = [1i32 << (BITS - 1); 3];
        for (i, weight) in weights.iter().enumerate() {
            let index = start + i as u32;
            let pixel = if horizontal {
                input.get_pixel(index, y)
            } else {
                input.get_pixel(x, index)
            };
            for (total, channel) in sum.iter_mut().zip(pixel.0) {
                *total += i32::from(channel) * weight;
            }
        }
        Rgb(sum.map(|value| (value >> BITS).clamp(0, 255) as u8))
    })
}

pub fn prepare(path: &Path) -> Result<(RgbImage, Placement)> {
    let (canvas, placement, _) = prepare_reader(BufReader::new(File::open(path)?), true)?;
    Ok((canvas, placement))
}

pub fn prepare_embedded(png: &[u8]) -> Result<(RgbImage, Placement, (u32, u32))> {
    prepare_reader(Cursor::new(png), false)
}

fn prepare_reader(
    reader: impl BufRead + Seek,
    apply_exif: bool,
) -> Result<(RgbImage, Placement, (u32, u32))> {
    let mut decoder = PngDecoder::new(reader)?;
    decoder.set_limits(image::Limits::default())?;
    let orientation = decoder.orientation()?;
    ensure!(
        apply_exif || orientation == Orientation::NoTransforms,
        "Embedded PNG has unsupported EXIF orientation"
    );
    let source_size = decoder.dimensions();
    let mut image = DynamicImage::from_decoder(decoder)?;
    image.apply_orientation(orientation);
    // Pillow converts 16-bit grayscale PNG to 8-bit by clipping, and uses the
    // high byte for 16-bit color PNG.
    let gray16 = matches!(image, DynamicImage::ImageLuma16(_));
    let rgba = match image {
        DynamicImage::ImageLuma16(_)
        | DynamicImage::ImageLumaA16(_)
        | DynamicImage::ImageRgb16(_)
        | DynamicImage::ImageRgba16(_) => {
            let source = image.into_rgba16();
            image::RgbaImage::from_fn(source.width(), source.height(), |x, y| {
                let [r, g, b, a] = source.get_pixel(x, y).0;
                let color = |v: u16| {
                    if gray16 {
                        v.min(255) as u8
                    } else {
                        (v >> 8) as u8
                    }
                };
                image::Rgba([color(r), color(g), color(b), (a >> 8) as u8])
            })
        }
        _ => image.into_rgba8(),
    };
    let rgb = RgbImage::from_fn(rgba.width(), rgba.height(), |x, y| {
        let [r, g, b, a] = rgba.get_pixel(x, y).0.map(u32::from);
        Rgb([r, g, b].map(|v| ((v * a + 255 * (255 - a) + 127) / 255) as u8))
    });
    let ratio = f64::from(rgb.width()) / f64::from(rgb.height());
    let side = SIZE as u32;
    let (width, height) = if ratio >= 1.0 {
        (side, (f64::from(side) / ratio).round_ties_even() as u32)
    } else {
        ((f64::from(side) * ratio).round_ties_even() as u32, side)
    };
    ensure!(
        width > 0 && height > 0,
        "PNG aspect ratio exceeds the model canvas"
    );
    let x = (f64::from(side - width) / 2.0).round_ties_even() as u32;
    let y = (f64::from(side - height) / 2.0).round_ties_even() as u32;
    let fit = resize_axis(resize_axis(rgb, width, true), height, false);
    let mut canvas = RgbImage::from_pixel(side, side, Rgb([127; 3]));
    imageops::replace(&mut canvas, &fit, i64::from(x), i64::from(y));
    Ok((
        canvas,
        Placement {
            width,
            height,
            x,
            y,
        },
        source_size,
    ))
}

pub fn normalize(image: &RgbImage) -> Vec<f32> {
    let mut pixels = vec![0.0; SIZE * SIZE * 3];
    for (i, pixel) in image.pixels().enumerate() {
        for (channel, v) in pixel.0.into_iter().enumerate() {
            pixels[channel * SIZE * SIZE + i] = f32::from(v) / 255.0 * 2.0 - 1.0;
        }
    }
    pixels
}
