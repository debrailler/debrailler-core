//! Grayscale and resampling, bit-exact with Pillow (`Image.convert("L")`,
//! `Image.resize(size, Image.LANCZOS)` on 8-bit images, Resample.c / Convert.c),
//! and the canonical-scale model input of `debrailler_train.decode.to_canonical`.

/// An 8-bit grayscale image, row-major.
#[derive(Debug, Clone, PartialEq)]
pub struct Gray {
    pub data: Vec<u8>,
    pub w: usize,
    pub h: usize,
}

impl Gray {
    /// Pillow's RGB → L: ITU-R 601-2 luma in 16-bit fixed point.
    pub fn from_rgb(rgb: &[u8], w: usize, h: usize) -> Self {
        assert_eq!(rgb.len(), w * h * 3);
        Self { data: rgb.as_chunks::<3>().0.iter().map(|p| luma(p)).collect(), w, h }
    }

    /// Same from RGBA (canvas pixels); alpha is ignored, as Pillow does.
    pub fn from_rgba(rgba: &[u8], w: usize, h: usize) -> Self {
        assert_eq!(rgba.len(), w * h * 4);
        Self { data: rgba.as_chunks::<4>().0.iter().map(|p| luma(p)).collect(), w, h }
    }

    /// Decode a JPEG/PNG file with its EXIF orientation applied (Pillow's `exif_transpose`).
    #[cfg(feature = "image-io")]
    pub fn open(path: &std::path::Path) -> Result<Self, image::ImageError> {
        use image::{DynamicImage, ImageDecoder, ImageReader};
        let mut dec = ImageReader::open(path)?.with_guessed_format()?.into_decoder()?;
        let orientation = dec.orientation()?;
        let mut img = DynamicImage::from_decoder(dec)?;
        img.apply_orientation(orientation);
        let (w, h) = (img.width() as usize, img.height() as usize);
        Ok(match img {
            DynamicImage::ImageLuma8(g) => Self { data: g.into_raw(), w, h },
            other => Self::from_rgb(other.to_rgb8().as_raw(), w, h),
        })
    }
}

#[inline]
fn luma(p: &[u8]) -> u8 {
    ((u32::from(p[0]) * 19595 + u32::from(p[1]) * 38470 + u32::from(p[2]) * 7471 + 0x8000) >> 16) as u8
}

const PRECISION_BITS: u32 = 32 - 8 - 2;

fn lanczos(x: f64) -> f64 {
    fn sinc(x: f64) -> f64 {
        if x == 0.0 {
            1.0
        } else {
            let x = x * std::f64::consts::PI;
            x.sin() / x
        }
    }
    if (-3.0..3.0).contains(&x) { sinc(x) * sinc(x / 3.0) } else { 0.0 }
}

/// Pillow's `precompute_coeffs` + `normalize_coeffs_8bpc`: per output pixel,
/// (first input pixel, count, fixed-point weights).
fn coeffs(in_size: usize, out_size: usize, bilinear: bool) -> Vec<(usize, Vec<i32>)> {
    let scale = in_size as f64 / out_size as f64;
    let filterscale = scale.max(1.0);
    let support = if bilinear { filterscale } else { 3.0 * filterscale };
    let ss = 1.0 / filterscale;
    (0..out_size)
        .map(|xx| {
            let center = (xx as f64 + 0.5) * scale;
            let xmin = ((center - support + 0.5) as i64).max(0) as usize; // C casts truncate
            let xmax = ((center + support + 0.5) as i64).min(in_size as i64) as usize;
            let n = xmax.saturating_sub(xmin);
            let mut k: Vec<f64> = (0..n).map(|x| {
                let v = (x as f64 + xmin as f64 - center + 0.5) * ss;
                if bilinear { (1.0 - v.abs()).max(0.0) } else { lanczos(v) }
            }).collect();
            let ww: f64 = k.iter().sum();
            if ww != 0.0 {
                k.iter_mut().for_each(|v| *v /= ww);
            }
            let one = f64::from(1u32 << PRECISION_BITS);
            let k = k.iter().map(|&v| if v < 0.0 { (-0.5 + v * one) as i32 } else { (0.5 + v * one) as i32 }).collect();
            (xmin, k)
        })
        .collect()
}

#[inline]
fn clip8(v: i64) -> u8 {
    if v >= (1i64 << PRECISION_BITS << 8) {
        255
    } else if v <= 0 {
        0
    } else {
        (v >> PRECISION_BITS) as u8
    }
}

/// `Image.resize((w, h), Image.LANCZOS)` for an 8-bit image. Pillow 13 uses
/// vertical-first when height reduction exceeds twice width reduction; otherwise
/// horizontal-first. Each pass rounds/clips to 8 bits and skips unchanged axes.
pub fn resize_lanczos(img: &Gray, w: usize, h: usize) -> Gray {
    resize(img, w, h, false)
}

/// Pillow-exact 8-bit BILINEAR resize, including antialiasing when reducing.
pub fn resize_bilinear(img: &Gray, w: usize, h: usize) -> Gray {
    resize(img, w, h, true)
}

fn resize(img: &Gray, w: usize, h: usize, bilinear: bool) -> Gray {
    let dh = img.h.saturating_sub(h);
    if w != img.w && dh > 0 && dh > img.w.saturating_sub(w).saturating_mul(2) {
        // Single-axis recursive calls cannot enter this branch: bounded to two passes.
        let vertical = resize(img, img.w, h, bilinear);
        return resize(&vertical, w, h, bilinear);
    }
    let mut cur = img.clone();
    if w != cur.w {
        let k = coeffs(cur.w, w, bilinear);
        let mut out = vec![0u8; w * cur.h];
        for y in 0..cur.h {
            let row = &cur.data[y * cur.w..(y + 1) * cur.w];
            for (xx, (xmin, kk)) in k.iter().enumerate() {
                let mut s: i64 = 1 << (PRECISION_BITS - 1);
                for (x, &c) in kk.iter().enumerate() {
                    s += i64::from(row[xmin + x]) * i64::from(c);
                }
                out[y * w + xx] = clip8(s);
            }
        }
        cur = Gray { data: out, w, h: cur.h };
    }
    if h != cur.h {
        let k = coeffs(cur.h, h, bilinear);
        let mut out = vec![0u8; cur.w * h];
        for (yy, (ymin, kk)) in k.iter().enumerate() {
            for x in 0..cur.w {
                let mut s: i64 = 1 << (PRECISION_BITS - 1);
                for (y, &c) in kk.iter().enumerate() {
                    s += i64::from(cur.data[(ymin + y) * cur.w + x]) * i64::from(c);
                }
                out[yy * cur.w + x] = clip8(s);
            }
        }
        cur = Gray { data: out, w: cur.w, h };
    }
    cur
}

/// The model input at canonical scale.
#[derive(Debug, Clone, PartialEq)]
pub struct Canonical {
    /// f32 in [0, 1], (h, w) row-major, edge-padded to multiples of the model's input multiple.
    pub data: Vec<f32>,
    pub w: usize,
    pub h: usize,
    /// Size before padding.
    pub valid_w: usize,
    pub valid_h: usize,
    /// Canonical px per original px, per axis.
    pub fx: f64,
    pub fy: f64,
}

/// Resize so the dot pitch becomes `pitch`, scale to [0, 1], pad by edge replication.
pub fn to_canonical(img: &Gray, native_pitch: f64, pitch: f64, multiple: usize) -> Canonical {
    let f = pitch / native_pitch;
    let w = ((img.w as f64 * f).round_ties_even() as usize).max(1);
    let h = ((img.h as f64 * f).round_ties_even() as usize).max(1);
    let r = if (w, h) != (img.w, img.h) { resize_lanczos(img, w, h) } else { img.clone() };
    let (pw, ph) = (w.div_ceil(multiple) * multiple, h.div_ceil(multiple) * multiple);
    let mut data = vec![0f32; pw * ph];
    for y in 0..ph {
        let sy = y.min(h - 1);
        for x in 0..pw {
            data[y * pw + x] = f32::from(r.data[sy * w + x.min(w - 1)]) / 255.0;
        }
    }
    Canonical { data, w: pw, h: ph, valid_w: w, valid_h: h, fx: w as f64 / img.w as f64, fy: h as f64 / img.h as f64 }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn luma_matches_pillow_examples() {
        // Image.new("RGB", (1, 1), c).convert("L").getpixel((0, 0))
        assert_eq!(luma(&[255, 0, 0]), 76);
        assert_eq!(luma(&[0, 255, 0]), 150);
        assert_eq!(luma(&[0, 0, 255]), 29);
        assert_eq!(luma(&[255, 255, 255]), 255);
    }

    #[test]
    fn tall_downscale_matches_pillow_vertical_first_pass_order() {
        let data = (0..13).flat_map(|y| (0..5).map(move |x| ((37*x+53*y+11*x*y)%256) as u8)).collect();
        let img = Gray { data, w: 5, h: 13 };
        let vertical = resize_lanczos(&img, 5, 5);
        let expected = resize_lanczos(&vertical, 2, 5);
        assert_eq!(resize_lanczos(&img, 2, 5), expected);
    }

    #[test]
    fn constant_image_stays_constant_and_pads() {
        let g = Gray { data: vec![100; 37 * 23], w: 37, h: 23 };
        let r = resize_lanczos(&g, 11, 30);
        assert!(r.data.iter().all(|&v| v == 100));
        let c = to_canonical(&g, 20.0, 8.0, 16);
        assert_eq!((c.valid_w, c.valid_h, c.w, c.h), (15, 9, 16, 16)); // round(14.8), round(9.2)
        assert!(c.data.iter().all(|&v| v == 100.0 / 255.0));
    }
}
