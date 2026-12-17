//! Port of direction_normalization.py: float32 relief, SciPy nearest edges,
//! double interpolation/weights and ties-to-even uint8 output.
use super::geometry::{Grid, Point, numpy_sum};
use super::{Result, check_gray, check_pitch, check_points, error};
use crate::Gray;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::f64::consts::PI;

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Stats {
    pub input_points: usize,
    pub merged_centres: usize,
    pub edge_skipped: usize,
    pub usable_centres: usize,
    pub angle_degrees: f64,
    pub covered_pixels: usize,
    pub overlapping_pixels: usize,
    pub clipped_pixels: usize,
    pub mean_absolute_change: f64,
    pub changed_pixels: usize,
}

pub fn rotation_angle(axis: Point, sign: f64) -> Result<f64> {
    if !axis.iter().all(|v| v.is_finite())
        || (axis[0].hypot(axis[1]) - 1.).abs() > 1e-9
        || ![-1., 1.].contains(&sign)
    {
        return Err(error("unit axis and sign +/-1 required"));
    }
    Ok((-PI / 2. - (sign * axis[1]).atan2(sign * axis[0]) + PI).rem_euclid(2. * PI) - PI)
}

pub fn merge_centres(points: &[Point], pitch: f64) -> Result<Vec<Point>> {
    check_points(points)?;
    check_pitch(pitch)?;
    let mut points = points.to_vec();
    points.sort_by(|a, b| a[0].total_cmp(&b[0]).then(a[1].total_cmp(&b[1])));
    points.dedup();
    let mut parents: Vec<usize> = (0..points.len()).collect();
    fn root(parents: &mut [usize], mut i: usize) -> usize {
        while parents[i] != i {
            parents[i] = parents[parents[i]];
            i = parents[i];
        }
        i
    }
    let radius = 0.25 * pitch;
    let grid = Grid::new(&points, radius);
    for (i, &point) in points.iter().enumerate() {
        for j in grid.near(point, radius).into_iter().filter(|&j| j > i) {
            let a = root(&mut parents, i);
            let b = root(&mut parents, j);
            parents[a.max(b)] = a.min(b);
        }
    }
    let mut groups: BTreeMap<usize, (Point, usize)> = BTreeMap::new();
    for (i, p) in points.iter().enumerate() {
        let (sum, n) = groups.entry(root(&mut parents, i)).or_default();
        sum[0] += p[0];
        sum[1] += p[1];
        *n += 1;
    }
    Ok(groups
        .values()
        .map(|(s, n)| [s[0] / *n as f64, s[1] / *n as f64])
        .collect())
}

fn gaussian(pixels: &Gray, sigma: f64) -> Vec<f32> {
    let radius = (4. * sigma + 0.5) as usize;
    let weights: Vec<f64> = (0..=2 * radius)
        .map(|i| {
            let x = i as f64 - radius as f64;
            (-0.5 / (sigma * sigma) * x * x).exp()
        })
        .collect();
    let sum = numpy_sum(&weights);
    let weights: Vec<f64> = weights.into_iter().map(|x| x / sum).collect();
    let mut source: Vec<f32> = pixels.data.iter().map(|&v| v as f32).collect();
    let mut output = vec![0f32; source.len()];
    // scipy.ndimage.gaussian_filter: axis 0, then axis 1, rounding each pass to f32.
    for vertical in [true, false] {
        for y in 0..pixels.h {
            for x in 0..pixels.w {
                let at = |offset: isize| {
                    let xx = if vertical {
                        x
                    } else {
                        (x as isize + offset).clamp(0, pixels.w as isize - 1) as usize
                    };
                    let yy = if vertical {
                        (y as isize + offset).clamp(0, pixels.h as isize - 1) as usize
                    } else {
                        y
                    };
                    f64::from(source[yy * pixels.w + xx])
                };
                // SciPy's symmetric correlate1d accumulation order.
                let mut value = at(0) * weights[radius];
                for (i, weight) in weights[..radius].iter().enumerate() {
                    let offset = i as isize - radius as isize;
                    value += (at(offset) + at(-offset)) * weight;
                }
                output[y * pixels.w + x] = value as f32;
            }
        }
        std::mem::swap(&mut source, &mut output);
    }
    source
}

fn bilinear(data: &[f32], w: usize, h: usize, x: f64, y: f64) -> f32 {
    let x = x.clamp(0., (w - 1) as f64);
    let y = y.clamp(0., (h - 1) as f64);
    let (ix, iy) = (x.floor() as usize, y.floor() as usize);
    let (dx, dy) = (x - ix as f64, y - iy as f64);
    let mut value = 0.;
    for (yy, wy) in [(iy, 1. - dy), ((iy + 1).min(h - 1), dy)] {
        for (xx, wx) in [(ix, 1. - dx), ((ix + 1).min(w - 1), dx)] {
            let mut coefficient = f64::from(data[yy * w + xx]);
            coefficient *= wy;
            coefficient *= wx;
            value += coefficient;
        }
    }
    value as f32
}

pub fn normalize(pixels: &Gray, points: &[Point], pitch: f64, angle: f64) -> Result<(Gray, Stats)> {
    check_gray(pixels)?;
    check_pitch(pitch)?;
    if !angle.is_finite() {
        return Err(error("finite angle required"));
    }
    let centres = merge_centres(points, pitch)?;
    let (radius, inner) = (0.5 * pitch, 0.35 * pitch);
    let usable: Vec<Point> = centres
        .iter()
        .copied()
        .filter(|p| {
            p[0] >= radius + 1.
                && p[0] < pixels.w as f64 - radius - 1.
                && p[1] >= radius + 1.
                && p[1] < pixels.h as f64 - radius - 1.
        })
        .collect();
    let mut stats = Stats {
        input_points: points.len(),
        merged_centres: centres.len(),
        usable_centres: usable.len(),
        edge_skipped: centres.len() - usable.len(),
        angle_degrees: angle.to_degrees(),
        ..Default::default()
    };
    let angle = (angle + PI).rem_euclid(2. * PI) - PI;
    if angle.abs() < 1e-12 || usable.is_empty() {
        return Ok((pixels.clone(), stats));
    }
    let background = gaussian(pixels, 1.5 * pitch);
    let detail: Vec<f32> = pixels
        .data
        .iter()
        .zip(background)
        .map(|(&x, b)| f32::from(x) - b)
        .collect();
    let mut delta = vec![0f32; detail.len()];
    let mut weights = vec![0f32; detail.len()];
    let mut hits = vec![0u16; detail.len()];
    let (cosine, sine) = (angle.cos(), angle.sin());
    for [cx, cy] in usable {
        let x0 = (cx - radius).floor().max(0.) as usize;
        let x1 = ((cx + radius).ceil() as usize + 1).min(pixels.w);
        let y0 = (cy - radius).floor().max(0.) as usize;
        let y1 = ((cy + radius).ceil() as usize + 1).min(pixels.h);
        for y in y0..y1 {
            for x in x0..x1 {
                let (dx, dy) = (x as f64 - cx, y as f64 - cy);
                let phase = ((dx.hypot(dy) - inner) / (radius - inner)).clamp(0., 1.);
                let alpha = (0.5 + 0.5 * (PI * phase).cos()) as f32;
                let sx = cx + cosine * dx + sine * dy;
                let sy = cy - sine * dx + cosine * dy;
                let rotated = bilinear(&detail, pixels.w, pixels.h, sx, sy);
                let i = y * pixels.w + x;
                delta[i] += alpha * (rotated - detail[i]);
                weights[i] += alpha;
                hits[i] = hits[i].wrapping_add(u16::from(alpha > 0.));
            }
        }
    }
    let mut output = pixels.clone();
    let mut change = 0u64;
    for i in 0..pixels.data.len() {
        let value = f32::from(pixels.data[i]) + delta[i] / weights[i].max(1.);
        stats.covered_pixels += usize::from(weights[i] > 0.);
        stats.overlapping_pixels += usize::from(hits[i] > 1);
        stats.clipped_pixels += usize::from(!(0. ..=255.).contains(&value));
        output.data[i] = value.round_ties_even().clamp(0., 255.) as u8;
        change += u64::from(output.data[i].abs_diff(pixels.data[i]));
        stats.changed_pixels += usize::from(output.data[i] != pixels.data[i]);
    }
    stats.mean_absolute_change = change as f64 / pixels.data.len() as f64;
    Ok((output, stats))
}
