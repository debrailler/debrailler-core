use super::geometry::{Point, numpy_sum};
use super::{Result, Sign, check_gray, check_pitch, check_points, error};
use crate::{Gray, preprocess::resize_bilinear};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Shading {
    pub vectors: Vec<Point>,
    pub valid: Vec<bool>,
    pub axis: Point,
    pub projections: Vec<f64>,
    pub observable: bool,
    pub prior: Option<Sign>,
}

pub fn shading(img: &Gray, points: &[Point], pitch: f64) -> Result<Shading> {
    check_gray(img)?;
    check_points(points)?;
    check_pitch(pitch)?;
    let w = (img.w as f64 * 8. / pitch).round_ties_even().max(8.) as usize;
    let h = (img.h as f64 * 8. / pitch).round_ties_even().max(8.) as usize;
    super::check_area(w, h, super::MAX_CANONICAL_PIXELS)?;
    let resized = resize_bilinear(img, w, h);
    let mut vectors = vec![[0.; 2]; points.len()];
    let mut valid = vec![false; points.len()];
    for (i, point) in points.iter().enumerate() {
        let x = ((point[0] + 0.5) * (w as f64 / img.w as f64) - 0.5).round_ties_even() as isize;
        let y = ((point[1] + 0.5) * (h as f64 / img.h as f64) - 0.5).round_ties_even() as isize;
        if x < 4 || y < 4 || x >= w as isize - 4 || y >= h as isize - 4 {
            continue;
        }
        valid[i] = true;
        let patch = |dx, dy| {
            let mut sum = 0.;
            for u in -1..=1 {
                for v in -1..=1 {
                    sum +=
                        f64::from(resized.data[(y + dy + v) as usize * w + (x + dx + u) as usize]);
                }
            }
            sum / 9.
        };
        let patches = [
            patch(3, 0),
            patch(-3, 0),
            patch(0, 3),
            patch(0, -3),
            patch(0, 0),
        ];
        let mean = patches.iter().sum::<f64>() / 5.;
        let std = (patches.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / 5.).sqrt() + 0.001;
        vectors[i] = [
            (patches[0] - patches[1]) / std,
            (patches[2] - patches[3]) / std,
        ];
    }
    Ok(split(vectors, valid))
}

fn split(vectors: Vec<Point>, valid: Vec<bool>) -> Shading {
    let mut moment = [0.; 3];
    for v in &vectors {
        moment[0] += v[0] * v[0];
        moment[1] += v[0] * v[1];
        moment[2] += v[1] * v[1];
    }
    let mut axis = if moment[1] == 0. {
        if moment[0] > moment[2] {
            [1., 0.]
        } else {
            [0., -1.]
        }
    } else {
        let angle = 0.5 * (2. * moment[1]).atan2(moment[0] - moment[2]);
        [angle.cos(), angle.sin()]
    };
    if (axis[1].abs() >= axis[0].abs() && axis[1] > 0.)
        || (axis[1].abs() < axis[0].abs() && axis[0] < 0.)
    {
        axis = [-axis[0], -axis[1]];
    }
    let projections: Vec<_> = vectors
        .iter()
        .map(|v| v[0] * axis[0] + v[1] * axis[1])
        .collect();
    let observable = projections.iter().zip(&valid).any(|(p, v)| *v && *p != 0.);
    let prior = if !observable || axis[1] == 0. {
        None
    } else if axis[1] < 0. {
        Some(Sign::Positive)
    } else {
        Some(Sign::Negative)
    };
    Shading {
        vectors,
        valid,
        axis,
        projections,
        observable,
        prior,
    }
}

pub fn confidence(scores: &[f64]) -> Result<f64> {
    if scores
        .iter()
        .any(|v| !v.is_finite() || !(0. ..=1.).contains(v))
    {
        return Err(error("finite confidence in [0,1] required"));
    }
    if scores.is_empty() {
        return Ok(0.);
    }
    let mut sorted = scores.to_vec();
    sorted.sort_by(f64::total_cmp);
    let n = sorted.len().div_ceil(4);
    Ok(numpy_sum(&sorted[sorted.len() - n..]) / n as f64)
}
