//! The page's dot pitch, estimated by the model (port of `decode.estimate_pitch`).
//!
//! Run the model at candidate pitches ×1.25 apart (the training jitter is ±20%)
//! so the canonical long side spans 384–4096 px; keep the candidate with the most
//! lattice-consistent recto peaks (nearest neighbour 0.8–1.25 pitches away), then
//! refine by their median spacing. No labels involved.

use braille_core::maps::RECTO;
use braille_core::peaks::peaks;

use crate::preprocess::{to_canonical, Gray};
use crate::runner::{Model, Result};

#[path = "scale_pair.rs"]
mod pair;
#[path = "scale_search.rs"]
mod search;
pub use pair::{PairLatticeScore, pair_lattice_score};
pub use search::{CandidatePitchEstimate, ScaleStop, ScaleStrategy, estimate_pitch_candidate, estimate_pitch_candidate_with_strategy};

/// Explicit historical entry point; `estimate_pitch` remains unchanged/default.
pub fn estimate_pitch_legacy(model: &mut Model, img: &Gray, pitch: f64) -> Result<PitchEstimate> {
    estimate_pitch(model, img, pitch)
}

pub const LADDER: f64 = 1.25;
pub const CANON_LONG: (f64, f64) = (384.0, 4096.0);
pub const PEAK_THR: f32 = 0.5;

#[derive(Debug, Clone, PartialEq)]
pub struct PitchEstimate {
    pub pitch: f64,
    /// (candidate native pitch, lattice-consistent peaks) per rung of the ladder.
    pub candidates: Vec<(f64, usize)>,
    pub coarse: f64,
}

/// (count of peaks whose nearest neighbour is 0.8–1.25 `pitch` away, median of those distances).
pub fn lattice_score(recto: &[f32], h: usize, w: usize, stride: usize, pitch: f64) -> (usize, Option<f64>) {
    let pts: Vec<[f64; 2]> =
        peaks(recto, h, w, PEAK_THR).iter().map(|p| [p.x * stride as f64, p.y * stride as f64]).collect();
    if pts.len() < 3 {
        return (0, None);
    }
    // nearest neighbour through a hash grid; only distances below 1.25 pitch matter
    let cell = 1.25 * pitch;
    let key = |p: &[f64; 2]| ((p[0] / cell).floor() as i64, (p[1] / cell).floor() as i64);
    let mut grid: std::collections::HashMap<(i64, i64), Vec<usize>> = Default::default();
    for (i, p) in pts.iter().enumerate() {
        grid.entry(key(p)).or_default().push(i);
    }
    let mut ok = Vec::new();
    for (i, p) in pts.iter().enumerate() {
        let (kx, ky) = key(p);
        let mut best = f64::INFINITY;
        for dy in -1..=1 {
            for dx in -1..=1 {
                for &j in grid.get(&(kx + dx, ky + dy)).map_or(&[][..], |v| v.as_slice()) {
                    if j != i {
                        best = best.min((pts[j][0] - p[0]).hypot(pts[j][1] - p[1]));
                    }
                }
            }
        }
        if best > 0.8 * pitch && best < 1.25 * pitch {
            ok.push(best);
        }
    }
    if ok.is_empty() {
        return (0, None);
    }
    ok.sort_by(f64::total_cmp);
    let n = ok.len();
    let med = if n % 2 == 1 { ok[n / 2] } else { (ok[n / 2 - 1] + ok[n / 2]) / 2.0 };
    (n, Some(med))
}

pub fn estimate_pitch(model: &mut Model, img: &Gray, pitch: f64) -> Result<PitchEstimate> {
    let long = img.w.max(img.h) as f64;
    let (p_hi, p_lo) = (pitch * long / CANON_LONG.0, pitch * long / CANON_LONG.1);
    let mut cands = vec![];
    let mut p = p_hi;
    while p >= p_lo {
        cands.push(p);
        p /= LADDER;
    }
    let mut best: Option<(usize, Option<f64>, f64)> = None;
    let mut scores = vec![];
    for &p in &cands {
        let c = to_canonical(img, p, pitch, model.multiple);
        let maps = model.run(&c.data, c.h, c.w)?;
        let (n, med) = lattice_score(maps.view().channel(RECTO), maps.h, maps.w, c.h / maps.h, pitch);
        scores.push((p, n));
        if best.is_none_or(|b| n > b.0) {
            best = Some((n, med, p)); // first maximum, like Python's max()
        }
    }
    let (_, med, coarse) = best.unwrap_or((0, None, p_hi));
    Ok(PitchEstimate { pitch: med.map_or(coarse, |m| coarse * m / pitch), candidates: scores, coarse })
}
