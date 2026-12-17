//! Opt-in scale research. The legacy estimator remains the default.

use braille_core::peaks::peaks;

use super::PEAK_THR;

/// Evidence for the short, approximately axial dot-pair distance.
#[derive(Debug, Clone, PartialEq)]
pub struct PairLatticeScore {
    /// Canonical-pixel distance; None when there is no supported mode.
    pub pitch: Option<f64>,
    /// Distinct peaks belonging to pairs within 8% of the winning mode.
    pub support: usize,
    pub pairs: usize,
    pub peaks: usize,
}

/// Robust replacement for NN-median refinement. Missing dots remove votes rather
/// than turning diagonal neighbours into an inflated dot pitch. Only vectors
/// within 20 degrees of either page axis vote; page orientation is not estimated.
/// Pair lengths may be 0.65–1.30 times the coarse hint. At least six pairs and
/// eight distinct peaks are required; weaker evidence returns None.
/// The first (shortest) maximum wins, then an 8%-trimmed median refines the mode.
pub fn pair_lattice_score(recto: &[f32], h: usize, w: usize, stride: usize, hint: f64) -> PairLatticeScore {
    let pts: Vec<[f64; 2]> = peaks(recto, h, w, PEAK_THR)
        .into_iter()
        .filter(|p| p.x.is_finite() && p.y.is_finite())
        .map(|p| [p.x * stride as f64, p.y * stride as f64])
        .collect();
    pair_score(&pts, hint)
}

fn pair_score(pts: &[[f64; 2]], hint: f64) -> PairLatticeScore {
    let empty = PairLatticeScore {
        pitch: None,
        support: 0,
        pairs: 0,
        peaks: pts.len(),
    };
    if !hint.is_finite() || hint <= 0.0 || pts.len() < 3 {
        return empty;
    }
    let radius = 1.30 * hint;
    let key = |p: &[f64; 2]| ((p[0] / radius).floor() as i64, (p[1] / radius).floor() as i64);
    let mut grid: std::collections::HashMap<(i64, i64), Vec<usize>> = Default::default();
    for (i, p) in pts.iter().enumerate() {
        grid.entry(key(p)).or_default().push(i);
    }
    let mut pairs = Vec::new();
    for (i, p) in pts.iter().enumerate() {
        let (kx, ky) = key(p);
        for dy in -1..=1 {
            for dx in -1..=1 {
                for &j in grid.get(&(kx + dx, ky + dy)).map_or(&[][..], |v| v.as_slice()) {
                    if j <= i {
                        continue;
                    }
                    let x = (pts[j][0] - p[0]).abs();
                    let y = (pts[j][1] - p[1]).abs();
                    // tan(20deg), excludes the diagonal even if it is the NN.
                    if x.min(y) > 0.364 * x.max(y) {
                        continue;
                    }
                    let d = x.hypot(y);
                    if d >= 0.65 * hint && d <= radius {
                        pairs.push((d, i, j));
                    }
                }
            }
        }
    }
    if pairs.len() < 3 {
        return empty;
    }
    // Fixed bins bound the work: O(peaks + local pairs), not all-pairs O(N²).
    let mut hist = [0usize; 129];
    for &(d, _, _) in &pairs {
        let b = ((d / hint - 0.65) * 128.0 / 0.65).round() as usize;
        hist[b.min(128)] += 1;
    }
    let mut best = (0, 0);
    for i in 0..hist.len() {
        let n: usize = hist[i.saturating_sub(4)..(i + 5).min(hist.len())].iter().sum();
        if n > best.1 {
            best = (i, n);
        }
    }
    let mode = hint * (0.65 + best.0 as f64 * 0.65 / 128.0);
    let mut distances = Vec::new();
    let mut used = vec![false; pts.len()];
    for &(d, i, j) in &pairs {
        if (d / mode - 1.0).abs() <= 0.08 {
            distances.push(d);
            used[i] = true;
            used[j] = true;
        }
    }
    let support = used.into_iter().filter(|x| *x).count();
    if distances.len() < 6 || support < 8 {
        return empty;
    }
    distances.sort_by(f64::total_cmp);
    let n = distances.len();
    let pitch = (distances[(n - 1) / 2] + distances[n / 2]) / 2.0;
    PairLatticeScore {
        pitch: Some(pitch),
        support,
        pairs: n,
        peaks: pts.len(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rotated_thinned_braille_lattices_keep_the_axial_pitch() {
        for seed in 0..8 {
            for pitch in [6.0, 8.0, 12.0] {
                for degrees in [-15.0_f64, 0.0, 15.0] {
                    let (s, c) = degrees.to_radians().sin_cos();
                    let mut pts = Vec::new();
                    for line in 0..5 {
                        for col in 0..12 {
                            for bit in 0..6 {
                                if (line * 31 + col * 17 + bit * 7 + seed * 13 + col * bit) % 11 >= 5 {
                                    continue;
                                }
                                let x = (col as f64 * 2.4 + (bit / 3) as f64) * pitch;
                                let y = (line as f64 * 5.0 + (bit % 3) as f64) * pitch;
                                pts.push([x * c - y * s, x * s + y * c]);
                            }
                        }
                    }
                    let got = pair_score(&pts, pitch * 1.2);
                    assert!(got.support >= 8, "seed={seed}, degrees={degrees}, got={got:?}");
                    assert!((got.pitch.unwrap() / pitch - 1.0).abs() < 1e-12, "{got:?}");
                }
            }
        }
    }

    #[test]
    fn empty_or_invalid_hint_never_invents_a_pitch() {
        for hint in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert_eq!(pair_score(&[[0.0, 0.0]; 10], hint).pitch, None);
        }
        assert_eq!(pair_score(&[], 8.0).pitch, None);
    }
}
