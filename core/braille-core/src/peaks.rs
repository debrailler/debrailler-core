//! Heatmap peaks: 3×3 max-pool NMS plus threshold, plateau merge, sub-pixel refinement.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Peak {
    /// Map pixels, refined by the 3×3 weighted centroid.
    pub x: f64,
    pub y: f64,
    /// Heatmap value at the peak pixel.
    pub score: f32,
}

/// Peaks of one (H, W) heatmap with value ≥ `thr`.
///
/// A pixel survives when it equals the 3×3 maximum around it (outside the map
/// counts as −∞, like `max_pool2d` padding). Equal maxima on adjacent pixels (a
/// flat top) all survive that test; of each such pair only the earlier pixel in
/// raster order is kept. The position is refined by the 3×3 centroid of the
/// heat, with zeros outside the map.
pub fn peaks(heat: &[f32], h: usize, w: usize, thr: f32) -> Vec<Peak> {
    assert_eq!(heat.len(), h * w);
    let at = |y: isize, x: isize| -> Option<f32> {
        (y >= 0 && x >= 0 && (y as usize) < h && (x as usize) < w).then(|| heat[y as usize * w + x as usize])
    };
    let mut cand = vec![false; h * w];
    for y in 0..h as isize {
        for x in 0..w as isize {
            let v = heat[y as usize * w + x as usize];
            if v < thr {
                continue;
            }
            let mut is_max = true;
            'win: for dy in -1..=1 {
                for dx in -1..=1 {
                    if let Some(u) = at(y + dy, x + dx)
                        && u > v
                    {
                        is_max = false;
                        break 'win;
                    }
                }
            }
            cand[y as usize * w + x as usize] = is_max;
        }
    }
    let is_cand = |y: isize, x: isize| y >= 0 && x >= 0 && (x as usize) < w && cand[y as usize * w + x as usize];
    let mut out = Vec::new();
    for y in 0..h as isize {
        for x in 0..w as isize {
            if !cand[y as usize * w + x as usize] {
                continue;
            }
            // dropped if an earlier (raster order) candidate is adjacent
            if is_cand(y - 1, x - 1) || is_cand(y - 1, x) || is_cand(y - 1, x + 1) || is_cand(y, x - 1) {
                continue;
            }
            let (mut sum, mut sx, mut sy) = (0f64, 0f64, 0f64);
            for dy in -1..=1isize {
                for dx in -1..=1isize {
                    let v = f64::from(at(y + dy, x + dx).unwrap_or(0.0));
                    sum += v;
                    sx += v * dx as f64;
                    sy += v * dy as f64;
                }
            }
            out.push(Peak { x: x as f64 + sx / sum, y: y as f64 + sy / sum, score: heat[y as usize * w + x as usize] });
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn single_peak_refined() {
        // 5×5 with a peak at (2, 2) and more weight to the right
        let mut m = vec![0f32; 25];
        m[2 * 5 + 2] = 1.0;
        m[2 * 5 + 3] = 0.5;
        let p = peaks(&m, 5, 5, 0.3);
        assert_eq!(p.len(), 1);
        assert!((p[0].x - (2.0 + 0.5 / 1.5)).abs() < 1e-12);
        assert_eq!(p[0].y, 2.0);
        assert_eq!(p[0].score, 1.0);
    }

    #[test]
    fn plateau_kept_once_and_threshold() {
        let mut m = vec![0f32; 25];
        m[5 + 1] = 0.8;
        m[5 + 2] = 0.8; // flat top: two equal maxima
        m[4 * 5 + 4] = 0.2; // below threshold
        let p = peaks(&m, 5, 5, 0.3);
        assert_eq!(p.len(), 1);
        assert!((p[0].x - 1.5).abs() < 1e-12);
    }
}
