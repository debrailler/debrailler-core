//! numpy-compatible order statistics.

/// `np.median`: mean of the two middle values for even lengths. NaN-free input.
pub fn median(v: &mut [f64]) -> f64 {
    assert!(!v.is_empty());
    v.sort_by(f64::total_cmp);
    let n = v.len();
    if n % 2 == 1 { v[n / 2] } else { (v[n / 2 - 1] + v[n / 2]) / 2.0 }
}

/// `np.percentile(v, q)` with the default linear method (numpy's `_lerp`).
pub fn percentile(v: &mut [f64], q: f64) -> f64 {
    assert!(!v.is_empty());
    v.sort_by(f64::total_cmp);
    let idx = (v.len() - 1) as f64 * q / 100.0;
    let lo = idx.floor() as usize;
    let hi = (lo + 1).min(v.len() - 1);
    let t = idx - lo as f64;
    let (a, b) = (v[lo], v[hi]);
    let d = b - a;
    if t >= 0.5 { b - d * (1.0 - t) } else { a + d * t }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn median_and_percentile_match_numpy() {
        assert_eq!(median(&mut [3.0, 1.0, 2.0]), 2.0);
        assert_eq!(median(&mut [4.0, 1.0, 2.0, 3.0]), 2.5);
        // np.percentile([1, 2, 3, 4, 10], 25) == 2.0; ([1, 2, 3, 4], 25) == 1.75
        assert_eq!(percentile(&mut [10.0, 1.0, 2.0, 3.0, 4.0], 25.0), 2.0);
        assert_eq!(percentile(&mut [4.0, 3.0, 2.0, 1.0], 25.0), 1.75);
    }
}
