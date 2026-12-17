//! Deterministic spatial queries. Grid iteration never defines a tie-break.
use std::collections::HashMap;

pub type Point = [f64; 2];

pub fn distance(a: Point, b: Point) -> f64 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)).sqrt()
}

pub struct Grid {
    size: f64,
    points: Vec<Point>,
    bins: HashMap<(i64, i64), Vec<usize>>,
}

impl Grid {
    pub fn new(points: &[Point], size: f64) -> Self {
        let mut grid = Self {
            size,
            points: Vec::new(),
            bins: HashMap::new(),
        };
        for &point in points {
            grid.push(point);
        }
        grid
    }

    fn key(&self, p: Point) -> (i64, i64) {
        (
            (p[0] / self.size).floor() as i64,
            (p[1] / self.size).floor() as i64,
        )
    }

    pub fn push(&mut self, point: Point) {
        self.bins
            .entry(self.key(point))
            .or_default()
            .push(self.points.len());
        self.points.push(point);
    }

    pub fn near(&self, point: Point, radius: f64) -> Vec<usize> {
        let (x, y) = self.key(point);
        let cells = (radius / self.size).ceil() as i64;
        let mut found = Vec::new();
        for dy in -cells..=cells {
            for dx in -cells..=cells {
                let (Some(xx), Some(yy)) = (x.checked_add(dx), y.checked_add(dy)) else {
                    continue;
                };
                if let Some(indices) = self.bins.get(&(xx, yy)) {
                    for &i in indices {
                        if distance(point, self.points[i]) <= radius {
                            found.push(i);
                        }
                    }
                }
            }
        }
        found.sort_unstable();
        found
    }
}

pub fn median(values: &mut [f64]) -> f64 {
    values.sort_by(f64::total_cmp);
    let n = values.len();
    if n.is_multiple_of(2) {
        (values[n / 2 - 1] + values[n / 2]) / 2.
    } else {
        values[n / 2]
    }
}

/// NumPy's contiguous pairwise reduction for small vectors (the 3x3 peaks).
pub fn numpy_sum(values: &[f64]) -> f64 {
    if values.len() < 8 {
        return values.iter().fold(-0.0, |a, b| a + b);
    }
    if values.len() <= 128 {
        let mut accum: [f64; 8] = values[..8].try_into().unwrap();
        let stop = values.len() - values.len() % 8;
        for chunk in values[8..stop].as_chunks::<8>().0 {
            for i in 0..8 {
                accum[i] += chunk[i];
            }
        }
        let mut total = ((accum[0] + accum[1]) + (accum[2] + accum[3]))
            + ((accum[4] + accum[5]) + (accum[6] + accum[7]));
        for x in &values[stop..] {
            total += x;
        }
        total
    } else {
        let half = (values.len() / 2) / 8 * 8;
        numpy_sum(&values[..half]) + numpy_sum(&values[half..])
    }
}
