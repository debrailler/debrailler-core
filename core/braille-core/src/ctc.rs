//! Frozen R3 CTC decoding and source/strip geometry (no image or model dependencies).
//!
//! Pattern 0 is a literal space, not the alignment blank (64). Emission spans
//! provide approximate review locations, not calibrated cell/dot confidence.

use std::fmt;

pub const CLASSES: usize = 65;
pub const BLANK: u8 = 64;
pub const STRIDE: usize = 4;
pub const HEIGHT: usize = 32;
pub const MIDLINE: f64 = 15.5;
pub const CANONICAL_PITCH: f64 = 8.0;
pub const MARGIN: f64 = 12.0;
pub const ALIGNMENT_WARNING: &str =
    "approximate CTC emission spans, not calibrated cell geometry or confidence";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Error(pub &'static str);

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.0)
    }
}
impl std::error::Error for Error {}
pub type Result<T> = std::result::Result<T, Error>;

/// A maximal nonblank run in the greedy path. `end` is exclusive; `x` is
/// its representative strip-pixel coordinate, not a calibrated cell centre.
#[derive(Debug, Clone, PartialEq)]
pub struct Emission {
    pub pattern: u8,
    pub start: usize,
    pub end: usize,
    pub x: f64,
}

/// Decode class-major `(65, time)` raw logits, using only ceil(true_width / 4)
/// frames. Ties select the first class, just like numpy.argmax.
pub fn emissions(logits: &[f32], time: usize, true_width: usize) -> Result<Vec<Emission>> {
    let length = true_width.div_ceil(STRIDE);
    if true_width == 0
        || length > time
        || time.checked_mul(CLASSES) != Some(logits.len())
        || logits.iter().any(|v| !v.is_finite())
    {
        return Err(Error("invalid CTC logits or true width"));
    }
    let path: Vec<_> = (0..length)
        .map(|t| {
            let mut best = 0;
            for class in 1..CLASSES {
                if logits[class * time + t] > logits[best * time + t] {
                    best = class;
                }
            }
            best as u8
        })
        .collect();
    let mut result = Vec::new();
    let mut start = 0;
    while start < length {
        let pattern = path[start];
        let mut end = start + 1;
        while end < length && path[end] == pattern {
            end += 1;
        }
        if pattern != BLANK {
            let x = (STRIDE as f64 * (start as f64 + end as f64 - 1.0) / 2.0)
                .min((true_width - 1) as f64);
            result.push(Emission {
                pattern,
                start,
                end,
                x,
            });
        }
        start = end;
    }
    Ok(result)
}

/// Validated piecewise-linear centre curve in canonical pixels. Endpoints are
/// outer cell centres: the constructor adds the frozen reader's 12px margins.
/// Fields are read-only so sampling cannot receive an inconsistent transform.
#[derive(Debug, Clone, PartialEq)]
pub struct Geometry {
    source_size: [usize; 2],
    canonical_size: [usize; 2],
    scale: [f64; 2],
    curve: Vec<[f64; 2]>,
    x0: i64,
    width: usize,
}

impl Geometry {
    pub fn source_size(&self) -> [usize; 2] {
        self.source_size
    }
    pub fn canonical_size(&self) -> [usize; 2] {
        self.canonical_size
    }
    pub fn scale(&self) -> [f64; 2] {
        self.scale
    }
    pub fn curve(&self) -> &[[f64; 2]] {
        &self.curve
    }
    pub fn x0(&self) -> i64 {
        self.x0
    }
    pub fn width(&self) -> usize {
        self.width
    }
    pub fn height(&self) -> usize {
        HEIGHT
    }

    /// Strip pixel centre -> canonical pixel centre. Piecewise interpolation
    /// extends endpoint y values, matching numpy.interp (not linear extrapolation).
    pub fn to_canonical(&self, x: f64, y: f64) -> Result<[f64; 2]> {
        if !x.is_finite() || !y.is_finite() {
            return Err(Error("invalid strip coordinate"));
        }
        let cx = x + self.x0 as f64;
        let i = self.curve.partition_point(|p| p[0] <= cx);
        let center = if i == 0 {
            self.curve[0][1]
        } else if i == self.curve.len() {
            self.curve[i - 1][1]
        } else {
            let [ax, ay] = self.curve[i - 1];
            let [bx, by] = self.curve[i];
            ay + (by - ay) / (bx - ax) * (cx - ax)
        };
        let cy = y - MIDLINE + center;
        if !cx.is_finite() || !cy.is_finite() {
            return Err(Error("strip coordinate overflow"));
        }
        Ok([cx, cy])
    }
}

/// Source-pixel centre curve -> frozen R3.1 strip geometry. Resizing uses
/// Python's ties-to-even rounding and pixel-centre (half-pixel) transforms.
pub fn geometry_from_curve(
    image_size: (usize, usize),
    curve: &[[f64; 2]],
    pitch: f64,
) -> Result<Geometry> {
    let (w, h) = image_size;
    if w == 0 || h == 0 || w.checked_mul(h).is_none() {
        return Err(Error("invalid source image size"));
    }
    if !pitch.is_finite() || pitch <= 0.0 {
        return Err(Error("invalid line pitch"));
    }
    if curve.is_empty()
        || curve.iter().flatten().any(|v| !v.is_finite())
        || curve.windows(2).any(|p| p[0][0] >= p[1][0])
    {
        return Err(Error("invalid line curve"));
    }
    let mut size = [0; 2];
    for (dim, input) in size.iter_mut().zip([w, h]) {
        // Keep the operation order w*8/pitch from the reference.
        let rounded = (input as f64 * CANONICAL_PITCH / pitch)
            .round_ties_even()
            .max(1.0);
        if !rounded.is_finite() || rounded >= isize::MAX as f64 {
            return Err(Error("canonical image size overflow"));
        }
        *dim = rounded as usize;
    }
    if size[0]
        .checked_mul(size[1])
        .filter(|&n| n <= isize::MAX as usize)
        .is_none()
    {
        return Err(Error("canonical image size overflow"));
    }
    let scale = [size[0] as f64 / w as f64, size[1] as f64 / h as f64];
    let curve: Vec<_> = curve
        .iter()
        .map(|p| [(p[0] + 0.5) * scale[0] - 0.5, (p[1] + 0.5) * scale[1] - 0.5])
        .collect();
    // Bound integer pixel extents to f64's exact range before any integer cast.
    if curve
        .iter()
        .flatten()
        .any(|v| !v.is_finite() || v.abs() >= (1u64 << 52) as f64)
        || curve.windows(2).any(|p| p[0][0] >= p[1][0])
    {
        return Err(Error("canonical curve overflow"));
    }
    let x0 = (curve[0][0] - MARGIN).floor() as i64;
    let end = (curve[curve.len() - 1][0] + MARGIN).ceil() as i64;
    let width = usize::try_from(end - x0 + 1).map_err(|_| Error("strip width overflow"))?;
    if width
        .checked_mul(HEIGHT)
        .filter(|&n| n <= isize::MAX as usize)
        .is_none()
    {
        return Err(Error("strip size overflow"));
    }
    Ok(Geometry {
        source_size: [w, h],
        canonical_size: size,
        scale,
        curve,
        x0,
        width,
    })
}

/// Inverse strip transform. Returned locations may be outside the image at
/// padded edges; do not silently clip them or treat them as calibrated geometry.
pub fn to_source(geometry: &Geometry, x: f64, y: f64) -> Result<[f64; 2]> {
    let [cx, cy] = geometry.to_canonical(x, y)?;
    let point = [
        (cx + 0.5) / geometry.scale[0] - 0.5,
        (cy + 0.5) / geometry.scale[1] - 0.5,
    ];
    if point.iter().any(|v| !v.is_finite()) {
        return Err(Error("source coordinate overflow"));
    }
    Ok(point)
}

/// Decode emitted labels without whitespace normalization or dropping spaces.
pub fn emission_text(tokens: &[Emission]) -> Result<String> {
    tokens
        .iter()
        .map(|token| match token.pattern {
            0 => Ok(' '),
            1..=63 => Ok(char::from_u32(0x2800 + u32::from(token.pattern)).unwrap()),
            _ => Err(Error("invalid six-dot pattern")),
        })
        .collect()
}
