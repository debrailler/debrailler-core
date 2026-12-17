//! The canonical serialized page and its input limits, shared by mobile and research decoders.
use crate::Side;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::io::{Error, ErrorKind, Result};

type Point = [f64; 2];

fn error(message: &'static str) -> Error {
    Error::new(ErrorKind::InvalidData, message)
}

pub const MAX_IMAGE_DIMENSION: usize = 16_384;
pub const MAX_IMAGE_PIXELS: usize = 52_000_000;
pub const MAX_CANONICAL_PIXELS: usize = 16_777_216;
pub const MAX_POINTS: usize = 200_000;

pub fn check_area(w: usize, h: usize, maximum: usize) -> Result<()> {
    if w == 0
        || h == 0
        || w > MAX_IMAGE_DIMENSION
        || h > MAX_IMAGE_DIMENSION
        || w.checked_mul(h).is_none_or(|n| n > maximum)
    {
        return Err(error("image/canonical dimensions exceed candidate limits"));
    }
    Ok(())
}

pub fn check_pitch(pitch: f64) -> Result<()> {
    if !pitch.is_finite() || pitch <= 0. {
        return Err(error("positive finite pitch required"));
    }
    Ok(())
}

pub fn check_points(points: &[Point]) -> Result<()> {
    if points.len() > MAX_POINTS
        || points
            .iter()
            .flatten()
            .any(|v| !v.is_finite() || v.abs() > 1e8)
    {
        return Err(error("invalid or excessive observed points"));
    }
    Ok(())
}

fn recto() -> String {
    "recto".into()
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Cell {
    pub center: Point,
    pub dots: u8,
    pub score: f64,
    pub line: usize,
    pub col: usize,
    #[serde(default = "recto")]
    pub side: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Dot {
    pub xy: Point,
    #[serde(default = "recto")]
    pub side: String,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Page {
    pub cells: Vec<Cell>,
    pub dots: Vec<Dot>,
    pub lines: Vec<String>,
}

impl Page {
    pub fn validate(&self) -> Result<()> {
        check_points(&self.cells.iter().map(|c| c.center).collect::<Vec<_>>())?;
        check_points(&self.dots.iter().map(|d| d.xy).collect::<Vec<_>>())?;
        if self.cells.iter().any(|c| {
            c.dots == 0
                || c.dots > 63
                || !c.score.is_finite()
                || !(0. ..=1.).contains(&c.score)
                || c.side != "recto"
        }) || self
            .dots
            .iter()
            .any(|d| d.side != "recto" && d.side != "verso")
        {
            return Err(error("invalid decoded geometry"));
        }
        Ok(())
    }

    pub fn filtered(&self) -> Result<Self> {
        self.filtered_with(5, 0.5)
    }

    /// The published legacy recipe above stays independent of the printed reader.
    pub fn filtered_with(&self, short_line_cells: usize, short_line_score: f64) -> Result<Self> {
        self.validate()?;
        let mut indexed = BTreeMap::new();
        let mut sizes = BTreeMap::<usize, usize>::new();
        for cell in &self.cells {
            if indexed.insert((cell.line, cell.col), cell).is_some() {
                return Err(error("duplicate line/column"));
            }
            *sizes.entry(cell.line).or_default() += 1;
        }
        let mut output = Self {
            dots: self.dots.clone(),
            ..Default::default()
        };
        let mut seen = 0;
        for (line, text) in self.lines.iter().enumerate() {
            let mut chars = String::new();
            let mut cells = Vec::new();
            let mut col = 0;
            for ch in text.chars() {
                if ch == ' ' {
                    chars.push(ch);
                    continue;
                }
                let cell = indexed
                    .get(&(line, col))
                    .ok_or_else(|| error("cell/text correspondence differs"))?;
                if ch as u32 != 0x2800 + u32::from(cell.dots) {
                    return Err(error("cell/text pattern differs"));
                }
                col += 1;
                seen += 1;
                if cell.score < short_line_score && sizes[&line] < short_line_cells {
                    continue;
                }
                chars.push(ch);
                let mut cell = (**cell).clone();
                cell.line = output.lines.len();
                cell.col = cells.len();
                cells.push(cell);
            }
            if !cells.is_empty() {
                output
                    .lines
                    .push(chars.split_whitespace().collect::<Vec<_>>().join(" "));
                output.cells.extend(cells);
            }
        }
        if seen != self.cells.len() {
            return Err(error("unrepresented decoded cell"));
        }
        Ok(output)
    }
}

impl From<crate::Page> for Page {
    fn from(native: crate::Page) -> Self {
        Self {
            cells: native
                .cells
                .iter()
                .map(|c| Cell {
                    center: [rounded(c.x, 2), rounded(c.y, 2)],
                    dots: c.dots,
                    score: rounded(f64::from(c.score), 3),
                    line: c.line,
                    col: c.col,
                    side: recto(),
                })
                .collect(),
            dots: native
                .dots
                .iter()
                .map(|d| Dot {
                    xy: [rounded(d.x, 2), rounded(d.y, 2)],
                    side: if d.side == Side::Recto {
                        "recto".into()
                    } else {
                        "verso".into()
                    },
                })
                .collect(),
            lines: native.lines,
        }
    }
}

fn rounded(v: f64, precision: usize) -> f64 {
    // Decimal formatting rounds the original binary value, like Python round(x,n),
    // without the extra binary rounding of round(x*10**n)/10**n.
    format!("{v:.precision$}").parse().unwrap()
}
