use super::geometry::{Grid, Point, distance, median};
use super::{Arm, Frame, Page, Result, check_pitch, error, shading::shading};
use crate::Gray;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CellEvidence {
    pub center: Point,
    pub dots: u8,
    pub score: f64,
    #[serde(default)]
    pub active_sites: usize,
    #[serde(default)]
    pub supported_sites: usize,
    pub supported: bool,
    pub protected: bool,
    pub tile: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Evidence {
    pub cells: Vec<CellEvidence>,
    pub supported: usize,
    pub protected: usize,
    #[serde(default)]
    pub observed_recto: usize,
    #[serde(default)]
    pub observed_verso: usize,
    #[serde(default)]
    pub bright_above: usize,
    #[serde(default)]
    pub valid_shading: usize,
}

pub fn evidence(page: &Page, pixels: &Gray, frame: &Frame) -> Result<Evidence> {
    frame.validate()?;
    page.validate()?;
    if (pixels.h, pixels.w) != (frame.valid_h, frame.valid_w) {
        return Err(error("evidence frame differs"));
    }
    let pitch = frame.native_pitch;
    let recto: Vec<_> = page
        .dots
        .iter()
        .filter(|d| d.side == "recto")
        .map(|d| d.xy)
        .collect();
    let verso: Vec<_> = page
        .dots
        .iter()
        .filter(|d| d.side == "verso")
        .map(|d| d.xy)
        .collect();
    let scaled: Vec<_> = recto.iter().map(|p| frame.forward(*p)).collect();
    let shading = shading(pixels, &scaled, pitch * (frame.fx + frame.fy) / 2.)?;
    let bright: Vec<_> = shading
        .vectors
        .iter()
        .zip(&shading.valid)
        .map(|(v, valid)| *valid && v[1] <= -0.25)
        .collect();
    let rt = Grid::new(&recto, 0.5 * pitch);
    let vt = Grid::new(&verso, 0.5 * pitch);
    let offsets = [
        [-0.5, -1.],
        [-0.5, 0.],
        [-0.5, 1.],
        [0.5, -1.],
        [0.5, 0.],
        [0.5, 1.],
    ];
    let mut cells = Vec::new();
    for cell in &page.cells {
        let mut nearby: Vec<_> = page.cells.iter().filter(|c| c.line == cell.line).collect();
        nearby.sort_by(|a, b| {
            (a.center[0] - cell.center[0])
                .abs()
                .total_cmp(&(b.center[0] - cell.center[0]).abs())
        });
        nearby.truncate(7);
        nearby.sort_by(|a, b| a.center[0].total_cmp(&b.center[0]));
        let mut angles: Vec<_> = nearby
            .windows(2)
            .filter(|p| p[1].center[0] - p[0].center[0] > pitch)
            .map(|p| (p[1].center[1] - p[0].center[1]).atan2(p[1].center[0] - p[0].center[0]))
            .collect();
        let angle = if angles.is_empty() {
            0.
        } else {
            median(&mut angles)
        };
        let (cos, sin) = (angle.cos(), angle.sin());
        let mut near = Vec::new();
        let mut conflicts = Vec::new();
        let mut occurrences = BTreeMap::<usize, usize>::new();
        for (bit, offset) in offsets.iter().enumerate() {
            if cell.dots >> bit & 1 == 0 {
                continue;
            }
            let site = [
                cell.center[0] + offset[0] * (pitch * cos) + offset[1] * (pitch * -sin),
                cell.center[1] + offset[0] * (pitch * sin) + offset[1] * (pitch * cos),
            ];
            let hits = rt.near(site, 0.5 * pitch);
            for &hit in &hits {
                *occurrences.entry(hit).or_default() += 1;
            }
            near.push(hits);
            conflicts.push(!vt.near(site, 0.5 * pitch).is_empty());
        }
        let supported_sites = near
            .iter()
            .zip(conflicts)
            .filter(|(hits, conflict)| {
                hits.len() == 1 && !conflict && occurrences[&hits[0]] == 1 && bright[hits[0]]
            })
            .count();
        let supported = cell.score >= 0.5
            && !near.is_empty()
            && supported_sites as f64 / near.len() as f64 >= 2. / 3.;
        let [x, y] = frame.forward(cell.center);
        let tile_x = (((x + 0.5) / pixels.w as f64 * 4.) as isize).clamp(0, 3) as usize;
        let tile_y = (((y + 0.5) / pixels.h as f64 * 4.) as isize).clamp(0, 3) as usize;
        cells.push(CellEvidence {
            center: cell.center,
            dots: cell.dots,
            score: cell.score,
            active_sites: near.len(),
            supported_sites,
            supported,
            protected: supported && cell.score >= 0.8,
            tile: tile_y * 4 + tile_x,
        });
    }
    Ok(Evidence {
        supported: cells.iter().filter(|c| c.supported).count(),
        protected: cells.iter().filter(|c| c.protected).count(),
        cells,
        observed_recto: recto.len(),
        observed_verso: verso.len(),
        bright_above: bright.iter().filter(|v| **v).count(),
        valid_shading: shading.valid.iter().filter(|v| **v).count(),
    })
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Comparison {
    pub eligible: bool,
    pub checks: BTreeMap<String, bool>,
    pub rejected: Vec<String>,
    pub gain: f64,
    pub net_supported: i64,
    pub new_cells: usize,
    pub new_supported: usize,
    pub protected_lost: Vec<usize>,
    pub tile_losses: BTreeMap<String, i64>,
    pub matched: usize,
}

pub fn compare(
    a: &Evidence,
    b: &Evidence,
    pitch: f64,
    identical: bool,
    has_sign: bool,
) -> Result<Comparison> {
    check_pitch(pitch)?;
    for item in [a, b] {
        if item.supported != item.cells.iter().filter(|c| c.supported).count()
            || item.protected != item.cells.iter().filter(|c| c.protected).count()
            || item
                .cells
                .iter()
                .any(|c| c.tile >= 16 || c.dots > 63 || !c.center.iter().all(|v| v.is_finite()))
        {
            return Err(error("invalid selector evidence"));
        }
    }
    let points: Vec<_> = b.cells.iter().map(|c| c.center).collect();
    let grid = Grid::new(&points, 0.5 * pitch);
    let mut pairs = Vec::new();
    for (i, cell) in a.cells.iter().enumerate() {
        for j in grid.near(cell.center, 0.5 * pitch) {
            pairs.push((distance(cell.center, points[j]), i, j));
        }
    }
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
    let mut pairing = vec![None; a.cells.len()];
    let mut inherited = vec![None; b.cells.len()];
    for (_, i, j) in pairs {
        if pairing[i].is_none() && inherited[j].is_none() {
            pairing[i] = Some(j);
            inherited[j] = Some(a.cells[i].tile);
        }
    }
    let new_cells = inherited.iter().filter(|v| v.is_none()).count();
    let new_supported = inherited
        .iter()
        .zip(&b.cells)
        .filter(|(p, c)| p.is_none() && c.supported)
        .count();
    let protected_lost: Vec<_> = a
        .cells
        .iter()
        .enumerate()
        .filter(|(i, c)| c.protected && pairing[*i].is_none_or(|j| b.cells[j].dots != c.dots))
        .map(|(i, _)| i)
        .collect();
    let mut counts = [0i64; 16];
    for c in a.cells.iter().filter(|c| c.supported) {
        counts[c.tile] += 1;
    }
    for (j, c) in b.cells.iter().enumerate().filter(|(_, c)| c.supported) {
        counts[inherited[j].unwrap_or(c.tile)] -= 1;
    }
    let tile_losses: BTreeMap<_, _> = counts
        .into_iter()
        .enumerate()
        .filter(|(_, n)| *n > 1)
        .map(|(tile, n)| (tile.to_string(), n))
        .collect();
    let net_supported = b.supported as i64 - a.supported as i64;
    let gain = net_supported as f64 / a.supported.max(10) as f64;
    let ordered = [
        ("has_sign", has_sign),
        ("changed_pixels", !identical),
        ("nonempty", !b.cells.is_empty()),
        ("protected_patterns", protected_lost.is_empty()),
        ("spatial_retention", tile_losses.is_empty()),
        ("new_coverage", new_supported >= 3),
        (
            "new_precision",
            new_cells > 0 && new_supported as f64 / new_cells as f64 >= 2. / 3.,
        ),
        ("net_coverage", net_supported >= 3 && gain > 0.05),
    ];
    Ok(Comparison {
        eligible: ordered.iter().all(|(_, v)| *v),
        rejected: ordered
            .iter()
            .filter(|(_, v)| !v)
            .map(|(k, _)| k.to_string())
            .collect(),
        checks: ordered
            .into_iter()
            .map(|(k, v)| (k.to_string(), v))
            .collect(),
        gain,
        net_supported,
        new_cells,
        new_supported,
        protected_lost,
        tile_losses,
        matched: pairing.iter().filter(|v| v.is_some()).count(),
    })
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Decision {
    pub arm: Arm,
    pub accepted: bool,
    pub eligible: Vec<Arm>,
    pub margin_rejected: Vec<Arm>,
}

pub fn decide(comparisons: &[Comparison; 3], margins: [f64; 2]) -> Result<Decision> {
    if margins.iter().any(|v| !v.is_finite() || *v < 0.05) {
        return Err(error("invalid public margins"));
    }
    let mut out = Decision {
        arm: Arm::Selected,
        accepted: false,
        eligible: Vec::new(),
        margin_rejected: Vec::new(),
    };
    let mut best = f64::NEG_INFINITY;
    for (i, (&arm, comparison)) in Arm::CANDIDATES.iter().zip(comparisons).enumerate() {
        if !comparison.gain.is_finite() {
            return Err(error("nonfinite selector gain"));
        }
        if !comparison.eligible {
            continue;
        }
        out.eligible.push(arm);
        let margin = margins[usize::from(i != 0)];
        if comparison.gain <= margin {
            out.margin_rejected.push(arm);
        } else if comparison.gain > best {
            best = comparison.gain;
            out.arm = arm;
            out.accepted = true;
        }
    }
    Ok(out)
}
