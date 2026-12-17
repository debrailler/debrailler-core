//! Opt-in layout candidate and centre-guided geometric evidence.
//!
//! This is NOT an independent dot-only decoder: B proposes cells/line guides
//! and their spacing; recto peaks supply the horizontal two-column phase and
//! observed bits. Agreement is a consistency flag, not a calibrated probability.
//! No geometric suggestion silently replaces B's bits, centres, or detections.

use crate::decode::{BOX_H, BOX_W, DecodeParams, Head, Page, Side, decode_page};
use crate::lines::{CandidateLinked, lines_from_slots, link_lines_candidate};
use crate::maps::{Maps, N_HEAT};
use crate::stats::median;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Agreement {
    Agree,
    Disagree,
    Abstain,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GeometryStatus {
    Supported,
    InsufficientAnchors,
    AmbiguousPhase,
    OffLattice,
    NoRectoSupport,
    ConflictingPeaks,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CellEvidence {
    /// Same index as `CandidatePage.page.cells`.
    pub cell: usize,
    /// Uncalibrated 3x3 means of B's bit head; softmax heads are marginalized.
    pub bit_probabilities: [f32; 6],
    /// Original 64 means for a softmax head, otherwise None.
    pub pattern_probabilities: Option<Vec<f32>>,
    /// Observed recto peak pattern at the dot-derived column phase. None means
    /// abstention, not blank. Missing peaks are not proof of missing physical dots.
    pub geometric_dots: Option<u8>,
    /// Suggested lattice centre in original pixels, even when no recto dots hit.
    pub geometric_center: Option<[f64; 2]>,
    /// Peak scores at each geometric dot slot; None if phase is unsupported or
    /// that slot falls outside the valid image. Some(0) means no thresholded peak.
    pub recto_support: [Option<f32>; 6],
    pub agreement: Agreement,
    pub status: GeometryStatus,
    pub phase_anchor_count: usize,
    /// (best anchor support - strongest distinct phase support) / best support.
    /// Diagnostic separation, NOT probability of correctness.
    pub phase_margin: Option<f64>,
    /// Median phase residual / dot pitch, for the supporting anchors.
    pub phase_residual: Option<f64>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CandidatePage {
    /// B detections/bit decisions unchanged; only lines, gaps, line/col change.
    pub page: Page,
    pub layout: CandidateLinked,
    pub evidence: Vec<CellEvidence>,
}

/// Opt-in only; `decode_page` and its legacy tuple layout remain untouched.
pub fn decode_page_candidate(maps: &Maps, p: &DecodeParams) -> CandidatePage {
    let (page, layout) = decode_layout(maps, p);
    let evidence = geometric_evidence(maps, p, &page, &layout);
    CandidatePage { page, layout, evidence }
}

/// Selected local layout without the optional geometric-evidence computation.
pub fn decode_page_layout(maps: &Maps, p: &DecodeParams) -> Page {
    decode_layout(maps, p).0
}

fn decode_layout(maps: &Maps, p: &DecodeParams) -> (Page, CandidateLinked) {
    let mut page = decode_page(maps, p);
    let centers: Vec<_> = page.cells.iter().map(|c| [c.x, c.y]).collect();
    let layout = link_lines_candidate(&centers, BOX_W * p.native_pitch, BOX_H * p.native_pitch);
    let codes: Vec<_> = page.cells.iter().map(|c| c.dots).collect();
    let (lines, pos) = lines_from_slots(&codes, &layout.linked);
    for (c, (line, col)) in page.cells.iter_mut().zip(pos) {
        c.line = line;
        c.col = col;
    }
    page.lines = lines;
    page.skew = layout.linked.skew;
    if !page.cells.is_empty() {
        page.cell_pitch = layout.linked.cell_pitch;
    }
    (page, layout)
}

fn head_probabilities(
    maps: &Maps,
    p: &DecodeParams,
    x: f64,
    y: f64,
) -> ([f32; 6], Option<Vec<f32>>) {
    // Invert decode_page's exact half-pixel transform before the same 3x3 read.
    let cx = ((x + 0.5) * p.fx - 0.5) / p.stride as f64;
    let cy = ((y + 0.5) * p.fy - 0.5) / p.stride as f64;
    let ix = (cx.round_ties_even() as isize).clamp(1, maps.w as isize - 2) as usize;
    let iy = (cy.round_ties_even() as isize).clamp(1, maps.h as isize - 2) as usize;
    let mean = |k| {
        let mut sum = 0.0;
        for yy in iy - 1..=iy + 1 {
            for xx in ix - 1..=ix + 1 {
                sum += maps.at(k, yy, xx);
            }
        }
        sum / 9.0
    };
    let mut bits = [0.0; 6];
    if p.head == Head::Bits {
        for (b, v) in bits.iter_mut().enumerate() {
            *v = mean(N_HEAT + b);
        }
        (bits, None)
    } else {
        let patterns: Vec<_> = (0..64).map(|k| mean(N_HEAT + k)).collect();
        for (b, v) in bits.iter_mut().enumerate() {
            *v = patterns
                .iter()
                .enumerate()
                .filter(|(k, _)| k & (1 << b) != 0)
                .map(|(_, v)| *v)
                .sum();
        }
        (bits, Some(patterns))
    }
}

fn geometric_evidence(
    maps: &Maps,
    p: &DecodeParams,
    page: &Page,
    layout: &CandidateLinked,
) -> Vec<CellEvidence> {
    let dp = p.native_pitch;
    let recto: Vec<_> = page.dots.iter().filter(|d| d.side == Side::Recto).collect();
    page.cells
        .iter()
        .enumerate()
        .map(|(i, cell)| {
            let (bit_probabilities, pattern_probabilities) =
                head_probabilities(maps, p, cell.x, cell.y);
            let mut out = CellEvidence {
                cell: i,
                bit_probabilities,
                pattern_probabilities,
                geometric_dots: None,
                geometric_center: None,
                recto_support: [None; 6],
                agreement: Agreement::Abstain,
                status: GeometryStatus::InsufficientAnchors,
                phase_anchor_count: 0,
                phase_margin: None,
                phase_residual: None,
            };
            let pitch = layout.line_pitches[cell.line];
            if !dp.is_finite() || dp <= 0.0 || !pitch.is_finite() || pitch < 2.15 * dp {
                return out;
            }
            let mut near: Vec<_> = page.cells.iter().filter(|c| c.line == cell.line).collect();
            near.sort_by(|a, b| (a.x - cell.x).abs().total_cmp(&(b.x - cell.x).abs()));
            near.truncate(7);
            near.sort_by(|a, b| a.x.total_cmp(&b.x));
            let mut angles: Vec<_> = near
                .windows(2)
                .filter_map(|ab| {
                    let (dx, dy) = (ab[1].x - ab[0].x, ab[1].y - ab[0].y);
                    (dx > 0.5 * pitch && dx < 1.6 * pitch).then(|| dy.atan2(dx))
                })
                .collect();
            let angle = if angles.is_empty() {
                page.skew
            } else {
                median(&mut angles)
            };
            let (s, c) = angle.sin_cos();
            let project = |x: f64, y: f64| {
                [
                    (x - cell.x) * c + (y - cell.y) * s,
                    (y - cell.y) * c - (x - cell.x) * s,
                ]
            };
            // B supplies only the row band and local tangent, not the column phase
            // or bits. Short local windows avoid pretending a curved page is rigid.
            let points: Vec<_> = recto
                .iter()
                .filter_map(|d| {
                    let xy = project(d.x, d.y);
                    (xy[0].abs() <= 6.0 * pitch && xy[1].abs() <= 1.35 * dp)
                        .then_some((xy, d.score))
                })
                .collect();
            let mut anchors = Vec::new();
            for a in 0..points.len() {
                for b in a + 1..points.len() {
                    let (l, r) = if points[a].0[0] < points[b].0[0] {
                        (points[a].0, points[b].0)
                    } else {
                        (points[b].0, points[a].0)
                    };
                    let (dx, dy) = (r[0] - l[0], (r[1] - l[1]).abs() / dp);
                    if (dx / dp - 1.0).abs() <= 0.18
                        && dy <= 2.18
                        && (dy - dy.round()).abs() <= 0.22
                    {
                        anchors.push(0.5 * (l[0] + r[0]));
                    }
                }
            }
            anchors.sort_by(f64::total_cmp);
            // Count distinct paired columns, not multiple dot pairs in one cell.
            let mut distinct = Vec::new();
            for a in anchors {
                if distinct
                    .last()
                    .is_none_or(|last: &f64| (a - *last).abs() > 0.25 * dp)
                {
                    distinct.push(a);
                }
            }
            if distinct.len() < 2 {
                out.phase_anchor_count = distinct.len();
                return out;
            }
            let cyclic = |v: f64| v - (v / pitch).round() * pitch;
            let mut hypotheses: Vec<_> = distinct
                .iter()
                .map(|&seed| {
                    let residuals: Vec<_> = distinct
                        .iter()
                        .map(|&a| cyclic(a - seed))
                        .filter(|d| d.abs() <= 0.23 * dp)
                        .collect();
                    let adjustment = median(&mut residuals.clone());
                    let phase = seed + adjustment;
                    let error = median(
                        &mut residuals
                            .iter()
                            .map(|r| (r - adjustment).abs() / dp)
                            .collect::<Vec<_>>(),
                    );
                    (residuals.len(), error, phase)
                })
                .collect();
            hypotheses.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.total_cmp(&b.1)));
            let (support, error, phase) = hypotheses[0];
            let second = hypotheses
                .iter()
                .filter(|h| cyclic(h.2 - phase).abs() > 0.35 * dp)
                .map(|h| h.0)
                .max()
                .unwrap_or(0);
            let margin = (support - second) as f64 / support as f64;
            out.phase_anchor_count = support;
            out.phase_margin = Some(margin);
            out.phase_residual = Some(error);
            if support < 2 || support * 4 < distinct.len() * 3 || margin < 0.25 {
                out.status = GeometryStatus::AmbiguousPhase;
                return out;
            }
            let offset = cyclic(phase);
            if offset.abs() > 1.1 * dp || pitch - 2.0 * offset.abs() < 0.25 * dp {
                out.status = GeometryStatus::OffLattice;
                return out;
            }
            let gc = [cell.x + offset * c, cell.y + offset * s];
            out.geometric_center = Some(gc);
            let mut code = 0u8;
            let mut matched = Vec::new();
            for (b, slot) in out.recto_support.iter_mut().enumerate() {
                let ox = offset + if b < 3 { -0.5 * dp } else { 0.5 * dp };
                let oy = (b % 3) as f64 * dp - dp;
                let (x, y) = (cell.x + ox * c - oy * s, cell.y + ox * s + oy * c);
                let (can_x, can_y) = ((x + 0.5) * p.fx - 0.5, (y + 0.5) * p.fy - 0.5);
                if can_x < 0.0
                    || can_y < 0.0
                    || can_x >= p.valid_w as f64
                    || can_y >= p.valid_h as f64
                {
                    continue;
                }
                let hit = points
                    .iter()
                    .enumerate()
                    .filter_map(|(j, (q, score))| {
                        let dist = (q[0] - ox).hypot(q[1] - oy);
                        (dist <= 0.3 * dp).then_some((j, dist, *score))
                    })
                    .min_by(|a, b| a.1.total_cmp(&b.1));
                *slot = Some(hit.map_or(0.0, |v| v.2));
                if let Some((j, _, _)) = hit {
                    code |= 1 << b;
                    matched.push(j);
                }
            }
            if out.recto_support.iter().any(Option::is_none) {
                out.status = GeometryStatus::OffLattice;
                return out;
            }
            let conflicting = points.iter().enumerate().any(|(j, (q, _))| {
                (q[0] - offset).abs() < 0.8 * dp && q[1].abs() < 1.3 * dp && !matched.contains(&j)
            });
            if conflicting {
                out.status = GeometryStatus::ConflictingPeaks;
                return out;
            }
            if code == 0 {
                out.status = GeometryStatus::NoRectoSupport;
                return out;
            }
            out.geometric_dots = Some(code);
            out.status = GeometryStatus::Supported;
            out.agreement = if code == cell.dots {
                Agreement::Agree
            } else {
                Agreement::Disagree
            };
            out
        })
        .collect()
}
