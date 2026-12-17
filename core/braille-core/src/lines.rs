//! Link cell centres into text lines, order them, and place word gaps.
//!
//! Port of `link_lines` / `lines_from_slots` (research/debrailler_data/). Each
//! cell links to its best right-hand neighbour along its *local* line direction
//! (the median nearest-right-neighbour angle around it), so curled pages bend
//! their lines instead of breaking them. Lines are ordered by the median y after
//! undoing the page skew; slots along a line are distances in cell pitches, and
//! a jump of more than one slot is a word gap.

#![allow(clippy::needless_range_loop)] // index loops mirror the numpy reference

use crate::reader_settings::LineSettings;
use crate::stats::{median, percentile};

/// Longest link along a line, × box width.
pub const MAX_GAP: f64 = LineSettings::HISTORICAL.max_gap_widths;

#[derive(Debug, Clone, PartialEq)]
pub struct Linked {
    /// Line index per cell, in reading order (before empty lines are dropped).
    pub line_of: Vec<usize>,
    /// Position along its line in cell pitches.
    pub slot_of: Vec<i64>,
    pub skew: f64,
    pub cell_pitch: f64,
}

pub fn link_lines(centers: &[[f64; 2]], box_w: f64, box_h: f64) -> Linked {
    link_with_settings(centers, box_w, box_h, &LineSettings::HISTORICAL, None)
}

pub(crate) fn link_with_settings(
    centers: &[[f64; 2]], box_w: f64, box_h: f64, settings: &LineSettings, map_step_px: Option<f64>,
) -> Linked {
    link_observed(centers, box_w, box_h, settings, map_step_px, |_| {})
}

/// Observe proposed successors before the one-predecessor rule discards competing links.
pub(crate) fn link_observed(
    centers: &[[f64; 2]], box_w: f64, box_h: f64, settings: &LineSettings, map_step_px: Option<f64>,
    observe: impl FnOnce(&[Option<usize>]),
) -> Linked {
    // Distinct maxima of the decoder's 3×3 NMS can first occur two samples apart.
    let sufficiently_forward = |distance| match map_step_px {
        Some(step) => distance >= 2.0 * step,
        None => distance > LineSettings::HISTORICAL_MIN_FORWARD_WIDTHS * box_w,
    };
    let skew_reach = settings.skew_reach_widths * box_w;
    let skew_offset = settings.skew_offset_heights * box_h;
    let max_gap = settings.max_gap_widths * box_w;
    let n = centers.len();
    if n == 0 {
        return Linked { line_of: vec![], slot_of: vec![], skew: 0.0, cell_pitch: f64::NAN };
    }
    let d = |i: usize, j: usize| [centers[j][0] - centers[i][0], centers[j][1] - centers[i][1]];

    // skew: angle to the nearest right-hand neighbour, page median and local median
    let mut angle = vec![f64::NAN; n];
    let mut short_steps = Vec::new();
    for i in 0..n {
        let mut best: Option<(f64, usize)> = None;
        for j in 0..n {
            let [dx, dy] = d(i, j);
            if sufficiently_forward(dx) && dx < skew_reach && dy.abs() < skew_offset
                && best.is_none_or(|(b, _)| dx < b)
            {
                best = Some((dx, j));
            }
        }
        if let Some((_, j)) = best {
            let [dx, dy] = d(i, j);
            angle[i] = dy.atan2(dx);
            if map_step_px.is_some() { short_steps.push(dx.hypot(dy)); }
        }
    }
    // Cover enough short steps for a local median, within the maximum link distance.
    // Sparse pages without enough neighbours already use the page-wide angle.
    let local_radius = if map_step_px.is_none() {
        LineSettings::HISTORICAL_RADIUS_WIDTHS * box_w
    } else if short_steps.len() < settings.min_local_angles {
        0.0
    } else {
        (settings.min_local_angles as f64 * median(&mut short_steps)).min(max_gap)
    };
    let has: Vec<bool> = angle.iter().map(|a| !a.is_nan()).collect();
    let mut all: Vec<f64> = angle.iter().copied().filter(|a| !a.is_nan()).collect();
    let skew = if all.is_empty() { 0.0 } else { median(&mut all) };
    let spread = |angles: &[f64], direction: f64| {
        if angles.is_empty() { return 0.0; }
        let mut deviations = angles.iter().map(|a| (a - direction).abs()).collect::<Vec<_>>();
        median(&mut deviations).tan()
    };
    let page_spread = if map_step_px.is_some() { spread(&all, skew) } else { LineSettings::HISTORICAL_SLOPE_SPREAD };
    let mut slope_spread = vec![page_spread; n];
    let mut local = vec![skew; n];
    for i in 0..n {
        let mut near: Vec<f64> = (0..n)
            .filter(|&j| has[j] && { let [dx, dy] = d(i, j); dx.hypot(dy) < local_radius })
            .map(|j| angle[j])
            .collect();
        if near.len() >= settings.min_local_angles {
            local[i] = median(&mut near);
            if map_step_px.is_some() { slope_spread[i] = spread(&near, local[i]); }
        }
    }

    // best right-hand neighbour along the local direction
    let mut right: Vec<Option<usize>> = vec![None; n];
    let mut cost = vec![f64::INFINITY; n];
    for i in 0..n {
        let (s, c) = local[i].sin_cos();
        for j in 0..n {
            let [dx, dy] = d(i, j);
            let along = dx * c + dy * s;
            let across = dy * c - dx * s;
            let tolerance = settings.offset_heights * box_h + slope_spread[i] * along;
            if sufficiently_forward(along) && along < max_gap && across.abs() < tolerance {
                let k = along + settings.across_penalty * across.abs();
                if k < cost[i] {
                    cost[i] = k;
                    right[i] = Some(j);
                }
            }
        }
    }
    observe(&right);
    // one left-hand neighbour per cell: the cheapest link wins
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| cost[a].total_cmp(&cost[b]));
    let mut left: Vec<Option<usize>> = vec![None; n];
    for &i in &order {
        match right[i] {
            Some(j) if left[j].is_none() => left[j] = Some(i),
            _ => right[i] = None,
        }
    }

    let dist = |a: usize, b: usize| { let [dx, dy] = d(a, b); dx.hypot(dy) };
    let gaps: Vec<f64> = (0..n).filter_map(|i| right[i].map(|j| dist(i, j))).collect();
    let cell_pitch = typical_gap(&gaps, box_w, settings);
    let (ss, cs) = skew.sin_cos();
    let y_deskewed: Vec<f64> = centers.iter().map(|p| p[1] * cs - p[0] * ss).collect();
    let mut chains: Vec<(f64, Vec<usize>)> = (0..n)
        .filter(|&i| left[i].is_none())
        .map(|start| {
            let mut chain = vec![start];
            while let Some(j) = right[*chain.last().unwrap()] {
                chain.push(j);
            }
            let mut ys: Vec<f64> = chain.iter().map(|&i| y_deskewed[i]).collect();
            (median(&mut ys), chain)
        })
        .collect();
    chains.sort_by(|a, b| a.0.total_cmp(&b.0)); // stable, like Python's sort
    let (mut line_of, mut slot_of) = (vec![0usize; n], vec![0i64; n]);
    for (ln, (_, chain)) in chains.iter().enumerate() {
        let mut slot = 0i64;
        for (k, &b) in chain.iter().enumerate() {
            if k > 0 {
                slot += ((dist(chain[k - 1], b) / cell_pitch).round_ties_even() as i64).max(1);
            }
            line_of[b] = ln;
            slot_of[b] = slot;
        }
    }
    Linked { line_of, slot_of, skew, cell_pitch }
}

/// Evidence for one candidate word-gap decision (indices refer to input cells).
#[derive(Debug, Clone, PartialEq)]
pub struct GapEvidence {
    pub left: usize,
    pub right: usize,
    /// Local centre-to-centre pitch, in original image pixels.
    pub pitch: f64,
    pub ratio: f64,
    /// Inferred unobserved slots, NOT proof of blank cells rather than missed detections.
    pub missing_slots: usize,
    pub pitch_samples: usize,
}

/// Opt-in linker result. The legacy `Linked` layout and API stay unchanged.
#[derive(Debug, Clone, PartialEq)]
pub struct CandidateLinked {
    pub linked: Linked,
    pub line_pitches: Vec<f64>,
    pub gaps: Vec<GapEvidence>,
    pub stitched_chains: usize,
}

/// Candidate linker: estimate spacing independently for each line and locally
/// around each gap. No language model and no insertion of unobserved cells.
pub fn link_lines_candidate(centers: &[[f64; 2]], box_w: f64, box_h: f64) -> CandidateLinked {
    let mut linked = link_lines(centers, box_w, box_h);
    let mut rows: std::collections::BTreeMap<usize, Vec<usize>> = Default::default();
    for (i, &ln) in linked.line_of.iter().enumerate() {
        rows.entry(ln).or_default().push(i);
    }
    let mut rows: Vec<Vec<usize>> = rows.into_values().collect();
    for row in &mut rows { row.sort_by_key(|&i| linked.slot_of[i]); }
    let stitched_chains = stitch_candidate_chains(centers, &mut rows, linked.skew, box_w, box_h);
    let mut gaps = Vec::new();
    let mut line_pitches = Vec::new();
    for (ln, chain) in rows.iter_mut().enumerate() {
        let distances: Vec<f64> = chain.windows(2).map(|ab| {
            let (a, b) = (centers[ab[0]], centers[ab[1]]);
            (a[0] - b[0]).hypot(a[1] - b[1])
        }).collect();
        let pitch = if distances.is_empty() { linked.cell_pitch } else { typical_gap(&distances, box_w, &LineSettings::HISTORICAL) };
        line_pitches.push(pitch);
        let mut slot = 0;
        for (k, &i) in chain.iter().enumerate() {
            if k > 0 {
                let g = k - 1;
                // Nearby short links provide a robust local metric. Exclude the
                // queried gap so that a missing cell cannot explain itself away.
                let mut near: Vec<(usize, f64)> = distances.iter().enumerate()
                    .filter(|&(j, &v)| j != g && v > 0.55 * pitch && v < 1.5 * pitch)
                    .map(|(j, &v)| (j.abs_diff(g), v)).collect();
                near.sort_by_key(|v| v.0);
                let mut samples: Vec<f64> = near.iter().take(6).map(|v| v.1).collect();
                let local = if samples.len() >= 2 { median(&mut samples) } else { pitch };
                let ratio = distances[g] / local;
                let jump = (ratio.round_ties_even() as i64).max(1);
                slot += jump;
                gaps.push(GapEvidence { left: chain[k - 1], right: i, pitch: local, ratio,
                    missing_slots: (jump - 1) as usize, pitch_samples: samples.len() });
            }
            linked.line_of[i] = ln;
            linked.slot_of[i] = slot;
        }
    }
    if !line_pitches.is_empty() {
        linked.cell_pitch = median(&mut line_pitches.clone());
    }
    CandidateLinked { linked, line_pitches, gaps, stitched_chains }
}

// Only join mutually unambiguous, non-overlapping continuations, supported by
// three cells on each side. Both endpoint tangents must predict the other end.
fn stitch_candidate_chains(centers: &[[f64; 2]], rows: &mut Vec<Vec<usize>>, skew: f64, box_w: f64, box_h: f64) -> usize {
    let (s, c) = skew.sin_cos();
    let xy: Vec<[f64; 2]> = centers.iter().map(|p| [p[0]*c+p[1]*s, p[1]*c-p[0]*s]).collect();
    let pitch = |row: &[usize]| typical_gap(&row.windows(2).map(|ab| {
        let (a, b) = (xy[ab[0]], xy[ab[1]]); (b[0]-a[0]).hypot(b[1]-a[1])
    }).collect::<Vec<_>>(), box_w, &LineSettings::HISTORICAL);
    let mut stitched = 0;
    loop {
        // A collision may strand a single cell even though a longer chain has
        // exactly its slot missing. Do not merge overlapping occupied slots.
        let mut insertions = Vec::new();
        for a in 0..rows.len() {
            if rows[a].len() < 3 { continue; }
            let p = pitch(&rows[a]);
            for b in 0..rows.len() {
                if rows[b].len() != 1 { continue; }
                let q = xy[rows[b][0]];
                for (k, ab) in rows[a].windows(2).enumerate() {
                    let (l,r) = (xy[ab[0]],xy[ab[1]]);
                    let dx = r[0]-l[0];
                    if dx < 1.6*p || dx > 2.4*p { continue; }
                    let f = (q[0]-l[0])/dx;
                    if (q[0]-l[0]-p).abs() > 0.2*p || (r[0]-q[0]-p).abs() > 0.2*p { continue; }
                    if (q[1]-(l[1]+f*(r[1]-l[1]))).abs() > 0.35*box_h { continue; }
                    insertions.push((a,b,k+1));
                }
            }
        }
        if let Some((a,b,k)) = insertions.iter().copied().find(|&(_,b,_)|
            insertions.iter().filter(|&&(_,other,_)| b==other).count()==1) {
            let orphan = rows[b][0];
            rows[a].insert(k, orphan);
            rows.remove(b);
            stitched += 1;
            continue;
        }
        let mut edges = Vec::new();
        for a in 0..rows.len() {
            for b in 0..rows.len() {
                let (ra, rb) = (&rows[a], &rows[b]);
                if a == b || ra.len() < 3 || rb.len() < 3 { continue; }
                let (aa, az) = (xy[ra[ra.len()-3]], xy[*ra.last().unwrap()]);
                let (ba, bz) = (xy[rb[0]], xy[rb[2]]);
                let dx = ba[0]-az[0];
                if dx <= 0.3*box_w || dx >= 20.0*box_w { continue; }
                let (pa, pb) = (pitch(ra), pitch(rb));
                if (pa/pb-1.0).abs() > 0.18 { continue; }
                let (ma, mb) = ((az[1]-aa[1])/(az[0]-aa[0]), (bz[1]-ba[1])/(bz[0]-ba[0]));
                if (ma-mb).abs() > 0.06 { continue; }
                let dy = ba[1]-az[1];
                if (dy-ma*dx).abs().max((dy-mb*dx).abs()) > 0.25*box_h { continue; }
                let ratio = dx/(0.5*(pa+pb));
                if (ratio-ratio.round()).abs() > 0.18 { continue; }
                edges.push((a,b));
            }
        }
        let selected = edges.iter().copied().find(|&(a,b)|
            edges.iter().filter(|&&(x,_)| x==a).count()==1 &&
            edges.iter().filter(|&&(_,y)| y==b).count()==1);
        let Some((a,b)) = selected else { break; };
        let continuation = rows[b].clone();
        rows[a].extend(continuation);
        rows.remove(b);
        stitched += 1;
    }
    rows.sort_by(|a,b| {
        let y = |r: &[usize]| median(&mut r.iter().map(|&i| xy[i][1]).collect::<Vec<_>>());
        y(a).total_cmp(&y(b))
    });
    stitched
}

/// The typical distance between adjacent cells, from right-neighbour distances.
fn typical_gap(gaps: &[f64], box_w: f64, settings: &LineSettings) -> f64 {
    if gaps.is_empty() {
        return 1.6 * box_w;
    }
    let short_reference = percentile(&mut gaps.to_vec(), settings.gap_percentile);
    let mut near: Vec<f64> = gaps.iter().copied().filter(|&g| g < settings.short_gap_ratio * short_reference).collect();
    if near.is_empty() { median(&mut gaps.to_vec()) } else { median(&mut near) }
}

/// Lines of Unicode Braille from linked cells; also each cell's (line, col) with
/// empty lines dropped. `col` counts cells only, not gaps.
pub fn lines_from_slots(dots: &[u8], linked: &Linked) -> (Vec<String>, Vec<(usize, usize)>) {
    let n = dots.len();
    let mut rows: std::collections::BTreeMap<usize, Vec<usize>> = Default::default();
    for i in 0..n {
        rows.entry(linked.line_of[i]).or_default().push(i);
    }
    let mut lines = Vec::with_capacity(rows.len());
    let mut pos = vec![(0, 0); n];
    for (new_ln, (_, mut idx)) in rows.into_iter().enumerate() {
        idx.sort_by_key(|&i| linked.slot_of[i]); // stable
        let mut s = String::new();
        let mut prev: Option<i64> = None;
        for (col, &i) in idx.iter().enumerate() {
            if prev.is_some_and(|p| linked.slot_of[i] - p > 1) {
                s.push(' ');
            }
            s.push(crate::cell::to_char(dots[i]));
            prev = Some(linked.slot_of[i]);
            pos[i] = (new_ln, col);
        }
        lines.push(s);
    }
    (lines, pos)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hybrid_minimum_separation_tracks_the_map_grid() {
        let centers = [[0.0, 0.0], [8.0, 0.0], [16.0, 0.0]];
        let layout = |step| link_with_settings(&centers, 18.0, 28.0, &LineSettings::HISTORICAL, Some(step));
        assert_eq!(layout(4.0).line_of, [0, 0, 0]);
        assert_ne!(layout(5.0).line_of, [0, 0, 0]);
    }

    #[test]
    fn two_tilted_lines_with_a_gap() {
        // two lines, 2° tilt, cell pitch 25, a word gap after the third cell of line 0
        let t = 2f64.to_radians();
        let mut pts = vec![];
        for (row, slots) in [(0, vec![0, 1, 2, 4, 5]), (1, vec![0, 1, 2, 3])] {
            for s in slots {
                let (x, y) = (100.0 + 25.0 * s as f64, 100.0 + 40.0 * row as f64);
                pts.push([x * t.cos() - y * t.sin(), x * t.sin() + y * t.cos()]);
            }
        }
        // shuffle the input order
        pts.reverse();
        let l = link_lines(&pts, 18.0, 28.0);
        assert!((l.skew - t).abs() < 1e-9);
        assert!((l.cell_pitch - 25.0).abs() < 1e-9);
        let dots: Vec<u8> = (0..pts.len() as u8).map(|i| i + 1).collect();
        let (lines, _) = lines_from_slots(&dots, &l);
        assert_eq!(lines.len(), 2);
        assert_eq!(lines[0].chars().filter(|&c| c == ' ').count(), 1);
        assert_eq!(lines[0].chars().count(), 6);
        assert_eq!(lines[1].chars().count(), 4);
    }
}
