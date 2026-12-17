//! Restore a word start displaced by one dot pitch only when two cells compete
//! for its successor. Preserve every detected dot, all other rows and word gaps.
use crate::decode::{BOX_H, BOX_W, CellOut, DotOut, Side};
use crate::lines::{Linked, link_observed, link_with_settings};
use crate::reader_settings::LineSettings;

/// Local cell interval bounds and site tolerance from the document settings.
#[derive(Clone, Copy, Debug)]
pub struct Alignment {
    pub min_gap: f64,
    pub max_gap: f64,
    pub gap_error: f64,
    pub support_radius: f64,
}

/// Move a center along its local down axis, keeping each raised site fixed.
/// Refuse to shift a set bit beyond the three rows of either column.
fn shifted(bits: u8, down: bool) -> Option<u8> {
    match (bits, down) {
        (0, _) => None,
        (b, true) if b & 0b001001 == 0 => Some(b >> 1),
        (b, false) if b & 0b100100 == 0 => Some(b << 1),
        _ => None,
    }
}

fn chains(linked: &Linked) -> Vec<Vec<usize>> {
    let mut rows = vec![Vec::new(); linked.line_of.len()];
    for (i, &row) in linked.line_of.iter().enumerate() {
        rows[row].push(i);
    }
    rows.retain(|row| !row.is_empty());
    for row in &mut rows {
        row.sort_by_key(|&i| linked.slot_of[i]);
    }
    rows
}

/// A proposed move must join exactly these two chains, in order, and
/// preserve all other cell memberships, line order and word boundaries.
fn valid_join(
    before: &Linked,
    after: &Linked,
    rows: &[Vec<usize>],
    a: usize,
    b: usize,
    c: usize,
) -> bool {
    let mut expected = rows.to_vec();
    let (left, right) = (before.line_of[a], before.line_of[b]);
    let mut joined = rows[left].clone();
    joined.extend(&rows[right]);
    expected[left.min(right)] = joined;
    expected.remove(left.max(right));
    if chains(after) != expected
        || after.slot_of[b] - after.slot_of[a] != 2
        || after.slot_of[c] - after.slot_of[b] != 1
    {
        return false;
    }
    rows.iter().all(|row| {
        row.windows(2).all(|p| {
            (before.slot_of[p[1]] - before.slot_of[p[0]] > 1)
                == (after.slot_of[p[1]] - after.slot_of[p[0]] > 1)
        })
    })
}

impl Alignment {
    fn supported(
        &self,
        xy: [f64; 2],
        bits: u8,
        axis: [f64; 2],
        pitch: f64,
        dots: &[DotOut],
    ) -> bool {
        for k in 0..6 {
            let u = (if k < 3 { -0.5 } else { 0.5 }) * pitch;
            let v = (k % 3 - 1) as f64 * pitch;
            let x = xy[0] + axis[0] * u - axis[1] * v;
            let y = xy[1] + axis[1] * u + axis[0] * v;
            let mut front = f64::INFINITY;
            let mut back = f64::INFINITY;
            for dot in dots {
                let d = (dot.x - x).hypot(dot.y - y);
                match dot.side {
                    Side::Recto => front = front.min(d),
                    Side::Verso => back = back.min(d),
                }
            }
            let raised = bits & (1 << k) != 0;
            if raised != (front <= self.support_radius * pitch) || (raised && back <= front) {
                return false;
            }
        }
        true
    }

    /// Report decisions to the geometry probe. The app supplies a no-op observer.
    pub(crate) fn align(
        &self,
        cells: &mut [CellOut],
        dots: &[DotOut],
        pitch: f64,
        step_px: f64,
        cfg: &LineSettings,
        mut observe: impl FnMut(usize, &'static str),
    ) -> Linked {
        let mut xy: Vec<_> = cells.iter().map(|p| [p.x, p.y]).collect();
        let (w, h) = (BOX_W * pitch, BOX_H * pitch);
        let stride = Some(step_px);
        // Keep only pairs. A third predecessor disqualifies this successor.
        let mut incoming = vec![[usize::MAX; 2]; cells.len()];
        let mut counts = vec![0usize; cells.len()];
        let before = link_observed(&xy, w, h, cfg, stride, |proposals| {
            for (i, &target) in proposals.iter().enumerate() {
                if let Some(j) = target {
                    if counts[j] < 2 {
                        incoming[j][counts[j]] = i;
                    }
                    counts[j] += 1;
                }
            }
        });
        if !counts.contains(&2) {
            return before;
        }
        let rows = chains(&before);
        let mut accepted = None;
        for (c, mut pred) in incoming.into_iter().enumerate() {
            if counts[c] != 2 {
                continue;
            }
            pred.sort_by(|&i, &j| xy[i][0].total_cmp(&xy[j][0]));
            let (a, b) = (pred[0], pred[1]);
            let left = &rows[before.line_of[a]];
            let right = &rows[before.line_of[b]];
            // The rejected link ends one chain and the winner starts the other.
            if left.last() != Some(&a)
                || !right.starts_with(&[b, c])
                || before.line_of[a] == before.line_of[b]
            {
                observe(b, "topology");
                continue;
            }
            let (dx, dy) = (xy[c][0] - xy[a][0], xy[c][1] - xy[a][1]);
            let len = dx.hypot(dy);
            let step = len / 3.;
            if !(self.min_gap..=self.max_gap).contains(&(step / pitch)) {
                observe(b, "step");
                continue;
            }
            let (ux, uy) = (dx / len, dy / len);
            let along = |i: usize| (xy[i][0] - xy[a][0]) * ux + (xy[i][1] - xy[a][1]) * uy;
            let across = |i: usize| (xy[i][1] - xy[a][1]) * ux - (xy[i][0] - xy[a][0]) * uy;
            let offset = across(b) / pitch;
            if (along(b) / step - 2.).abs() > self.gap_error
                || (offset.abs() - 1.).abs() > self.support_radius
            {
                observe(b, "offset");
                continue;
            }
            let mut support = 0;
            let mut conflict = false;
            for &i in left.iter().rev().nth(1).into_iter().chain(right.get(2)) {
                let gap = if before.line_of[i] == before.line_of[a] {
                    -along(i)
                } else {
                    along(i) - len
                };
                if (self.min_gap..=self.max_gap).contains(&(gap / pitch)) {
                    support += 1;
                    conflict |= across(i).abs() >= 0.5 * pitch;
                }
            }
            if support == 0 || conflict {
                observe(b, "neighbors");
                continue;
            }
            let Some(bits) = shifted(cells[b].dots, offset < 0.) else {
                observe(b, "mask");
                continue;
            };
            let change = -offset.signum() * pitch;
            let center = [xy[b][0] - change * uy, xy[b][1] + change * ux];
            if !self.supported(center, bits, [ux, uy], pitch, dots) {
                observe(b, "dots");
                continue;
            }
            let old = std::mem::replace(&mut xy[b], center);
            let after = link_with_settings(&xy, w, h, cfg, stride);
            xy[b] = old;
            if !valid_join(&before, &after, &rows, a, b, c) {
                observe(b, "relink");
                continue;
            }
            observe(b, "proposed");
            // A second plausible change makes the pass ambiguous. Neither is applied.
            if accepted.is_some() {
                return before;
            }
            accepted = Some((b, center, bits, after));
        }
        let Some((b, center, bits, after)) = accepted else {
            return before;
        };
        cells[b].x = center[0];
        cells[b].y = center[1];
        cells[b].dots = bits;
        observe(b, "accepted");
        after
    }
}
