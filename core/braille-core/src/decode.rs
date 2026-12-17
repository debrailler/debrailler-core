//! Decoder B: cell-centre peaks, then the cell head read around each of them.

use crate::lines::{Linked, lines_from_slots, link_with_settings};
use crate::reader_settings::LineSettings;
use crate::maps::{Maps, CENTER, N_HEAT, RECTO, VERSO};
use crate::peaks::peaks;

/// Angelina "books" box size in dot pitches (RESULTS.md 0.3), used to scale the linker.
pub const BOX_W: f64 = 1.82;
pub const BOX_H: f64 = 2.76;

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Head {
    /// Six independent dot probabilities.
    Bits,
    /// 64-way softmax over the patterns.
    Softmax,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Thresholds {
    pub recto: f32,
    pub verso: f32,
    pub center: f32,
}

/// How the canonical maps relate to the original photo.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DecodeParams {
    pub stride: usize,
    pub head: Head,
    pub thr: Thresholds,
    /// Canonical px per original px, per axis (canonical x + 0.5 = (orig x + 0.5) · fx).
    pub fx: f64,
    pub fy: f64,
    /// The canonical image before padding; points beyond it are dropped.
    pub valid_w: usize,
    pub valid_h: usize,
    /// Dot pitch in original px (scales the line linker).
    pub native_pitch: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Side {
    Recto,
    Verso,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CellOut {
    /// Original image px.
    pub x: f64,
    pub y: f64,
    pub dots: u8,
    /// Cell-centre heatmap value.
    pub score: f32,
    pub line: usize,
    pub col: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub struct DotOut {
    pub x: f64,
    pub y: f64,
    pub side: Side,
    pub score: f32,
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct Page {
    pub cells: Vec<CellOut>,
    pub dots: Vec<DotOut>,
    /// Recto transcription in reading order, one space per word gap.
    pub lines: Vec<String>,
    pub skew: f64,
    pub cell_pitch: f64,
}

/// Dots of a cell centred at map pixel (cx, cy): the head averaged over the 3×3 around it.
pub fn read_cell(maps: &Maps, cx: f64, cy: f64, head: Head) -> u8 {
    let ix = (cx.round_ties_even() as isize).clamp(1, maps.w as isize - 2) as usize;
    let iy = (cy.round_ties_even() as isize).clamp(1, maps.h as isize - 2) as usize;
    let mean = |k: usize| -> f32 {
        let mut s = 0f32;
        for y in iy - 1..=iy + 1 {
            for x in ix - 1..=ix + 1 {
                s += maps.at(k, y, x);
            }
        }
        s / 9.0
    };
    match head {
        Head::Bits => (0..6).filter(|&b| mean(N_HEAT + b) > 0.5).fold(0, |d, b| d | 1 << b),
        Head::Softmax => {
            let mut best = (0u8, f32::NEG_INFINITY);
            for k in 0..64 {
                let v = mean(N_HEAT + k);
                if v > best.1 {
                    best = (k as u8, v);
                }
            }
            best.0
        }
    }
}

pub fn decode_page(maps: &Maps, p: &DecodeParams) -> Page {
    decode_with_layout(maps, p, &LineSettings::HISTORICAL, None)
}

pub fn decode_hybrid(maps: &Maps, p: &DecodeParams, settings: &LineSettings) -> Page {
    decode_with_layout(maps, p, settings, Some(p.stride as f64 / p.fx))
}

fn decode_with_layout(maps: &Maps, p: &DecodeParams, settings: &LineSettings, map_step_px: Option<f64>) -> Page {
    decode_with_linker(maps, p, |cells, _| {
        let centers: Vec<_> = cells.iter().map(|c| [c.x, c.y]).collect();
        link_with_settings(&centers, BOX_W * p.native_pitch, BOX_H * p.native_pitch, settings, map_step_px)
    })
}

/// The printed reader checks contested links before filtering short lines.
/// Keep the historical and desktop layouts independent of this mobile policy.
pub fn decode_printed(
    maps: &Maps, p: &DecodeParams, settings: &LineSettings, alignment: &crate::vertical::Alignment,
) -> Page {
    decode_with_linker(maps, p, |cells, dots| {
        alignment.align(cells, dots, p.native_pitch, p.stride as f64 / p.fx, settings, |_, _| {})
    })
}

fn decode_with_linker(
    maps: &Maps, p: &DecodeParams, link: impl FnOnce(&mut [CellOut], &[DotOut]) -> Linked,
) -> Page {
    let need = N_HEAT + if p.head == Head::Bits { 6 } else { 64 };
    assert_eq!(maps.c, need, "maps: {} channels, the head needs {need}", maps.c);
    let s = p.stride as f64;
    let (vw, vh) = (p.valid_w as f64, p.valid_h as f64);
    let back = |x: f64, y: f64| ((x + 0.5) / p.fx - 0.5, (y + 0.5) / p.fy - 0.5);
    let inside = |x: f64, y: f64| x < vw && y < vh;

    let mut dots = Vec::new();
    for (ch, thr, side) in [(RECTO, p.thr.recto, Side::Recto), (VERSO, p.thr.verso, Side::Verso)] {
        for q in peaks(maps.channel(ch), maps.h, maps.w, thr) {
            let (x, y) = (q.x * s, q.y * s);
            if inside(x, y) {
                let (x, y) = back(x, y);
                dots.push(DotOut { x, y, side, score: q.score });
            }
        }
    }
    let mut cells = Vec::new();
    for q in peaks(maps.channel(CENTER), maps.h, maps.w, p.thr.center) {
        let d = read_cell(maps, q.x, q.y, p.head);
        let (x, y) = (q.x * s, q.y * s);
        if d > 0 && inside(x, y) {
            let (x, y) = back(x, y);
            cells.push(CellOut { x, y, dots: d, score: q.score, line: 0, col: 0 });
        }
    }
    if cells.is_empty() {
        return Page { dots, ..Default::default() };
    }
    let linked = link(&mut cells, &dots);
    let codes: Vec<u8> = cells.iter().map(|c| c.dots).collect();
    let (lines, pos) = lines_from_slots(&codes, &linked);
    for (c, (ln, col)) in cells.iter_mut().zip(pos) {
        c.line = ln;
        c.col = col;
    }
    Page { cells, dots, lines, skew: linked.skew, cell_pitch: linked.cell_pitch }
}
