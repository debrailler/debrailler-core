//! CPU-only frozen-map comparison. No model, Python binding, or dependencies.
//! stdin: channel-major little-endian f32 probabilities.
//! args: C H W stride bits|softmax fx fy valid_w valid_h native_pitch
//! stdout: JSON. Threshold is deliberately fixed to public-val calibration 0.4.
use braille_core::candidate::decode_page_candidate;
use braille_core::{DecodeParams, Head, Maps, Page, Thresholds, decode_page};
use std::io::Read;

fn number(v: f64) -> String {
    if v.is_finite() {
        v.to_string()
    } else {
        "null".into()
    }
}
fn page_json(page: &Page) -> String {
    let cells: Vec<_> = page
        .cells
        .iter()
        .map(|c| {
            format!(
                "[{},{},{},{},{},{}]",
                c.x, c.y, c.dots, c.score, c.line, c.col
            )
        })
        .collect();
    format!(
        "{{\"lines\":{:?},\"cells\":[{}],\"cell_pitch\":{}}}",
        page.lines,
        cells.join(","),
        number(page.cell_pitch)
    )
}
fn main() {
    let a: Vec<_> = std::env::args().skip(1).collect();
    assert_eq!(
        a.len(),
        10,
        "C H W stride head fx fy valid_w valid_h native_pitch"
    );
    let us = |i: usize| a[i].parse::<usize>().expect("integer argument");
    let f = |i: usize| a[i].parse::<f64>().expect("float argument");
    let (c, h, w) = (us(0), us(1), us(2));
    let head = match a[4].as_str() {
        "bits" => Head::Bits,
        "softmax" => Head::Softmax,
        _ => panic!("unknown head"),
    };
    let p = DecodeParams {
        stride: us(3),
        head,
        thr: Thresholds {
            recto: 0.4,
            verso: 0.4,
            center: 0.4,
        },
        fx: f(5),
        fy: f(6),
        valid_w: us(7),
        valid_h: us(8),
        native_pitch: f(9),
    };
    let mut bytes = Vec::new();
    std::io::stdin().read_to_end(&mut bytes).unwrap();
    assert_eq!(bytes.len(), c * h * w * 4, "input length");
    let data: Vec<_> = bytes
        .as_chunks::<4>().0.iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect();
    let maps = Maps::new(&data, c, h, w);
    let baseline = decode_page(&maps, &p);
    let candidate = decode_page_candidate(&maps, &p);
    let evidence:Vec<_>=candidate.evidence.iter().map(|e| format!(
        "{{\"geometric_dots\":{},\"agreement\":\"{:?}\",\"status\":\"{:?}\",\"anchors\":{},\"phase_margin\":{}}}",
        e.geometric_dots.map_or("null".into(),|v|v.to_string()),e.agreement,e.status,e.phase_anchor_count,
        e.phase_margin.map_or("null".into(),number))).collect();
    println!(
        "{{\"baseline\":{},\"candidate\":{},\"evidence\":[{}],\"stitched_chains\":{}}}",
        page_json(&baseline),
        page_json(&candidate.page),
        evidence.join(","),
        candidate.layout.stitched_chains
    );
}
