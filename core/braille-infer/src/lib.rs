//! Debrailler inference (PLAN 2.3): photo → canonical scale → model maps → page.
//!
//! - [`preprocess`]: grayscale and LANCZOS resize, bit-exact with Pillow (what the
//!   model was trained and evaluated on), and the canonical-scale input.
//! - [`runner`]: the ONNX model under tract, optimized once per input size.
//! - [`scale`]: the page's dot pitch, estimated by the model itself.
//! - [`recognize`]: the whole pipeline, decoded by `braille-core`.

pub mod ctc;
pub mod ctc_bridge;
pub mod preprocess;
pub mod product;
pub mod runner;
pub mod scale;

use braille_core::{decode_page, DecodeParams, Head, Page, Thresholds};
pub use preprocess::{Canonical, Gray};
pub use runner::{Model, OwnedMaps};

/// Canonical dot pitch the model was trained at, px.
pub const CANONICAL_PITCH: f64 = 8.0;

#[derive(Debug, Clone)]
pub struct Recognized {
    pub page: Page,
    /// Dot pitch of the photo in px (given or estimated).
    pub native_pitch: f64,
}

/// Run the model on a grayscale page at `native_pitch` (estimated if None) and decode it.
pub fn recognize(model: &mut Model, img: &Gray, native_pitch: Option<f64>, thr: Thresholds) -> runner::Result<Recognized> {
    recognize_with_options(model, img, native_pitch, thr, false, true)
}

/// Explicit layout control for isolated comparisons and the selected pipeline.
pub fn recognize_with_layout(model: &mut Model, img: &Gray, native_pitch: Option<f64>,
                             thr: Thresholds, local_layout: bool) -> runner::Result<Recognized> {
    recognize_with_options(model, img, native_pitch, thr, local_layout, true)
}

/// Explicit controls retain the historical scale/decoder protocol for comparisons.
pub fn recognize_with_options(model: &mut Model, img: &Gray, native_pitch: Option<f64>,
                              thr: Thresholds, local_layout: bool, fast_scale: bool) -> runner::Result<Recognized> {
    let native_pitch = match native_pitch {
        Some(p) => p,
        None if fast_scale => scale::estimate_pitch_candidate_with_strategy(
            model, img, CANONICAL_PITCH, scale::ScaleStrategy::EarlyStopLegacy)?.pitch,
        None => scale::estimate_pitch_legacy(model, img, CANONICAL_PITCH)?.pitch,
    };
    let canon = preprocess::to_canonical(img, native_pitch, CANONICAL_PITCH, model.multiple);
    let maps = model.run(&canon.data, canon.h, canon.w)?;
    let p = DecodeParams {
        stride: canon.h / maps.h,
        head: if maps.c == 3 + 6 { Head::Bits } else { Head::Softmax },
        thr,
        fx: canon.fx,
        fy: canon.fy,
        valid_w: canon.valid_w,
        valid_h: canon.valid_h,
        native_pitch,
    };
    let page = if local_layout { braille_core::decode_page_layout(&maps.view(), &p) }
               else { decode_page(&maps.view(), &p) };
    Ok(Recognized { page, native_pitch })
}
