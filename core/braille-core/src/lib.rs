//! Debrailler post-processing (PLAN phase 2, `braille-core`).
//!
//! Input: the model's maps for one page at canonical scale. Output: cells with
//! positions, dots and confidence, linked into lines of Unicode Braille, in the
//! original image frame. The default decoder has no dependencies. The product-page feature adds serialization.
//!
//! The first version is a port of the Python reference decoder
//! (`research/debrailler_train/decode.py`, decoder B, and the line linker in
//! `research/debrailler_data/angelina.py`); `research/scripts/decoder_parity.py`
//! checks that both produce the same pages.

pub mod candidate;
pub mod cell;
pub mod ctc;
pub mod decode;
pub mod lines;
pub mod maps;
pub mod peaks;
pub mod reader_settings;
#[cfg(feature = "product-page")]
pub mod product_page;
mod stats;
pub mod vertical;

pub use candidate::{decode_page_candidate, decode_page_layout, Agreement, CandidatePage, CellEvidence, GeometryStatus};
pub use decode::{decode_page, CellOut, DecodeParams, DotOut, Head, Page, Side, Thresholds};
pub use maps::Maps;
