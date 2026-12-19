// SPDX-License-Identifier: MIT

//! Current Document pipeline with a model-independent, synchronous tile provider.
//! The caller supplies upright, rectified RGBA; this API does not find page corners.

#[cfg(feature = "onnx")]
mod onnx;
#[cfg(feature = "onnx")]
pub use onnx::OnnxTileProvider;

use braille_ffi::{DBResult, db_valid_source_size};
use serde::Deserialize;
use std::ffi::{CStr, CString, c_char, c_void};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::slice;

pub const TILE_SIZE: usize = 1024;
pub const MAP_SIZE: usize = 256;
pub const MAP_HEADS: usize = 9;
pub const RGB_BYTES: usize = TILE_SIZE * TILE_SIZE * 3;
pub const PROBABILITIES: usize = MAP_SIZE * MAP_SIZE * MAP_HEADS;
pub const SETTINGS_JSON: &str =
    include_str!("../../../Sources/DebraillerInference/Resources/document-settings.json");

#[repr(i32)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PageSide {
    #[default]
    Unknown = 0,
    Single = 1,
    Double = 2,
}

#[repr(i32)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Orientation {
    #[default]
    Auto = -1,
    Original = 0,
    Right = 1,
    HalfTurn = 2,
    Left = 3,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct ReadOptions {
    pub side: PageSide,
    pub orientation: Orientation,
    pub full_sheet: bool,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Page {
    pub width: usize,
    pub height: usize,
    pub quarter_turns: u8,
    /// Native ABI stores a 0/1 integer to avoid backend-specific boolean serialization.
    pub orientation_retried: u8,
    pub lines: Vec<String>,
    pub cells: Vec<Cell>,
    pub dots: Vec<Dot>,
}

impl Page {
    /// Unicode Braille lines joined with newline characters.
    pub fn text(&self) -> String {
        self.lines.join("\n")
    }
}

#[derive(Debug, Deserialize)]
pub struct Cell {
    pub center: [f64; 2],
    pub dots: u8,
    pub score: f64,
    pub line: usize,
    pub col: usize,
    pub side: String,
}

#[derive(Debug, Deserialize)]
pub struct Dot {
    pub xy: [f64; 2],
    pub side: String,
}

#[derive(Debug)]
pub enum ReadError<E> {
    InvalidRaster,
    Provider(E),
    CallbackPanicked,
    Native { status: i32, message: String },
    InvalidResponse(serde_json::Error),
}

impl<E: std::fmt::Display> std::fmt::Display for ReadError<E> {
    fn fmt(&self, out: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidRaster => out.write_str("Invalid RGBA raster dimensions or buffer length"),
            Self::Provider(e) => write!(out, "Tile provider failed: {e}"),
            Self::CallbackPanicked => out.write_str("A Document reader callback panicked"),
            Self::Native { status, message } => write!(out, "Native reader {status}: {message}"),
            Self::InvalidResponse(e) => write!(out, "Invalid native response: {e}"),
        }
    }
}

// A provider can report a displayable error such as tract's anyhow::Error.
impl<E: std::fmt::Debug + std::fmt::Display + 'static> std::error::Error for ReadError<E> {}

type PredictFn = extern "C" fn(*mut c_void, *const u8, *mut f32) -> i32;
type ProgressFn = extern "C" fn(*mut c_void, f64);

unsafe extern "C" {
    fn db_read_printed_oriented(
        rgba: *const u8,
        count: usize,
        width: i32,
        height: i32,
        side: i32,
        full_sheet: i32,
        orientation: i32,
        settings: *const c_char,
        predict: PredictFn,
        progress: ProgressFn,
        context: *mut c_void,
    ) -> DBResult;
    fn db_printed_text_free(text: *mut c_char);
}

struct Response(DBResult);

impl Drop for Response {
    fn drop(&mut self) {
        // Only this owner releases the C++ result, with its matching allocator.
        unsafe { db_printed_text_free(self.0.text) };
    }
}

struct Callbacks<P, G, E> {
    predict: P,
    progress: G,
    failure: Option<ReadError<E>>,
}

extern "C" fn predict_trampoline<P, G, E>(
    context: *mut c_void,
    rgb: *const u8,
    maps: *mut f32,
) -> i32
where
    P: FnMut(&[u8], &mut [f32]) -> Result<(), E>,
{
    // The native pipeline guarantees these buffers for the duration of a synchronous call.
    let callbacks = unsafe { &mut *context.cast::<Callbacks<P, G, E>>() };
    if callbacks.failure.is_some() {
        return 1;
    }
    let outcome = catch_unwind(AssertUnwindSafe(|| {
        // C++ may provide uninitialized float storage. Initialize it before exposing a Rust
        // float slice; NaN makes incomplete providers fail the native probability check.
        let rgb = unsafe { slice::from_raw_parts(rgb, RGB_BYTES) };
        let maps = unsafe {
            std::ptr::write_bytes(maps, 0xff, PROBABILITIES);
            slice::from_raw_parts_mut(maps, PROBABILITIES)
        };
        (callbacks.predict)(rgb, maps)
    }));
    callbacks.failure = match outcome {
        Ok(Ok(())) => return 0,
        Ok(Err(e)) => Some(ReadError::Provider(e)),
        Err(payload) => {
            // A custom panic payload may itself panic on drop; do not unwind into C++.
            std::mem::forget(payload);
            Some(ReadError::CallbackPanicked)
        }
    };
    1
}

extern "C" fn progress_trampoline<P, G, E>(context: *mut c_void, value: f64)
where
    G: FnMut(f64),
{
    let callbacks = unsafe { &mut *context.cast::<Callbacks<P, G, E>>() };
    if callbacks.failure.is_some() {
        return;
    }
    if let Err(payload) = catch_unwind(AssertUnwindSafe(|| (callbacks.progress)(value))) {
        std::mem::forget(payload);
        callbacks.failure = Some(ReadError::CallbackPanicked);
    }
}

/// Decode one already-oriented, rectified RGBA raster. Callbacks run on this thread
/// and never escape the call. Supply RGB packed by pixel, and fill every output
/// entry with a finite probability in `[0, 1]` in channel/row/column order.
/// Return a provider error to cancel or report a failed prediction.
/// Output geometry refers to the supplied raster, including after a forced turn.
pub fn read_rgba<P, G, E>(
    rgba: &[u8],
    width: usize,
    height: usize,
    options: ReadOptions,
    predict: P,
    progress: G,
) -> Result<Page, ReadError<E>>
where
    P: FnMut(&[u8], &mut [f32]) -> Result<(), E>,
    G: FnMut(f64),
{
    if db_valid_source_size(width, height) == 0
        || width.checked_mul(height).and_then(|n| n.checked_mul(4)) != Some(rgba.len())
    {
        return Err(ReadError::InvalidRaster);
    }
    let settings = CString::new(SETTINGS_JSON).expect("checked-in JSON has no NUL");
    let mut callbacks = Callbacks {
        predict,
        progress,
        failure: None,
    };
    let response = Response(unsafe {
        db_read_printed_oriented(
            rgba.as_ptr(),
            rgba.len(),
            width as i32,
            height as i32,
            options.side as i32,
            i32::from(options.full_sheet),
            options.orientation as i32,
            settings.as_ptr(),
            predict_trampoline::<P, G, E>,
            progress_trampoline::<P, G, E>,
            (&mut callbacks as *mut Callbacks<P, G, E>).cast(),
        )
    });
    if let Some(error) = callbacks.failure {
        return Err(error);
    }
    let text = if response.0.text.is_null() {
        return Err(ReadError::Native {
            status: response.0.status,
            message: "No response text".into(),
        });
    } else {
        // The text is still owned by `response` and copied out before it is freed.
        unsafe { CStr::from_ptr(response.0.text) }
    };
    if response.0.status != 0 {
        return Err(ReadError::Native {
            status: response.0.status,
            message: text.to_string_lossy().into_owned(),
        });
    }
    serde_json::from_slice(text.to_bytes()).map_err(ReadError::InvalidResponse)
}
