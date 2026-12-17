//! Decode Core ML probability maps. See include/braille_ffi.h for input and result lifetimes.
use braille_core::product_page::{
    MAX_CANONICAL_PIXELS, MAX_IMAGE_PIXELS, Page, check_area, check_pitch,
};
use braille_core::reader_settings::LineSettings;
use braille_core::vertical::Alignment;
use braille_core::{DecodeParams, Head, Maps, Thresholds};
use serde::{Deserialize, Serialize};
use std::ffi::{CStr, CString, c_char};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::slice;
use std::sync::OnceLock;

const OK: i32 = 0;
const INVALID_INPUT: i32 = 1;
const DECODE_ERROR: i32 = 3;
const INTERNAL_ERROR: i32 = 5;

#[repr(C)]
pub struct DBResult {
    pub status: i32,
    pub text: *mut c_char,
}

type Failure = (i32, String);

fn boundary(call: impl FnOnce() -> Result<String, Failure>) -> DBResult {
    let (status, message) = match catch_unwind(AssertUnwindSafe(call)) {
        Ok(Ok(reply)) => (OK, reply),
        Ok(Err((code, message))) => (code, message),
        Err(_) => (INTERNAL_ERROR, "Native decoding failed internally.".into()),
    };
    DBResult {
        status,
        text: CString::new(message.replace('\0', "�"))
            .expect("NULs removed")
            .into_raw(),
    }
}

#[derive(Serialize)]
struct Response<'a> {
    width: usize,
    height: usize,
    policy: &'a str,
    #[serde(flatten)]
    page: &'a Page,
}

fn invalid(message: impl ToString) -> Failure {
    (INVALID_INPUT, message.to_string())
}

#[derive(Deserialize, PartialEq)]
struct ReaderSettings {
    lines: LineSettings,
    document: Document,
}

#[derive(Deserialize, PartialEq)]
struct Document {
    reader: Reader,
    lattice: Lattice,
    phase: Phase,
    registration: Registration,
}

#[derive(Deserialize, PartialEq)]
struct Reader {
    dot_floor: f32,
    center_floor: f32,
    sparse_retry_floor: f32,
    sparse_max_cells: usize,
    short_line_cells: usize,
    short_line_score: f64,
}

#[derive(Deserialize, PartialEq)]
struct Lattice {
    box_width: f64,
    box_height: f64,
}

#[derive(Deserialize, PartialEq)]
struct Phase {
    min_gap: f64,
    max_gap: f64,
    gap_error: f64,
}

#[derive(Deserialize, PartialEq)]
struct Registration {
    support_radius: f64,
}

impl Document {
    fn alignment(&self) -> Alignment {
        Alignment {
            min_gap: self.phase.min_gap,
            max_gap: self.phase.max_gap,
            gap_error: self.phase.gap_error,
            support_radius: self.registration.support_radius,
        }
    }
}

const SETTINGS_JSON: &str =
    include_str!("../../../Sources/DebraillerInference/Resources/document-settings.json");

#[unsafe(no_mangle)]
pub extern "C" fn db_valid_source_size(width: usize, height: usize) -> i32 {
    i32::from(check_area(width, height, MAX_IMAGE_PIXELS).is_ok())
}

/// Compare only the sections consumed by Rust. Other stages can vary independently.
/// # Safety
/// A non-null pointer must be a readable, NUL-terminated string for this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn db_printed_settings_match(json: *const c_char) -> i32 {
    if json.is_null() {
        return 0;
    }
    let bytes = unsafe { CStr::from_ptr(json) }.to_bytes();
    let Ok(compiled) = reader_settings() else {
        return 0;
    };
    i32::from(
        bytes == SETTINGS_JSON.as_bytes()
            || serde_json::from_slice::<ReaderSettings>(bytes)
                .is_ok_and(|settings| &settings == compiled),
    )
}

fn reader_settings() -> Result<&'static ReaderSettings, Failure> {
    static SETTINGS: OnceLock<Result<ReaderSettings, String>> = OnceLock::new();
    let loaded = SETTINGS.get_or_init(|| {
        let settings: ReaderSettings =
            serde_json::from_str(SETTINGS_JSON).map_err(|e| e.to_string())?;
        let reader = &settings.document.reader;
        let lattice = &settings.document.lattice;
        let alignment = settings.document.alignment();
        if !(settings.lines.valid()
            && reader.dot_floor > 0.
            && reader.dot_floor <= 1.
            && reader.center_floor > 0.
            && reader.center_floor <= reader.sparse_retry_floor
            && reader.sparse_retry_floor <= 1.
            && reader.sparse_max_cells > 0
            && reader.short_line_cells > 0
            && reader.short_line_score > 0.
            && reader.short_line_score <= 1.
            && lattice.box_width > 0.
            && lattice.box_height > 0.
            && alignment.min_gap > 0.
            && alignment.min_gap < alignment.max_gap
            && alignment.gap_error > 0.
            && alignment.gap_error < 0.5
            && alignment.support_radius > 0.
            && alignment.support_radius < 0.5)
        {
            return Err("Invalid printed decoder settings".into());
        }
        Ok(settings)
    });
    loaded.as_ref().map_err(|e| (INTERNAL_ERROR, e.clone()))
}

/// # Safety
/// If non-null, maps must point to count initialized, aligned floats in a
/// single allocation, borrowed immutably for the duration of the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn db_decode_hybrid(
    maps: *const f32,
    count: usize,
    canonical_width: usize,
    canonical_height: usize,
    source_width: usize,
    source_height: usize,
    native_pitch: f64,
) -> DBResult {
    unsafe {
        decode_sparse(
            maps,
            count,
            canonical_width,
            canonical_height,
            source_width,
            source_height,
            native_pitch,
            Recipe::Hybrid,
        )
    }
}

/// Sparse base page for the printed-interpoint view and lattice stages.
/// # Safety
/// The map buffer has the same requirements as `db_decode_hybrid`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn db_decode_printed_base(
    maps: *const f32,
    count: usize,
    canonical_width: usize,
    canonical_height: usize,
    source_width: usize,
    source_height: usize,
    native_pitch: f64,
) -> DBResult {
    unsafe {
        decode_sparse(
            maps,
            count,
            canonical_width,
            canonical_height,
            source_width,
            source_height,
            native_pitch,
            Recipe::Printed,
        )
    }
}

enum Recipe {
    Hybrid,
    Printed,
}

#[allow(clippy::too_many_arguments)]
unsafe fn decode_sparse(
    maps: *const f32,
    count: usize,
    canonical_width: usize,
    canonical_height: usize,
    source_width: usize,
    source_height: usize,
    native_pitch: f64,
    recipe: Recipe,
) -> DBResult {
    boundary(|| {
        check_area(source_width, source_height, MAX_IMAGE_PIXELS).map_err(invalid)?;
        check_area(canonical_width, canonical_height, MAX_CANONICAL_PIXELS).map_err(invalid)?;
        check_pitch(native_pitch).map_err(invalid)?;
        let (w, h) = (canonical_width.div_ceil(4), canonical_height.div_ceil(4));
        if w < 3 || h < 3 || maps.is_null() || !maps.is_aligned() || count != 9 * w * h {
            return Err(invalid(
                "Expected nine contiguous stride-four probability maps.",
            ));
        }
        let data = unsafe { slice::from_raw_parts(maps, count) };
        if !data.iter().all(|v| (0.0..=1.0).contains(v)) {
            return Err(invalid("Model output contains invalid probabilities."));
        }
        let maps = Maps::new(data, 9, h, w);
        let settings = reader_settings()?;
        let reader = &settings.document.reader;
        let decode = |center| {
            let params = DecodeParams {
                stride: 4,
                head: Head::Bits,
                thr: Thresholds {
                    recto: reader.dot_floor,
                    verso: reader.dot_floor,
                    center,
                },
                fx: canonical_width as f64 / source_width as f64,
                fy: canonical_height as f64 / source_height as f64,
                valid_w: canonical_width,
                valid_h: canonical_height,
                native_pitch,
            };
            Page::from(match recipe {
                Recipe::Printed => braille_core::decode::decode_printed(
                    &maps,
                    &params,
                    &settings.lines,
                    &settings.document.alignment(),
                ),
                Recipe::Hybrid => {
                    braille_core::decode::decode_hybrid(&maps, &params, &settings.lines)
                }
            })
            .filtered_with(reader.short_line_cells, reader.short_line_score)
            .map_err(|e| (DECODE_ERROR, e.to_string()))
        };
        // Both recipes retry tiny pages with the stricter public-calibrated floor.
        let threshold = match recipe {
            Recipe::Hybrid => 0.55,
            Recipe::Printed => reader.center_floor,
        };
        let mut page = decode(threshold)?;
        if (1..=reader.sparse_max_cells).contains(&page.cells.len()) {
            page = decode(reader.sparse_retry_floor)?;
        }
        serde_json::to_string(&Response {
            width: source_width,
            height: source_height,
            policy: &format!("hybrid-sparse-{threshold}"),
            page: &page,
        })
        .map_err(|e| (INTERNAL_ERROR, e.to_string()))
    })
}

/// # Safety
/// Pass NULL or live text from a DBResult exactly once, after copying it.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn db_text_free(text: *mut c_char) {
    if !text.is_null() {
        drop(unsafe { CString::from_raw(text) });
    }
}

/// Link lattice candidates expressed in native dot-pitch units.
/// # Safety
/// xy contains 2*n doubles, and rows and slots each have space for n integers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn db_link_printed_rows(
    xy: *const f64,
    n: usize,
    rows: *mut i32,
    slots: *mut i32,
) -> f64 {
    if n == 0
        || n > braille_core::product_page::MAX_POINTS
        || xy.is_null()
        || rows.is_null()
        || slots.is_null()
        || !xy.is_aligned()
        || !rows.is_aligned()
        || !slots.is_aligned()
    {
        return f64::NAN;
    }
    let points = unsafe { slice::from_raw_parts(xy.cast::<[f64; 2]>(), n) };
    if braille_core::product_page::check_points(points).is_err() {
        return f64::NAN;
    }
    let Ok(settings) = reader_settings() else {
        return f64::NAN;
    };
    let grid = &settings.document.lattice;
    let Ok(linked) =
        catch_unwind(|| braille_core::lines::link_lines(points, grid.box_width, grid.box_height))
    else {
        return f64::NAN;
    };
    for i in 0..n {
        unsafe {
            *rows.add(i) = linked.line_of[i] as i32;
            *slots.add(i) = linked.slot_of[i] as i32;
        }
    }
    linked.cell_pitch
}
