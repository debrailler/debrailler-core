//! `braille_py`: the Rust decoder and inference pipeline for the Python eval harness.

mod ctc;
mod product;

use std::path::PathBuf;

use braille_core::{decode_page as core_decode, DecodeParams, Head, Maps, Page, Side, Thresholds};
use braille_infer::{preprocess, scale, Gray};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

type CellTuple = (f64, f64, u8, f32, usize, usize);
type DotTuple = (f64, f64, &'static str, f32);

/// decode_page(maps, c, h, w, stride, head, thr, fx, fy, valid_w, valid_h, native_pitch)
///
/// `maps`: float32 (C, H, W) as bytes (`np.ascontiguousarray(m, np.float32).tobytes()`),
/// probabilities already. `head`: "bits" or "softmax"; `thr`: (recto, verso, centre).
/// Returns (cells [(x, y, dots, score, line, col)], dots [(x, y, side, score)], lines,
/// skew, cell_pitch), positions in original image px.
#[pyfunction]
#[allow(clippy::type_complexity)]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (maps, c, h, w, stride, head, thr, fx, fy, valid_w, valid_h, native_pitch, local_layout = false, line_settings = None))]
fn decode_page(
    maps: &[u8],
    c: usize,
    h: usize,
    w: usize,
    stride: usize,
    head: &str,
    thr: (f32, f32, f32),
    fx: f64,
    fy: f64,
    valid_w: usize,
    valid_h: usize,
    native_pitch: f64,
    local_layout: bool,
    line_settings: Option<&str>,
) -> PyResult<(Vec<CellTuple>, Vec<DotTuple>, Vec<String>, f64, f64)> {
    if maps.len() != c * h * w * 4 {
        return Err(PyValueError::new_err(format!("maps: {} bytes, expected {}", maps.len(), c * h * w * 4)));
    }
    let head = match head {
        "bits" => Head::Bits,
        "softmax" => Head::Softmax,
        _ => return Err(PyValueError::new_err(format!("unknown head {head:?}"))),
    };
    let data: Vec<f32> = maps.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
    let need = 3 + if head == Head::Bits { 6 } else { 64 };
    if c != need {
        return Err(PyValueError::new_err(format!("maps: {c} channels, the head needs {need}")));
    }
    let p = DecodeParams {
        stride,
        head,
        thr: Thresholds { recto: thr.0, verso: thr.1, center: thr.2 },
        fx,
        fy,
        valid_w,
        valid_h,
        native_pitch,
    };
    let maps = Maps::new(&data, c, h, w);
    if let Some(json) = line_settings {
        let settings: braille_core::reader_settings::LineSettings = serde_json::from_str(json).map_err(err)?;
        if local_layout || !settings.valid() {
            return Err(PyValueError::new_err("invalid hybrid line settings or conflicting local layout"));
        }
        return Ok(page_tuple(braille_core::decode::decode_hybrid(&maps, &p, &settings)));
    }
    Ok(page_tuple(if local_layout { braille_core::decode_page_layout(&maps, &p) }
                  else { core_decode(&maps, &p) }))
}


/// Opt-in layout candidate plus uncalibrated A/B consistency evidence.
/// Returns (legacy-shaped page tuple, evidence dictionaries, layout dictionary).
#[pyfunction]
#[allow(clippy::type_complexity, clippy::too_many_arguments)]
fn decode_page_candidate(
    py: Python<'_>, maps: &[u8], c: usize, h: usize, w: usize, stride: usize,
    head: &str, thr: (f32, f32, f32), fx: f64, fy: f64,
    valid_w: usize, valid_h: usize, native_pitch: f64,
) -> PyResult<(PageTuple, Vec<Py<pyo3::types::PyDict>>, Py<pyo3::types::PyDict>)> {
    if maps.len() != c * h * w * 4 || h < 3 || w < 3 || stride == 0 {
        return Err(PyValueError::new_err("maps: invalid shape or byte length"));
    }
    let head = match head {
        "bits" => Head::Bits, "softmax" => Head::Softmax,
        _ => return Err(PyValueError::new_err("unknown head")),
    };
    if c != 3 + if head == Head::Bits { 6 } else { 64 } {
        return Err(PyValueError::new_err("maps: channel count does not match head"));
    }
    let data: Vec<f32> = maps.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
    let p = DecodeParams { stride, head, thr: Thresholds { recto: thr.0, verso: thr.1, center: thr.2 },
                           fx, fy, valid_w, valid_h, native_pitch };
    let result = braille_core::decode_page_candidate(&Maps::new(&data, c, h, w), &p);
    let mut evidence = Vec::new();
    for e in result.evidence {
        let d = pyo3::types::PyDict::new(py);
        d.set_item("cell", e.cell)?;
        d.set_item("bit_probabilities", e.bit_probabilities)?;
        d.set_item("pattern_probabilities", e.pattern_probabilities)?;
        d.set_item("geometric_dots", e.geometric_dots)?;
        d.set_item("geometric_center", e.geometric_center)?;
        d.set_item("recto_support", e.recto_support)?;
        d.set_item("agreement", match e.agreement { braille_core::Agreement::Agree => "agree",
                   braille_core::Agreement::Disagree => "disagree", braille_core::Agreement::Abstain => "abstain" })?;
        d.set_item("status", format!("{:?}", e.status))?;
        d.set_item("phase_anchor_count", e.phase_anchor_count)?;
        d.set_item("phase_margin", e.phase_margin)?;
        d.set_item("phase_residual", e.phase_residual)?;
        evidence.push(d.unbind());
    }
    let layout = pyo3::types::PyDict::new(py);
    layout.set_item("line_pitches", result.layout.line_pitches)?;
    layout.set_item("stitched_chains", result.layout.stitched_chains)?;
    layout.set_item("gaps", result.layout.gaps.iter().map(|g|
        (g.left, g.right, g.pitch, g.ratio, g.missing_slots, g.pitch_samples)).collect::<Vec<_>>())?;
    Ok((page_tuple(result.page), evidence, layout.unbind()))
}


type PageTuple = (Vec<CellTuple>, Vec<DotTuple>, Vec<String>, f64, f64);

fn page_tuple(page: Page) -> PageTuple {
    let cells = page.cells.iter().map(|c| (c.x, c.y, c.dots, c.score, c.line, c.col)).collect();
    let dots = page
        .dots
        .iter()
        .map(|d| (d.x, d.y, if d.side == Side::Recto { "recto" } else { "verso" }, d.score))
        .collect();
    (cells, dots, page.lines, page.skew, page.cell_pitch)
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn gray(data: &[u8], w: usize, h: usize) -> PyResult<Gray> {
    if data.len() != w * h {
        return Err(PyValueError::new_err(format!("gray: {} bytes for {w}x{h}", data.len())));
    }
    Ok(Gray { data: data.to_vec(), w, h })
}

fn err(e: impl std::fmt::Display) -> PyErr {
    PyValueError::new_err(e.to_string())
}

/// gray_from_rgb(rgb, w, h) -> bytes: Pillow's convert("L").
#[pyfunction]
#[allow(clippy::type_complexity)]
fn gray_from_rgb(rgb: &[u8], w: usize, h: usize) -> PyResult<Vec<u8>> {
    if rgb.len() != w * h * 3 {
        return Err(PyValueError::new_err("rgb: wrong length"));
    }
    Ok(Gray::from_rgb(rgb, w, h).data)
}

/// open_gray(path) -> (bytes, w, h): decode with EXIF orientation, then Pillow's convert("L").
#[pyfunction]
#[allow(clippy::type_complexity)]
fn open_gray(path: PathBuf) -> PyResult<(Vec<u8>, usize, usize)> {
    let g = Gray::open(&path).map_err(err)?;
    Ok((g.data, g.w, g.h))
}

/// to_canonical(gray, w, h, native_pitch, pitch, multiple)
/// -> (f32 bytes, H, W, valid_w, valid_h, fx, fy)
#[pyfunction]
#[allow(clippy::type_complexity)]
fn to_canonical(
    data: &[u8],
    w: usize,
    h: usize,
    native_pitch: f64,
    pitch: f64,
    multiple: usize,
) -> PyResult<(Vec<u8>, usize, usize, usize, usize, f64, f64)> {
    let c = preprocess::to_canonical(&gray(data, w, h)?, native_pitch, pitch, multiple);
    Ok((f32_bytes(&c.data), c.h, c.w, c.valid_w, c.valid_h, c.fx, c.fy))
}

/// Model(onnx_path): the tract runner (braille-infer).
#[pyclass(unsendable)]
struct Model {
    inner: braille_infer::Model,
}

#[pymethods]
#[allow(clippy::type_complexity)]
impl Model {
    #[new]
    fn new(path: PathBuf) -> PyResult<Self> {
        Ok(Self { inner: braille_infer::Model::open(&path).map_err(err)? })
    }

    #[getter]
    fn multiple(&self) -> usize {
        self.inner.multiple
    }

    fn set_plan_cache_limit(&mut self, limit: usize) {
        self.inner.set_plan_cache_limit(limit);
    }

    /// run(canonical f32 bytes, h, w) -> (f32 bytes, c, h, w)
    fn run(&mut self, input: &[u8], h: usize, w: usize) -> PyResult<(Vec<u8>, usize, usize, usize)> {
        if h.checked_mul(w).and_then(|n| n.checked_mul(4)) != Some(input.len()) {
            return Err(PyValueError::new_err("input: wrong length"));
        }
        let x: Vec<f32> = input.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
        let m = self.inner.run(&x, h, w).map_err(err)?;
        Ok((f32_bytes(&m.data), m.c, m.h, m.w))
    }

    /// estimate_pitch(gray, w, h, pitch=8.0) -> (native pitch, [(candidate, count)], coarse)
    #[pyo3(signature = (data, w, h, pitch = 8.0))]
    fn estimate_pitch(&mut self, data: &[u8], w: usize, h: usize, pitch: f64) -> PyResult<(f64, Vec<(f64, usize)>, f64)> {
        let e = scale::estimate_pitch(&mut self.inner, &gray(data, w, h)?, pitch).map_err(err)?;
        Ok((e.pitch, e.candidates, e.coarse))
    }

    /// Explicit research strategies; the fast strategy retains NN refinement.
    #[pyo3(signature = (data, w, h, pitch = 8.0, strategy = "robust-pair"))]
    fn estimate_pitch_candidate(&mut self, py: Python<'_>, data: &[u8], w: usize, h: usize,
                                pitch: f64, strategy: &str) -> PyResult<(f64, Py<pyo3::types::PyDict>)> {
        let selected = match strategy {
            "robust-pair" => scale::ScaleStrategy::RobustPair,
            "early-stop-legacy" => scale::ScaleStrategy::EarlyStopLegacy,
            _ => return Err(PyValueError::new_err("unknown scale strategy")),
        };
        let e = scale::estimate_pitch_candidate_with_strategy(&mut self.inner, &gray(data, w, h)?, pitch, selected).map_err(err)?;
        let details = pyo3::types::PyDict::new(py);
        details.set_item("strategy", strategy)?;
        details.set_item("coarse", e.coarse)?;
        details.set_item("candidates", e.candidates)?;
        details.set_item("model_calls", e.model_calls)?;
        details.set_item("model_pixels", e.model_pixels)?;
        details.set_item("used_fallback", e.used_fallback)?;
        details.set_item("stop", format!("{:?}", e.stop))?;
        Ok((e.pitch, details.unbind()))
    }

    /// recognize(gray, w, h, thr, native_pitch=None) -> (page tuple as decode_page, native pitch)
    #[allow(clippy::too_many_arguments)] // Keep Python controls keyword-compatible with the existing FFI.
    #[pyo3(signature = (data, w, h, thr, native_pitch = None, local_layout = false, fast_scale = true))]
    fn recognize(
        &mut self,
        data: &[u8],
        w: usize,
        h: usize,
        thr: (f32, f32, f32),
        native_pitch: Option<f64>,
        local_layout: bool,
        fast_scale: bool,
    ) -> PyResult<(PageTuple, f64)> {
        let t = Thresholds { recto: thr.0, verso: thr.1, center: thr.2 };
        let r = braille_infer::recognize_with_options(&mut self.inner, &gray(data, w, h)?, native_pitch, t, local_layout, fast_scale).map_err(err)?;
        Ok((page_tuple(r.page), r.native_pitch))
    }
}

#[pymodule]
fn braille_py(m: &Bound<'_, PyModule>) -> PyResult<()> {
    ctc::register(m)?;
    product::register(m)?;
    m.add_function(wrap_pyfunction!(decode_page, m)?)?;
    m.add_function(wrap_pyfunction!(decode_page_candidate, m)?)?;
    m.add_function(wrap_pyfunction!(gray_from_rgb, m)?)?;
    m.add_function(wrap_pyfunction!(open_gray, m)?)?;
    m.add_function(wrap_pyfunction!(to_canonical, m)?)?;
    m.add_class::<Model>()?;
    Ok(())
}
