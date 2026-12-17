//! Opt-in shared CTC primitives. Legacy Model and decoder defaults are unchanged.
use std::path::PathBuf;

use braille_core::ctc::{emission_text, emissions, geometry_from_curve};
use braille_infer::ctc::{CtcModel, Curve, canonical_image, sample_strip};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use super::{err, f32_bytes, gray};

type TokenTuple = (u8, usize, usize, f64);
type DecodeResult = (String, Vec<TokenTuple>);
type SampleResult = (Vec<u8>, usize, usize, Vec<u8>, usize);
type ReadCellTuple = (f64, f64, u8, usize, usize);
type ReadResult = (Vec<String>, Vec<ReadCellTuple>, Vec<Vec<TokenTuple>>);

fn floats(input: &[u8]) -> PyResult<Vec<f32>> {
    if !input.len().is_multiple_of(4) {
        return Err(PyValueError::new_err(
            "float byte length must be a multiple of four",
        ));
    }
    Ok(input
        .as_chunks::<4>()
        .0
        .iter()
        .map(|p| f32::from_le_bytes(*p))
        .collect())
}

#[pyfunction]
fn ctc_decode(logits: &[u8], time: usize, true_width: usize) -> PyResult<DecodeResult> {
    let tokens = emissions(&floats(logits)?, time, true_width).map_err(err)?;
    let text = emission_text(&tokens).map_err(err)?;
    Ok((
        text,
        tokens
            .iter()
            .map(|t| (t.pattern, t.start, t.end, t.x))
            .collect(),
    ))
}

#[pyfunction]
fn ctc_sample(
    data: &[u8],
    w: usize,
    h: usize,
    curve: Vec<(f64, f64)>,
    pitch: f64,
) -> PyResult<SampleResult> {
    let points: Vec<_> = curve.into_iter().map(|(x, y)| [x, y]).collect();
    let geometry = geometry_from_curve((w, h), &points, pitch).map_err(err)?;
    let canonical = canonical_image(&gray(data, w, h)?, &geometry).map_err(err)?;
    let strip = sample_strip(&canonical, &geometry).map_err(err)?;
    Ok((
        canonical.data,
        canonical.w,
        canonical.h,
        strip.data,
        strip.w,
    ))
}

#[pyclass(unsendable)]
pub struct CtcReader {
    inner: CtcModel,
}

#[pymethods]
impl CtcReader {
    #[new]
    fn new(path: PathBuf) -> PyResult<Self> {
        Ok(Self {
            inner: CtcModel::open(&path).map_err(err)?,
        })
    }

    /// Raw N=1,C=1,H=32 input floats -> raw (65,T) logits. No second normalization.
    fn run(&mut self, input: &[u8], width: usize) -> PyResult<(Vec<u8>, usize)> {
        let output = self.inner.run(&floats(input)?, 32, width).map_err(err)?;
        Ok((f32_bytes(&output.data), output.time))
    }

    fn read_curves(
        &mut self,
        data: &[u8],
        w: usize,
        h: usize,
        curves: Vec<Vec<(f64, f64)>>,
        pitches: Vec<f64>,
    ) -> PyResult<ReadResult> {
        if curves.len() != pitches.len() {
            return Err(PyValueError::new_err("curve/pitch population differs"));
        }
        let proposals: Vec<_> = curves
            .into_iter()
            .zip(pitches)
            .map(|(curve, pitch)| Curve {
                points: curve.into_iter().map(|(x, y)| [x, y]).collect(),
                pitch,
            })
            .collect();
        let page = self
            .inner
            .read_curves(&gray(data, w, h)?, &proposals)
            .map_err(err)?;
        Ok((
            page.lines,
            page.cells
                .iter()
                .map(|c| (c.center[0], c.center[1], c.pattern, c.line, c.col))
                .collect(),
            page.tokens
                .iter()
                .map(|ts| {
                    ts.iter()
                        .map(|t| (t.pattern, t.start, t.end, t.x))
                        .collect()
                })
                .collect(),
        ))
    }
}

/// Opt-in automatic FCN-to-frozen-CTC page reader. No calibrated confidence.
#[pyclass(unsendable)]
pub struct FcnCtcReader {
    inner: braille_infer::ctc_bridge::FcnCtcReader,
}

type BridgeResult = (Vec<String>, Vec<ReadCellTuple>, Vec<Vec<TokenTuple>>, f64);

fn bridge_result(result: braille_infer::ctc_bridge::BridgePage) -> BridgeResult {
    (
        result.page.lines,
        result
            .page
            .cells
            .iter()
            .map(|c| (c.center[0], c.center[1], c.pattern, c.line, c.col))
            .collect(),
        result
            .page
            .tokens
            .iter()
            .map(|ts| {
                ts.iter()
                    .map(|t| (t.pattern, t.start, t.end, t.x))
                    .collect()
            })
            .collect(),
        result.native_pitch,
    )
}

#[pymethods]
impl FcnCtcReader {
    #[new]
    fn new(ctc_onnx: PathBuf, fcn_onnx: PathBuf) -> PyResult<Self> {
        Ok(Self {
            inner: braille_infer::ctc_bridge::FcnCtcReader::open(&ctc_onnx, &fcn_onnx)
                .map_err(err)?,
        })
    }

    /// Raw lines, cells (x,y,pattern,line,col), per-line spans, native pitch.
    /// Raw spaces/empty lines are preserved; cells have approximate coordinates.
    fn recognize(&mut self, data: &[u8], w: usize, h: usize) -> PyResult<BridgeResult> {
        if w == 0 || h == 0 || w.checked_mul(h) != Some(data.len()) {
            return Err(PyValueError::new_err(
                "invalid bridge grayscale dimensions or pixel count",
            ));
        }
        Ok(bridge_result(
            self.inner.recognize(&gray(data, w, h)?).map_err(err)?,
        ))
    }

    fn recognize_file(&mut self, path: PathBuf) -> PyResult<BridgeResult> {
        Ok(bridge_result(
            self.inner.recognize_file(&path).map_err(err)?,
        ))
    }
}

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(ctc_decode, module)?)?;
    module.add_function(wrap_pyfunction!(ctc_sample, module)?)?;
    module.add_class::<CtcReader>()?;
    module.add_class::<FcnCtcReader>()?;
    Ok(())
}
