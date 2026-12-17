//! Thin adapters for the typed Rust product API. JSON is diagnostic transport;
//! production recognition takes pixels only, never cached observations or labels.
use braille_infer::{Gray, OwnedMaps, product as p};
use pyo3::{exceptions::PyValueError, prelude::*};
use serde_json::{Value, json};
use std::path::PathBuf;

fn err(e: impl std::fmt::Display) -> PyErr {
    PyValueError::new_err(e.to_string())
}

fn field<T: serde::de::DeserializeOwned>(value: &Value, key: &str) -> PyResult<T> {
    serde_json::from_value(
        value
            .get(key)
            .cloned()
            .ok_or_else(|| err(format!("missing {key}")))?,
    )
    .map_err(err)
}

fn maps(value: &Value, data: &[u8]) -> PyResult<OwnedMaps> {
    let frame: p::Frame = field(value, "frame")?;
    frame.validate().map_err(err)?;
    if data.len() != 9 * frame.w * frame.h * 4 {
        return Err(err("map byte length differs"));
    }
    Ok(OwnedMaps {
        c: 9,
        h: frame.h,
        w: frame.w,
        data: data
            .as_chunks::<4>()
            .0
            .iter()
            .map(|x| f32::from_le_bytes(*x))
            .collect(),
    })
}

/// Primitive parity/debug interface. It is not the photo recognition entry point.
#[pyfunction]
fn product_stage(
    request: &str,
    pixels: &[u8],
    probabilities: &[u8],
) -> PyResult<(String, Vec<u8>)> {
    let value: Value = serde_json::from_str(request).map_err(err)?;
    let op: String = field(&value, "op")?;
    let image = || -> PyResult<Gray> {
        let w: usize = field(&value, "w")?;
        let h: usize = field(&value, "h")?;
        p::check_area(w, h, p::MAX_IMAGE_PIXELS).map_err(err)?;
        if pixels.len() != w * h {
            return Err(err("grayscale byte length differs"));
        }
        Ok(Gray {
            w,
            h,
            data: pixels.to_vec(),
        })
    };
    let mut output = Vec::new();
    let result = match op.as_str() {
        "resize_bilinear" => {
            let w: usize = field(&value, "out_w")?;
            let h: usize = field(&value, "out_h")?;
            p::check_area(w, h, p::MAX_CANONICAL_PIXELS).map_err(err)?;
            output = braille_infer::preprocess::resize_bilinear(&image()?, w, h).data;
            json!({})
        }
        "normalize" => {
            let (pixels, stats) = p::normalize::normalize(
                &image()?,
                &field::<Vec<_>>(&value, "points")?,
                field(&value, "pitch")?,
                field(&value, "angle")?,
            )
            .map_err(err)?;
            output = pixels.data;
            json!(stats)
        }
        "merge_centres" => json!(
            p::normalize::merge_centres(
                &field::<Vec<_>>(&value, "points")?,
                field(&value, "pitch")?
            )
            .map_err(err)?
        ),
        "shading" => json!(
            p::shading::shading(
                &image()?,
                &field::<Vec<_>>(&value, "points")?,
                field(&value, "pitch")?
            )
            .map_err(err)?
        ),
        "render" => {
            let support: Option<p::Support> = value
                .get("support")
                .filter(|v| !v.is_null())
                .map(|v| serde_json::from_value(v.clone()))
                .transpose()
                .map_err(err)?;
            let (pixels, stats) = p::render(
                &image()?,
                &field(&value, "observation")?,
                &field(&value, "frame")?,
                field(&value, "arm")?,
                support.as_ref(),
            )
            .map_err(err)?;
            output = pixels.data;
            json!(stats)
        }
        "expand" => json!(
            p::expand(
                &field::<Vec<_>>(&value, "points")?,
                &maps(&value, probabilities)?,
                &field(&value, "frame")?
            )
            .map_err(err)?
        ),
        "scale_score" => json!(p::scale_score(&maps(&value, probabilities)?).map_err(err)?),
        "decode" => json!(
            p::decode(
                &maps(&value, probabilities)?,
                &field(&value, "frame")?,
                field(&value, "threshold")?,
                field(&value, "filter")?
            )
            .map_err(err)?
        ),
        "filter" => json!(field::<p::Page>(&value, "page")?.filtered().map_err(err)?),
        "evidence" => json!(
            p::selection::evidence(&field(&value, "page")?, &image()?, &field(&value, "frame")?)
                .map_err(err)?
        ),
        "compare" => json!(
            p::selection::compare(
                &field(&value, "baseline")?,
                &field(&value, "candidate")?,
                field(&value, "pitch")?,
                field(&value, "identical")?,
                field(&value, "has_sign")?
            )
            .map_err(err)?
        ),
        "decide" => json!(
            p::selection::decide(&field(&value, "comparisons")?, field(&value, "margins")?)
                .map_err(err)?
        ),
        _ => return Err(err("unknown product parity stage")),
    };
    Ok((serde_json::to_string(&result).map_err(err)?, output))
}

#[pyclass(unsendable)]
pub struct ProductModel {
    inner: p::Product,
}

#[pymethods]
impl ProductModel {
    #[new]
    fn new(producer: PathBuf, reader: PathBuf) -> PyResult<Self> {
        Ok(Self {
            inner: p::Product::open(&producer, &reader).map_err(err)?,
        })
    }

    /// Complete automatic scale/observation/normalization/recovery pipeline.
    fn recognize(&mut self, py: Python<'_>, data: &[u8], w: usize, h: usize) -> PyResult<String> {
        p::check_area(w, h, p::MAX_IMAGE_PIXELS).map_err(err)?;
        if data.len() != w * h {
            return Err(err("grayscale byte length differs"));
        }
        let mut signal = None;
        let result = self.inner.recognize_with_progress(
            &Gray {
                data: data.to_vec(),
                w,
                h,
            },
            &mut |_| {
                if let Err(e) = py.check_signals() {
                    signal = Some(e);
                    return Err(std::io::Error::other("recognition interrupted").into());
                }
                Ok(())
            },
        );
        if let Some(signal) = signal {
            return Err(signal);
        }
        let result = result.map_err(err)?;
        serde_json::to_string(&result).map_err(err)
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(product_stage, m)?)?;
    m.add_class::<ProductModel>()?;
    m.add_function(wrap_pyfunction!(product_open_gray, m)?)?;
    Ok(())
}

#[pyfunction]
fn product_open_gray(path: PathBuf) -> PyResult<(Vec<u8>, usize, usize)> {
    let g = p::open_gray(&path).map_err(err)?;
    Ok((g.data, g.w, g.h))
}
