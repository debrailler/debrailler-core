//! Frozen R3 strip sampling, input padding and raw-logit CTC inference.
//! These primitives do not select/extract page proposals or change legacy defaults.

use braille_core::ctc::{
    CLASSES, Emission, Geometry, HEIGHT, MIDLINE, STRIDE, emission_text, emissions,
    geometry_from_curve, to_source,
};
use tract_onnx::prelude::*;

use crate::preprocess::{Gray, resize_lanczos};
pub use crate::runner::Result;

/// Raw network output, `(1,65,time)` flattened class-major. No sigmoid/softmax;
/// pass `data`, `time` and the strip's *true* width to braille_core::ctc::emissions.
#[derive(Debug, Clone, PartialEq)]
pub struct OwnedLogits {
    pub data: Vec<f32>,
    pub time: usize,
}

/// Automatically proposed source-pixel centre curve, independent of glyph labels.
pub struct Curve {
    pub points: Vec<[f64; 2]>,
    pub pitch: f64,
}

/// Approximate CTC image location. No confidence or per-dot probabilities implied.
#[derive(Debug, Clone, PartialEq)]
pub struct ReadCell {
    pub center: [f64; 2],
    pub pattern: u8,
    pub line: usize,
    pub col: usize,
}

#[derive(Debug, Default, PartialEq)]
pub struct ReadPage {
    pub lines: Vec<String>,
    pub cells: Vec<ReadCell>,
    pub tokens: Vec<Vec<Emission>>,
}

/// CTC-specific tract runner, separate from the legacy dense-map Model.
/// The parsed graph is retained; each concrete plan is released after its run.
/// Arbitrarily many distinct line widths therefore cannot grow a plan cache.
/// This deliberately prioritizes bounded retained memory over warm-plan latency.
pub struct CtcModel {
    proto: InferenceModel,
}

impl CtcModel {
    pub fn from_bytes(onnx: &[u8]) -> Result<Self> {
        let proto = tract_onnx::onnx().model_for_read(&mut &*onnx)?;
        if proto.input_outlets()?.len() != 1 || proto.output_outlets()?.len() != 1 {
            return Err(TractError::msg(
                "CTC model must have exactly one input and one output",
            ));
        }
        Ok(Self { proto })
    }

    pub fn open(path: &std::path::Path) -> Result<Self> {
        Self::from_bytes(&std::fs::read(path)?)
    }

    /// Shared curved sampling -> CTC -> source-coordinate tokens, for native/wasm.
    /// Keep every emitted line, including empty lines; normalization is downstream.
    pub fn read_curves(&mut self, image: &Gray, curves: &[Curve]) -> Result<ReadPage> {
        validate_gray(image)?;
        let mut page = ReadPage::default();
        // One retained canonical image, never a cache proportional to page lines.
        let mut canonical: Option<Gray> = None;
        for (line, proposal) in curves.iter().enumerate() {
            let geometry =
                geometry_from_curve((image.w, image.h), &proposal.points, proposal.pitch)?;
            if canonical
                .as_ref()
                .is_none_or(|im| [im.w, im.h] != geometry.canonical_size())
            {
                canonical = Some(canonical_image(image, &geometry)?);
            }
            let strip = sample_strip(canonical.as_ref().unwrap(), &geometry)?;
            let input = pad_strip(&strip)?;
            let logits = self.run(&input.data, input.h, input.w)?;
            let tokens = emissions(&logits.data, logits.time, input.true_width)?;
            page.lines.push(emission_text(&tokens)?);
            for (col, token) in tokens.iter().filter(|t| t.pattern != 0).enumerate() {
                page.cells.push(ReadCell {
                    center: to_source(&geometry, token.x, MIDLINE)?,
                    pattern: token.pattern,
                    line,
                    col,
                });
            }
            page.tokens.push(tokens);
        }
        Ok(page)
    }

    /// Run N=C=1, H=32, positive W, float pixels in [0,1]. Any positive W is
    /// valid; use `pad_strip` to supply the frozen evaluation padding convention.
    /// Normalization is inside the model, and every raw output frame is returned.
    pub fn run(&mut self, input: &[f32], h: usize, w: usize) -> Result<OwnedLogits> {
        if h != HEIGHT
            || w == 0
            || h.checked_mul(w) != Some(input.len())
            || input
                .iter()
                .any(|v| !v.is_finite() || !(0.0..=1.0).contains(v))
        {
            return Err(TractError::msg(
                "CTC input must be 1x1x32xW finite float pixels in [0,1]",
            ));
        }
        let plan = self
            .proto
            .clone()
            .with_input_fact(0, f32::fact([1, 1, h, w]).into())?
            .into_optimized()?
            .into_runnable()?;
        let input: Tensor =
            tract_ndarray::Array4::from_shape_vec((1, 1, h, w), input.to_vec())?.into();
        let outputs = plan.run(tvec!(input.into()))?;
        let output = &outputs[0];
        let time = w.div_ceil(STRIDE);
        if output.shape() != [1, CLASSES, time] {
            return Err(TractError::msg(format!(
                "unexpected CTC output shape {:?}; expected [1,{CLASSES},{time}]",
                output.shape()
            )));
        }
        let data = output.try_as_plain_ram()?.as_slice::<f32>()?.to_vec();
        if data.iter().any(|v| !v.is_finite()) {
            return Err(TractError::msg("CTC output logits must be finite"));
        }
        Ok(OwnedLogits { data, time })
    }
}

/// Single-image NCHW input (N=C=1), with the true pixel width kept separately.
#[derive(Debug, Clone, PartialEq)]
pub struct PaddedStrip {
    pub data: Vec<f32>,
    pub h: usize,
    pub w: usize,
    pub true_width: usize,
}

/// Match line_sampling.pad_batch for one strip: ceil(width/16)*16 + 64,
/// edge replication on the right, and floats in [0,1]. Normalization to the
/// model's feature range is already inside the exported network; do not repeat it.
pub fn pad_strip(strip: &Gray) -> Result<PaddedStrip> {
    validate_gray(strip)?;
    if strip.h != HEIGHT {
        return Err(TractError::msg("CTC strip height must be 32"));
    }
    let w = strip
        .w
        .div_ceil(16)
        .checked_mul(16)
        .and_then(|w| w.checked_add(64))
        .ok_or_else(|| TractError::msg("padded strip width overflow"))?;
    let length = w
        .checked_mul(HEIGHT)
        .filter(|&n| n <= isize::MAX as usize / size_of::<f32>())
        .ok_or_else(|| TractError::msg("padded strip size overflow"))?;
    let mut data = vec![0.0; length];
    for y in 0..HEIGHT {
        for x in 0..w {
            data[y * w + x] = f32::from(strip.data[y * strip.w + x.min(strip.w - 1)]) / 255.0;
        }
    }
    Ok(PaddedStrip {
        data,
        h: HEIGHT,
        w,
        true_width: strip.w,
    })
}

fn validate_gray(image: &Gray) -> Result<()> {
    if image.w == 0 || image.h == 0 || image.w.checked_mul(image.h) != Some(image.data.len()) {
        return Err(TractError::msg(
            "invalid grayscale image dimensions or pixel count",
        ));
    }
    Ok(())
}

/// Resize the original grayscale image, not detector-resized pixels. Uses the
/// existing Pillow-exact LANCZOS implementation with no float image conversion.
/// Call once and reuse with `sample_strip` for geometries sharing the same size.
pub fn canonical_image(image: &Gray, geometry: &Geometry) -> Result<Gray> {
    validate_gray(image)?;
    if [image.w, image.h] != geometry.source_size() {
        return Err(TractError::msg("source image dimensions changed"));
    }
    let [w, h] = geometry.canonical_size();
    Ok(resize_lanczos(image, w, h))
}

/// Piecewise-linear vertical shear, with bilinear interpolation and nearest-edge
/// boundary handling. Like scipy.map_coordinates on uint8, round before conversion
/// to network floats. Locations outside the source are sampled, not dropped.
pub fn sample_strip(canonical: &Gray, geometry: &Geometry) -> Result<Gray> {
    validate_gray(canonical)?;
    if [canonical.w, canonical.h] != geometry.canonical_size() {
        return Err(TractError::msg("canonical image dimensions changed"));
    }
    let w = geometry.width();
    let mut data = vec![0; w * HEIGHT];
    for x in 0..w {
        for y in 0..HEIGHT {
            let [cx, cy] = geometry.to_canonical(x as f64, y as f64)?;
            let sx = cx.clamp(0.0, (canonical.w - 1) as f64);
            let sy = cy.clamp(0.0, (canonical.h - 1) as f64);
            let (x0, y0) = (sx.floor() as usize, sy.floor() as usize);
            let (x1, y1) = ((x0 + 1).min(canonical.w - 1), (y0 + 1).min(canonical.h - 1));
            let (dx, dy) = (sx - x0 as f64, sy - y0 as f64);
            let at = |x, y| f64::from(canonical.data[y * canonical.w + x]);
            let top = (1.0 - dx) * at(x0, y0) + dx * at(x1, y0);
            let bottom = (1.0 - dx) * at(x0, y1) + dx * at(x1, y1);
            data[y * w + x] = ((1.0 - dy) * top + dy * bottom).round().clamp(0.0, 255.0) as u8;
        }
    }
    Ok(Gray { data, w, h: HEIGHT })
}

/// Original source pixels -> uint8 curved strip; no inference or normalization.
pub fn extract_strip(image: &Gray, geometry: &Geometry) -> Result<Gray> {
    sample_strip(&canonical_image(image, geometry)?, geometry)
}
