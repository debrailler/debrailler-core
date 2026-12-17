//! Opt-in selected bridge: automatic FCN geometry, frozen CTC glyphs.
//! No labels, detector glyphs or detector scores enter the line guides.
use crate::ctc::{CtcModel, Curve, ReadPage};
use crate::runner::Result;
use crate::{Gray, Model, recognize_with_options};
use braille_core::Page;
use std::collections::BTreeMap;
use tract_onnx::prelude::TractError;

/// Complete automatic page result. Curves are diagnostics, not trusted labels.
pub struct BridgePage {
    pub page: ReadPage,
    pub curves: Vec<Curve>,
    pub native_pitch: f64,
}

/// Keep only FCN bytes between pages. Its concrete-size plan cache is scoped to
/// one page and released *before* CTC inference. CTC retains only its proto.
pub struct FcnCtcReader {
    fcn_onnx: Vec<u8>,
    ctc: CtcModel,
}

impl FcnCtcReader {
    pub fn from_bytes(ctc_onnx: &[u8], fcn_onnx: &[u8]) -> Result<Self> {
        // Validate eagerly, but never retain a detector plan/model across pages.
        let fcn = Model::from_bytes(fcn_onnx)?;
        if fcn.multiple == 0 {
            return Err(TractError::msg("FCN input_multiple must be positive"));
        }
        Ok(Self {
            fcn_onnx: fcn_onnx.to_vec(),
            ctc: CtcModel::from_bytes(ctc_onnx)?,
        })
    }

    pub fn open(ctc: &std::path::Path, fcn: &std::path::Path) -> Result<Self> {
        Self::from_bytes(&std::fs::read(ctc)?, &std::fs::read(fcn)?)
    }

    pub fn recognize(&mut self, image: &Gray) -> Result<BridgePage> {
        if image.w == 0 || image.h == 0 || image.w.checked_mul(image.h) != Some(image.data.len()) {
            return Err(TractError::msg(
                "invalid bridge grayscale dimensions or pixel count",
            ));
        }
        let detected = {
            let mut fcn = Model::from_bytes(&self.fcn_onnx)?;
            recognize_with_options(
                &mut fcn,
                image,
                None,
                braille_core::Thresholds {
                    recto: 0.4,
                    verso: 0.4,
                    center: 0.4,
                },
                false,
                true,
            )?
        };
        let curves = fcn_proposals(&detected.page, detected.native_pitch)?;
        let page = self.ctc.read_curves(image, &curves)?;
        Ok(BridgePage {
            page,
            curves,
            native_pitch: detected.native_pitch,
        })
    }

    /// Decode JPEG/PNG and apply EXIF through the existing native image policy.
    #[cfg(feature = "image-io")]
    pub fn recognize_file(&mut self, path: &std::path::Path) -> Result<BridgePage> {
        self.recognize(&Gray::open(path)?)
    }
}

/// Match the research bridge exactly: ascending line IDs, ascending unique x,
/// median y at equal x. FCN source-pixel centres are not rescaled here.
pub fn fcn_proposals(page: &Page, pitch: f64) -> Result<Vec<Curve>> {
    if !pitch.is_finite() || pitch <= 0.0 {
        return Err(TractError::msg("invalid bridge pitch"));
    }
    let mut lines: BTreeMap<usize, Vec<[f64; 2]>> = BTreeMap::new();
    for cell in &page.cells {
        if !cell.x.is_finite() || !cell.y.is_finite() {
            return Err(TractError::msg("nonfinite bridge centre"));
        }
        lines.entry(cell.line).or_default().push([cell.x, cell.y]);
    }
    Ok(lines
        .into_values()
        .map(|mut points| {
            points.sort_by(|a, b| a[0].partial_cmp(&b[0]).unwrap());
            let mut curve = Vec::new();
            let mut start = 0;
            while start < points.len() {
                let x = points[start][0];
                let mut end = start + 1;
                while end < points.len() && points[end][0] == x {
                    end += 1;
                }
                let mut ys: Vec<_> = points[start..end].iter().map(|p| p[1]).collect();
                ys.sort_by(f64::total_cmp);
                let n = ys.len();
                let y = if n % 2 == 0 {
                    (ys[n / 2 - 1] + ys[n / 2]) / 2.0
                } else {
                    ys[n / 2]
                };
                curve.push([x, y]);
                start = end;
            }
            Curve {
                points: curve,
                pitch,
            }
        })
        .collect())
}
