// SPDX-License-Identifier: MIT

use crate::{MAP_HEADS, MAP_SIZE, PROBABILITIES, RGB_BYTES, TILE_SIZE};
use std::path::Path;
use tract_onnx::prelude::*;

const INPUT: [usize; 4] = [1, 3, TILE_SIZE, TILE_SIZE];
const OUTPUT: [usize; 4] = [1, MAP_HEADS, MAP_SIZE, MAP_SIZE];

/// CPU tile provider for the fixed-size v4 Document ONNX export.
///
/// Load once and pass `|rgb, maps| provider.predict(rgb, maps)` to
/// [`read_rgba`](crate::read_rgba). Verify release hashes separately.
pub struct OnnxTileProvider {
    plan: Arc<TypedRunnableModel>,
}

impl OnnxTileProvider {
    /// Load a self-contained HybridBraille.onnx file.
    pub fn open(path: impl AsRef<Path>) -> TractResult<Self> {
        Self::load(&mut std::fs::File::open(path)?)
    }

    /// Check the model's declared FP32 tensor contract and compile one plan for all tiles.
    pub fn from_bytes(mut bytes: &[u8]) -> TractResult<Self> {
        Self::load(&mut bytes)
    }

    fn load(reader: &mut dyn std::io::Read) -> TractResult<Self> {
        let model = tract_onnx::onnx()
            .with_ignore_output_shapes(false)
            .model_for_read(reader)?;
        let ([input], [output]) = (model.input_outlets()?, model.output_outlets()?) else {
            return Err(TractError::msg(
                "Document ONNX requires one input and one output",
            ));
        };
        if model.node(input.node).name != "rgb"
            || model.input_fact(0)? != &InferenceFact::from(f32::fact(INPUT))
        {
            return Err(TractError::msg(format!(
                "expected Document input rgb: FP32 {INPUT:?}"
            )));
        }
        if model.outlet_label(*output) != Some("probabilities")
            || model.output_fact(0)? != &InferenceFact::from(f32::fact(OUTPUT))
        {
            return Err(TractError::msg(format!(
                "expected Document output probabilities: FP32 {OUTPUT:?}"
            )));
        }
        Ok(Self {
            plan: model.into_optimized()?.into_runnable()?,
        })
    }

    /// Convert one packed RGB8 tile to planar FP32 in [0, 1]. The graph handles
    /// normalization and sigmoid. Copy recto, verso, center and dots 1–6 in order.
    pub fn predict(&self, rgb: &[u8], maps: &mut [f32]) -> TractResult<()> {
        if rgb.len() != RGB_BYTES || maps.len() != PROBABILITIES {
            return Err(TractError::msg(format!(
                "expected {RGB_BYTES} RGB bytes and {PROBABILITIES} output probabilities"
            )));
        }
        let mut tile = Tensor::zero::<f32>(&INPUT)?;
        let mut storage = tile.try_as_plain_ram_mut()?;
        let (red, rest) = storage
            .as_slice_mut::<f32>()?
            .split_at_mut(TILE_SIZE * TILE_SIZE);
        let (green, blue) = rest.split_at_mut(TILE_SIZE * TILE_SIZE);
        for (i, &[r, g, b]) in rgb.as_chunks::<3>().0.iter().enumerate() {
            red[i] = f32::from(r) / 255.0;
            green[i] = f32::from(g) / 255.0;
            blue[i] = f32::from(b) / 255.0;
        }

        let outputs = self.plan.run(tvec!(tile.into()))?;
        let [output] = outputs.as_slice() else {
            return Err(TractError::msg("expected one Document output tensor"));
        };
        if output.shape() != OUTPUT {
            return Err(TractError::msg(format!(
                "unexpected Document output shape {:?}",
                output.shape()
            )));
        }
        let storage = output.try_as_plain_ram()?;
        let probabilities = storage.as_slice::<f32>()?;
        if !probabilities.iter().all(|p| (0.0..=1.0).contains(p)) {
            return Err(TractError::msg(
                "Document probabilities must be finite and in [0, 1]",
            ));
        }
        maps.copy_from_slice(probabilities);
        Ok(())
    }
}
