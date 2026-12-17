//! The ONNX model under tract.
//!
//! tract cannot prove the U-Net's skip connections line up for symbolic H, W
//! (spikes/tract-check), so the model is optimized per concrete input size;
//! that costs ~13 ms and the plans are cached.

use std::collections::{HashMap, VecDeque};
use std::sync::Arc;

use tract_onnx::prelude::*;

pub type Result<T> = TractResult<T>;
type Plan = Arc<TypedRunnableModel>;

pub struct Model {
    proto: InferenceModel,
    /// Input height and width must be multiples of this (ONNX metadata `input_multiple`).
    pub multiple: usize,
    plans: HashMap<(usize, usize), Plan>,
    plan_order: VecDeque<(usize, usize)>,
    plan_limit: usize,
}

/// Model output: probabilities, (C, H, W) row-major.
#[derive(Debug, Clone)]
pub struct OwnedMaps {
    pub data: Vec<f32>,
    pub c: usize,
    pub h: usize,
    pub w: usize,
}

impl OwnedMaps {
    pub fn view(&self) -> braille_core::Maps<'_> {
        braille_core::Maps::new(&self.data, self.c, self.h, self.w)
    }
}

impl Model {
    pub fn from_bytes(onnx: &[u8]) -> Result<Self> {
        let pb = tract_onnx::onnx().proto_model_for_read(&mut &*onnx)?;
        let multiple: usize = pb
            .metadata_props
            .iter()
            .find(|p| p.key == "input_multiple")
            .and_then(|p| p.value.parse().ok())
            .ok_or_else(|| TractError::msg("ONNX metadata has no input_multiple (export with dbr-export)"))?;
        if multiple == 0 {
            return Err(TractError::msg("input_multiple must be positive"));
        }
        let proto = tract_onnx::onnx().model_for_proto_model(&pb)?;
        Ok(Self { proto, multiple, plans: HashMap::new(), plan_order: VecDeque::new(), plan_limit: usize::MAX })
    }

    pub fn open(path: &std::path::Path) -> Result<Self> {
        Self::from_bytes(&std::fs::read(path)?)
    }

    /// Bound retained shape-specific plans. Existing callers retain their prior
    /// behavior; the product pipeline explicitly uses a two-plan LRU per model.
    pub fn set_plan_cache_limit(&mut self, limit: usize) {
        self.plan_limit = limit.max(1);
        while self.plans.len() > self.plan_limit {
            if let Some(key) = self.plan_order.pop_front() { self.plans.remove(&key); }
        }
    }

    fn plan(&mut self, h: usize, w: usize) -> Result<Plan> {
        if let Some(p) = self.plans.get(&(h, w)) {
            self.plan_order.retain(|key| *key != (h, w));
            self.plan_order.push_back((h, w));
            return Ok(p.clone());
        }
        let m = self.proto.clone().with_input_fact(0, f32::fact([1, 1, h, w]).into())?;
        let p = m.into_optimized()?.into_runnable()?;
        while self.plans.len() >= self.plan_limit {
            if let Some(key) = self.plan_order.pop_front() { self.plans.remove(&key); }
        }
        self.plans.insert((h, w), p.clone());
        self.plan_order.push_back((h, w));
        Ok(p)
    }

    /// Run on a canonical (h, w) input; h and w must be multiples of `multiple`.
    pub fn run(&mut self, input: &[f32], h: usize, w: usize) -> Result<OwnedMaps> {
        if h == 0 || w == 0 || h.checked_mul(w) != Some(input.len()) || input.iter().any(|x| !x.is_finite()) {
            return Err(TractError::msg("invalid input shape, buffer length or nonfinite pixels"));
        }
        if !h.is_multiple_of(self.multiple) || !w.is_multiple_of(self.multiple) {
            return Err(TractError::msg(format!("input {h}x{w} is not a multiple of {}", self.multiple)));
        }
        let plan = self.plan(h, w)?;
        let x: Tensor = tract_ndarray::Array4::from_shape_vec((1, 1, h, w), input.to_vec())?.into();
        let y = plan.run(tvec!(x.into()))?.remove(0);
        let shape = y.shape().to_vec();
        if shape.len() != 4 || shape[0] != 1 {
            return Err(TractError::msg(format!("unexpected output shape {shape:?}")));
        }
        Ok(OwnedMaps { data: y.try_as_plain_ram()?.as_slice::<f32>()?.to_vec(), c: shape[1], h: shape[2], w: shape[3] })
    }
}
