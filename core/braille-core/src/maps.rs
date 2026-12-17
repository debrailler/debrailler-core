//! The model's output maps, channel-major (C, H, W), already through sigmoid/softmax.

/// Channel indices of the heatmaps; the cell heads follow from `N_HEAT`.
pub const RECTO: usize = 0;
pub const VERSO: usize = 1;
pub const CENTER: usize = 2;
pub const N_HEAT: usize = 3;

#[derive(Debug, Clone)]
pub struct Maps<'a> {
    pub data: &'a [f32],
    pub c: usize,
    pub h: usize,
    pub w: usize,
}

impl<'a> Maps<'a> {
    pub fn new(data: &'a [f32], c: usize, h: usize, w: usize) -> Self {
        assert_eq!(data.len(), c * h * w, "maps: data length does not match (C, H, W)");
        Self { data, c, h, w }
    }

    pub fn channel(&self, k: usize) -> &'a [f32] {
        &self.data[k * self.h * self.w..(k + 1) * self.h * self.w]
    }

    #[inline]
    pub fn at(&self, k: usize, y: usize, x: usize) -> f32 {
        self.data[(k * self.h + y) * self.w + x]
    }
}
