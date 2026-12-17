//! Line-grouping priors. The Phase 4 callers load these from reader-settings.json.
//! The dependency-free historical decoder keeps its original operating point.

#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(
    feature = "product-page",
    derive(serde::Deserialize),
    serde(deny_unknown_fields)
)]
pub struct LineSettings {
    pub skew_reach_widths: f64,
    pub skew_offset_heights: f64,
    pub min_local_angles: usize,
    pub max_gap_widths: f64,
    pub offset_heights: f64,
    pub across_penalty: f64,
    pub gap_percentile: f64,
    pub short_gap_ratio: f64,
}

impl LineSettings {
    pub(crate) const HISTORICAL_MIN_FORWARD_WIDTHS: f64 = 0.3;
    pub(crate) const HISTORICAL_RADIUS_WIDTHS: f64 = 8.0;
    pub(crate) const HISTORICAL_SLOPE_SPREAD: f64 = 0.03;

    pub const HISTORICAL: Self = Self {
        skew_reach_widths: 2.5,
        skew_offset_heights: 0.5,
        min_local_angles: 5,
        max_gap_widths: 10.0,
        offset_heights: 0.4,
        across_penalty: 4.0,
        gap_percentile: 25.0,
        short_gap_ratio: 1.5,
    };

    pub fn valid(&self) -> bool {
        [
            self.skew_reach_widths,
            self.skew_offset_heights,
            self.max_gap_widths,
            self.offset_heights,
            self.across_penalty,
            self.short_gap_ratio,
        ]
        .iter()
        .all(|v| v.is_finite() && *v > 0.0)
            && self.min_local_angles > 0
            && (0.0..=100.0).contains(&self.gap_percentile)
    }
}
