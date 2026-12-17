//! Explicit scale strategies: selected early-stop legacy and research pair refinement.

use super::{CANON_LONG, LADDER, PairLatticeScore, lattice_score, pair_lattice_score};
use crate::preprocess::{Gray, to_canonical};
use crate::runner::{Model, Result};
use braille_core::maps::RECTO;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScaleStop {
    PitchAgreed,
    ScoreDeclined,
    LadderExhausted,
    LegacyFallback,
}

/// Search/refinement choices are explicit: the cheaper legacy mode is not a
/// sparse/diagonal refinement fix. RobustPair remains a research-only option.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScaleStrategy {
    RobustPair,
    /// Legacy NN count selects the first maximum; its NN median refines pitch.
    /// Pair evidence only guards early exits, never changes maximum/refinement.
    EarlyStopLegacy,
}

/// A candidate estimate plus measured work, excluding the final recognition call.
#[derive(Debug, Clone, PartialEq)]
pub struct CandidatePitchEstimate {
    pub pitch: f64,
    pub coarse: f64,
    /// (native pitch, strategy score); only rungs actually evaluated. The score
    /// is qualified axial support for RobustPair, legacy NN count otherwise.
    pub candidates: Vec<(f64, usize)>,
    pub model_calls: usize,
    pub model_pixels: usize,
    pub used_fallback: bool,
    pub stop: ScaleStop,
}

/// Opt-in pair-mode refinement + early-stopping ladder. Two adjacent strongly
/// supported native estimates agreeing within 3.5%, or two consecutive rungs
/// below 85% of a strongly supported maximum, stop the search. Unsupported pages complete
/// the old ladder and use its exact first-maximum NN result, without rerunning
/// any model calls. A model error propagates, never silently becoming a pitch.
/// This candidate is not selected until public-val CER/latency gates are run.
pub fn estimate_pitch_candidate(
    model: &mut Model,
    img: &Gray,
    pitch: f64,
) -> Result<CandidatePitchEstimate> {
    estimate_pitch_candidate_with_strategy(model, img, pitch, ScaleStrategy::RobustPair)
}

/// Additive strategy selector; the historical and original candidate entry
/// points retain their behavior. No strategy is selected by recognize().
pub fn estimate_pitch_candidate_with_strategy(
    model: &mut Model,
    img: &Gray,
    pitch: f64,
    strategy: ScaleStrategy,
) -> Result<CandidatePitchEstimate> {
    if img.w == 0
        || img.h == 0
        || img.data.len() != img.w * img.h
        || !pitch.is_finite()
        || pitch <= 0.0
    {
        return Err(tract_onnx::prelude::TractError::msg(
            "invalid scale-estimator image or canonical pitch",
        ));
    }
    search_candidate(img.w.max(img.h) as f64, pitch, strategy, |native| {
        let canon = to_canonical(img, native, pitch, model.multiple);
        let maps = model.run(&canon.data, canon.h, canon.w)?;
        let heat = maps.view().channel(RECTO);
        let stride = canon.h / maps.h;
        Ok((
            pair_lattice_score(heat, maps.h, maps.w, stride, pitch),
            lattice_score(heat, maps.h, maps.w, stride, pitch),
            canon.h * canon.w,
        ))
    })
}

type Observation = (PairLatticeScore, (usize, Option<f64>), usize);

fn search_candidate(
    long: f64,
    pitch: f64,
    strategy: ScaleStrategy,
    mut run: impl FnMut(f64) -> Result<Observation>,
) -> Result<CandidatePitchEstimate> {
    let p_hi = pitch * long / CANON_LONG.0;
    let p_lo = pitch * long / CANON_LONG.1;
    let mut p = p_hi;
    let mut candidates = Vec::new();
    let mut pixels = 0;
    let mut legacy = None;
    let mut best = None;
    let mut best_strong = false;
    let mut declines = 0;
    let mut previous: Option<(f64, usize)> = None;
    let mut stop = ScaleStop::LadderExhausted;
    while p >= p_lo {
        let (pair, old, work) = run(p)?;
        pixels += work;
        if legacy.is_none_or(|b: (usize, Option<f64>, f64)| old.0 > b.0) {
            legacy = Some((old.0, old.1, p));
        }
        let pair_qualified = pair.support >= 32
            && pair.pairs >= 24
            && pair.support * 5 >= pair.peaks
            && pair
                .pitch
                .is_some_and(|m| m >= 0.75 * pitch && m <= 1.25 * pitch);
        let pair_strong = pair_qualified && pair.support >= 64 && pair.pairs >= 48;
        let (qualified, n, refined, strong) = match strategy {
            ScaleStrategy::RobustPair => (
                pair_qualified,
                if pair_qualified { pair.support } else { 0 },
                pair.pitch,
                pair_strong,
            ),
            ScaleStrategy::EarlyStopLegacy => (
                old.0 > 0 && old.1.is_some(),
                old.0,
                old.1,
                pair_strong && old.0 >= 64 && old.1.is_some(),
            ),
        };
        candidates.push((p, n));
        if qualified && best.is_none_or(|b: (usize, f64, f64)| n > b.0) {
            best = Some((n, refined.unwrap(), p));
            best_strong = strong;
            declines = 0;
        } else if best.is_some_and(|b| n * 100 < b.0 * 85) {
            declines += 1;
        } else {
            declines = 0;
        }
        let native = refined.map_or(p, |m| p * m / pitch);
        if strong
            && best_strong
            && previous.is_some_and(|(prev, prev_n)| {
                let b = best.unwrap();
                (native / prev - 1.0).abs() <= 0.035
                    && n * 100 >= b.0 * 85
                    && prev_n * 100 >= b.0 * 85
                    && (native / (b.2 * b.1 / pitch) - 1.0).abs() <= 0.035
            })
        {
            stop = ScaleStop::PitchAgreed;
            break;
        }
        previous = strong.then_some((native, n));
        if best_strong && declines >= 2 {
            stop = ScaleStop::ScoreDeclined;
            break;
        }
        p /= LADDER;
    }
    let used_fallback = best.is_none();
    let (coarse, refined) = match best {
        Some((_, refined, coarse)) => (coarse, Some(refined)),
        None => {
            stop = ScaleStop::LegacyFallback;
            let (_, med, coarse) = legacy.unwrap_or((0, None, p_hi));
            (coarse, med)
        }
    };
    Ok(CandidatePitchEstimate {
        pitch: refined.map_or(coarse, |m| coarse * m / pitch),
        coarse,
        model_calls: candidates.len(),
        candidates,
        model_pixels: pixels,
        used_fallback,
        stop,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scale::PairLatticeScore;

    fn observation(n: usize) -> (PairLatticeScore, (usize, Option<f64>), usize) {
        (
            PairLatticeScore {
                pitch: (n > 0).then_some(8.0),
                support: n,
                pairs: n,
                peaks: n * 2,
            },
            (n, (n > 0).then_some(8.0)),
            100,
        )
    }

    #[test]
    fn stops_after_two_supported_score_declines() {
        let scores = [0, 16, 100, 400, 300, 200];
        let mut calls = 0;
        let got = search_candidate(1200.0, 8.0, ScaleStrategy::RobustPair, |_| {
            let n = scores.get(calls).copied().unwrap_or(0);
            calls += 1;
            Ok(observation(n))
        })
        .unwrap();
        assert_eq!(calls, 6);
        assert_eq!(got.model_calls, calls);
        assert_eq!(got.model_pixels, 600);
        assert_eq!(got.stop, ScaleStop::ScoreDeclined);
        assert!(!got.used_fallback);
        assert!((got.pitch - 25.0 / 1.25_f64.powi(3)).abs() < 1e-12);
    }

    #[test]
    fn weak_qualified_peak_followed_by_two_zeros_does_not_hide_true_pitch() {
        // Public-val index 43 began with support 38, 0, 0 at native pitches
        // 28.6667, 22.9333, 18.3467. That weak maximum is not an exit warrant.
        let scores = [38, 0, 0, 400, 0, 0];
        for strategy in [ScaleStrategy::RobustPair, ScaleStrategy::EarlyStopLegacy] {
            let mut calls = 0;
            let got = search_candidate(1376.0, 8.0, strategy, |native| {
                let n = scores.get(calls).copied().unwrap_or(0);
                calls += 1;
                let mut obs = observation(n);
                if calls == 4 {
                    obs.0.pitch = Some(12.02 * 8.0 / native);
                    obs.1.1 = obs.0.pitch;
                }
                Ok(obs)
            })
            .unwrap();
            assert_eq!(
                calls, 6,
                "weak support must not stop before the strong true-pitch observation"
            );
            assert_eq!(got.stop, ScaleStop::ScoreDeclined);
            assert!((got.pitch - 12.02).abs() < 1e-12);
        }
    }

    #[test]
    fn agreeing_native_pitch_at_adjacent_rungs_stops_before_large_images() {
        let mut calls = 0;
        let got = search_candidate(1200.0, 8.0, ScaleStrategy::RobustPair, |native| {
            calls += 1;
            let mut obs = observation(if calls < 3 { 0 } else { 200 });
            obs.0.pitch = (calls >= 3).then_some(13.0 * 8.0 / native);
            Ok(obs)
        })
        .unwrap();
        assert_eq!(calls, 4);
        assert_eq!(got.stop, ScaleStop::PitchAgreed);
        assert!((got.pitch - 13.0).abs() < 1e-12);
    }

    #[test]
    fn unsupported_page_runs_exact_legacy_fallback_deterministically() {
        for strategy in [ScaleStrategy::RobustPair, ScaleStrategy::EarlyStopLegacy] {
            let mut calls = 0;
            let got = search_candidate(1200.0, 8.0, strategy, |_| {
                calls += 1;
                Ok(observation(0))
            })
            .unwrap();
            assert_eq!(calls, 11);
            assert_eq!(got.pitch, 25.0);
            assert_eq!(got.coarse, 25.0);
            assert!(got.used_fallback);
            assert_eq!(got.stop, ScaleStop::LegacyFallback);
        }
    }

    #[test]
    fn early_stop_legacy_keeps_nn_first_maximum_and_nn_refinement() {
        let pair_scores = [0, 400, 300, 200, 0, 0];
        let nn_scores = [0, 200, 300, 400, 100, 50];
        let mut calls = 0;
        let got = search_candidate(1200.0, 8.0, ScaleStrategy::EarlyStopLegacy, |_| {
            let mut obs = observation(pair_scores.get(calls).copied().unwrap_or(0));
            obs.1 = (nn_scores.get(calls).copied().unwrap_or(0), Some(7.5));
            calls += 1;
            Ok(obs)
        })
        .unwrap();
        assert_eq!(
            calls, 6,
            "pair-score declines must not preempt the NN maximum"
        );
        assert_eq!(got.stop, ScaleStop::ScoreDeclined);
        assert_eq!(got.candidates[3].1, 400);
        assert!((got.coarse - 25.0 / 1.25_f64.powi(3)).abs() < 1e-12);
        assert!((got.pitch - got.coarse * 7.5 / 8.0).abs() < 1e-12);
    }

    #[test]
    fn legacy_count_ties_keep_the_first_rung_and_do_not_enable_unbacked_exit() {
        let mut calls = 0;
        let got = search_candidate(1200.0, 8.0, ScaleStrategy::EarlyStopLegacy, |_| {
            calls += 1;
            let mut obs = observation(0);
            obs.1 = (100, Some(if calls == 1 { 7.5 } else { 8.0 }));
            Ok(obs)
        })
        .unwrap();
        assert_eq!(calls, 11);
        assert_eq!(got.coarse, 25.0);
        assert_eq!(got.pitch, 25.0 * 7.5 / 8.0);
        assert_eq!(got.stop, ScaleStop::LadderExhausted);
    }

    #[test]
    fn model_errors_propagate_for_both_strategies() {
        for strategy in [ScaleStrategy::RobustPair, ScaleStrategy::EarlyStopLegacy] {
            let got = search_candidate(1200.0, 8.0, strategy, |_| {
                Err(tract_onnx::prelude::TractError::msg("scale model failure"))
            });
            assert!(got.unwrap_err().to_string().contains("scale model failure"));
        }
    }

    #[test]
    fn weak_pair_mode_does_not_trigger_early_exit() {
        let mut calls = 0;
        let got = search_candidate(1200.0, 8.0, ScaleStrategy::RobustPair, |_| {
            calls += 1;
            let mut obs = observation(if calls == 2 { 7 } else { 0 });
            // The legacy first maximum still supplies its own refinement.
            obs.1 = (if calls == 4 { 20 } else { 0 }, Some(7.5));
            Ok(obs)
        })
        .unwrap();
        assert_eq!(calls, 11);
        assert!(got.used_fallback);
        assert!((got.pitch - (25.0 / 1.25_f64.powi(3)) * 7.5 / 8.0).abs() < 1e-12);
    }
}
