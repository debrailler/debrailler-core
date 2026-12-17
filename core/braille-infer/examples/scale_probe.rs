//! CPU-only scale probes. Protocol is newline-delimited, whitespace separated:
//! `map RAW_F32 H W STRIDE HINT`, `search ONNX IMAGE BASELINE_PITCH`, or
//! `search-legacy ONNX IMAGE BASELINE_PITCH` (early-stop + legacy NN refinement)
//! (paths without whitespace).
//! No model is loaded for map probes; no CUDA path exists.
use std::io::{self, BufRead};
use std::path::Path;
use std::time::Instant;

use braille_infer::scale::{lattice_score, pair_lattice_score};

fn number(value: Option<f64>) -> String {
    value.map_or_else(|| "null".to_owned(), |v| v.to_string())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    for line in io::stdin().lock().lines() {
        let line = line?;
        let args: Vec<_> = line.split_whitespace().collect();
        match args.as_slice() {
            ["map", path, h, w, stride, hint] => {
                let (h, w, stride, hint) = (h.parse()?, w.parse()?, stride.parse()?, hint.parse()?);
                let bytes = std::fs::read(Path::new(path))?;
                if bytes.len() != h * w * 4 {
                    return Err("raw heatmap size mismatch".into());
                }
                let data: Vec<f32> = bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .copied()
                    .map(f32::from_le_bytes)
                    .collect();
                let now = Instant::now();
                let (count, legacy) = lattice_score(&data, h, w, stride, hint);
                let legacy_us = now.elapsed().as_micros();
                let now = Instant::now();
                let pair = pair_lattice_score(&data, h, w, stride, hint);
                let pair_us = now.elapsed().as_micros();
                println!(
                    "{{\"legacy_count\":{count},\"legacy_pitch\":{},\"pair_support\":{},\"pair_pitch\":{},\"pairs\":{},\"peaks\":{},\"legacy_us\":{legacy_us},\"pair_us\":{pair_us}}}",
                    number(legacy),
                    pair.support,
                    number(pair.pitch),
                    pair.pairs,
                    pair.peaks
                );
            }
            [mode @ ("search" | "search-legacy"), onnx, path, baseline] => {
                #[cfg(feature = "image-io")]
                {
                    use braille_core::Thresholds;
                    use braille_infer::{Gray, Model, recognize_with_options};
                    let img = Gray::open(Path::new(path))?;
                    let mut model = Model::open(Path::new(onnx))?;
                    let multiple = model.multiple;
                    let strategy = if *mode == "search-legacy" {
                        braille_infer::scale::ScaleStrategy::EarlyStopLegacy
                    } else {
                        braille_infer::scale::ScaleStrategy::RobustPair
                    };
                    let now = Instant::now();
                    let estimate = braille_infer::scale::estimate_pitch_candidate_with_strategy(
                        &mut model, &img, 8.0, strategy,
                    )?;
                    let estimate_ms = now.elapsed().as_secs_f64() * 1000.0;
                    let thr = Thresholds {
                        recto: 0.4,
                        verso: 0.4,
                        center: 0.4,
                    };
                    let candidate = recognize_with_options(&mut model, &img, Some(estimate.pitch), thr, false, false)?;
                    let baseline = recognize_with_options(&mut model, &img, Some(baseline.parse()?), thr, false, false)?;
                    println!(
                        "{{\"strategy\":\"{strategy:?}\",\"pitch\":{},\"coarse\":{},\"model_calls\":{},\"multiple\":{multiple},\"model_pixels\":{},\"used_fallback\":{},\"stop\":\"{:?}\",\"estimate_ms\":{},\"candidate_lines\":{:?},\"baseline_lines\":{:?},\"candidates\":{:?}}}",
                        estimate.pitch,
                        estimate.coarse,
                        estimate.model_calls,
                        estimate.model_pixels,
                        estimate.used_fallback,
                        estimate.stop,
                        estimate_ms,
                        candidate.page.lines,
                        baseline.page.lines,
                        estimate
                            .candidates
                            .iter()
                            .map(|(p, n)| [*p, *n as f64])
                            .collect::<Vec<_>>()
                    );
                }
                #[cfg(not(feature = "image-io"))]
                return Err(format!("image-io is required: {mode} {onnx} {path} {baseline}").into());
            }
            _ => return Err(format!("unknown command: {line}").into()),
        }
    }
    Ok(())
}
