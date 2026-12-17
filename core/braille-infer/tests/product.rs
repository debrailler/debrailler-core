use braille_infer::product::{Arm, Cell, Frame, MAX_IMAGE_PIXELS, Page, Product, check_area};
use braille_infer::{Gray, Model};

// Real dynamic ONNX graph: Mul(image, 0) -> Tile([1,9,1,1]).
// Exercises all 11 scale forwards and the complete absent-sign recovery path
// without trained models, external fixtures, or a mocked inference runtime.
const EMPTY_ONNX: &str = concat!(
    "08083ac3010a190a05696d6167650a047a65726f1205626c616e6b22034d756c0a250a05626c616e6b0a0772657065617473120d70726f626162696c6974696573220454696c65",
    "120c70726f647563742d746573742a0e100122040000000042047a65726f2a13080410073a04010901014207726570656174735a210a05696d61676512180a16080112120a0208010a0208010a031201480a03120157",
    "62290a0d70726f626162696c697469657312180a16080112120a0208010a0208090a031201480a0312015742040a00101272140a0e696e7075745f6d756c7469706c6512023136",
);

fn bytes(hex: &str) -> Vec<u8> {
    hex.as_bytes()
        .as_chunks::<2>()
        .0
        .iter()
        .map(|p| u8::from_str_radix(std::str::from_utf8(p).unwrap(), 16).unwrap())
        .collect()
}
fn model() -> Product {
    Product::from_bytes(&bytes(EMPTY_ONNX), &bytes(EMPTY_ONNX)).unwrap()
}
fn image() -> Gray {
    Gray {
        w: 128,
        h: 1,
        data: vec![127; 128],
    }
}

#[test]
fn complete_pipeline_retains_historical_search_and_reuses_identical_views() {
    let result = model().recognize(&image()).unwrap();
    assert_eq!(result.scale.len(), 11);
    assert!(
        result
            .scale
            .iter()
            .all(|s| s.count == 0 && s.median.is_none())
    );
    assert_eq!(result.observation.native_pitch, result.scale[0].pitch);
    assert!(!result.observation.observable);
    assert!(result.observation.sign.is_none());
    assert!(result.support.points.is_empty());
    assert_eq!(result.page, Page::default());
    assert_eq!(result.decision.arm, Arm::Selected);
    assert_eq!(result.views.len(), 4);
    assert!(
        result
            .views
            .iter()
            .all(|v| v.pixels_sha256 == result.views[0].pixels_sha256)
    );
    assert_eq!(result.forwards.len(), 15);
    assert_eq!(result.forwards.last().unwrap().stage, "reader/original");
}

#[test]
fn cancellation_is_returned_and_does_not_poison_reuse() {
    let mut product = model();
    let mut stages = Vec::new();
    let failure = product
        .recognize_with_progress(&image(), &mut |stage| {
            stages.push(stage.to_owned());
            if stages.len() == 3 {
                return Err(std::io::Error::other("cancelled by caller").into());
            }
            Ok(())
        })
        .unwrap_err();
    assert!(failure.to_string().contains("cancelled by caller"));
    assert_eq!(stages.len(), 3);
    assert_eq!(product.recognize(&image()).unwrap().forwards.len(), 15);
}

#[test]
fn product_rejects_bad_models_images_and_model_probabilities() {
    assert!(Product::from_bytes(b"bad", &bytes(EMPTY_ONNX)).is_err());
    let wrong_multiple = EMPTY_ONNX.replace("12023136", "12023332");
    assert!(Product::from_bytes(&bytes(&wrong_multiple), &bytes(EMPTY_ONNX)).is_err());
    let mut product = model();
    for bad in [
        Gray {
            w: 0,
            h: 1,
            data: vec![],
        },
        Gray {
            w: 2,
            h: 2,
            data: vec![0],
        },
        Gray {
            w: usize::MAX,
            h: 1,
            data: vec![],
        },
    ] {
        assert!(product.recognize(&bad).is_err());
    }
    assert!(check_area(8064, 6048, MAX_IMAGE_PIXELS).is_ok());
    assert!(check_area(10000, 10000, MAX_IMAGE_PIXELS).is_err());
    // A finite-shaped graph returning NaN must fail before peak extraction.
    let nan = EMPTY_ONNX.replace("22040000000042047a65726f", "22040000c07f42047a65726f");
    let mut invalid = Product::from_bytes(&bytes(&nan), &bytes(EMPTY_ONNX)).unwrap();
    assert!(
        invalid
            .recognize(&image())
            .unwrap_err()
            .to_string()
            .contains("finite nine-channel")
    );
}

#[test]
fn bounded_runner_survives_eviction_and_rejects_invalid_buffers() {
    let mut runner = Model::from_bytes(&bytes(EMPTY_ONNX)).unwrap();
    runner.set_plan_cache_limit(2);
    for w in [16, 32, 48, 16, 64, 32] {
        let result = runner.run(&vec![0.7; 16 * w], 16, w).unwrap();
        assert_eq!((result.c, result.h, result.w), (9, 16, w));
        assert!(result.data.iter().all(|&v| v == 0.));
    }
    assert!(runner.run(&[], usize::MAX, 16).is_err());
    assert!(runner.run(&[f32::NAN; 256], 16, 16).is_err());
    assert!(runner.run(&[0.; 255], 16, 16).is_err());
}

#[test]
fn short_line_filter_preserves_gaps_without_relinking_and_reindexes_cells() {
    let make = |line, col, score| Cell {
        center: [20. * col as f64, 30. * line as f64],
        dots: 1,
        score,
        line,
        col,
        side: "recto".into(),
    };
    let page = Page {
        cells: vec![
            make(0, 0, 0.499),
            make(0, 1, 0.5),
            make(0, 2, 0.9),
            make(1, 0, 0.2),
        ],
        dots: vec![],
        lines: vec!["⠁ ⠁  ⠁".into(), "⠁".into()],
    };
    let filtered = page.filtered().unwrap();
    assert_eq!(filtered.lines, ["⠁ ⠁"]);
    assert_eq!(
        filtered
            .cells
            .iter()
            .map(|c| (c.line, c.col))
            .collect::<Vec<_>>(),
        [(0, 0), (0, 1)]
    );
    assert_eq!(filtered.cells[0].center, page.cells[1].center);
    let dense = Page {
        cells: (0..5).map(|c| make(0, c, 0.4)).collect(),
        dots: vec![],
        lines: vec!["⠁⠁⠁⠁⠁".into()],
    };
    assert_eq!(dense.filtered().unwrap(), dense);
}

#[test]
fn canonical_padding_retains_half_pixel_transform_and_replicates_edges() {
    let image = Gray {
        w: 2,
        h: 1,
        data: vec![0, 255],
    };
    let (frame, pixels) = Frame::canonical(&image, 8.).unwrap();
    let canonical = frame.padded(&pixels).unwrap();
    assert_eq!((frame.w, frame.h), (16, 16));
    assert_eq!((frame.valid_w, frame.valid_h), (2, 1));
    assert_eq!(frame.back(frame.forward([0.25, 0.75])), [0.25, 0.75]);
    for y in 0..16 {
        assert_eq!(canonical.data[y * 16], 0.);
        assert!(
            canonical.data[y * 16 + 1..y * 16 + 16]
                .iter()
                .all(|&v| v == 1.)
        );
    }
}

#[test]
fn normalization_merges_transitive_duplicates_and_abstains_at_edges() {
    use braille_infer::product::normalize::{merge_centres, normalize};
    let points = [[24., 30.], [20., 30.], [22., 30.], [20., 30.], [1., 3.]];
    assert_eq!(merge_centres(&points, 8.).unwrap(), [[1., 3.], [22., 30.]]);
    let pixels = Gray {
        w: 16,
        h: 16,
        data: (0..=255).collect(),
    };
    let (unchanged, stats) = normalize(&pixels, &[[0., 0.], [15., 15.]], 8., 1.).unwrap();
    assert_eq!(unchanged, pixels);
    assert_eq!(stats.edge_skipped, 2);
    assert_eq!(stats.covered_pixels, 0);
}

#[test]
fn selector_uses_strict_margins_and_stable_coverage_then_sign_ties() {
    use braille_infer::product::selection::{Comparison, decide};
    let c = Comparison {
        eligible: true,
        checks: Default::default(),
        rejected: vec![],
        gain: 0.3,
        net_supported: 3,
        new_cells: 3,
        new_supported: 3,
        protected_lost: vec![],
        tile_losses: Default::default(),
        matched: 0,
    };
    let all = [c.clone(), c.clone(), c];
    let decision = decide(&all, [0.3, 0.3]).unwrap();
    assert_eq!(decision.arm, Arm::Selected);
    assert_eq!(decision.margin_rejected.len(), 3);
    assert_eq!(decide(&all, [0.3, 0.05]).unwrap().arm, Arm::Opposite);
    assert_eq!(
        decide(&all, [0.2, 0.05]).unwrap().arm,
        Arm::ExpandedSelected
    );
}

#[test]
fn invalid_scale_maps_return_errors_without_overflow_or_nan_coordinates() {
    use braille_infer::{OwnedMaps, product::scale_score};
    assert!(
        scale_score(&OwnedMaps {
            c: 9,
            w: usize::MAX,
            h: 16,
            data: vec![]
        })
        .is_err()
    );
    assert!(
        scale_score(&OwnedMaps {
            c: 9,
            w: 16,
            h: 16,
            data: vec![f32::NAN; 9 * 16 * 16]
        })
        .is_err()
    );
}

#[test]
fn tiny_pitch_spatial_queries_return_without_integer_overflow() {
    use braille_infer::product::normalize::merge_centres;
    assert_eq!(
        merge_centres(&[[20., 30.], [21., 30.]], 1e-30).unwrap(),
        [[20., 30.], [21., 30.]]
    );
}

#[test]
fn rotated_overlapping_relief_matches_independent_scipy_fixture() {
    use braille_infer::product::{hash, normalize::normalize, shading::shading};
    let pixels = Gray {
        w: 24,
        h: 16,
        data: (0..16)
            .flat_map(|y| (0..24).map(move |x| ((37 * x + 53 * y + 11 * x * y) % 256) as u8))
            .collect(),
    };
    let points = [[8.4, 7.8], [10.2, 8.8], [1., 1.], [18.2, 8.3]];
    // Frozen Python/SciPy reference, independent from the native implementation.
    let (output, stats) = normalize(&pixels, &points, 5.25, 0.781).unwrap();
    assert_eq!(
        hash(&output.data),
        "5052e59105f646b6f119367a0d47da56212f60dcc65843106018159782af905b"
    );
    assert_eq!(
        (
            stats.usable_centres,
            stats.edge_skipped,
            stats.covered_pixels,
            stats.overlapping_pixels
        ),
        (3, 1, 55, 11)
    );
    assert_eq!(stats.mean_absolute_change, 7.528645833333333);
    let lighting = shading(&pixels, &points, 5.25).unwrap();
    assert_eq!(lighting.valid, [true, true, false, true]);
    for (actual, expected) in lighting
        .axis
        .iter()
        .zip([0.6371187866277008, -0.770765626974923])
    {
        assert!((actual - expected).abs() < 1e-12);
    }
}
