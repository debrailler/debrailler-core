use braille_core::ctc::{Emission, emission_text, emissions, geometry_from_curve, to_source};

fn close(actual: f64, expected: f64) {
    assert!((actual - expected).abs() < 1e-12, "{actual} != {expected}");
}

#[test]
fn geometry_matches_python_noninteger_resize_and_inverse_shear() {
    let source = [[19.25, 29.3], [91.7, 35.2]];
    let g = geometry_from_curve((131, 109), &source, 11.3).unwrap();
    assert_eq!(g.source_size(), [131, 109]);
    assert_eq!(g.canonical_size(), [93, 77]);
    assert_eq!((g.x0(), g.width(), g.height()), (1, 77, 32));
    for (i, p) in source.iter().enumerate() {
        let c = g.curve()[i];
        close(c[0], (p[0] + 0.5) * g.scale()[0] - 0.5);
        close(c[1], (p[1] + 0.5) * g.scale()[1] - 0.5);
        let restored = to_source(&g, c[0] - g.x0() as f64, 15.5).unwrap();
        close(restored[0], p[0]);
        close(restored[1], p[1]);
    }
    // Independent values from page_reader.to_source; outside-curve y is clamped.
    for (p, expected) in [
        ([0.0, 0.0], [1.6129032258064515, 7.358441558441556]),
        ([76.0, 31.0], [108.66666666666667, 57.14155844155845]),
        ([40.25, 17.75], [58.30913978494624, 35.66586444826277]),
    ] {
        let actual = to_source(&g, p[0], p[1]).unwrap();
        close(actual[0], expected[0]);
        close(actual[1], expected[1]);
    }
}

#[test]
fn blank_only_is_empty_but_zero_class_is_a_literal_space_and_ties_are_first() {
    assert!(emissions(&logits(&[64, 64, 64]), 3, 9).unwrap().is_empty());
    assert_eq!(emission_text(&[]).unwrap(), "");
    let tokens = emissions(&[0.0; 65], 1, 1).unwrap();
    assert_eq!(
        tokens,
        [Emission {
            pattern: 0,
            start: 0,
            end: 1,
            x: 0.0
        }]
    );
    assert_eq!(emission_text(&tokens).unwrap(), " ");
    let tokens = emissions(&logits(&[0, 64, 0, 63]), 4, 13).unwrap();
    assert_eq!(emission_text(&tokens).unwrap(), "  ⠿");
    assert_eq!(tokens.last().unwrap().x, 12.0);
    let mut tied = logits(&[9]);
    tied[3] = 10.0;
    assert_eq!(emissions(&tied, 1, 4).unwrap()[0].pattern, 3);
}

#[test]
fn invalid_logits_widths_and_emitted_patterns_are_errors() {
    for (values, time, width) in [
        (vec![], 0, 0),
        (vec![], 0, 1),
        (vec![0.0; 64], 1, 1),
        (vec![0.0; 65], 1, 0),
        (vec![0.0; 65], 1, 5),
        (vec![0.0; 65], usize::MAX, 1),
        (vec![0.0; 65], 1, usize::MAX),
    ] {
        assert!(emissions(&values, time, width).is_err());
    }
    for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut values = logits(&[1, 64]);
        values[129] = value; // Even nonfinite *guard* logits must be rejected.
        assert!(emissions(&values, 2, 1).is_err());
    }
    assert!(
        emission_text(&[Emission {
            pattern: 64,
            start: 0,
            end: 1,
            x: 0.0
        }])
        .is_err()
    );
}

#[test]
fn geometry_accepts_single_knots_rounds_ties_even_and_extends_endpoints() {
    let g = geometry_from_curve((5, 7), &[[1.0, 2.0]], 16.0).unwrap();
    assert_eq!(g.canonical_size(), [2, 4]);
    assert_eq!((g.x0(), g.width()), (-12, 26));
    close(to_source(&g, 0.0, 15.5).unwrap()[1], 2.0);
    close(to_source(&g, 25.0, 15.5).unwrap()[1], 2.0);
    let g = geometry_from_curve((1, 1), &[[0.0, 0.0]], 1000.0).unwrap();
    assert_eq!(g.canonical_size(), [1, 1]);
    assert_eq!(g.width(), 25);
    let g = geometry_from_curve((40, 40), &[[1.0, 1.0], [4.0, 7.0], [10.0, 1.0]], 8.0).unwrap();
    for (cx, cy) in [
        (-5.0, 1.0),
        (1.0, 1.0),
        (2.5, 4.0),
        (4.0, 7.0),
        (7.0, 4.0),
        (12.0, 1.0),
    ] {
        let p = g.to_canonical(cx - g.x0() as f64, 15.5).unwrap();
        close(p[0], cx);
        close(p[1], cy);
    }
}

#[test]
fn malformed_geometry_and_nonfinite_coordinates_are_errors() {
    for size in [(0, 1), (1, 0), (usize::MAX, 2)] {
        assert!(geometry_from_curve(size, &[[0.0, 0.0]], 8.0).is_err());
    }
    for pitch in [0.0, -1.0, f64::NAN, f64::INFINITY, f64::MIN_POSITIVE] {
        assert!(geometry_from_curve((4, 4), &[[0.0, 0.0]], pitch).is_err());
    }
    for curve in [
        vec![],
        vec![[2.0, 1.0], [1.0, 2.0]],
        vec![[1.0, 1.0], [1.0, 2.0]],
        vec![[f64::NAN, 0.0]],
        vec![[0.0, f64::INFINITY]],
        vec![[f64::MAX, 1.0]],
    ] {
        assert!(geometry_from_curve((4, 4), &curve, 8.0).is_err());
    }
    let g = geometry_from_curve((10, 10), &[[1.0, 1.0]], 8.0).unwrap();
    for p in [[f64::NAN, 1.0], [1.0, f64::INFINITY]] {
        assert!(to_source(&g, p[0], p[1]).is_err());
    }
}

fn logits(path: &[usize]) -> Vec<f32> {
    let mut values = vec![-10.0; 65 * path.len()];
    for (t, &label) in path.iter().enumerate() {
        values[label * path.len() + t] = 10.0;
    }
    values
}

#[test]
fn collapse_preserves_blank_separated_repeats_spaces_and_true_width() {
    // Exact page_reader.py fixture; the last path element is guard padding.
    let path = [1, 1, 64, 1, 0, 0, 64, 9, 9, 63];
    let tokens = emissions(&logits(&path), path.len(), 35).unwrap();
    let actual: Vec<_> = tokens
        .iter()
        .map(|t| (t.pattern, t.start, t.end, t.x))
        .collect();
    assert_eq!(
        actual,
        [
            (1, 0, 2, 2.0),
            (1, 3, 4, 12.0),
            (0, 4, 6, 18.0),
            (9, 7, 9, 30.0)
        ]
    );
    assert_eq!(emission_text(&tokens).unwrap(), "⠁⠁ ⠉");
}
