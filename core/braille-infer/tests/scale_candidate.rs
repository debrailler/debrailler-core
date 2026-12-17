use braille_infer::scale::{lattice_score, pair_lattice_score};

fn sparse_lattice() -> (Vec<f32>, usize, usize) {
    let (h, w) = (96, 96);
    let mut heat = vec![0.0; h * w];
    // Deterministic thinning of a 6px lattice, observed at an 8px coarse hint.
    // Missing axial neighbours leave sqrt(2)*6px diagonal nearest neighbours.
    for y in 0..12 {
        for x in 0..12 {
            if (x * 37 + y * 19 + x * y * 13) % 11 < 4 {
                heat[(8 + y * 6) * w + 8 + x * 6] = 1.0;
            }
        }
    }
    (heat, h, w)
}

#[test]
fn sparse_refinement_does_not_drift_to_diagonal_spacing() {
    let (heat, h, w) = sparse_lattice();
    let (_, legacy) = lattice_score(&heat, h, w, 1, 8.0);
    assert!((legacy.unwrap() - 72.0_f64.sqrt()).abs() < 1e-12);
    let score = pair_lattice_score(&heat, h, w, 1, 8.0);
    assert!(score.support > 0);
    let refined = score.pitch.unwrap();
    assert!((refined / 6.0 - 1.0).abs() < 0.05, "refined={refined}");
}

#[test]
fn insufficient_pair_evidence_does_not_refine() {
    let (h, w) = (80, 80);
    let mut heat = vec![0.0; h * w];
    for &(x, y) in &[(8, 8), (18, 8), (40, 30), (50, 30), (8, 60), (18, 60)] {
        heat[y * w + x] = 1.0;
    }
    assert_eq!(pair_lattice_score(&heat, h, w, 1, 8.0).pitch, None);
}
