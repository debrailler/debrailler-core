//! Candidate-only regression fixtures: legacy behavior is deliberately unchanged.
use braille_core::lines::{lines_from_slots, link_lines};

#[test]
fn varying_line_pitch_does_not_create_word_spaces() {
    let mut points = Vec::new();
    for (y, pitch, count) in [(0.0, 25.0, 12), (50.0, 45.0, 5)] {
        points.extend((0..count).map(|i| [i as f64 * pitch, y]));
    }
    let legacy = link_lines(&points, 18.0, 28.0);
    let codes = vec![1; points.len()];
    assert!(
        lines_from_slots(&codes, &legacy).0[1].contains(' '),
        "root cause: the page-wide 25px pitch splits a 45px-pitch line"
    );
    let candidate = braille_core::lines::link_lines_candidate(&points, 18.0, 28.0).linked;
    assert_eq!(lines_from_slots(&codes, &candidate).0[1], "⠁⠁⠁⠁⠁");
}

#[test]
fn long_gap_fragments_are_stitched_without_joining_adjacent_rows() {
    let mut points: Vec<_> = [0.0, 25.0, 50.0, 275.0, 300.0, 325.0]
        .into_iter()
        .map(|x| [x, 0.0])
        .collect();
    points.extend([0.0, 25.0, 50.0].into_iter().map(|x| [x, 45.0]));
    let codes = vec![1; points.len()];
    let legacy = link_lines(&points, 18.0, 28.0);
    assert_eq!(
        lines_from_slots(&codes, &legacy).0.len(),
        3,
        "root cause: MAX_GAP cuts the first physical line in two"
    );
    let candidate = braille_core::lines::link_lines_candidate(&points, 18.0, 28.0);
    assert_eq!(
        lines_from_slots(&codes, &candidate.linked).0,
        vec!["⠁⠁⠁ ⠁⠁⠁", "⠁⠁⠁"]
    );
    assert_eq!(candidate.stitched_chains, 1);
}

#[test]
fn collision_orphan_is_inserted_only_into_an_empty_lattice_slot() {
    let points = [
        [0.0, 0.0],
        [25.0, 9.0],
        [50.0, 0.0],
        [75.0, 0.0],
        [100.0, 0.0],
    ];
    let legacy = link_lines(&points, 18.0, 28.0);
    assert_ne!(
        legacy.line_of[0], legacy.line_of[1],
        "root cause: 0→50 wins; 25→50 is discarded without rerouting"
    );
    let candidate = braille_core::lines::link_lines_candidate(&points, 18.0, 28.0);
    assert!(candidate.linked.line_of.iter().all(|&ln| ln == 0));
    assert_eq!(candidate.linked.slot_of, vec![0, 1, 2, 3, 4]);
}

#[test]
fn selected_layout_matches_full_evidence_page_without_rewriting_bits() {
    let (data, p) = phase_fixture();
    let maps = braille_core::Maps::new(&data, 9, p.valid_h, p.valid_w);
    assert_eq!(
        braille_core::decode_page_layout(&maps, &p),
        braille_core::decode_page_candidate(&maps, &p).page
    );
}

fn phase_fixture() -> (Vec<f32>, braille_core::DecodeParams) {
    let (w, h) = (128, 80);
    let mut data = vec![0.0; 9 * w * h];
    for (x, code) in [(20usize, 63u8), (40, 63), (52, 8), (80, 63), (100, 63)] {
        data[(2 * h + 32) * w + x] = 0.95;
        for bit in 0..6 {
            for y in 31..=33 {
                for xx in x - 1..=x + 1 {
                    data[((3 + bit) * h + y) * w + xx] =
                        if code & (1 << bit) != 0 { 0.95 } else { 0.05 };
                }
            }
        }
    }
    for (x, code) in [(20i32, 63u8), (40, 63), (60, 1), (80, 63), (100, 63)] {
        for bit in 0..6 {
            if code & (1 << bit) != 0 {
                let xx = (x + if bit < 3 { -4 } else { 4 }) as usize;
                let yy = (32 + ((bit % 3) - 1) * 8) as usize;
                data[yy * w + xx] = 0.95;
            }
        }
    }
    let p = braille_core::DecodeParams {
        stride: 1,
        head: braille_core::Head::Bits,
        thr: braille_core::Thresholds {
            recto: 0.4,
            verso: 0.4,
            center: 0.4,
        },
        fx: 1.0,
        fy: 1.0,
        valid_w: w,
        valid_h: h,
        native_pitch: 8.0,
    };
    (data, p)
}

#[test]
fn line_phase_resolves_a_mirrored_single_column_without_overwriting_b() {
    let (data, p) = phase_fixture();
    let maps = braille_core::Maps::new(&data, 9, 80, 128);
    let page = braille_core::decode_page(&maps, &p);
    assert_eq!(
        page.cells[2].dots, 8,
        "root cause: B's shifted centre explains the lone column as the right column"
    );
    let candidate = braille_core::candidate::decode_page_candidate(&maps, &p);
    assert_eq!(candidate.evidence[2].geometric_dots, Some(1));
    assert_eq!(candidate.page.cells[2].dots, 8);
    assert_eq!(
        candidate.evidence[2].agreement,
        braille_core::candidate::Agreement::Disagree
    );
    assert_eq!(candidate.evidence[2].geometric_center, Some([60.0, 32.0]));
}

#[test]
fn single_column_only_line_abstains_despite_confident_b_bits() {
    let (mut data, p) = phase_fixture();
    data[..128 * 80].fill(0.0);
    for x in [16, 36, 56, 76, 96] {
        data[24 * 128 + x] = 0.95;
    }
    let candidate = braille_core::candidate::decode_page_candidate(
        &braille_core::Maps::new(&data, 9, 80, 128),
        &p,
    );
    for evidence in candidate.evidence {
        assert_eq!(
            evidence.agreement,
            braille_core::candidate::Agreement::Abstain
        );
        assert_eq!(evidence.geometric_dots, None);
        assert_eq!(
            evidence.status,
            braille_core::candidate::GeometryStatus::InsufficientAnchors
        );
        assert!(
            evidence
                .bit_probabilities
                .iter()
                .all(|v| !v.is_nan() && !(0.1..=0.9).contains(v))
        );
    }
}

#[test]
fn missing_recto_evidence_is_not_confident_agreement_or_cell_deletion() {
    let (mut data, p) = phase_fixture();
    data[24 * 128 + 56] = 0.0;
    let candidate = braille_core::candidate::decode_page_candidate(
        &braille_core::Maps::new(&data, 9, 80, 128),
        &p,
    );
    assert_eq!(candidate.page.cells.len(), 5);
    assert_eq!(candidate.page.cells[2].dots, 8);
    assert_eq!(
        candidate.evidence[2].status,
        braille_core::candidate::GeometryStatus::NoRectoSupport
    );
    assert_eq!(
        candidate.evidence[2].agreement,
        braille_core::candidate::Agreement::Abstain
    );
    assert_eq!(candidate.evidence[2].recto_support, [Some(0.0); 6]);
}

#[test]
fn off_lattice_false_peak_forces_abstention_without_suppressing_b() {
    let (mut data, p) = phase_fixture();
    data[32 * 128 + 60] = 0.95; // between columns; no genuine dot slot here
    let candidate = braille_core::candidate::decode_page_candidate(
        &braille_core::Maps::new(&data, 9, 80, 128),
        &p,
    );
    assert_eq!(candidate.page.cells.len(), 5);
    assert_eq!(
        candidate.evidence[2].status,
        braille_core::candidate::GeometryStatus::ConflictingPeaks
    );
    assert_eq!(candidate.evidence[2].geometric_dots, None);
    assert_eq!(
        candidate.evidence[2].agreement,
        braille_core::candidate::Agreement::Abstain
    );
}

#[test]
fn missing_or_extra_lattice_dot_is_a_disagreement_not_a_silent_correction() {
    for (x, y, value, expected) in [(16, 24, 0.0, 62), (24, 32, 0.0, 47)] {
        let (mut data, p) = phase_fixture();
        data[y * 128 + x] = value;
        let candidate = braille_core::candidate::decode_page_candidate(
            &braille_core::Maps::new(&data, 9, 80, 128),
            &p,
        );
        assert_eq!(candidate.page.cells[0].dots, 63);
        assert_eq!(candidate.evidence[0].geometric_dots, Some(expected));
        assert_eq!(
            candidate.evidence[0].agreement,
            braille_core::candidate::Agreement::Disagree
        );
    }
    let (mut data, p) = phase_fixture();
    data[32 * 128 + 64] = 0.95; // extra right-middle dot on the sparse target
    let candidate = braille_core::candidate::decode_page_candidate(
        &braille_core::Maps::new(&data, 9, 80, 128),
        &p,
    );
    assert_eq!(candidate.evidence[2].geometric_dots, Some(17));
    assert_eq!(candidate.page.cells[2].dots, 8);
}

#[test]
fn perfect_maps_preserve_all_63_patterns_and_head_probabilities() {
    let (w, h) = (1320, 80);
    let mut data = vec![0.0; 9 * w * h];
    for code in 1u8..=63 {
        let x = 20 * code as usize;
        data[(2 * h + 32) * w + x] = 0.95;
        for b in 0..6 {
            let prob = if code & (1 << b) != 0 { 0.97 } else { 0.03 };
            for yy in 31..=33 {
                for xx in x - 1..=x + 1 {
                    data[((3 + b) * h + yy) * w + xx] = prob;
                }
            }
            if code & (1 << b) != 0 {
                data[(24 + (b % 3) * 8) * w + x + if b < 3 { 0 } else { 8 } - 4] = 0.95;
            }
        }
    }
    let mut p = phase_fixture().1;
    p.valid_w = w;
    let maps = braille_core::Maps::new(&data, 9, h, w);
    let legacy = braille_core::decode_page(&maps, &p);
    let candidate = braille_core::candidate::decode_page_candidate(&maps, &p);
    let expected: String = (1u8..=63).map(braille_core::cell::to_char).collect();
    assert_eq!(legacy.lines, vec![expected.clone()]);
    assert_eq!(candidate.page.lines, vec![expected]);
    assert_eq!(candidate.page.cells.len(), 63);
    for (i, e) in candidate.evidence.iter().enumerate() {
        if let Some(code) = e.geometric_dots {
            assert_eq!(code, i as u8 + 1, "pattern {}", i + 1);
            assert_eq!(e.agreement, braille_core::candidate::Agreement::Agree);
        } else {
            assert_eq!(
                e.status,
                braille_core::candidate::GeometryStatus::InsufficientAnchors
            );
            assert!(e.phase_anchor_count < 2);
        }
        for (b, &probability) in e.bit_probabilities.iter().enumerate() {
            let expected = if (i + 1) & (1 << b) != 0 { 0.97 } else { 0.03 };
            assert!((probability - expected).abs() < 1e-6);
        }
    }
}

#[test]
fn gap_evidence_does_not_claim_whether_an_unseen_slot_is_blank() {
    let points = [[0.0, 0.0], [25.0, 0.0], [75.0, 0.0], [100.0, 0.0]];
    let candidate = braille_core::lines::link_lines_candidate(&points, 18.0, 28.0);
    assert_eq!(candidate.gaps[1].missing_slots, 1);
    assert_eq!(candidate.gaps[1].pitch, 25.0);
    assert_eq!(candidate.gaps[1].ratio, 2.0);
    assert_eq!(candidate.linked.slot_of, vec![0, 1, 3, 4]);
    assert_eq!(
        lines_from_slots(&[1, 1, 1, 1], &candidate.linked).0,
        vec!["⠁⠁ ⠁⠁"]
    );
}

#[test]
fn competing_column_phases_abstain() {
    let (mut data, p) = phase_fixture();
    data[..128 * 80].fill(0.0);
    for x in [20, 40, 88, 108] {
        for xx in [x - 4, x + 4] {
            for yy in [24, 32, 40] {
                data[yy * 128 + xx] = 0.95;
            }
        }
    }
    data[24 * 128 + 56] = 0.95;
    let candidate = braille_core::candidate::decode_page_candidate(
        &braille_core::Maps::new(&data, 9, 80, 128),
        &p,
    );
    let e = &candidate.evidence[2];
    assert_eq!(
        e.status,
        braille_core::candidate::GeometryStatus::AmbiguousPhase
    );
    assert_eq!(e.phase_margin, Some(0.0));
    assert_eq!(e.geometric_dots, None);
}

#[test]
fn softmax_evidence_keeps_all_patterns_and_marginal_bits() {
    let (data, mut p) = phase_fixture();
    let mut soft = vec![0.0; 67 * 128 * 80];
    soft[..3 * 128 * 80].copy_from_slice(&data[..3 * 128 * 80]);
    for (x, code) in [(20, 63), (40, 63), (52, 8), (80, 63), (100, 63)] {
        for yy in 31..=33 {
            for xx in x - 1..=x + 1 {
                soft[((3 + code) * 80 + yy) * 128 + xx] = 0.9;
                soft[(3 * 80 + yy) * 128 + xx] = 0.1;
            }
        }
    }
    p.head = braille_core::Head::Softmax;
    let candidate = braille_core::candidate::decode_page_candidate(
        &braille_core::Maps::new(&soft, 67, 80, 128),
        &p,
    );
    assert_eq!(candidate.page.cells[0].dots, 63);
    let e = &candidate.evidence[0];
    assert_eq!(e.pattern_probabilities.as_ref().unwrap().len(), 64);
    assert!((e.pattern_probabilities.as_ref().unwrap()[0] - 0.1).abs() < 1e-6);
    assert!(e.bit_probabilities.iter().all(|v| (*v - 0.9).abs() < 1e-6));
}

#[test]
fn evidence_uses_stride_and_half_pixel_original_frame() {
    let (data, mut p) = phase_fixture();
    p.stride = 2;
    p.fx = 0.5;
    p.fy = 0.5;
    p.valid_w = 256;
    p.valid_h = 160;
    p.native_pitch = 32.0;
    let candidate = braille_core::candidate::decode_page_candidate(
        &braille_core::Maps::new(&data, 9, 80, 128),
        &p,
    );
    assert_eq!(candidate.evidence[2].geometric_center, Some([240.5, 128.5]));
    assert_eq!(candidate.evidence[2].geometric_dots, Some(1));
    assert!(candidate.evidence[2].bit_probabilities[3] > 0.94);
}

#[test]
fn cropped_lattice_slots_abstain_instead_of_counting_padding_as_absence() {
    let (data, mut p) = phase_fixture();
    p.valid_w = 102;
    let candidate = braille_core::candidate::decode_page_candidate(
        &braille_core::Maps::new(&data, 9, 80, 128),
        &p,
    );
    assert_eq!(
        candidate.evidence[4].agreement,
        braille_core::candidate::Agreement::Abstain
    );
    assert_eq!(
        candidate.evidence[4].status,
        braille_core::candidate::GeometryStatus::OffLattice
    );
    assert!(candidate.evidence[4].recto_support[3].is_none());
}

#[test]
fn stitching_rejects_incompatible_tangents_and_occupied_slots() {
    let points = [
        [0., 0.],
        [25., 0.],
        [50., 0.],
        [275., 12.],
        [300., 14.],
        [325., 16.],
    ];
    let candidate = braille_core::lines::link_lines_candidate(&points, 18., 28.);
    assert_eq!(candidate.stitched_chains, 0);
    let points = [
        [0., 0.],
        [25., 0.],
        [26., 9.],
        [50., 0.],
        [75., 0.],
        [100., 0.],
    ];
    let candidate = braille_core::lines::link_lines_candidate(&points, 18., 28.);
    assert_ne!(candidate.linked.line_of[1], candidate.linked.line_of[2]);
}

#[test]
fn empty_map_and_negative_result_keep_legacy_page_contract() {
    let (mut data, p) = phase_fixture();
    data.fill(0.0);
    let maps = braille_core::Maps::new(&data, 9, 80, 128);
    let legacy = braille_core::decode_page(&maps, &p);
    let candidate = braille_core::candidate::decode_page_candidate(&maps, &p);
    assert_eq!(candidate.page, legacy);
    assert!(candidate.evidence.is_empty());
    assert!(candidate.layout.gaps.is_empty());
}

#[test]
fn local_gap_oracle_is_stable_under_skew_and_input_permutation() {
    for deg in [-7.0f64,-2.0,0.0,7.0] {
        for reverse in [false,true] {
            let t=deg.to_radians();
            let mut points=Vec::new();
            for (row,pitch,slots) in [(0,25.0,vec![0,1,2,4,5]),(1,40.0,vec![0,1,2,3])] {
                for slot in slots {
                    let (x,y)=(100.0+pitch*slot as f64,100.0+50.0*row as f64);
                    points.push([x*t.cos()-y*t.sin(),x*t.sin()+y*t.cos()]);
                }
            }
            if reverse {points.reverse();}
            let candidate=braille_core::lines::link_lines_candidate(&points,18.0,28.0);
            assert_eq!(lines_from_slots(&vec![63;points.len()],&candidate.linked).0,
                vec!["⠿⠿⠿ ⠿⠿","⠿⠿⠿⠿"],"{deg}, reverse={reverse}");
            assert!((candidate.line_pitches[0]-25.0).abs()<1e-8);
            assert!((candidate.line_pitches[1]-40.0).abs()<1e-8);
            assert!((candidate.linked.skew-t).abs()<1e-8);
        }
    }
}
