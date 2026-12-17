use braille_core::ctc::geometry_from_curve;
use braille_infer::Gray;
use braille_infer::ctc::{CtcModel, canonical_image, extract_strip, pad_strip, sample_strip};

// A real, tiny ONNX graph made with onnx.helper (opset 18, IR 8), not a
// runtime mock: AveragePool([32,1], stride=[32,4]) -> Squeeze(axis=2) ->
// Tile([1,65,1]) -> Sub(0.5) -> Mul(4). No trained weights/external test data.
const TOY_ONNX: &str = concat!(
    "08083ad4020a450a05696d6167651206706f6f6c6564220b41766572616765506f6f6c2a150a0c6b65726e656c5f736861706540204001a001072a100a077374726964657340204004a00107",
    "0a1d0a06706f6f6c65640a04617865731204666c6174220753717565657a650a1c0a04666c61740a0772657065617473120574696c6564220454696c650a1b0a0574696c65640a0468616c661207736869667465642203537562",
    "0a1c0a07736869667465640a04666f757212066c6f6769747322034d756c120f6374632d72756e6e65722d746573742a0d080110073a01024204617865732a12080310073a03014101420772657065617473",
    "2a0e100122040000003f420468616c662a0e10012204000080404204666f75725a200a05696d61676512170a15080112110a0208010a0208010a0208200a03120157621d0a066c6f6769747312130a110801120d0a0208010a0208410a0312015442040a001012",
);

#[test]
fn tract_runs_dynamic_widths_as_raw_class_major_logits_without_normalizing_twice() {
    let mut model = CtcModel::from_bytes(&unhex(TOY_ONNX)).unwrap();
    // Alternate widths, including odd/non-multiple widths; no page-width plan cache.
    for width in [1_usize, 4, 5, 97, 112, 5] {
        let input: Vec<_> = (0..32)
            .flat_map(|_| (0..width).map(|x| (x % 5) as f32 / 4.0))
            .collect();
        let output = model.run(&input, 32, width).unwrap();
        assert_eq!(output.time, width.div_ceil(4));
        assert_eq!(output.data.len(), 65 * output.time);
        for class in 0..65 {
            for t in 0..output.time {
                let expected = ((4 * t) % 5) as f32 - 2.0;
                assert_eq!(output.data[class * output.time + t], expected);
            }
        }
    }
}

#[test]
fn tract_rejects_bad_model_bytes_and_input_before_execution() {
    assert!(CtcModel::from_bytes(b"not an ONNX graph").is_err());
    assert!(CtcModel::from_bytes(&[]).is_err());
    let mut model = CtcModel::from_bytes(&unhex(TOY_ONNX)).unwrap();
    for (input, h, w) in [
        (vec![], 32, 0),
        (vec![0.5; 32], 31, 1),
        (vec![0.5; 31], 32, 1),
        (vec![], 32, usize::MAX),
        (vec![f32::NAN; 32], 32, 1),
        (vec![f32::INFINITY; 32], 32, 1),
        (vec![-0.1; 32], 32, 1),
        (vec![1.1; 32], 32, 1),
    ] {
        let message = model.run(&input, h, w).unwrap_err().to_string();
        assert!(message.contains("CTC input"), "{message}");
    }
    // A rejected input does not poison the next call.
    assert_eq!(model.run(&[0.0; 32], 32, 1).unwrap().data, vec![-2.0; 65]);
}

#[test]
fn tract_rejects_wrong_output_rank_class_count_time_and_nonfinite_logits() {
    // Real ONNX Identity graph, returning the rank-4 input unchanged.
    let bad_rank = "08083a6a0a190a05696d61676512066c6f6769747322084964656e7469747912086261642d72616e6b5a200a05696d61676512170a15080112110a0208010a0208010a0208200a0312015762210a066c6f6769747312170a15080112110a0208010a0208010a0208200a0312015742040a001012";
    // Replace the packed repeats constant [1,65,1] and output C hint with 64.
    let bad_classes = TOY_ONNX
        .replace("3a03014101", "3a03014001")
        .replace("0a020841", "0a020840");
    // Change only AveragePool width stride from 4 to 2.
    let bad_time = TOY_ONNX.replace("7374726964657340204004", "7374726964657340204002");
    for bytes in [unhex(bad_rank), unhex(&bad_classes), unhex(&bad_time)] {
        let mut model = CtcModel::from_bytes(&bytes).unwrap();
        let err = model.run(&[0.5; 32 * 9], 32, 9).unwrap_err().to_string();
        assert!(err.contains("CTC output shape"), "{err}");
    }
    // Change the float constant four from 4.0 to +inf without changing the graph.
    let nonfinite = TOY_ONNX.replace("000080404204666f7572", "0000807f4204666f7572");
    let mut model = CtcModel::from_bytes(&unhex(&nonfinite)).unwrap();
    let err = model.run(&[0.0; 32], 32, 1).unwrap_err().to_string();
    assert!(err.contains("logits must be finite"), "{err}");
}

fn pixels(w: usize, h: usize) -> Gray {
    Gray {
        data: (0..h)
            .flat_map(|y| (0..w).map(move |x| ((37 * x + 53 * y + 11 * x * y) % 256) as u8))
            .collect(),
        w,
        h,
    }
}

fn unhex(s: &str) -> Vec<u8> {
    s.as_bytes()
        .as_chunks::<2>()
        .0
        .iter()
        .map(|p| u8::from_str_radix(std::str::from_utf8(p).unwrap(), 16).unwrap())
        .collect()
}

#[test]
fn padding_rounds_width_up_to_sixteen_then_adds_64_edge_pixels() {
    for (width, expected_padded) in [
        (1, 80),
        (15, 80),
        (16, 80),
        (17, 96),
        (31, 96),
        (32, 96),
        (33, 112),
    ] {
        let strip = pixels(width, 32);
        let padded = pad_strip(&strip).unwrap();
        assert_eq!(
            (padded.h, padded.w, padded.true_width),
            (32, expected_padded, width)
        );
        assert_eq!(padded.data.len(), 32 * expected_padded);
        for y in 0..32 {
            for x in 0..expected_padded {
                assert_eq!(
                    padded.data[y * expected_padded + x],
                    f32::from(strip.data[y * width + x.min(width - 1)]) / 255.0
                );
            }
        }
    }
}

#[test]
fn sampling_and_padding_reject_wrong_sizes_and_malformed_images() {
    let g = geometry_from_curve((7, 9), &[[3.0, 4.0]], 8.0).unwrap();
    for bad in [
        Gray {
            data: vec![],
            w: 0,
            h: 0,
        },
        Gray {
            data: vec![0],
            w: 7,
            h: 9,
        },
        Gray {
            data: vec![],
            w: usize::MAX,
            h: 2,
        },
        pixels(6, 9),
    ] {
        assert!(extract_strip(&bad, &g).is_err());
        assert!(sample_strip(&bad, &g).is_err());
        assert!(pad_strip(&bad).is_err());
    }
    assert!(pad_strip(&pixels(10, 31)).is_err());
    assert!(
        pad_strip(&Gray {
            data: vec![],
            w: 0,
            h: 32
        })
        .is_err()
    );
}

#[test]
fn nearest_edges_and_half_integer_uint8_rounding_match_scipy() {
    let image = Gray {
        data: vec![0, 1, 254, 255],
        w: 2,
        h: 2,
    };
    let g = geometry_from_curve((2, 2), &[[0.0, 0.0]], 8.0).unwrap();
    let strip = extract_strip(&image, &g).unwrap();
    assert_eq!(strip.data[15 * strip.w + 12], 0); // y=-0.5 -> nearest top edge
    assert_eq!(strip.data[16 * strip.w + 12], 127); // y=0.5
    assert_eq!(strip.data[16 * strip.w + 13], 128); // 127.5 -> round up
    assert_eq!(strip.data[31 * strip.w], 254); // nearest left/bottom
    assert_eq!(*strip.data.last().unwrap(), 255);
    assert_eq!(canonical_image(&image, &g).unwrap(), image);
}

#[test]
fn noninteger_curved_sampling_matches_pillow_scipy_at_all_pixels() {
    let image = pixels(7, 9);
    let g = geometry_from_curve((7, 9), &[[-1.25, 0.3], [3.4, 4.6], [7.2, 8.1]], 11.3).unwrap();
    let canonical = canonical_image(&image, &g).unwrap();
    // Independent Python reference: Pillow 13.0.0 LANCZOS, then SciPy 1.18.1
    // map_coordinates(order=1, mode="nearest", prefilter=False), uint8 input.
    assert_eq!((canonical.w, canonical.h), (5, 6));
    assert_eq!(
        canonical.data,
        [
            20, 74, 162, 160, 149, 106, 187, 116, 139, 128, 194, 113, 106, 154, 161, 63, 119, 105,
            117, 131, 117, 117, 114, 158, 102, 141, 123, 113, 94, 94
        ]
    );
    let rows = [
        (
            11,
            "1414141414141414141414141414144aa2a09595959595959595959595959595",
        ),
        (
            1,
            "1414141414141414141414141414144aa2a09586868686868686868686868686",
        ),
        (
            1,
            "1414141414141414141414141414144aa2a08398989898989898989898989898",
        ),
        (
            1,
            "1414141414141414141414141414144a9b8b9d8b8b8b8b8b8b8b8b8b8b8b8b8b",
        ),
        (
            1,
            "1414141414141414141414141414146b7299876e6e6e6e6e6e6e6e6e6e6e6e6e",
        ),
        (
            1,
            "141414141414141414141414141439a66a766a60606060606060606060606060",
        ),
        (
            1,
            "424242424242424242424242424590736a9d5f5e5e5e5e5e5e5e5e5e5e5e5e5e",
        ),
        (
            1,
            "999999999999999999999999999c8a76725e5e5e5e5e5e5e5e5e5e5e5e5e5e5e",
        ),
        (
            1,
            "7c7c7c7c7c7c7c7c7c7c7c7c7c785677715e5e5e5e5e5e5e5e5e5e5e5e5e5e5e",
        ),
        (
            1,
            "5c5c5c5c5c5c5c5c5c5c5c5c5c5d7f7b715e5e5e5e5e5e5e5e5e5e5e5e5e5e5e",
        ),
        (
            1,
            "82828282828282828282828282838d7b715e5e5e5e5e5e5e5e5e5e5e5e5e5e5e",
        ),
        (
            11,
            "8d8d8d8d8d8d8d8d8d8d8d8d8d8d8d7b715e5e5e5e5e5e5e5e5e5e5e5e5e5e5e",
        ),
    ];
    let expected: Vec<_> = rows
        .iter()
        .flat_map(|(n, row)| unhex(row).repeat(*n))
        .collect();
    let strip = extract_strip(&image, &g).unwrap();
    assert_eq!((strip.w, strip.h), (32, 32));
    assert_eq!(sample_strip(&canonical, &g).unwrap(), strip);
    assert_eq!(strip.data.len(), expected.len());
    for (i, (&actual, &expected)) in strip.data.iter().zip(&expected).enumerate() {
        assert!(
            actual.abs_diff(expected) <= 1,
            "pixel {i}: {actual} != {expected}"
        );
    }
}
