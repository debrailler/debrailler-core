use braille_ffi::*;
use serde_json::Value;
use std::ffi::CStr;

fn consume(result: DBResult, expected_status: i32) -> String {
    let text = if result.text.is_null() {
        String::new()
    } else {
        let text = unsafe { CStr::from_ptr(result.text) }
            .to_str()
            .unwrap()
            .to_owned();
        unsafe { db_text_free(result.text) };
        text
    };
    assert_eq!(result.status, expected_status, "{text}");
    text
}

#[test]
fn rejects_invalid_map_buffers_dimensions_and_values_before_decoding() {
    let good = [0.0_f32; 81];
    for (count, width, height, pitch) in [
        (80, 9, 9, 16.),
        (81, usize::MAX, 9, 16.),
        (81, 8, 9, 16.),
        (81, 9, 9, f64::NAN),
    ] {
        consume(
            unsafe { db_decode_hybrid(good.as_ptr(), count, width, height, 9, 9, pitch) },
            1,
        );
    }
    let mut bad = good;
    for value in [f32::INFINITY, -0.01, 1.01] {
        bad[1] = value;
        consume(
            unsafe { db_decode_hybrid(bad.as_ptr(), 81, 9, 9, 9, 9, 16.) },
            1,
        );
    }
    for (source_w, source_h, expected) in [(8064, 6048, 0), (6048, 8064, 0), (8000, 6501, 1)] {
        consume(
            unsafe { db_decode_printed_base(good.as_ptr(), 81, 9, 9, source_w, source_h, 16.) },
            expected,
        );
    }
}

#[test]
fn sparse_decoder_returns_unicode_and_geometry_in_the_original_image() {
    const W: usize = 12;
    const H: usize = 10;
    let mut maps = vec![0.; 9 * W * H];
    let i = |ch, y, x| (ch * H + y) * W + x;
    maps[i(0, 3, 4)] = 1.;
    maps[i(1, 3, 6)] = 1.;
    for dy in 2..=4 {
        for dx in 4..=6 {
            maps[i(3, dy, dx)] = 1.;
            maps[i(7, dy, dx)] = 1.;
        }
    }
    let decode = |maps: &[f32]| {
        let result =
            unsafe { db_decode_hybrid(maps.as_ptr(), maps.len(), W * 4, H * 4, W * 8, H * 8, 8.) };
        serde_json::from_str::<Value>(&consume(result, 0)).unwrap()
    };
    maps[i(2, 3, 5)] = 0.74;
    assert_eq!(decode(&maps)["lines"], serde_json::json!([]));
    maps[i(2, 3, 5)] = 0.8;
    let page = decode(&maps);
    assert_eq!(page["lines"], serde_json::json!(["⠑"]));
    assert_eq!(page["cells"][0]["center"], serde_json::json!([40.5, 24.5]));
    assert_eq!(page["dots"][0]["side"], "recto");
    assert_eq!(page["dots"][1]["side"], "verso");
}

#[test]
fn v1_uses_the_public_selected_center_threshold_on_populated_lines() {
    const W: usize = 32;
    const H: usize = 5;
    let mut maps = vec![0.; 9 * W * H];
    for (x, score) in [(3, 0.8), (9, 0.55), (15, 0.8), (21, 0.549)] {
        maps[(2 * H + 2) * W + x] = score;
        for y in 1..=3 {
            for near_x in x - 1..=x + 1 {
                maps[(3 * H + y) * W + near_x] = 1.;
            }
        }
    }
    let result =
        unsafe { db_decode_hybrid(maps.as_ptr(), maps.len(), W * 4, H * 4, W * 4, H * 4, 9.) };
    let page = serde_json::from_str::<Value>(&consume(result, 0)).unwrap();
    assert_eq!(page["cells"].as_array().unwrap().len(), 3);
    assert_eq!(page["lines"], serde_json::json!(["⠁⠁⠁"]));
    assert_eq!(page["policy"], "hybrid-sparse-0.55");
}

#[test]
fn printed_reader_restores_a_contested_word_start_only_with_recto_support() {
    // One blank after slot 6. The word start is one row high. Its lower two
    // bits occupy the same physical sites as the correct upper two bits.
    const W: usize = 112;
    const H: usize = 24;
    let mut maps = vec![0.; 9 * W * H];
    let index = |ch, y, x| (ch * H + y) * W + x;
    for slot in (0..15).filter(|&s| s != 7) {
        let x = 6 + 7 * slot;
        let y = if slot == 8 { 9 } else { 12 };
        maps[index(2, y, x)] = 0.9;
        for dy in y - 1..=y + 1 {
            for dx in x - 1..=x + 1 {
                maps[index(if slot == 8 { 4 } else { 3 }, dy, dx)] = 1.;
                if slot == 8 {
                    maps[index(5, dy, dx)] = 1.;
                }
            }
        }
    }
    let decode = |data: &[f32]| {
        let result = unsafe {
            db_decode_printed_base(data.as_ptr(), data.len(), W * 4, H * 4, W * 4, H * 4, 12.)
        };
        serde_json::from_str::<Value>(&consume(result, 0)).unwrap()
    };
    let before = decode(&maps);
    assert_eq!(before["lines"].as_array().unwrap().len(), 2);
    for y in [9, 12] {
        maps[index(0, y, 61)] = 0.9;
    }
    let page = decode(&maps);
    assert_eq!(page["lines"], serde_json::json!(["⠁⠁⠁⠁⠁⠁⠁ ⠃⠁⠁⠁⠁⠁⠁"]));
    assert_eq!(page["cells"][7]["center"], serde_json::json!([248., 48.]));
    assert_eq!(page["cells"].as_array().unwrap().len(), 14);
    maps[index(1, 9, 61)] = 0.9;
    assert_eq!(decode(&maps)["lines"], before["lines"]);
}
