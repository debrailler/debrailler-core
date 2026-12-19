// SPDX-License-Identifier: MIT

#![cfg(feature = "onnx")]

use braille_document::{
    MAP_HEADS, MAP_SIZE, OnnxTileProvider, PROBABILITIES, RGB_BYTES, TILE_SIZE,
};

// Generated with onnx.helper (IR 8, opset 18), no trained weights. A 1x1 Conv
// with stride 4 and weights [I; I/2; I/4] samples the top-left pixel of each
// 4x4 block. Every plane has a distinct expected result.
const FIXTURE: &str = concat!(
    "08083a9a020a460a037267620a0177120d70726f626162696c69746965732204436f6e762a150a0c6b65726e",
    "656c5f736861706540014001a001072a100a077374726964657340044004a001071207666978747572652a7b",
    "08090803080108011001226c0000803f0000000000000000000000000000803f000000000000000000000000",
    "0000803f0000003f0000000000000000000000000000003f0000000000000000000000000000003f0000803e",
    "0000000000000000000000000000803e0000000000000000000000000000803e4201775a1f0a037267621218",
    "0a16080112120a0208010a0208030a030880080a0308800862290a0d70726f626162696c697469657312180a",
    "16080112120a0208010a0208090a030880020a0308800242040a001012",
);

fn bytes(hex: &str) -> Vec<u8> {
    (0..hex.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap())
        .collect()
}

#[test]
fn packed_rgb_becomes_nchw_and_all_nine_planes_stay_in_order() {
    let provider = OnnxTileProvider::from_bytes(&bytes(FIXTURE)).unwrap();
    let mut tile = vec![0; RGB_BYTES];
    let mut maps = vec![f32::NAN; PROBABILITIES];
    assert!(provider.predict(&tile[1..], &mut maps).is_err());
    assert!(provider.predict(&tile, &mut maps[1..]).is_err());

    for row in 0..MAP_SIZE {
        for col in 0..MAP_SIZE {
            let at = (4 * row * TILE_SIZE + 4 * col) * 3;
            tile[at..at + 3].copy_from_slice(&[row as u8, col as u8, 173]);
        }
    }
    provider.predict(&tile, &mut maps).unwrap();
    for head in 0..MAP_HEADS {
        for row in 0..MAP_SIZE {
            for col in 0..MAP_SIZE {
                let sample = [row, col, 173][head % 3] as f32;
                let expected = sample / 255.0 * [1.0, 0.5, 0.25][head / 3];
                assert_eq!(maps[(head * MAP_SIZE + row) * MAP_SIZE + col], expected);
            }
        }
    }
    tile.fill(0);
    provider.predict(&tile, &mut maps).unwrap();
    assert!(maps.iter().all(|&p| p == 0.0));
}

#[test]
fn rejects_incompatible_onnx_tensors() {
    assert!(OnnxTileProvider::from_bytes(b"bad ONNX").is_err());
    for (old, new) in [
        ("0a03726762", "0a03626772"), // rgb -> bgr
        ("0a020803", "0a020801"),     // grayscale
        ("0a03088008", "0a03088004"), // 1024 -> 512
        ("0a020809", "0a020808"),     // 9 -> 8 planes
        ("0a03088002", "0a03088001"), // 256 -> 128
        ("1608011212", "16080b1212"), // FP32 -> FP64
    ] {
        let model = bytes(&FIXTURE.replace(old, new));
        assert!(OnnxTileProvider::from_bytes(&model).is_err(), "{old}");
    }
}

#[test]
fn invalid_probabilities_fail_before_copy() {
    let tile = vec![255; RGB_BYTES];
    let mut maps = vec![f32::NAN; PROBABILITIES];
    for weight in ["00000040", "000080bf", "0000c07f"] {
        // 2, -1, NaN
        let model = bytes(&FIXTURE.replace("0000803f", weight));
        let provider = OnnxTileProvider::from_bytes(&model).unwrap();
        let err = provider.predict(&tile, &mut maps).unwrap_err();
        assert!(err.to_string().contains("probabilities"), "{err}");
        assert!(maps.iter().all(|p| p.is_nan()));
    }
}

/// Three rows on tinted paper. The second and third add lower dots to
/// disambiguate the baseline. Unused tile pixels replicate the paper color.
fn synthetic_tile() -> image::RgbImage {
    use image::{Rgb, RgbImage};

    let mut tile = RgbImage::from_pixel(TILE_SIZE as u32, TILE_SIZE as u32, Rgb([206, 198, 181]));
    for (row, bottom) in [0, 4, 36].into_iter().enumerate() {
        for (col, pattern) in [1, 3, 9, 25, 17, 11, 27, 19, 10, 26]
            .into_iter()
            .enumerate()
        {
            for bit in 0..6 {
                if (pattern | bottom) & (1 << bit) == 0 {
                    continue;
                }
                let x = 44 + 40 * col as i32 + 16 * (bit / 3);
                let y = 40 + 72 * row as i32 + 16 * (bit % 3);
                for dy in -7..=7 {
                    for dx in -7..=7 {
                        let spot = |v: i32| (-f64::from(dx * dx + v * v) / 10.0).exp();
                        let relief = (48.0 * spot(dy + 3) - 86.0 * spot(dy - 3)).round() as i32;
                        let pixel = tile.get_pixel_mut((x + dx) as u32, (y + dy) as u32);
                        for channel in &mut pixel.0 {
                            *channel = (i32::from(*channel) + relief) as u8;
                        }
                    }
                }
            }
        }
    }
    tile
}

#[test]
#[ignore = "set DEBRAILLER_DOCUMENT_ONNX to the verified v4 HybridBraille.onnx"]
fn v4_probabilities_and_native_document() {
    use braille_document::{ReadOptions, read_rgba};
    use image::DynamicImage;

    let path = std::env::var_os("DEBRAILLER_DOCUMENT_ONNX").expect("path to HybridBraille.onnx");
    let provider = OnnxTileProvider::open(path).unwrap();
    let tile = synthetic_tile();
    let mut maps = vec![f32::NAN; PROBABILITIES];
    provider.predict(&tile, &mut maps).unwrap();
    // onnx.reference.ReferenceEvaluator at [0, :, 61, 67] on the same RGB tile.
    let reference = [
        0.00875109, 0.2118563, 0.00537301, 0.90225524, 0.22950895, 0.22596414, 0.6331888,
        0.5212522, 0.24758846,
    ];
    for (head, expected) in reference.into_iter().enumerate() {
        let value = maps[(head * MAP_SIZE + 61) * MAP_SIZE + 67];
        assert!(
            (value - expected).abs() < 1e-4,
            "plane {head}: {value} vs {expected}"
        );
    }

    let rgba = DynamicImage::ImageRgb8(tile)
        .crop_imm(0, 0, 480, 257)
        .into_rgba8();
    let page = read_rgba(
        &rgba,
        480,
        257,
        ReadOptions::default(),
        |rgb, maps| provider.predict(rgb, maps),
        |_| {},
    )
    .unwrap();
    assert_eq!(page.text(), "⠁⠃⠉⠙⠑⠋⠛⠓⠊⠚\n⠅⠇⠍⠝⠕⠏⠟⠗⠎⠞\n⠥⠧⠭⠽⠵⠯⠿⠷⠮⠾");
    assert_eq!((page.cells.len(), page.dots.len()), (30, 105));
}
