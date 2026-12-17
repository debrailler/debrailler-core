// SPDX-License-Identifier: AGPL-3.0-only

use braille_document::{Orientation, PROBABILITIES, RGB_BYTES, ReadError, ReadOptions, read_rgba};

const WIDTH: usize = 128;
const HEIGHT: usize = 129;

#[test]
fn same_raster_dimensions_after_forced_turn() {
    let pixels = vec![255; WIDTH * HEIGHT * 4];
    let mut progress = Vec::new();
    let mut calls = 0;
    let page = read_rgba(
        &pixels,
        WIDTH,
        HEIGHT,
        ReadOptions {
            orientation: Orientation::Right,
            ..Default::default()
        },
        |tile, maps| {
            assert_eq!(tile.len(), RGB_BYTES);
            assert_eq!(maps.len(), PROBABILITIES);
            calls += 1;
            maps.fill(0.);
            Ok::<_, &str>(())
        },
        |fraction| progress.push(fraction),
    )
    .unwrap();
    assert!(calls > 0);
    assert!(!progress.is_empty());
    assert!(progress.windows(2).all(|p| p[0] <= p[1]));
    assert_eq!(
        (page.width, page.height, page.quarter_turns),
        (WIDTH, HEIGHT, 1)
    );
    assert!(page.cells.is_empty() && page.dots.is_empty() && page.text().is_empty());
}

#[test]
fn provider_error_is_not_an_empty_success() {
    let pixels = vec![255; WIDTH * HEIGHT * 4];
    let mut calls = 0;
    let result = read_rgba(
        &pixels,
        WIDTH,
        HEIGHT,
        Default::default(),
        |_, _| {
            calls += 1;
            Err("cancelled")
        },
        |_| {},
    );
    assert!(matches!(result, Err(ReadError::Provider("cancelled"))));
    assert_eq!(calls, 1);
}

#[test]
fn invalid_inputs_and_incomplete_model_output_fail() {
    let pixels = vec![255; WIDTH * HEIGHT * 4];
    let invalid = read_rgba(
        &pixels[..pixels.len() - 1],
        WIDTH,
        HEIGHT,
        Default::default(),
        |_, _| -> Result<(), ()> { panic!("must not invoke callback") },
        |_| {},
    );
    assert!(matches!(invalid, Err(ReadError::InvalidRaster)));
    let incomplete = read_rgba(
        &pixels,
        WIDTH,
        HEIGHT,
        Default::default(),
        |_, maps| {
            maps[0] = 0.;
            Ok::<_, ()>(())
        },
        |_| {},
    );
    assert!(matches!(incomplete, Err(ReadError::Native { .. })));
}

#[test]
fn panics_do_not_unwind_through_cpp() {
    let pixels = vec![255; WIDTH * HEIGHT * 4];
    let result = read_rgba(
        &pixels,
        WIDTH,
        HEIGHT,
        Default::default(),
        |_, _| -> Result<(), ()> { panic!("test callback panic") },
        |_| {},
    );
    assert!(matches!(result, Err(ReadError::CallbackPanicked)));
}

#[test]
fn positive_control_returns_unicode_and_cells() {
    // A fake backend emits a stable row of center peaks and bit neighborhoods.
    // The white raster is synthetic, so this measures neither optics nor model accuracy.
    use braille_document::{MAP_SIZE, PageSide};
    let pixels = vec![255; WIDTH * HEIGHT * 4];
    let page = read_rgba(
        &pixels,
        WIDTH,
        HEIGHT,
        ReadOptions {
            side: PageSide::Single,
            orientation: Orientation::Original,
            full_sheet: false,
        },
        |_, maps| {
            let at = |head, row, col| (head * MAP_SIZE + row) * MAP_SIZE + col;
            maps.fill(0.);
            let y = 18;
            for x in (10..110).step_by(9) {
                maps[at(2, y, x)] = 0.98;
                for bit in [0, 1, 3] {
                    for row in y - 1..=y + 1 {
                        for col in x - 1..=x + 1 {
                            maps[at(3 + bit, row, col)] = 1.;
                        }
                    }
                }
            }
            Ok::<_, &str>(())
        },
        |_| {},
    )
    .unwrap();
    assert_eq!(page.text(), "⠙⠙⠙⠙⠙");
    assert_eq!(page.cells.len(), 5);
    assert!(page.cells.iter().all(|cell| {
        cell.dots == 25
            && (0.0..WIDTH as f64).contains(&cell.center[0])
            && (0.0..HEIGHT as f64).contains(&cell.center[1])
    }));
}
