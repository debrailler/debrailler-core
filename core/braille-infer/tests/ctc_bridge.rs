use braille_core::{CellOut, Page};
use braille_infer::ctc_bridge::fcn_proposals;

#[test]
fn guides_sort_line_ids_then_x_and_take_duplicate_x_median_ignoring_glyphs() {
    let cell = |x, y, line, dots, score| CellOut {
        x,
        y,
        line,
        dots,
        score,
        col: 99,
    };
    let mut page = Page {
        cells: vec![
            cell(40.0, 12.0, 7, 63, 0.1),
            cell(10.0, 30.0, 2, 0, 0.0),
            cell(20.0, 8.0, 7, 1, 1.0),
            cell(20.0, 14.0, 7, 9, 0.5),
            cell(40.0, 20.0, 7, 5, 0.6),
            cell(40.0, 13.0, 7, 6, 0.8),
        ],
        ..Page::default()
    };
    let curves = fcn_proposals(&page, 11.3).unwrap();
    assert_eq!(curves.len(), 2);
    assert_eq!(curves[0].points, [[10.0, 30.0]]);
    assert_eq!(curves[1].points, [[20.0, 11.0], [40.0, 13.0]]);
    assert!(curves.iter().all(|p| p.pitch == 11.3));
    for cell in &mut page.cells {
        cell.dots = 0;
        cell.score = f32::NAN;
    }
    assert_eq!(
        fcn_proposals(&page, 11.3).unwrap()[1].points,
        curves[1].points
    );
}
