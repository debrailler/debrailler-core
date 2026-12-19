// SPDX-License-Identifier: MIT

//! Read an already rectified Document page with the v4 CPU ONNX model.
use braille_document::{OnnxTileProvider, ReadOptions, read_rgba};
use image::{DynamicImage, ImageDecoder, ImageReader};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let [model, path] = args.as_slice() else {
        return Err("usage: document_onnx HybridBraille.onnx RECTIFIED_PAGE.{png,jpg}".into());
    };

    let mut decoder = ImageReader::open(path)?
        .with_guessed_format()?
        .into_decoder()?;
    let orientation = decoder.orientation()?;
    let mut image = DynamicImage::from_decoder(decoder)?;
    image.apply_orientation(orientation);
    let rgba = image.into_rgba8();

    let provider = OnnxTileProvider::open(model)?;
    let mut tiles = 0;
    let page = read_rgba(
        &rgba,
        rgba.width() as usize,
        rgba.height() as usize,
        ReadOptions::default(),
        |rgb, maps| {
            tiles += 1;
            provider.predict(rgb, maps)
        },
        |_| {},
    )?;
    eprintln!(
        "{tiles} tiles, {} cells, {} dots",
        page.cells.len(),
        page.dots.len()
    );
    println!("{}", page.text());
    Ok(())
}
