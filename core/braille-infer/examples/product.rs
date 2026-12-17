//! Native file-to-output candidate runner; no Python or cached observations.
#[cfg(feature = "image-io")]
fn main() -> braille_infer::runner::Result<()> {
    use std::path::Path;
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.len() != 3 {
        return Err(std::io::Error::other(
            "usage: product PRODUCER.onnx READER.onnx PHOTO.{jpg,png}",
        )
        .into());
    }
    let mut product =
        braille_infer::product::Product::open(Path::new(&args[0]), Path::new(&args[1]))?;
    let image = braille_infer::product::open_gray(Path::new(&args[2]))?;
    let result = product.recognize(&image)?;
    println!("{}", serde_json::to_string(&result)?);
    Ok(())
}

#[cfg(not(feature = "image-io"))]
fn main() {
    eprintln!("product file runner requires the image-io feature");
    std::process::exit(1);
}
