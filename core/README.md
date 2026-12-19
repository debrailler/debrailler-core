# Rust Workspace

- `braille-core`: Heatmap peak detection, grid/lattice decoding, and Unicode Braille assembly.
- `braille-ffi`: C ABI static library used by iOS and C/C++ consumers.
- `braille-document`: Safe Rust wrapper over `../native/printed` with a pluggable tile inference callback (requires OpenCV 5 dev headers on Linux).
- `braille-infer` / `braille-py`: Standalone variable-size grayscale ONNX runner and PyO3 Python bindings.

## Document ONNX

Enable the `onnx` feature on `braille-document` for the v4 `HybridBraille.onnx` CPU provider. The default Document build leaves out tract. Both builds use the native reader and require [OpenCV 5](../README.md#quick-start-linux).

From `core/`, verify the separately supplied model and run the [example](braille-document/examples/document_onnx.rs) on a rectified PNG or JPEG. It applies EXIF orientation, writes Unicode Braille to stdout and reports tile, cell and dot counts on stderr.

```sh
export DEBRAILLER_DOCUMENT_ONNX=/path/to/HybridBraille.onnx
python3 -B ../tools/verify_model_release.py --surface core --package "printed=$DEBRAILLER_DOCUMENT_ONNX"
cargo run --release --locked -p braille-document --features onnx --example document_onnx -- \
  "$DEBRAILLER_DOCUMENT_ONNX" /path/to/rectified-page.png
```

For an upright RGBA raster, load the provider once and reuse it across tiles and pages.

```rust
use braille_document::{OnnxTileProvider, ReadOptions, read_rgba};

let provider = OnnxTileProvider::open("HybridBraille.onnx")?;
let page = read_rgba(
    &rgba, width, height, ReadOptions::default(),
    |rgb, maps| provider.predict(rgb, maps),
    |_| {},
)?;
println!("{}", page.text());
```

The provider checks the graph's FP32 input `rgb` of shape `[1, 3, 1024, 1024]` and output `probabilities` of shape `[1, 9, 256, 256]`. It converts interleaved RGB bytes to NCHW by dividing each channel by 255. The graph handles normalization and sigmoid. The provider fills contiguous recto, verso, center and dot 1–6 planes. Release hash verification is separate from loading.

## Tests

```sh
cargo test --locked -p braille-core -p braille-ffi
cargo test --release --locked -p braille-document
cargo test --locked -p braille-infer -p braille-py
```

Test the ONNX adapter with a generated graph, then optionally run the verified model on a synthetic page using the environment variable above.

```sh
cargo test --release --locked -p braille-document --features onnx
cargo test --release --locked -p braille-document --features onnx --test onnx -- --ignored
```
