# Debrailler Core

Debrailler Core combines C++ page processing and Rust Braille decoding behind a C ABI and a safe Rust API. It includes a Rust ONNX adapter and a Swift Core ML adapter.

No model weights or private fixtures are committed here; see [models/README.md](models/README.md) for the pinned clean-room model catalog and [LIBRARIES.md](LIBRARIES.md) for prebuilt decoder archives.

## Architecture

The Document reader accepts **upright, rectified RGBA** pixels and calls a synchronous tile inference provider with packed `1024 × 1024 × 3` RGB8 tiles. The ONNX and Core ML providers convert these bytes to planar FP32 in `[0, 1]`. Each call returns 9 contiguous `256 × 256` probability planes (recto, verso, center, dots 1–6), which the native pipeline decodes into Unicode Braille lines, cells, and dot coordinates.

| Component | Entry point | Purpose |
| --- | --- | --- |
| Safe Rust API | [`braille_document::read_rgba`](core/braille-document/src/lib.rs) | Native Document reader with pluggable inference callback |
| Document ONNX adapter | [`braille_document::OnnxTileProvider`](core/README.md#document-onnx) | Optional `onnx` feature for the v4 RGB model on CPU |
| C ABI | [`db_read_printed_oriented`](core/braille-ffi/include/braille_ffi.h) | Static library linked by iOS and C/C++ consumers |
| Swift Core ML adapter | [`DebraillerInference`](Sources/DebraillerInference) | Core ML tile runner and checkpoint/tensor contract checks |
| Standalone ONNX / Python | [`braille-infer` / `braille-py`](core/README.md) | Variable-size grayscale runner and PyO3 bindings |

## Quick Start (Linux)

Requires Rust stable (`1.94.1`), a C++17 compiler, `pkg-config`, Python 3.9+, and OpenCV 5 development headers (`opencv5.pc`).

```sh
# Build and test native C++ stages
./Scripts/build-printed-linux.sh build/libdebrailler-printed.so --test

# Run Rust workspace tests
cd core
cargo test --locked -p braille-core -p braille-ffi
cargo test --release --locked -p braille-document

# Run release-gate and packaging unit tests (from repo root)
cd ..
python3 -B -m unittest discover -s Tests -p 'test*.py'
```

Minimal Rust usage:

```rust
use braille_document::{read_rgba, ReadOptions};

let page = read_rgba(&rgba, width, height, ReadOptions::default(), provider, |_| {})?;
println!("{}", page.text());
```

## iOS / Apple Integration

Place `debrailler-core` alongside `debrailler-ios`. The Xcode project links `DebraillerInference`, compiles `native/printed/*.cpp` against pinned `opencv-spm 5.0.0`, and runs `Scripts/build-rust.sh` to build `braille-ffi` for iOS.

Check that app and core native settings match:

```sh
python3 Scripts/check-app-contract.py ../debrailler-ios/Sources/PageRectification/Resources/reader-settings.json
```

## License

Debrailler-owned code is licensed under the **[MIT License](LICENSE)**. Trained clean-room model weights are licensed under **Apache-2.0** (see [models/README.md](models/README.md)). Third-party dependencies keep their respective licenses; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
