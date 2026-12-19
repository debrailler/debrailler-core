# Rust Workspace

- `braille-core`: Heatmap peak detection, grid/lattice decoding, and Unicode Braille assembly.
- `braille-ffi`: C ABI static library used by iOS and C/C++ consumers.
- `braille-document`: Safe Rust wrapper over `../native/printed` with a pluggable tile inference callback (requires OpenCV 5 dev headers on Linux).
- `braille-infer` / `braille-py`: Standalone CPU ONNX (`tract`) runner and PyO3 Python bindings.

## Tests

```sh
cargo test --locked -p braille-core -p braille-ffi
cargo test --release --locked -p braille-document
cargo test --locked -p braille-infer -p braille-py
```
