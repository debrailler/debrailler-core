# Rust workspace

- `braille-core`: probability-map decoder, grouping, and Unicode Braille.
- `braille-ffi`: C ABI used by the iOS Document reader. The library decodes and
  validates the maps; the C++ Document stages are in `../native/printed`.
- `braille-document`: safe Rust API to those same C++ stages, with pluggable
  tile inference. Run its Linux test with OpenCV 5 development libraries.
- `braille-infer` and `braille-py`: earlier ONNX pipeline and its PyO3 wrapper.
  They accept explicitly supplied models and are retained for comparisons.
  They do **not** implement the current Document recipe.

Each release must name its pipeline and pin its exact model assets. No older
ONNX export is substituted for a current model.

```sh
cargo test --locked -p braille-core -p braille-ffi
cargo test --release --locked -p braille-document
cargo test --locked -p braille-infer -p braille-py
```
