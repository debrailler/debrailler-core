# Debrailler Core

Reusable Document / Book Page recognition for Debrailler. This source
candidate contains the C++ document stages used by the iOS app, their Rust
decoder, a safe Rust API and the Swift Core ML model adapter. It contains no
weights, photographed pages, credentials, or training environment.

For the private macOS and Linux decoder archives, C link example and Rust
source crate, see [Decoder downloads](LIBRARIES.md).

## Current Document reader

The API takes **upright, already rectified RGBA** pixels. A synchronous
inference provider receives an RGB tile packed as 1024 × 1024 × 3 bytes and
returns nine contiguous 256 × 256 probability planes in the agreed order:
recto heat, verso heat, cell-center heat, then dots 1–6. On success, the
reader returns Unicode Braille lines, cells and dot positions in the input
raster. Page finding, camera guidance, braille-to-print translation, and sign
recognition are not part of this Document API.

| Entry point | Runtime |
| --- | --- |
| [`braille_document::read_rgba`](core/braille-document/src/lib.rs) | Safe Rust API to the current native reader, supplied-model callback |
| [`db_read_printed_oriented`](core/braille-ffi/include/braille_ffi.h) | C ABI for the current native reader, supplied-model callback |
| [`DebraillerInference`](Sources/DebraillerInference) | Swift bridge and Core ML tile provider, caller-provided compiled Core ML model |
| [`braille-infer` / `braille-py`](core/README.md) | Earlier standalone ONNX and Python implementation, not the current Document result |

The four output categories below stay distinct: nonempty recognition,
successful empty recognition, prediction failure, invalid input. The Python
wheel for the earlier reader is not a substitute for the current release
baseline. See the [weight manifest](models/README.md) before obtaining,
building, or distributing models.

## Linux checks

Use Rust stable, a C++17 compiler, `pkg-config`, Python 3, and a system OpenCV 5
development installation with `opencv5.pc`.

```sh
./Scripts/build-printed-linux.sh build/libdebrailler-printed.so --test
cd core
cargo test --locked -p braille-core -p braille-ffi
cargo test --release --locked -p braille-document
```

Set `DEBRAILLER_OFFLINE=1` for the native script and pass `--offline` to Cargo
if the pinned dependencies are already cached. The tests use synthetic maps
or programmatically generated images. Passing them verifies the source,
settings, lifecycle and inference interface, not trained-model accuracy.

```rust
use braille_document::{read_rgba, ReadOptions};

// `provider` fills each output using your selected, independently verified model.
let page = read_rgba(&rgba, width, height, ReadOptions::default(), provider, |_| {})?;
println!("{}", page.text());
```

The OpenCV dependency for the Rust example above is currently verified on
Linux. The Swift Package is a source integration, not a prebuilt XCFramework:
Apple consumers also need to link the OpenCV project, native sources, and the
Rust archive described below.

## iOS / Apple integration

The iOS candidate uses a sibling `debrailler-core` checkout. It links the
`DebraillerInference` package product, compiles the core's C++ translation units
with its pinned OpenCV Swift package, and invokes `Scripts/build-rust.sh` during
its Xcode build. The script expects Xcode's `ARCHS`, `PLATFORM_NAME`,
`CONFIGURATION`, and `DERIVED_FILE_DIR`. It compiles only `braille-ffi`, not the
older ONNX backend. Install the appropriate rustup iOS targets before the Mac
build. The app supplies its own compiled model URL; the adapter verifies its
checkpoint identity and tensor contract.

`Scripts/check-app-contract.py PATH/TO/reader-settings.json` verifies that the
app and core use identical native Document settings, while allowing app-only
sign settings and a local package path. Freeze and pin the core revision
before release. The Xcode build, linked notices, and physical-device read are
separate release checks.

## License and provenance

Debrailler-owned code is **AGPL-3.0-only**; see [LICENSE](LICENSE). Third-party
work remains under its respective terms. See [Third-party notices](THIRD_PARTY_NOTICES.md).

The selected native Document reader began as the source in the private
research checkout at `fb3a076806d5e83047a11950a601e01addc7c611`. The current
release candidate retains the Document settings and adds standalone Rust/Swift
adapters and a native check that every tile probability is written. Historical
research files and private fixtures are not part of this candidate.
