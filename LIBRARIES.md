# Debrailler decoder downloads

This decoder turns model probability maps into Unicode
Braille and geometry. Bring your own inference provider. There are no weights,
ONNX runtimes, OpenCV binaries or full-image reader binaries in these downloads.
See `models/README.md` in the source ZIP for separate model release checks.

## Obtain and verify

Use the [Core releases page](https://github.com/debrailler/debrailler-core/releases).
Choose a release that lists the decoder for your target. Save its checksum file,
source ZIP, Rust crate and your target ZIP together. If the release has no
decoder for your platform, follow the local build instructions below.
The private Actions workflow is limited to maintainers.

- `debrailler-decoder-aarch64-apple-darwin.zip` targets Apple Silicon macOS.
- `debrailler-decoder-x86_64-unknown-linux-gnu.zip` targets x86-64 GNU/Linux.

For a release with a combined `SHA256SUMS`, restrict the check to the
three files you selected. In a fresh directory set the exact target and run

```sh
target=aarch64-apple-darwin  # or x86_64-unknown-linux-gnu
python3 - "$target" <<'PY'
from hashlib import sha256
from pathlib import Path
import sys
pins = {name: digest for digest, name in
        (line.split() for line in Path("SHA256SUMS").read_text().splitlines())}
for name in ("debrailler-core-source.zip", "braille-core-0.1.0.crate",
             "debrailler-decoder-" + sys.argv[1] + ".zip"):
    if pins[name] != sha256(Path(name).read_bytes()).hexdigest():
        raise SystemExit("Checksum mismatch for " + name)
    print("Verified", name)
PY
```

For a local build, use `shasum -a 256 -c SHA256SUMS-*` on macOS or
`sha256sum -c SHA256SUMS-*` on Linux. Check the release and commit
independently. Keep the source and crate alongside the binary.
The binary's `BUILD.txt` records their hashes,
target, revision and compiler versions.

## Use the C library

Unzip the decoder ZIP and enter the directory named for your target. Check
`SHA256SUMS` again, then compile and run the included synthetic example.

```sh
cc -std=c11 -Iinclude smoke.c lib/libbraille_ffi.a $(cat native-libs.txt) -o decoder-check
./decoder-check
```

Expect a JSON page containing `⠑` and exit code 0. Use the same include path,
archive and trailing link flags with your C or C++ code. The module map exposes
the shared header to Clang. Each returned string must be released once with
`db_text_free`. The archive exports the following functions from `include/braille_ffi.h`.

- `db_valid_source_size`, `db_printed_settings_match`
- `db_decode_hybrid`, `db_decode_printed_base`, `db_link_printed_rows`
- `db_text_free`

The shared header also declares `db_read_printed`, `db_read_printed_oriented`
and `db_printed_text_free`. These require the separate native C++ Document
reader and OpenCV 5. See the source README for the Linux build. The supplied
`document-settings.json` matches the decoder's compiled settings.

## Rust and rebuilding

To use the standalone Rust decoder, extract the crate with
`tar -xzf braille-core-0.1.0.crate`. Run
`cargo test --locked --all-features --manifest-path braille-core-0.1.0/Cargo.toml`
or use its directory as a Cargo path dependency. The optional `product-page`
feature adds serialization. The crate contains source and a license. It has
no stable precompiled Rust ABI and is built locally with Cargo publishing disabled.

For the FFI and the other workspace crates, unzip `debrailler-core-source.zip`
and enter `debrailler-core`. Keep the directory layout, including the Swift
resources folder used by Rust at compile time. Use Python 3.9+, a C compiler,
rustup and the platform's standard development tools (Xcode command line tools
or GCC and binutils). Cargo needs registry access on the first build.

```sh
rustup toolchain install 1.94.1 --profile minimal --no-self-update
export RUSTUP_TOOLCHAIN=1.94.1
cargo build --locked --release --manifest-path core/Cargo.toml -p braille-ffi
python3 -B Scripts/package-decoder.py
```

The script uses a fresh staging directory, tests the decoder, verifies the
crate, and writes to a new `build/downloads`. For a cached offline build set
`CARGO_NET_OFFLINE=true`. The source ZIP uses a fixed file list, timestamps
and modes. Update `Scripts/decoder-source.txt` when the required source changes.
Local builds say `local` in place of a workflow commit. Compiler, SDK, system
linker and runtime versions may affect the resulting binaries.

## What is linked

The static archive contains Rust code, including standard library components.
The final executable still uses platform libraries. Consult `native-libs.txt`
for rustc's ordered linker flags and `smoke-dependencies.txt` for the tested
example's dynamic dependencies. Apple's linker may ignore a duplicate `-lSystem`
when the compiler driver supplies that flag automatically. Test on your deployment host. An iOS target, a different
architecture or a musl environment needs another build.

`cargo-tree.txt` records target features, dependency licenses and build inputs,
including host procedural macros. `archive-members.txt` lists actual archive
members. The tree alone cannot identify code retained after final linking.
See `LICENSE`, `THIRD_PARTY_NOTICES.md`, the checked upstream crate texts in
`licenses/rust-ios` (shared with this decoder) and the selected toolchain's
`licenses/rust-stdlib/COPYRIGHT-library.html` and associated license texts. The
`rust-1.94.1-supplement.txt` file in the same folder covers five additional
standard library dependencies.
Review the final link and runtime dependencies of each consuming application.
