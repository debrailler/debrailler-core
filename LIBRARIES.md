# Prebuilt Decoder Archives

Standalone archives of the Rust/C probability-map decoder (`libbraille_ffi.a` + `braille-core` crate). Supply your own inference provider; these archives do not bundle model weights or OpenCV.

## Download & Verify

Download `SHA256SUMS`, `debrailler-core-source.zip`, `braille-core-0.1.0.crate`, and your platform archive from [GitHub Releases](https://github.com/debrailler/debrailler-core/releases):

- `debrailler-decoder-aarch64-apple-darwin.zip` (Apple Silicon macOS)
- `debrailler-decoder-x86_64-unknown-linux-gnu.zip` (x86-64 Linux)

Verify checksums in the download directory:

```sh
target=aarch64-apple-darwin  # or x86_64-unknown-linux-gnu
python3 - "$target" <<'PY'
from hashlib import sha256
from pathlib import Path
import sys
pins = {name: digest for digest, name in
        (line.split() for line in Path("SHA256SUMS").read_text().splitlines())}
for name in ("debrailler-core-source.zip", "braille-core-0.1.0.crate",
             f"debrailler-decoder-{sys.argv[1]}.zip"):
    if pins[name] != sha256(Path(name).read_bytes()).hexdigest():
        raise SystemExit(f"Checksum mismatch for {name}")
    print("Verified", name)
PY
```

## Use from C / C++

Unpack the target archive and run the included smoke test:

```sh
cc -std=c11 -Iinclude smoke.c lib/libbraille_ffi.a $(cat native-libs.txt) -o decoder-check
./decoder-check
```

Expect exit code `0` and a JSON page containing `⠑`. Free every returned string with `db_text_free`.

Exported decoder symbols (`include/braille_ffi.h`):
- `db_valid_source_size`, `db_printed_settings_match`
- `db_decode_hybrid`, `db_decode_printed_base`, `db_link_printed_rows`
- `db_text_free`

Full-page reading (`db_read_printed`, `db_read_printed_oriented`, `db_printed_text_free`) additionally links `native/printed` and OpenCV 5 (see [README.md](README.md)).

## Use from Rust or Rebuild Locally

Extract `braille-core-0.1.0.crate` to test or depend on it locally:

```sh
tar -xzf braille-core-0.1.0.crate
cargo test --locked --all-features --manifest-path braille-core-0.1.0/Cargo.toml
```

To rebuild all release archives locally from this repository (requires Rust `1.94.1`, Python 3.9+, and a C compiler):

```sh
rustup toolchain install 1.94.1 --profile minimal --no-self-update
export RUSTUP_TOOLCHAIN=1.94.1
python3 -B Scripts/package-decoder.py
```

Find the archives and platform checksums in `build/downloads/`. The decoder ZIP includes `cargo-tree.txt`, `archive-members.txt`, `smoke-dependencies.txt` and `licenses/`. For offline builds, first cache the workspace dependencies with `cargo fetch --locked --manifest-path core/Cargo.toml`, then set `CARGO_NET_OFFLINE=true`.

## Collect Rust notices for iOS

Use the same pinned toolchain for the app build and the notices. From the Core checkout, choose a new output directory and run

```sh
export RUSTUP_TOOLCHAIN=1.94.1
python3 -B Scripts/rust_notices.py --target aarch64-apple-ios --output build/ios-notices
```

The collector uses the locked `braille-ffi` build and its default features, as in `Scripts/build-rust.sh`. Keep `cargo-tree.txt` for review. Include all files under `licenses/` in the distribution, preserving the original text. The `rust-ios/<crate>-<version>/` directories include build dependencies and proc macros. The separate `rust-stdlib/` directory contains the toolchain's `COPYRIGHT-library.html`, its `licenses/` and the verified standard library supplement.

For custom builds, pass the same `--features` and `--no-default-features` options to the collector. A dependency update with unchanged licensing needs only the usual lockfile update. The collector copies attribution changes and additional text notices automatically. It checks the complete license terms without line wrapping or copyright headers. Review changes to the terms, required files or declared licenses before updating `Scripts/rust_notices.py`. A Rust toolchain update also requires checking the standard library's own dependency notices.
