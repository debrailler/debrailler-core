#!/usr/bin/env bash
# Build the same C++ stages and Rust decoder used by the iOS app.
set -euo pipefail
output=$(realpath -m "${1:?usage: build-printed-linux.sh OUTPUT.so [--test]}")
root=$(cd "$(dirname "$0")/.." && pwd)
if ! pkg-config --atleast-version=5.0.0 opencv5; then
    echo "OpenCV 5 and its pkg-config development metadata (opencv5) are required." >&2
    exit 1
fi
cargo_flags=(--locked)
if [[ ${DEBRAILLER_OFFLINE:-0} == 1 ]]; then
    cargo_flags+=(--offline)
fi
cargo build --manifest-path "$root/core/Cargo.toml" --release "${cargo_flags[@]}" -p braille-ffi
target=$(cargo metadata --manifest-path "$root/core/Cargo.toml" --no-deps --format-version 1 "${cargo_flags[@]}" |
    python3 -c 'import json,sys; print(json.load(sys.stdin)["target_directory"])')
mkdir -p "$(dirname "$output")"
# pkg-config's whitespace-separated arguments match the native baseline build.
# shellcheck disable=SC2046
"${CXX:-c++}" -std=c++17 -O2 -fPIC -shared -Wl,-z,defs "$root"/native/printed/*.cpp \
    -I"$root/core/braille-ffi/include" "$target/release/libbraille_ffi.a" \
    $(pkg-config --cflags --libs opencv5) -ldl -lpthread -o "$output"
if [[ ${2:-} == --test ]]; then
    scratch=$(mktemp -d)
    trap 'rm -rf "$scratch"' EXIT
    # shellcheck disable=SC2046
    "${CXX:-c++}" -std=c++17 "$root/Tests/native/PrintedInterpointTests.cpp" \
        -I"$root/native/printed" -I"$root/core/braille-ffi/include" \
        "$output" $(pkg-config --cflags --libs opencv5) -o "$scratch/reader-tests"
    "$scratch/reader-tests" "$root/Sources/DebraillerInference/Resources/document-settings.json"
fi
