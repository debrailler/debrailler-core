#!/bin/bash
# Xcode build phase. Build only the Rust page decoder used after Core ML inference.
set -e -o pipefail
export PATH="${CARGO_HOME:-$HOME/.cargo}/bin:$PATH"
cd "$(dirname "$0")/../core"
if ! command -v cargo >/dev/null; then
    echo "error: Building the Core ML output decoder requires Cargo. See debrailler-core/README.md." >&2
    exit 1
fi
profile=debug
flags=()
if [[ $CONFIGURATION == Release ]]; then
    profile=release
    flags+=(--release)
fi
# Prevent simulator/phone SDK settings from leaking into Cargo's *host* build scripts.
unset SDKROOT CC CXX CFLAGS CXXFLAGS LDFLAGS
export CARGO_PROFILE_DEV_DEBUG=0
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$PWD/target}"
archives=()
for arch in $ARCHS; do
    case "$PLATFORM_NAME-$arch" in
        iphoneos-arm64)          target=aarch64-apple-ios ;;
        iphonesimulator-arm64)   target=aarch64-apple-ios-sim ;;
        iphonesimulator-x86_64)  target=x86_64-apple-ios ;;
        *) echo "error: Unsupported Rust platform $PLATFORM_NAME/$arch" >&2; exit 1 ;;
    esac
    cargo build --locked -p braille-ffi --target "$target" "${flags[@]}"
    archives+=("$CARGO_TARGET_DIR/$target/$profile/libbraille_ffi.a")
done
mkdir -p "$DERIVED_FILE_DIR"
xcrun lipo -create "${archives[@]}" -output "$DERIVED_FILE_DIR/libbraille_ffi.a"
