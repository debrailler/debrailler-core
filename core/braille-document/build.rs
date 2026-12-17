// SPDX-License-Identifier: AGPL-3.0-only

use std::env;
use std::path::Path;
use std::process::Command;

fn pkg_config(arguments: &[&str]) -> String {
    let binary = env::var_os("PKG_CONFIG").unwrap_or_else(|| "pkg-config".into());
    let out = Command::new(binary)
        .args(arguments)
        .arg("opencv5")
        .output()
        .expect("install pkg-config and OpenCV 5 development metadata");
    if !out.status.success() {
        panic!(
            "OpenCV 5 pkg-config check failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
    String::from_utf8(out.stdout).expect("pkg-config returned non-UTF-8 output")
}

fn main() {
    println!("cargo:rerun-if-env-changed=PKG_CONFIG");
    println!("cargo:rerun-if-env-changed=PKG_CONFIG_PATH");
    println!("cargo:rerun-if-env-changed=PKG_CONFIG_LIBDIR");
    println!("cargo:rerun-if-env-changed=PKG_CONFIG_SYSROOT_DIR");
    println!("cargo:rerun-if-changed=../../native/printed");
    println!("cargo:rerun-if-changed=../braille-ffi/include/braille_ffi.h");
    pkg_config(&["--atleast-version=5.0.0"]);
    let mut build = cc::Build::new();
    build
        .cpp(true)
        .std("c++17")
        .include("../braille-ffi/include");
    for flag in pkg_config(&["--cflags"]).split_whitespace() {
        build.flag(flag);
    }
    for file in [
        "binding.cpp",
        "dedup.cpp",
        "grid.cpp",
        "lattice.cpp",
        "pitch.cpp",
        "radial.cpp",
        "reader.cpp",
        "registration.cpp",
        "relief.cpp",
        "sparse_rows.cpp",
        "views.cpp",
    ] {
        build.file(Path::new("../../native/printed").join(file));
    }
    build.compile("debrailler_printed");
    for flag in pkg_config(&["--libs-only-L"]).split_whitespace() {
        if let Some(path) = flag.strip_prefix("-L") {
            println!("cargo:rustc-link-search=native={path}");
        }
    }
    // Link just the three OpenCV modules actually used by the document reader.
    // The app Xcode product supplies the same module implementations on Apple platforms.
    for module in ["opencv_geometry", "opencv_imgproc", "opencv_core"] {
        println!("cargo:rustc-link-lib=dylib={module}");
    }
}
