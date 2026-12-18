# Third-party notices and binary release checks

The source checkout contains no prebuilt third-party binaries. The Rust lock
file and the Apple application's Swift Package lock select upstream
dependencies. Apache, MIT and other upstream terms remain in effect; the
Debrailler license does not relicense an upstream dependency.

| Component | Basis | License evidence |
| --- | --- | --- |
| OpenCV 5.0.0 | System OpenCV on Linux, [opencv-spm 5.0.0](https://github.com/yeatse/opencv-spm/releases/tag/5.0.0) on iOS | [OpenCV Apache-2.0](https://github.com/opencv/opencv/blob/5.0.0/LICENSE), [wrapper Apache-2.0](https://github.com/yeatse/opencv-spm/blob/106fd4aab9a0a83d46d3700b2dc3e2d6e6c93364/LICENSE) |
| Arm KleidiCV 26.03 | The [pinned XCFramework recipe](https://github.com/yeatse/opencv-spm/blob/106fd4aab9a0a83d46d3700b2dc3e2d6e6c93364/.github/workflows/build.yml) supplies the Arm library for arm64 | [Apache-2.0 from Arm](https://developer.arm.com/community/arm-community-blogs/b/ai-blog/posts/what-s-new-in-kleidicv-26-03-for-computer-vision-on-arm-cpus) |
| Serde, Serde Core, Serde JSON, itoa, memchr, zmij | Rust dependencies for the current app's static archive | Versioned crate notices in [licenses/rust-ios](licenses/rust-ios), selected by `core/Cargo.lock` |
| tract and PyO3 | Earlier `braille-infer` / `braille-py` path only | [tract](https://github.com/sonos/tract) and [PyO3](https://github.com/PyO3/pyo3) each offer MIT or Apache-2.0 |
| Rust standard library | Rust code linked for each final build target | [Rust COPYRIGHT and component notices](https://github.com/rust-lang/rust/tree/e408947bfd200af42db322daf0fadfe7e26d3bd1/library) at the toolchain revision |

For the Rust 1.94.1 decoder downloads, keep the supplemental MIT notices for
addr2line 0.25.1, adler2 2.0.1, memchr 2.7.6, miniz_oxide 0.8.9 and object
0.37.3 with the standard library index. See
`licenses/rust-1.94.1-supplement.txt` in the source tree or
`licenses/rust-stdlib/rust-1.94.1-supplement.txt` in each decoder ZIP.
The direct memchr 2.8.3 notices in `licenses/rust-ios` cover another version.

Before distributing an Apple binary, collect exact OpenCV XCFramework and Rust
runtime notices from the archive and link record. Preserve the relevant
modules' copyright and all applicable license/NOTICE texts, including
third-party codec or acceleration components actually linked.

Before publishing any Python wheel or native binary, build an artifact-specific
dependency inventory from its lock, target, resolved features, runtime libraries
and link inputs; package actual notice texts rather than an SBOM alone. This
file and the conservative iOS crate notices are not an approval to distribute
any model or trained artifact.
