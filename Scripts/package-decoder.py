#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Test and package the standalone decoder. Never fetch or stage model assets."""
import hashlib
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile


ROOT = Path(__file__).resolve().parents[1]
FILES = "Scripts/decoder-source.txt"
CARGO_HOME = Path(os.environ.get("CARGO_HOME", Path.home() / ".cargo")).resolve()
TARGETS = {
    ("Darwin", "arm64"): "aarch64-apple-darwin",
    ("Linux", "x86_64"): "x86_64-unknown-linux-gnu",
}
CRATE = "braille-core-0.1.0"
SETTINGS = "Sources/DebraillerInference/Resources/document-settings.json"


def require(condition, message):
    if not condition:
        raise SystemExit(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checksums(directory):
    return "".join(f"{sha(p)}  {p.relative_to(directory)}\n"
                   for p in sorted(directory.rglob("*")) if p.is_file())


def archive(directory, path, compression=zipfile.ZIP_STORED):
    # Stable paths, permissions and timestamps, including the hidden .cargo config.
    with zipfile.ZipFile(path, "x") as out:
        for p in sorted(directory.rglob("*")):
            if p.is_file():
                name = str(p.relative_to(directory.parent))
                info = zipfile.ZipInfo(name)
                info.create_system = 3
                info.external_attr = (0o100755 if p.stat().st_mode & 0o111 else 0o100644) << 16
                out.writestr(info, p.read_bytes(), compress_type=compression)


def stage_source(src, root=ROOT):
    # Include only reviewed text paths. Ignore checkout state, local files and targets.
    listing = root / FILES
    require(not listing.is_symlink() and listing.resolve() == listing, "Unsafe source list")
    paths = listing.read_text().splitlines()
    require(paths == sorted(set(paths)) and FILES in paths, "Invalid source list")
    for name in paths:
        p = root / name
        require(re.fullmatch(r"[a-zA-Z0-9._-][a-zA-Z0-9._/-]*", name)
                and name == str(p.relative_to(root)) and ".." not in p.parts
                and p.resolve() == p and p.is_file() and p.stat().st_size <= 512 * 1024,
                f"Unsafe or missing source file: {name}")
        require(p.suffix in {".rs", ".toml", ".lock", ".c", ".cpp", ".h", ".hpp", ".modulemap",
                             ".swift", ".py", ".sh", ".json", ".yml", ".md", ".txt"}
                or p.name in {".gitignore", "LICENSE", "LICENSE-APACHE", "LICENSE-MIT",
                              "LICENSE-UNICODE", "UNLICENSE"}, f"Unexpected type: {name}")
        data = p.read_bytes()
        require(b"\0" not in data and not data.startswith(b"version https://git-lfs."),
                f"Unexpected payload: {name}")
        data.decode("utf-8")
        dest = src / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        executable = name.startswith("Scripts/") and (name.endswith(".sh") or
                                                      name == "Scripts/check-app-contract.py")
        dest.chmod(0o755 if executable else 0o644)


def output(*args, **kw):
    return subprocess.check_output(args, text=True, **kw)


def notices(src, bundle, cargo):
    # Cargo tree includes proc macros and their host dependencies. They are build
    # inputs. Archive members and the linked C example give separate link evidence.
    tree = output(*cargo("tree", "-p", "braille-ffi", "--edges", "normal,build",
                         "--format", "{p} | {f} | {l}"))
    (bundle / "cargo-tree.txt").write_text(tree.replace(str(src), "debrailler-core"))
    crates = {f"{name}-{version}" for name, version in
              re.findall(r"([\w-]+) v([\d.]+) (?:\(proc-macro\) )?\|", tree)}
    inventory = src / "licenses/rust-ios"
    require(crates == {p.name for p in inventory.iterdir()}, "Review dependency notices")
    for crate in sorted(crates):
        upstream, = (CARGO_HOME / "registry/src").glob("index.crates.io-*/" + crate)
        texts = {p.name: p.read_bytes() for p in upstream.iterdir()
                 if p.name.upper().startswith(("LICENSE", "UNLICENSE", "COPYRIGHT", "NOTICE"))}
        require(texts and texts == {p.name: p.read_bytes() for p in (inventory / crate).iterdir()},
                f"Review license texts for {crate}")
    shutil.copytree(inventory, bundle / "licenses/rust-ios")
    rust = Path(output("rustc", "--print", "sysroot").strip()) / "share/doc/rust"
    dest = bundle / "licenses/rust-stdlib"
    shutil.copytree(rust / "licenses", dest / "licenses")
    shutil.copyfile(rust / "COPYRIGHT-library.html", dest / "COPYRIGHT-library.html")
    supplement = src / "licenses/rust-1.94.1-supplement.txt"
    require(sha(supplement) == "3589119dfef341beb31e571a5e717e4405dafc390443b40d2994825d0a9f53a0",
            "Review Rust 1.94.1 supplemental notices")
    shutil.copyfile(supplement, dest / supplement.name)


def link_check(bundle, scratch, libs):
    exe = scratch / "decoder-check"
    subprocess.run(["cc", "-std=c11", "-Wall", "-Wextra", "-Werror", "-Iinclude",
                    "smoke.c", "lib/libbraille_ffi.a", *libs, "-o", exe], cwd=bundle, check=True)
    subprocess.run([exe], check=True)
    inspect = ("otool", "-L") if sys.platform == "darwin" else ("readelf", "-d")
    linked = output(*inspect, exe.name, cwd=scratch)
    (bundle / "smoke-dependencies.txt").write_text(linked)
    (bundle / "archive-members.txt").write_text(output("ar", "t", "lib/libbraille_ffi.a", cwd=bundle))


def build(src, scratch, downloads, target, rustc):
    build_dir = scratch / "target"
    os.environ.update(CARGO_HOME=str(CARGO_HOME), CARGO_TARGET_DIR=str(build_dir), CARGO_TERM_COLOR="never")
    # Keep workstation, runner and dependency cache paths out of the static archive.
    os.environ["CARGO_ENCODED_RUSTFLAGS"] = "\x1f".join([
        f"--remap-path-prefix={scratch}=/build", f"--remap-path-prefix={CARGO_HOME}=/cargo"])
    if sys.platform == "darwin":
        os.environ["MACOSX_DEPLOYMENT_TARGET"] = "11.0"

    def cargo(command, *args):
        return ["cargo", command, "--locked", "--manifest-path", src / "core/Cargo.toml",
                "--target", target, *args]

    source = downloads / "debrailler-core-source.zip"
    archive(src, source)
    subprocess.run([sys.executable, "-B", "-m", "unittest", "discover", "-s", "Tests"],
                   cwd=src, check=True)
    subprocess.run(cargo("test", "-p", "braille-core", "-p", "braille-ffi"), check=True)
    compile_log = subprocess.run(cargo("rustc", "--release", "-p", "braille-ffi", "--lib",
                                      "--", "--print", "native-static-libs"),
                                 text=True, stderr=subprocess.PIPE)
    print(compile_log.stderr, file=sys.stderr)
    compile_log.check_returncode()
    flags, = re.findall(r"^note: native-static-libs: (.+)$", compile_log.stderr, re.MULTILINE)
    libs = flags.split()
    require(libs and all(re.fullmatch(r"-l[\w.-]+", arg) for arg in libs), "Review native link flags")

    bundle = scratch / f"debrailler-decoder-{target}"
    (bundle / "lib").mkdir(parents=True)
    staticlib = build_dir / target / "release/libbraille_ffi.a"
    shutil.copyfile(staticlib, bundle / "lib/libbraille_ffi.a")
    shutil.copytree(src / "core/braille-ffi/include", bundle / "include")
    for name in ("LICENSE", "THIRD_PARTY_NOTICES.md", SETTINGS):
        shutil.copyfile(src / name, bundle / Path(name).name)
    shutil.copyfile(src / "LIBRARIES.md", bundle / "README.md")
    shutil.copyfile(src / "Tests/native/decoder-smoke.c", bundle / "smoke.c")
    (bundle / "native-libs.txt").write_text(" ".join(libs) + "\n")
    notices(src, bundle, cargo)
    link_check(bundle, scratch, libs)

    # Cargo normalizes the workspace manifest and verifies this standalone crate.
    # braille-ffi uses a path dependency and compile-time settings outside its crate.
    shutil.copyfile(src / "LICENSE", src / "core/braille-core/LICENSE")
    subprocess.run(cargo("package", "-p", "braille-core"), check=True)
    package = build_dir / "package"
    subprocess.run(["cargo", "test", "--locked", "--manifest-path", package / CRATE / "Cargo.toml",
                    "--all-features", "--target", target], check=True)
    crate = downloads / (CRATE + ".crate")
    shutil.copyfile(package / crate.name, crate)

    revision = os.environ.get("GITHUB_SHA", "local")
    require(re.fullmatch(r"[a-f0-9]{40}|local", revision), "Invalid revision")
    (bundle / "BUILD.txt").write_text(
        f"revision {revision}\ntarget {target}\n{rustc}\n{output('cargo', '-V')}"
        f"{output('cc', '--version')}\n{sha(source)}  {source.name}\n{sha(crate)}  {crate.name}\n")
    for p in bundle.rglob("*"):
        if p.is_file():
            data = p.read_bytes()
            require(all(os.fsencode(prefix) not in data for prefix in
                        (Path.home(), scratch, CARGO_HOME, ROOT)), f"Build path leaked in {p.name}")
    (bundle / "SHA256SUMS").write_text(checksums(bundle))
    archive(bundle, downloads / (bundle.name + ".zip"), zipfile.ZIP_DEFLATED)
    sums = checksums(downloads)
    (downloads / f"SHA256SUMS-{target}").write_text(sums)
    print(sums, end="")


def main():
    target = TARGETS.get((platform.system(), platform.machine()))
    rustc = output("rustc", "-vV")
    require(target and target == os.environ.get("EXPECTED_TARGET", target)
            and f"host: {target}\n" in rustc and "release: 1.94.1\n" in rustc,
            "Expected native Rust 1.94.1 on Apple Silicon macOS or x86_64 GNU/Linux")
    out = ROOT / "build/downloads"
    require(out.resolve() == out and not out.exists(), "Use a clean build/downloads destination")
    out.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        scratch = Path(tmp).resolve()
        src = scratch / "debrailler-core"
        stage_source(src)
        downloads = scratch / "downloads"
        downloads.mkdir()
        build(src, scratch, downloads, target, rustc)
        downloads.rename(out)


if __name__ == "__main__":
    main()
