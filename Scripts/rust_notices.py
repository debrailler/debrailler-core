#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Collect the locked braille-ffi build's third-party notices for a new bundle."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess


ROOT = Path(__file__).resolve().parents[1]
CRATES_IO = "registry+https://github.com/rust-lang/crates.io-index"
NOTICE = re.compile(r"(?:^|[ ._-])(?:unlicen[cs]e|licen[cs]e|copyright|notice|copying|authors|patents)", re.I)

# Review texts once per license combination, independent of crate versions.
# A changed copyright line, additional NOTICE or new license needs review.
MIT = {"LICENSE-MIT": "23f18e03dc49df91622fe2a76176497404e46ced8a715d9d2b67a7446571cca3"}
DUAL = {**MIT, "LICENSE-APACHE": "62c7a1e35f56406896d7aa7ca52d0cc0d272ac022b5d2796e7d6905db8a3636a"}
REVIEWED = {
    "MIT": MIT,
    "MIT OR Apache-2.0": DUAL,
    "(MIT OR Apache-2.0) AND Unicode-3.0": {
        **DUAL, "LICENSE-UNICODE": "f7db81051789b729fea528a63ec4c938fdcb93d9d61d97dc8cc2e9df6d47f2a1",
    },
    "Unlicense OR MIT": {
        "COPYING": "01c266bced4a434da0051174d6bee16a4c82cf634e2679b6155d40d75012390f",
        "LICENSE-MIT": "0f96a83840e146e43c0ec96a22ec1f392e0680e6c1226e6f3ba87e0740af850f",
        "UNLICENSE": "7e12e5df4bae12cb21581ba157ced20e1986a0508dd10d0e8a4ab9a4cf94e85c",
    },
}


def require(condition, message):
    if not condition:
        raise SystemExit(message)


def output(*args):
    return subprocess.check_output(args, cwd=ROOT, encoding="utf-8")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_notice(path):
    require(path.is_file() and not path.is_symlink() and path.stat().st_size <= 1024 * 1024,
            f"Missing or unsafe notice: {path}")
    return path.read_bytes()


def crate_notices(package):
    crate = f"{package['name']}-{package['version']}"
    expected = REVIEWED.get(package["license"])
    require(package["source"] == CRATES_IO and expected and not package["license_file"],
            f"Review source and license for {crate}: {package['license']}")
    root = Path(package["manifest_path"]).parent
    files = {path.relative_to(root).as_posix(): read_notice(path)
             for path in root.rglob("*") if NOTICE.search(path.name)}
    require({name: sha(data) for name, data in files.items()} == expected,
            f"Review notice files and contents for {crate}: {sorted(files)}")
    return {f"licenses/rust-ios/{crate}/{name}": data for name, data in files.items()}


def selected_packages(tree, metadata):
    # Metadata can unify features across the entire workspace. Let Cargo select
    # the actual normal/build edges (including proc macros) for this target.
    resolved = {node["id"] for node in metadata["resolve"]["nodes"]}
    packages = {}
    for package in metadata["packages"]:
        if package["id"] in resolved:
            key = (package["name"], package["version"])
            packages.setdefault(key, []).append(package)

    selected = {}
    for line in tree.splitlines():
        # A tab separates Cargo's indentation from {p}. Never drop an unknown row.
        match = re.match(r"^[^\t]*\t([\w-]+) v([\w.+-]+)(?: \(.+\))? \| ", line)
        require(match, f"Unexpected cargo tree row: {line}")
        key = match.groups()
        matches = packages.get(key, [])
        require(len(matches) == 1, f"Missing or ambiguous Cargo metadata for {key}")
        package = matches[0]
        if package["id"] in metadata["workspace_members"]:
            require(package["name"] in {"braille-ffi", "braille-core"} and package["license"] == "MIT",
                    f"Review workspace package {key}")
        else:
            selected[key] = package
    require(selected, "Empty decoder dependency graph")
    return selected.values()


def decoder_notices(target, features):
    common = ["--locked", "--manifest-path", "core/braille-ffi/Cargo.toml", "--color", "never", *features]
    tree = output("cargo", "tree", *common, "--target", target, "-p", "braille-ffi",
                  "--edges", "normal,build", "--format", "\t{p} | {f} | {l}")
    metadata = json.loads(output("cargo", "metadata", *common, "--format-version", "1",
                                 "--filter-platform", target))
    files = {}
    for package in selected_packages(tree, metadata):
        files.update(crate_notices(package))
    files["cargo-tree.txt"] = tree.replace("\t", "").replace(str(ROOT), "debrailler-core").encode()
    return files


def stdlib_notices():
    # The standard library's own dependencies are outside the Cargo workspace.
    require("commit-hash: e408947bfd200af42db322daf0fadfe7e26d3bd1\n" in output("rustc", "-vV"),
            "Review Rust standard library notices or use RUSTUP_TOOLCHAIN=1.94.1")
    root = Path(output("rustc", "--print", "sysroot").strip()) / "share/doc/rust"
    docs = [root / "COPYRIGHT-library.html", *(root / "licenses").iterdir()]
    files = {p.relative_to(root).as_posix(): read_notice(p) for p in sorted(docs)}
    checksums = "".join(f"{sha(data)}  {name}\n" for name, data in files.items())
    require(sha(checksums.encode()) == "6e730909d7917d3257a4705a5240e279954a5c23f583ae81956d10f48b31cbc3",
            "Review Rust toolchain copyright and licenses")
    supplement = ROOT / "Scripts/rust-1.94.1-supplement.txt"
    files[supplement.name] = read_notice(supplement)
    require(sha(files[supplement.name]) == "3589119dfef341beb31e571a5e717e4405dafc390443b40d2994825d0a9f53a0",
            "Review Rust standard library supplemental notices")
    return {f"licenses/rust-stdlib/{name}": data for name, data in files.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", required=True, help="Cargo build target triple")
    parser.add_argument("--output", required=True, type=Path, help="New directory for cargo-tree.txt and licenses/")
    parser.add_argument("--features", help="Same comma-separated features as cargo build")
    parser.add_argument("--no-default-features", action="store_true")
    args = parser.parse_args()
    require(not args.output.exists() and not args.output.is_symlink(), "Choose a new output directory")
    features = ["--no-default-features"] if args.no_default_features else []
    if args.features:
        features.extend(["--features", args.features])
    files = stdlib_notices()
    files.update(decoder_notices(args.target, features))
    args.output.mkdir(parents=True)
    for name, data in files.items():
        path = args.output / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)


if __name__ == "__main__":
    main()
