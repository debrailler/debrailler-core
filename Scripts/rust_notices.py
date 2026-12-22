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

# Cargo's declared expression determines which upstream files must be present.
REQUIRED = {
    "MIT": {"LICENSE-MIT"},
    "MIT OR Apache-2.0": {"LICENSE-MIT", "LICENSE-APACHE"},
    "(MIT OR Apache-2.0) AND Unicode-3.0": {"LICENSE-MIT", "LICENSE-APACHE", "LICENSE-UNICODE"},
    "Unlicense OR MIT": {"LICENSE-MIT", "UNLICENSE", "COPYING"},
}
# One fingerprint per complete set of terms, independent of attribution and wrapping.
TERMS = {
    "LICENSE-MIT": "fe2a9817987f862eaced948f0468c7f51d2fedfc48c5c505b246a49a3870e9a5",
    "LICENSE-APACHE": "59d8f0ba87ad9a2f1a431123c8d16646e5b89ba53653e818f16d136d77263c99",
    "LICENSE-UNICODE": "5c5512ba03776ada54bf42f20e2310191338dc5ee895b2042be9a4105b5c6998",
    "UNLICENSE": "2069c208cba553e43cd0b730df8a0c10bf1b1101b96f661e2f1307c73b9722e3",
    "COPYING": "7e7a2c785f3db52a3daf64a62b76b09b940355e4fe1b7f7092f473b7663416b1",
}
COPYRIGHT = re.compile(r"Copyright (?:\(c\) |© )?\d{4}\S* .+", re.I)
SUPPLEMENTARY = re.compile(r"(?:third[ _-]party[ _-])?(?:notices?|copyrights?|authors)(?:\.(?:txt|md|rst))?", re.I)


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


def check_terms(crate, expression, name, text):
    # Only normalize for comparison. The archive gets the original bytes.
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if name == "LICENSE-MIT" and lines[0] in {"MIT License", "The MIT License (MIT)"}:
        lines.pop(0)
    terms = [line for line in lines if not COPYRIGHT.fullmatch(line)]
    # These two upstream texts require attribution in the file. Other MIT
    # dependencies ship only the terms, without a separate copyright line.
    if name == "LICENSE-UNICODE" or (name == "LICENSE-MIT" and expression == "Unlicense OR MIT"):
        require(len(terms) < len(lines), f"Missing copyright in {crate}/{name}")
    normalized = " ".join(word for line in terms for word in line.split())
    require(sha(normalized.encode()) == TERMS[name], f"Review license terms in {crate}/{name}")


def crate_notices(package):
    crate = f"{package['name']}-{package['version']}"
    required = REQUIRED.get(package["license"])
    require(package["source"] == CRATES_IO and required and not package["license_file"],
            f"Review source and license for {crate}: {package['license']}")
    root = Path(package["manifest_path"]).parent
    files = {path.relative_to(root).as_posix(): read_notice(path)
             for path in root.rglob("*") if NOTICE.search(path.name)}
    require(required <= files.keys(), f"Missing notices for {crate}: {sorted(required - files.keys())}")
    for name, data in files.items():
        try:
            text = data.decode("utf-8-sig")
        except UnicodeDecodeError:
            raise SystemExit(f"Review non-UTF-8 notice in {crate}/{name}") from None
        require(text.strip() and "\0" not in text, f"Empty or binary notice in {crate}/{name}")
        if name in required:
            check_terms(crate, package["license"], name, text)
        else:
            require(SUPPLEMENTARY.fullmatch(Path(name).name), f"Review additional terms in {crate}/{name}")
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
