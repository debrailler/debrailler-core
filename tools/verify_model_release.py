#!/usr/bin/env python3
"""Offline, fail-closed Debrailler model release gate (standard library only)."""
from __future__ import annotations

import argparse
import hashlib
import io
import zipfile
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat
import sys
from urllib.parse import urlsplit


MANIFEST = Path(__file__).resolve().parents[1] / "models" / "manifest.json"
ROLES = ("printed", "stage1", "factorized", "hybrid")
SURFACES = {"ios": ("coreml", ROLES), "core": ("cpu_onnx", ("printed",))}
SHA256 = re.compile(r"[a-f0-9]{64}\Z")
COMMIT = re.compile(r"(?:[a-f0-9]{40}|[a-f0-9]{64})\Z")


class GateError(ValueError):
    """The release is not qualified."""


def unique_object(items):
    result = {}
    for key, value in items:
        if key in result:
            raise GateError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def json_object(raw, name):
    try:
        value = json.loads(raw, object_pairs_hook=unique_object)
    except (UnicodeError, ValueError) as exc:
        raise GateError(f"{name}: {exc}") from exc
    if not isinstance(value, dict):
        raise GateError(f"{name}: expected an object")
    return value


def file_sha256(path):
    # Reject symlinks and special files. Never deserialize a model.
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    with os.fdopen(os.open(path, flags), "rb") as source:
        if not stat.S_ISREG(os.fstat(source.fileno()).st_mode):
            raise GateError(f"not a regular file: {path.name}")
        digest = hashlib.sha256()
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256(value, name):
    if not isinstance(value, str) or not SHA256.fullmatch(value):
        raise GateError(f"{name}: missing or invalid SHA-256")
    return value


def portable_path(value, field):
    if not isinstance(value, str) or not value or "\\" in value or any(ord(c) < 32 for c in value):
        raise GateError(f"{field}: invalid relative POSIX path")
    path = PurePosixPath(value)
    if path.is_absolute() or path.as_posix() != value or not path.parts or ".." in path.parts:
        raise GateError(f"{field}: invalid relative POSIX path")
    return path


def package_tree_sha256(files):
    canonical = json.dumps(files, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def check_https(value, field):
    parsed = urlsplit(value) if isinstance(value, str) else None
    if not parsed or parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password:
        raise GateError(f"approval receipt: missing HTTPS {field}")


def verify_receipt(pointer, base, surface, role, fmt, checkpoint, artifact_hash):
    if not isinstance(pointer, dict):
        raise GateError("no release sign-off receipt")
    relpath = portable_path(pointer.get("path"), "approval receipt path")
    if relpath.parts[0] != "receipts" or relpath.suffix != ".json":
        raise GateError("approval receipt must be a JSON file in models/receipts")
    path = base.joinpath(*relpath.parts)
    if any(base.joinpath(*relpath.parts[:depth]).is_symlink() for depth in range(1, len(relpath.parts) + 1)):
        raise GateError("approval receipt cannot use symlinks")
    if not path.is_file():
        raise GateError("approval receipt not found")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != sha256(pointer.get("sha256"), "receipt"):
        raise GateError("approval receipt SHA-256 mismatch")
    receipt = json_object(raw, "approval receipt")
    expected = {"schema_version": 1, "decision": "approved", "model_id": role, "format": fmt,
                "checkpoint_sha256": checkpoint, "artifact_sha256": artifact_hash}
    if type(receipt.get("schema_version")) is not int or any(receipt.get(key) != value for key, value in expected.items()):
        raise GateError("approval receipt is not an approval for this exact checkpoint/artifact")
    surfaces = receipt.get("approved_surfaces")
    if (not isinstance(surfaces, list) or not surfaces
            or any(not isinstance(item, str) or item not in SURFACES for item in surfaces)
            or surface not in surfaces):
        raise GateError(f"approval receipt does not cover {surface} distribution")
    for field in ("approved_by", "decision_reference", "license"):
        if not isinstance(receipt.get(field), str) or not receipt[field].strip():
            raise GateError(f"approval receipt: missing {field}")
    source = receipt.get("corresponding_source")
    if not isinstance(source, dict):
        raise GateError("approval receipt: missing corresponding source")
    for field in ("url", "rebuild_instructions", "third_party_notices"):
        check_https(source.get(field), field)
    revision = source.get("revision")
    if not isinstance(revision, str) or not COMMIT.fullmatch(revision):
        raise GateError("approval receipt: corresponding source requires a pinned commit")


def iOS_binding(settings, role):
    try:
        if role == "printed":
            entry = settings["printed_model"]
            return entry["package"], entry["checkpoint_sha256"]
        entry = settings["natural_scene"]["models"]
        return entry[f"{role}_package"], entry[f"{role}_checkpoint_sha256"]
    except (KeyError, TypeError) as exc:
        raise GateError("app settings have no corresponding model binding") from exc


def validate_metadata(manifest_path, surface, settings_path):
    catalog = json_object(manifest_path.read_bytes(), "model manifest")
    models = catalog.get("models")
    if type(catalog.get("schema_version")) is not int or catalog["schema_version"] != 1:
        raise GateError("unsupported model manifest schema")
    if not isinstance(models, dict) or set(models) != set(ROLES):
        raise GateError("manifest must identify exactly printed, stage1, factorized and hybrid")
    revision = catalog.get("frozen_research_revision")
    if not isinstance(revision, str) or not COMMIT.fullmatch(revision):
        raise GateError("missing pinned research revision")
    if surface == "ios" and settings_path is None:
        raise GateError("--settings is required for the iOS release gate")
    settings = json_object(settings_path.read_bytes(), "reader settings") if settings_path else None

    fmt, roles = SURFACES[surface]
    staged = {}
    failures = []
    for role in roles:
        try:
            item = models[role]
            if not isinstance(item, dict):
                raise GateError("invalid model record")
            digest = sha256(item.get("checkpoint_sha256"), "checkpoint")
            entry = item.get(fmt)
            if not isinstance(entry, dict):
                raise GateError(f"no pinned {fmt} artifact")
            relpath = portable_path(entry.get("path"), "artifact path")
            if fmt == "coreml":
                if relpath.suffix != ".mlpackage":
                    raise GateError("expected .mlpackage path")
                if iOS_binding(settings, role) != (relpath.as_posix(), digest):
                    raise GateError("app runtime binding differs from the release manifest")
                files = entry.get("files_sha256")
                if not isinstance(files, dict) or not files:
                    raise GateError("no pinned Core ML file inventory")
                addresses = set()
                for path, file_hash in files.items():
                    portable_path(path, "package member")
                    sha256(file_hash, "package member")
                    folded = path.casefold()
                    if folded in addresses:
                        raise GateError("case-insensitive duplicate package members")
                    addresses.add(folded)
                artifact_hash = sha256(entry.get("package_tree_sha256"), "package tree")
                if artifact_hash != package_tree_sha256(files):
                    raise GateError("package tree SHA-256 does not match the pinned inventory")
            else:
                if relpath.suffix != ".onnx":
                    raise GateError("expected .onnx path")
                files = None
                artifact_hash = sha256(entry.get("file_sha256"), "CPU ONNX artifact")
            verify_receipt(entry.get("approval_receipt"), manifest_path.parent, surface, role, fmt,
                           digest, artifact_hash)
            staged[role] = (relpath, files, artifact_hash)
        except (GateError, OSError) as exc:
            failures.append(f"{role}: {exc}")
    if failures:
        # Never read a model while any requested release approval or pin is incomplete.
        raise GateError("\n".join(failures))
    return staged


def verify_tree(path, expected):
    if path.is_symlink() or not path.is_dir():
        raise GateError("Core ML package missing or symlinked")
    actual = set()

    def unreadable(exc):
        raise exc

    for directory, dirs, names in os.walk(path, onerror=unreadable, followlinks=False):
        for name in sorted(dirs + names):
            child = Path(directory) / name
            kind = child.lstat().st_mode
            if stat.S_ISLNK(kind):
                raise GateError("symlink in Core ML package")
            if stat.S_ISDIR(kind):
                continue
            if not stat.S_ISREG(kind):
                raise GateError("nonregular Core ML package member")
            relative = child.relative_to(path).as_posix()
            if relative not in expected:
                raise GateError(f"unexpected Core ML member: {relative}")
            actual.add(relative)
            if file_sha256(child) != expected[relative]:
                raise GateError(f"Core ML member SHA-256 mismatch: {relative}")
    missing = sorted(expected.keys() - actual)
    if missing:
        raise GateError(f"missing Core ML member: {missing[0]}")


def verify_payloads(staged, model_root, specs):
    overrides = {}
    for spec in specs:
        role, sep, path = spec.partition("=")
        if not sep or not path or role not in staged or role in overrides:
            raise GateError("--package needs a unique MODEL_ID=/path for this surface")
        overrides[role] = Path(path)
    errors = []
    for role, (relpath, expected, digest) in staged.items():
        path = overrides[role] if role in overrides else model_root.joinpath(*relpath.parts)
        try:
            if path.suffix != relpath.suffix:
                raise GateError("model path has the wrong artifact suffix")
            if expected is not None:
                verify_tree(path, expected)
            elif path.is_symlink() or not path.is_file():
                raise GateError("CPU ONNX artifact missing or symlinked")
            elif file_sha256(path) != digest:
                raise GateError("CPU ONNX artifact SHA-256 mismatch")
        except (GateError, OSError) as exc:
            errors.append(f"{role}: {exc}")
    if errors:
        raise GateError("\n".join(errors))


def exact_fields(value, fields, name):
    if not isinstance(value, dict) or set(value) != set(fields):
        raise GateError(f"invalid {name} fields")


def regular_bytes(path):
    if path.absolute() != path.resolve(strict=True) or not path.is_file():
        raise GateError(f"expected regular, non-symlinked file: {path.name}")
    return path.read_bytes()


def checked_set(root, required):
    """Reject extra entries including empty directories and symlinked ancestors."""
    def fail(exc):
        raise exc
    if root.absolute() != root.resolve(strict=True) or not root.is_dir():
        raise GateError("missing or symlinked input directory")
    seen = set()
    parents = {p for name in required for p in name.parents}
    for folder, dirs, files in os.walk(root, onerror=fail):
        for name in dirs + files:
            path = Path(folder) / name
            relative = path.relative_to(root)
            if path.is_symlink() or (path.is_dir() and relative not in parents):
                raise GateError(f"unexpected directory or link: {relative}")
            if name in files:
                if not path.is_file() or relative not in required:
                    raise GateError(f"unexpected download member: {relative}")
                seen.add(relative)
    if seen != set(required):
        raise GateError("incomplete download inventory")


def check_source_archive(root, archive, expected):
    if archive is None:
        raise GateError("downloads require --source-zip")
    raw = regular_bytes(archive)
    if hashlib.sha256(raw).hexdigest() != sha256(expected, "corresponding source archive"):
        raise GateError("corresponding source ZIP digest mismatch")
    index = regular_bytes(root / "SOURCE-SHA256SUMS")
    inventory = {"SOURCE-SHA256SUMS": hashlib.sha256(index).hexdigest()}
    for line in index.decode("utf-8").splitlines():
        digest, sep, name = line.partition("  ")
        path = portable_path(name, "source member")
        if not sep or name in inventory or path.parts[0] in {"pytorch", "coreml"}:
            raise GateError("invalid source inventory")
        inventory[name] = sha256(digest, "source member")
    if not {"MODEL-NOTICE.md", "HOWTO.md", "NOTICES.md", "TRAINING-INPUTS.md",
            "source/debrailler-core/models/manifest.json",
            "source/debrailler-research/research/debrailler_train/natural_export.py",
            "source/debrailler-research/research/debrailler_train/hybrid_export.py",
            "source/requirements-mac-arm64.lock", "review/local_export.py"} <= inventory.keys():
        raise GateError("incomplete corresponding source")
    if len({name.casefold() for name in inventory}) != len(inventory):
        raise GateError("case collision in source manifest")
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        if sorted(z.namelist()) != sorted(inventory):
            raise GateError("source ZIP member set mismatch")
        for entry in z.infolist():
            name = entry.filename
            local = regular_bytes(root / name)
            if (not stat.S_ISREG(entry.external_attr >> 16) or entry.file_size != len(local)
                    or hashlib.sha256(local).hexdigest() != inventory[name] or z.read(entry) != local):
                raise GateError(f"source ZIP content mismatch: {name}")


def check_downloads(args):
    # The external decision is independent of iOS/Core receipts. Its digest
    # must be obtained from a trusted reviewer and never inferred from disk.
    if (args.preflight or args.package or args.settings or args.manifest != MANIFEST
            or args.models_root != MANIFEST.parent):
        raise GateError("downloads use the complete fixed layout with no overrides or preflight")
    if args.decision is None or not args.decision_sha256:
        raise GateError("no independent all-four downloads decision and trusted digest")
    raw = regular_bytes(args.decision)
    if hashlib.sha256(raw).hexdigest() != sha256(args.decision_sha256, "decision"):
        raise GateError("downloads decision digest mismatch")
    decision = json_object(raw, "downloads decision")
    exact_fields(decision, ("schema_version", "surface", "decision", "approved_by", "decision_reference",
                            "license", "models", "corresponding_source"), "downloads decision")
    if (type(decision["schema_version"]) is not int or decision["schema_version"] != 1
            or decision["decision"] != "approved" or decision["surface"] != "downloads"
            or decision["license"] != "AGPL-3.0-only"):
        raise GateError("expected one AGPL-3.0-only downloads approval")
    for field in ("approved_by", "decision_reference"):
        if not isinstance(decision[field], str) or not decision[field].strip():
            raise GateError(f"missing {field}")
    source = decision["corresponding_source"]
    exact_fields(source, ("sha256", "url", "rebuild_instructions", "third_party_notices"), "source")
    for field in ("url", "rebuild_instructions", "third_party_notices"):
        url = source[field]
        check_https(url, field)
        parsed = urlsplit(url)
        if (any(c.isspace() or ord(c) < 32 or ord(c) == 127 for c in url) or "\\" in url or "@" in parsed.netloc
                or not parsed.path.strip("/") or parsed.port == 0):
            raise GateError(f"invalid source URL: {field}")
    exact_fields(decision["models"], ROLES, "downloads roles")
    root = MANIFEST.parents[3]
    catalog = json_object(regular_bytes(MANIFEST), "catalog")
    if type(catalog.get("schema_version")) is not int or catalog["schema_version"] != 1:
        raise GateError("invalid catalog version")
    records = catalog.get("models")
    exact_fields(records, ROLES, "catalog roles")
    settings = json_object(regular_bytes(root / "source/debrailler-ios/Sources/PageRectification/Resources/reader-settings.json"), "settings")
    packages, weights, trees = {}, {}, {}
    for role in ROLES:
        model = records[role]
        if not isinstance(model, dict) or not isinstance(model.get("coreml"), dict):
            raise GateError("missing Core ML record")
        entry = model["coreml"]
        checkpoint = sha256(model.get("checkpoint_sha256"), role)
        pt = portable_path(model.get("checkpoint_run"), role)
        ml = portable_path(entry.get("path"), role)
        if (pt.suffix != ".pt" or ml.suffix != ".mlpackage" or
                iOS_binding(settings, role) != (str(ml), checkpoint)):
            raise GateError(f"{role}: invalid download binding")
        files = entry.get("files_sha256")
        exact_fields(files, ("Manifest.json", "Data/com.apple.CoreML/model.mlmodel",
                             "Data/com.apple.CoreML/weights/weight.bin"), "Core ML members")
        for digest in files.values():
            sha256(digest, role)
        tree = package_tree_sha256(files)
        if (tree != entry.get("package_tree_sha256") or
                decision["models"][role] != {"checkpoint_sha256": checkpoint, "package_tree_sha256": tree}):
            raise GateError(f"{role}: decision does not bind this checkpoint and tree")
        weights[pt] = checkpoint
        trees[ml] = tree
        packages[ml] = files
    for group in (weights, trees):
        if len({str(k).casefold() for k in group}) != 4 or len(set(group.values())) != 4:
            raise GateError("expected four distinct models")
    check_source_archive(root, args.source_zip, source["sha256"])
    checked_set(root / "pytorch", weights)
    checked_set(root / "coreml", {ml / name for ml, files in packages.items() for name in files})
    for pt, expected in weights.items():
        if file_sha256(root / "pytorch" / pt) != expected:
            raise GateError(f"checkpoint mismatch: {pt}")
    for ml, files in packages.items():
        verify_tree(root / "coreml" / ml, files)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--surface", choices=(*SURFACES, "downloads"), required=True)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--settings", type=Path, help="app reader settings (required for iOS)")
    parser.add_argument("--models-root", type=Path, default=MANIFEST.parent)
    parser.add_argument("--package", action="append", default=[], metavar="MODEL_ID=PATH")
    parser.add_argument("--preflight", action="store_true", help="verify pins/sign-off only; never read payloads")
    parser.add_argument("--source-zip", type=Path, help="exact source archive for downloads")
    parser.add_argument("--decision", type=Path, help="external all-four downloads decision")
    parser.add_argument("--decision-sha256", help="independently trusted downloads decision SHA-256")
    args = parser.parse_args(argv)
    try:
        if args.surface == "downloads":
            check_downloads(args)
            print("downloads: decision binding, corresponding source and all four pairs verified")
            return 0
        if any(x is not None for x in (args.decision, args.decision_sha256, args.source_zip)):
            raise GateError("download decision does not authorize this surface")
        if args.preflight and args.package:
            raise GateError("--package is not used in --preflight")
        staged = validate_metadata(args.manifest, args.surface, args.settings)
        if not args.preflight:
            verify_payloads(staged, args.models_root, args.package)
    except (ValueError, OSError, zipfile.BadZipFile, RuntimeError) as exc:
        print(f"Debrailler {args.surface} model release blocked:\n{exc}", file=sys.stderr)
        return 1
    print(f"{args.surface}: release model {'receipt preflight only' if args.preflight else 'payload verification'} passed"
          f" ({', '.join(staged)})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
