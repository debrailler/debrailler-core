# SPDX-License-Identifier: MIT
"""Check notice selection and review gates with disposable crate sources."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


path = Path(__file__).resolve().parents[1] / "Scripts/rust_notices.py"
spec = importlib.util.spec_from_file_location("rust_notices", path)
notices = importlib.util.module_from_spec(spec)
spec.loader.exec_module(notices)


class RustNoticeTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.package = dict(id="crate", name="example", version="1.0.0", license="MIT",
                            license_file=None, source=notices.CRATES_IO,
                            manifest_path=str(self.root / "Cargo.toml"))
        self.license = self.root / "LICENSE-MIT"
        self.original = (notices.ROOT / "LICENSE").read_bytes()
        self.license.write_bytes(self.original)

    def test_bump_preserves_original_bytes_without_version_inventory(self):
        for version in ("1.0.0", "1.1.0-rc.1+build"):
            self.package["version"] = version
            self.assertEqual(notices.crate_notices(self.package),
                             {f"licenses/rust-ios/example-{version}/LICENSE-MIT": self.original})

    def test_attribution_updates_and_new_notices_keep_exact_upstream_bytes(self):
        terms = self.original[self.original.index(b"Permission is hereby granted"):]
        for holder in (b"2024 Original Author", b"2024-2026 New Holder"):
            text = b"MIT License\r\n\r\nCopyright (c) " + holder + b"\r\n\r\n" + terms.replace(b"\n", b"\r\n")
            self.license.write_bytes(text)
            (self.root / "NOTICE").write_bytes(b"Upstream credits\r\n")
            (self.root / "COPYRIGHT.txt").write_bytes(holder)
            files = notices.crate_notices(self.package)
            prefix = "licenses/rust-ios/example-1.0.0/"
            self.assertEqual(files, {prefix + "LICENSE-MIT": text, prefix + "NOTICE": b"Upstream credits\r\n",
                                     prefix + "COPYRIGHT.txt": holder})

    def test_incomplete_incompatible_or_extra_terms_block(self):
        for text in (self.original[:-20], self.original.replace(b"free of charge", b"for a fee"),
                     self.original + b"\nOnly for non-commercial use\n", b"Apache License Version 2.0"):
            self.license.write_bytes(text)
            with self.assertRaises(SystemExit):
                notices.crate_notices(self.package)

    def test_supplementary_notice_cannot_replace_a_required_text(self):
        notice = self.root / "NOTICE"
        notice.write_bytes(self.original)
        for expression in ("MIT OR Apache-2.0", "(MIT OR Apache-2.0) AND Unicode-3.0", "Unlicense OR MIT"):
            with self.subTest(expression=expression), self.assertRaises(SystemExit):
                notices.crate_notices({**self.package, "license": expression})
        for payload in (b" ", b"\x00", b"\xff"):
            notice.write_bytes(payload)
            with self.assertRaises(SystemExit):
                notices.crate_notices(self.package)

    def test_required_attribution_cannot_disappear(self):
        terms = self.original[self.original.index(b"Permission is hereby granted"):].decode()
        with self.assertRaisesRegex(SystemExit, "Missing copyright"):
            notices.check_terms("example", "Unlicense OR MIT", "LICENSE-MIT", terms)

    def test_missing_modified_or_linked_text_blocks(self):
        self.license.write_bytes(b"Changed copyright")
        with self.assertRaises(SystemExit):
            notices.crate_notices(self.package)
        self.license.unlink()
        with self.assertRaises(SystemExit):
            notices.crate_notices(self.package)
        other = self.root / "other"
        other.write_bytes(self.original)
        self.license.symlink_to(other)
        with self.assertRaises(SystemExit):
            notices.crate_notices(self.package)

    def test_new_obligations_require_review(self):
        for change in (dict(license=None), dict(license="MIT AND BSD-3-Clause"),
                       dict(license_file="custom.txt"), dict(source=None)):
            with self.subTest(change=change), self.assertRaises(SystemExit):
                notices.crate_notices({**self.package, **change})
        for name in ("PATENTS", "COPYING", "UNLICENSE", "LICENSE-GPL", "vendor/License.txt"):
            extra = self.root / name
            extra.parent.mkdir(exist_ok=True)
            extra.write_text("Another notice")
            with self.subTest(name=name), self.assertRaises(SystemExit):
                notices.crate_notices(self.package)
            extra.unlink()

    def test_only_selected_build_graph_and_unique_resolved_ids(self):
        packages = [self.package, dict(id="other", name="dev-only", version="2.0.0")]
        metadata = dict(packages=packages, workspace_members=[],
                        resolve=dict(nodes=[dict(id="crate"), dict(id="other")]))
        row = "└── \texample v1.0.0 (proc-macro) | derive | MIT\n"
        selected = notices.selected_packages(row + row, metadata)
        self.assertEqual(list(selected), [self.package])
        for bad in (row + "unknown", row.replace("1.0.0", "1.1.0"), ""):
            with self.assertRaises(SystemExit):
                notices.selected_packages(bad, metadata)
        packages[1].update(name="example", version="1.0.0")
        with self.assertRaises(SystemExit):
            notices.selected_packages(row, metadata)

    def test_feature_and_target_selection_matches_metadata(self):
        metadata = dict(packages=[self.package], workspace_members=[],
                        resolve=dict(nodes=[dict(id="crate")]))
        tree = "\texample v1.0.0 | extra | MIT\n"
        flags = ["--no-default-features", "--features", "extra"]
        target = "aarch64-apple-ios"
        with patch.object(notices, "output", side_effect=[tree, json.dumps(metadata)]) as cargo:
            files = notices.decoder_notices(target, flags)
        self.assertIn("licenses/rust-ios/example-1.0.0/LICENSE-MIT", files)
        calls = {call.args[1]: call.args for call in cargo.call_args_list}
        for command, option in (("tree", "--target"), ("metadata", "--filter-platform")):
            args = calls[command]
            self.assertIn("--locked", args)
            self.assertIn("--no-default-features", args)
            self.assertEqual(args[args.index("--features") + 1], "extra")
            self.assertEqual(args[args.index(option) + 1], target)
        self.assertEqual(calls["tree"][calls["tree"].index("--edges") + 1], "normal,build")
