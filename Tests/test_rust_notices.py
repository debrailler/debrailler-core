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
        self.original = b"Sample copyright\r\n"
        self.license.write_bytes(self.original)
        reviewed = {"LICENSE-MIT": notices.sha(self.original)}
        patcher = patch.dict(notices.REVIEWED, {"MIT": reviewed})
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_bump_preserves_original_bytes_without_version_inventory(self):
        for version in ("1.0.0", "1.1.0-rc.1+build"):
            self.package["version"] = version
            self.assertEqual(notices.crate_notices(self.package),
                             {f"licenses/rust-ios/example-{version}/LICENSE-MIT": self.original})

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
        for name in ("NOTICE", "COPYRIGHT", "COPYING", "UNLICENSE", "vendor/License.txt"):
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
