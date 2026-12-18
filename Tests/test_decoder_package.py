# SPDX-License-Identifier: AGPL-3.0-only
"""Protect the decoder source boundary without compiling Rust or loading models."""
from pathlib import Path
import runpy
import tempfile
import unittest


script = runpy.run_path(str(Path(__file__).resolve().parents[1] / "Scripts/package-decoder.py"))


class DecoderPackageTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve() / "repo"
        self.listing = self.root / script["FILES"]
        self.listing.parent.mkdir(parents=True)
        self.output = self.root.parent / "stage"
        (self.root / "source.rs").write_text("fn main() {}\n")
        (self.root / "ignored.txt").write_text("unrelated\n")

    def stage(self, *files):
        self.listing.write_text("\n".join(sorted([script["FILES"], *files])) + "\n")
        script["stage_source"](self.output, self.root)

    def test_only_listed_files(self):
        self.stage("source.rs")
        self.assertEqual((self.output / "source.rs").read_bytes(), (self.root / "source.rs").read_bytes())
        self.assertFalse((self.output / "ignored.txt").exists())

    def test_reject_unsafe_paths(self):
        (self.root / "link.rs").symlink_to(self.root / "source.rs")
        (self.root.parent / "outside.rs").write_text("outside")
        for name in ("link.rs", "../outside.rs", "./source.rs", "missing.rs", str(self.root / "source.rs")):
            with self.subTest(name=name), self.assertRaises(SystemExit):
                self.stage(name)
        with self.assertRaises(SystemExit):
            self.stage("source.rs", "source.rs")

    def test_reject_payloads(self):
        for name, data in [("payload.bin", b"text"), ("payload.rs", b"\x00"),
                           ("payload.md", b"version https://git-lfs.github.com/spec/v1\n")]:
            (self.root / name).write_bytes(data)
            with self.subTest(name=name), self.assertRaises(SystemExit):
                self.stage(name)
