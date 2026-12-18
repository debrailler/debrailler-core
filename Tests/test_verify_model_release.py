from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest


GATE_PATH = Path(__file__).resolve().parents[1] / "tools/verify_model_release.py"
SPEC = importlib.util.spec_from_file_location("verify_model_release", GATE_PATH)
GATE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(GATE)


def digest(payload):
    return hashlib.sha256(payload).hexdigest()


class ModelReleaseGateTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.models_root = self.root / "payloads"
        self.manifest_path = self.root / "manifest.json"
        self.settings_path = self.root / "settings.json"
        self.manifest = {"schema_version": 1, "frozen_research_revision": "a" * 40, "models": {}}
        self.settings = {"printed_model": {}, "natural_scene": {"models": {}}}

        for role in GATE.ROLES:
            checkpoint = digest(("checkpoint " + role).encode())
            folder = role + ".mlpackage"
            payload = ("synthetic " + role).encode()
            package = self.models_root / folder
            package.mkdir(parents=True)
            (package / "Manifest.json").write_bytes(payload)
            files = {"Manifest.json": digest(payload)}
            entry = {"path": folder, "files_sha256": files, "package_tree_sha256": GATE.package_tree_sha256(files)}
            self.manifest["models"][role] = {"checkpoint_sha256": checkpoint, "coreml": entry}
            if role == "printed":
                self.settings["printed_model"] = {"package": folder, "checkpoint_sha256": checkpoint}
            else:
                self.settings["natural_scene"]["models"].update(
                    {f"{role}_package": folder, f"{role}_checkpoint_sha256": checkpoint})
            self.write_receipt(role)
        self.settings_path.write_text(json.dumps(self.settings), encoding="utf-8")
        self.save_manifest()

    def save_manifest(self):
        self.manifest_path.write_text(json.dumps(self.manifest), encoding="utf-8")

    def write_receipt(self, role, changes=None, fmt="coreml", scope="ios"):
        record = self.manifest["models"][role]
        entry = record[fmt]
        content = {
            "schema_version": 1, "decision": "approved", "model_id": role, "format": fmt,
            "checkpoint_sha256": record["checkpoint_sha256"],
            "artifact_sha256": entry["package_tree_sha256"] if fmt == "coreml" else entry["file_sha256"],
            "approved_surfaces": [scope], "approved_by": "Synthetic Fixture",
            "decision_reference": "fixture-only", "license": "AGPL-3.0-only",
            "corresponding_source": {"url": "https://example.test/src", "revision": "b" * 40,
                                     "rebuild_instructions": "https://example.test/rebuild",
                                     "third_party_notices": "https://example.test/notices"},
        }
        content.update(changes or {})
        relative = f"receipts/{role}.{fmt}.json"
        path = self.root / relative
        path.parent.mkdir(exist_ok=True)
        raw = json.dumps(content).encode()
        path.write_bytes(raw)
        entry["approval_receipt"] = {"path": relative, "sha256": digest(raw)}

    def ios_metadata(self):
        return GATE.validate_metadata(self.manifest_path, "ios", self.settings_path)

    def verify_ios(self, overrides=()):
        GATE.verify_payloads(self.ios_metadata(), self.models_root, overrides)

    def test_exact_payloads_pass(self):
        self.verify_ios()

    def test_unsigned_and_unpinned_fail_before_payloads(self):
        self.manifest["models"]["printed"]["coreml"]["approval_receipt"] = None
        self.manifest["models"]["stage1"]["coreml"]["files_sha256"] = None
        self.save_manifest()
        with self.assertRaisesRegex(GATE.GateError, "printed: no release sign-off receipt") as exc:
            self.ios_metadata()
        self.assertIn("stage1: no pinned Core ML file inventory", str(exc.exception))
        with self.assertRaisesRegex(GATE.GateError, "no pinned cpu_onnx artifact"):
            GATE.validate_metadata(self.manifest_path, "core", None)

    def test_settings_binding_mismatch_fails(self):
        self.settings["printed_model"]["checkpoint_sha256"] = "0" * 64
        self.settings_path.write_text(json.dumps(self.settings), encoding="utf-8")
        with self.assertRaisesRegex(GATE.GateError, "runtime binding differs"):
            self.ios_metadata()

    def test_exact_artifact_required_in_receipt(self):
        self.write_receipt("stage1", {"artifact_sha256": "0" * 64})
        self.save_manifest()
        with self.assertRaisesRegex(GATE.GateError, "not an approval for this exact"):
            self.ios_metadata()

    def test_receipt_mutation_or_wrong_scope_fail(self):
        receipt_path = self.root / "receipts/printed.coreml.json"
        receipt_path.write_text(receipt_path.read_text() + "\n", encoding="utf-8")
        with self.assertRaisesRegex(GATE.GateError, "receipt SHA-256 mismatch"):
            self.ios_metadata()
        self.write_receipt("printed", {"approved_surfaces": ["core"]})
        self.save_manifest()
        with self.assertRaisesRegex(GATE.GateError, "does not cover ios"):
            self.ios_metadata()

    def test_missing_modified_extra_and_symlink_members_fail(self):
        artifact = self.models_root / "printed.mlpackage" / "Manifest.json"
        original = artifact.read_bytes()
        artifact.unlink()
        with self.assertRaisesRegex(GATE.GateError, "missing Core ML member"):
            self.verify_ios()
        artifact.write_bytes(b"modified")
        with self.assertRaisesRegex(GATE.GateError, "member SHA-256 mismatch"):
            self.verify_ios()
        artifact.write_bytes(original)
        extra = artifact.with_name("unreviewed.bin")
        extra.write_bytes(b"extra")
        with self.assertRaisesRegex(GATE.GateError, "unexpected Core ML member"):
            self.verify_ios()
        extra.unlink()
        extra.symlink_to(artifact)
        with self.assertRaisesRegex(GATE.GateError, "symlink in Core ML package"):
            self.verify_ios()

    def test_override_uses_exact_files_and_cannot_repeat_role(self):
        alternate = self.root / "alt.mlpackage"
        (self.models_root / "printed.mlpackage").rename(alternate)
        with self.assertRaisesRegex(GATE.GateError, "package missing"):
            self.verify_ios()
        override = f"printed={alternate}"
        self.verify_ios([override])
        with self.assertRaisesRegex(GATE.GateError, "unique MODEL_ID"):
            self.verify_ios([override, override])
        with self.assertRaisesRegex(GATE.GateError, "member SHA-256 mismatch"):
            self.verify_ios([f"printed={self.models_root / 'stage1.mlpackage'}"])

    def test_core_requires_separate_cpu_model(self):
        payload = b"synthetic ONNX fixture bytes"
        path = self.models_root / "printed.onnx"
        path.write_bytes(payload)
        self.manifest["models"]["printed"]["cpu_onnx"] = {"path": path.name, "file_sha256": digest(payload)}
        self.write_receipt("printed", fmt="cpu_onnx", scope="core")
        self.save_manifest()
        staged = GATE.validate_metadata(self.manifest_path, "core", None)
        GATE.verify_payloads(staged, self.models_root, [])
        path.unlink()
        with self.assertRaisesRegex(GATE.GateError, "ONNX artifact missing"):
            GATE.verify_payloads(staged, self.models_root, [])

    def test_malformed_manifest_never_silently_overwrites_a_key(self):
        self.manifest_path.write_text('{"schema_version":1,"schema_version":1}', encoding="utf-8")
        with self.assertRaisesRegex(GATE.GateError, "duplicate JSON key"):
            self.ios_metadata()


if __name__ == "__main__":
    unittest.main()
