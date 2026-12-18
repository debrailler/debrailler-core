"""Exercise only generated fixtures under a disposable root. No production decisions."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile


def sha(b):
    return hashlib.sha256(b).hexdigest()


class DownloadTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.tmp = Path(temp.name).resolve()
        self.root = self.tmp / "mock"
        self.core = self.root / "source/debrailler-core"
        self.tool = self.core / "tools/verify_model_release.py"
        self.tool.parent.mkdir(parents=True)
        shutil.copyfile(Path(__file__).parents[1] / "tools/verify_model_release.py", self.tool)
        for n in ("MODEL-NOTICE.md", "HOWTO.md", "NOTICES.md", "TRAINING-INPUTS.md",
                  "source/debrailler-research/research/debrailler_train/natural_export.py",
                  "source/debrailler-research/research/debrailler_train/hybrid_export.py",
                  "source/requirements-mac-arm64.lock", "review/local_export.py"):
            self.write(n, b"synthetic source")
        settings = {"printed_model": {}, "natural_scene": {"models": {}}}
        catalog, approvals = {}, {}
        for role in ("printed", "stage1", "factorized", "hybrid"):
            path, pt = role+".mlpackage", role+".pt"
            ck = self.write("pytorch/"+pt, ("untrained "+role).encode())
            members = {name:self.write("coreml/"+path+"/"+name, (role+name).encode())
                       for name in ("Manifest.json","Data/com.apple.CoreML/model.mlmodel",
                                    "Data/com.apple.CoreML/weights/weight.bin")}
            tree = sha(json.dumps(members, sort_keys=True, separators=(",",":")).encode())
            catalog[role] = dict(checkpoint_run=pt, checkpoint_sha256=ck,
                                 coreml=dict(path=path, files_sha256=members, package_tree_sha256=tree))
            approvals[role] = dict(checkpoint_sha256=ck, package_tree_sha256=tree)
            if role == "printed":
                settings["printed_model"].update(package=path, checkpoint_sha256=ck)
            else:
                settings["natural_scene"]["models"].update({role+"_package":path,role+"_checkpoint_sha256":ck})
        self.write("source/debrailler-core/models/manifest.json",
                   json.dumps(dict(schema_version=1, models=catalog, frozen_research_revision="b"*40)).encode())
        self.settings = "source/debrailler-ios/Sources/PageRectification/Resources/reader-settings.json"
        self.write(self.settings, json.dumps(settings).encode())
        names = sorted(str(p.relative_to(self.root)) for p in self.root.rglob("*")
                       if p.is_file() and p.relative_to(self.root).parts[0] not in ("pytorch","coreml"))
        self.write("SOURCE-SHA256SUMS", "".join(sha((self.root/n).read_bytes())+"  "+n+"\n" for n in names).encode())
        self.archive = self.tmp / "source.zip"
        with zipfile.ZipFile(self.archive, "w") as z:
            for n in names+["SOURCE-SHA256SUMS"]:
                z.write(self.root/n,n)
        self.source = dict(sha256=sha(self.archive.read_bytes()),url="https://example.invalid/source.zip",
                           rebuild_instructions="https://example.invalid/build",third_party_notices="https://example.invalid/credits")
        self.result = dict(schema_version=1, surface="downloads", decision="approved", approved_by="synthetic only",
                           decision_reference="synthetic", license="AGPL-3.0-only", models=approvals,
                           corresponding_source=self.source)

    def write(self, name, value):
        path = self.root/name
        path.parent.mkdir(exist_ok=True,parents=True)
        path.write_bytes(value)
        return sha(value)

    def cli(self, success=False, surface="downloads", extra=(), pin=None):
        decision = self.tmp / "synthetic.json"
        decision.write_text(json.dumps(self.result))
        cmd = [sys.executable, "-B", self.tool, "--surface", surface, "--source-zip", self.archive,
               "--decision", decision, "--decision-sha256", pin or sha(decision.read_bytes()), *extra]
        r = subprocess.run(cmd, text=True, capture_output=True)
        self.assertEqual(r.returncode, 0 if success else 1, r.stdout+r.stderr)
        self.assertNotIn("Traceback", r.stderr)
        if not success:
            self.assertIn("blocked", r.stderr)

    def test_one_decision_exact_four(self):
        self.cli(True)
        self.cli(pin="0"*64)
        self.cli(extra=["--preflight"])
        self.cli(extra=["--package","stage1=wrong"])
        self.cli(surface="ios")
        self.cli(surface="core")
        for value in ("ios", "core", ["downloads","ios"]):
            self.result["surface"] = value
            self.cli()

    def test_wrong_pins(self):
        self.result["models"]["printed"]["checkpoint_sha256"]="1"*64
        self.cli()
        self.result["models"].pop("hybrid")
        self.cli()

    def test_wrong_tree(self):
        self.result["models"]["stage1"]["package_tree_sha256"]="1"*64
        self.cli()

    def test_wrong_source(self):
        for value in ("http://example.invalid/src", "https://user@example.invalid/src", ""):
            self.source["url"]=value
            self.cli()
        self.source["url"]="https://example.invalid/file"
        self.archive.write_bytes(b"broken")
        self.cli()
        self.source["sha256"]=sha(self.archive.read_bytes())
        self.cli()

    def test_wrong_inputs(self):
        self.write("pytorch/stage1.pt",b"wrong")
        self.cli()

    def test_wrong_ml(self):
        self.write("coreml/printed.mlpackage/Manifest.json",b"wrong")
        self.cli()

    def test_extra_source_or_link(self):
        self.write("HOWTO.md",b"altered instructions")
        self.cli()
        self.write("HOWTO.md",b"synthetic source")
        (self.root/"pytorch/extra").symlink_to(self.root/"pytorch/stage1.pt")
        self.cli()

    def test_wrong_notice_and_decision(self):
        self.result["license"]="other"
        self.cli()
        self.result["license"]="AGPL-3.0-only"
        self.result["decision"]="pending"
        self.cli()


if __name__ == "__main__":
    unittest.main()
