# Model artifacts and release checks

This repository ships source and model pins, not the four model binaries.
The catalog in [manifest.json](manifest.json) is a provenance record and an
allowlist, not a grant of rights. As checked in, **both distribution gates
must fail**: there is no approved receipt for any model, the Signs Core ML
package inventories are not pinned, and there is no released CPU ONNX model
for the current document reader.

The selected Document reader is sparse-sites, SHA-256 `1f3775c5…`.
The selected Signs recipe uses the v2 region detector, the v3 factorized
reader, and the v2 hybrid verifier. Each model inherits Ultralytics YOLO11s
weights directly or by transfer. See [the upstream model license](https://docs.ultralytics.com/models/yolo11)
and [mobile and Core ML distribution guidance](https://www.ultralytics.com/blog/yolo-license-edge-devices-mobile-apps).
The historical Signs CC BY-SA metadata does not resolve the upstream terms.
Keep the NSCR-trained research prototypes, their draft predictions, and the
restricted training and test media out of releases. See
[Creative Commons' AI-training guidance](https://creativecommons.org/using-cc-licensed-works-for-ai-training-2/)
for the distinction between conservative provenance practice and what
the licenses legally require.

## Offline checks

Run from the root of Debrailler Core with Python 3.9 or later:

```sh
python3 -B -m unittest discover -s tests -p test_verify_model_release.py
python3 -B tools/verify_model_release.py --surface ios \
  --settings ../debrailler-ios/Sources/PageRectification/Resources/reader-settings.json \
  --models-root /path/to/approved-models
python3 -B tools/verify_model_release.py --surface core \
  --models-root /path/to/approved-models
```

The iOS check covers all four uncompiled packages and compares the catalog
with the app's settings. The core check specifically requires a pinned
document CPU ONNX artifact. It does not pretend a Core ML package or the
historical tract pair is a qualified Linux model. Explicit
`--package MODEL_ID=/path` arguments let a release builder select paths
without changing identities; the allowed IDs are `printed`, `stage1`,
`factorized`, and `hybrid`. The app uses that option to verify the exact
snapshot it hands to the compiler. `--preflight` validates pins and sign-off
only; it does not qualify local weights. Neither check downloads, executes,
or deserializes a model.

For each Core ML package, pin every regular file by relative POSIX path and
SHA-256. The tree digest is the SHA-256 of that map as UTF-8 compact JSON,
sorted by path, with no trailing newline. Symlinks, special files, and
unexpected or missing files are errors. The current Document inventory is
the three published-in-source checksums from the frozen research manifest;
the audit did not read model bytes to reconstruct it.

## What must be approved before distribution

For each artifact, obtain a release review that covers the precise source,
checkpoint, conversion, training-data provenance, and target distribution
surface. Confirm upstream terms, attribution and notices, and the actual
scope of any alternate grant. For an AGPL route, the reviewed distribution
must make the applicable license and corresponding source available to
recipients, including the modifications, build and export scripts,
configuration and applicable model source. A source-only GitHub repo, a
credits screen, or a compiled Core ML file is not proof of compliance.
Review app distribution terms separately. If a necessary input or right is
unavailable, use a cleared replacement rather than removing the gate.

Record the affirmative review in a version-controlled JSON receipt under
`models/receipts/`; pin the receipt's SHA-256 in the catalog.
Receipts store references, not private license agreements or credentials.
The fields are:

| Field | Required content |
| --- | --- |
| `schema_version`, `decision` | `1`, `approved` |
| `model_id`, `format` | Exact role and `coreml` or `cpu_onnx` |
| `checkpoint_sha256`, `artifact_sha256` | Selected checkpoint and exact package tree or ONNX file digest |
| `approved_surfaces` | Explicit `ios` and/or `core` scope |
| `approved_by`, `decision_reference`, `license` | Authorized reviewer, review reference and approved license identifier |
| `corresponding_source` | HTTPS `url`, pinned full `revision`, HTTPS `rebuild_instructions` and `third_party_notices` |

The verifier checks binding and integrity against the **reviewed manifest
commit**; it cannot tell whether a sign-off was genuine on its own. Never
generate an approval for an unapproved artifact. Validate accuracy separately
with a cleared public example and the pinned evaluator, and run Apple
compile/device verification before claiming an iOS release works.
