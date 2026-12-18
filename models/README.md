# Model artifacts and release checks

This repository ships source and model pins, not the four model binaries.
The catalog in [manifest.json](manifest.json) records the observed file hashes
of four private Core ML packages. **All three distribution gates must fail in this private review.**
All four release receipts are absent. The current Document reader also lacks
a released CPU ONNX model. These pins confer no distribution rights.

The selected Document reader is sparse-sites, SHA-256 `1f3775c5…`.
The selected Signs recipe uses the v2 region detector, the v3 factorized
reader, and the v2 hybrid verifier. Each model inherits Ultralytics YOLO11s
weights directly or by transfer. See [the upstream model license](https://docs.ultralytics.com/models/yolo11)
and [mobile and Core ML distribution guidance](https://www.ultralytics.com/blog/yolo-license-edge-devices-mobile-apps).
The private Signs copies omit the historical `debrailler.license` entry.
Their model graphs and weights are unchanged. The runtime checks reader
compatibility. iOS distribution requires the pinned bytes and a reviewed receipt
for each package. Direct downloads require their own all-four decision.
Keep the NSCR-trained research prototypes, their draft predictions, and the
restricted training and test media out of releases. See
[Creative Commons' AI-training guidance](https://creativecommons.org/using-cc-licensed-works-for-ai-training-2/)
for the distinction between conservative provenance practice and what
the licenses legally require.

## Direct downloads

Run from the full extracted root with Python 3.13. The unapproved candidate must fail with this command.

~~~sh
python3 -B source/debrailler-core/tools/verify_model_release.py --surface downloads
~~~

For a future review, also specify --source-zip, --decision and --decision-sha256. Keep the decision external to the archive. Obtain its digest independently from the authorized reviewer. Never trust a digest simply because it came with the file.

Use a single JSON object with integer schema_version 1, surface downloads, decision approved, nonempty approved_by and decision_reference fields and license AGPL-3.0-only. Its models object must have exactly printed, stage1, factorized and hybrid. Each value must contain only checkpoint_sha256 and package_tree_sha256. A single corresponding_source object must provide sha256 for the exact source ZIP plus HTTPS url, rebuild_instructions and third_party_notices. Extra or duplicate fields fail. No actual decision is included.

The check binds all eight payloads, source ZIP contents, catalog and settings. It does not authenticate a reviewer or contact the URLs. Independently verify authority, availability, legal scope and notices. Only a complete package is eligible for this lane. No overrides or preflight are supported. The downloads decision cannot authorize iOS or Core. Their receipt formats remain separate.

## iOS and Core offline checks

Run from the root of Debrailler Core with Python 3.9 or later:

```sh
python3 -B -m unittest discover -s Tests -p 'test*.py'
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
unexpected or missing files are errors. The three existing Document pins were
verified against the local package. Each Signs inventory covers the corrected
package, including its modified `model.mlmodel`. Recheck every member after
any export before considering a new pin.

## iOS and Core approval records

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
