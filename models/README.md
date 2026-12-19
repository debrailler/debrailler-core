# Model Catalog & Release Verification

`debrailler-core` tracks pinned hashes and receipts in [manifest.json](manifest.json); model binaries are distributed separately from source control.

## Clean-Room Model Lineup (Apache-2.0, Zero Ultralytics)

All four production models are trained from scratch or fine-tuned strictly from Apache-2.0 upstream weights (`OpenMMLab RTMDet-s` and `timm MobileNetV4-Conv-Medium`) using clean-room PyTorch code in [`debrailler-research`](https://github.com/debrailler/debrailler-research).

| Role | Architecture | Upstream Init (License) | Core ML Package (`rgb` -> output) | Size |
| --- | --- | --- | --- | --- |
| `printed` | `CleanHybridReader(MNV4-Conv-M)` | `timm` MobileNetV4-Conv-Medium (Apache-2.0) | `HybridBraille.mlpackage` (`1024×1024` -> `[1,9,256,256]`) + `HybridBraille.onnx` | `15.06 MiB` FP16 / `30.33 MiB` ONNX |
| `stage1` | `CleanRTMDetS (nc=1)` | OpenMMLab RTMDet-s COCO (Apache-2.0) | `NaturalStage1.mlpackage` (`960×960` / `1280×1280` -> `[1,5,N]`) | `19.35 MiB` FP16 |
| `factorized` | `CleanRTMDetS (nc=7)` | OpenMMLab RTMDet-s -> Braille pretrain (Apache-2.0) | `NaturalStage2Factorized.mlpackage` (`256×640` -> `[1,11,3360]`) | `19.34 MiB` FP16 |
| `hybrid` | `CleanHybridReader(MNV4-Conv-M)` | Warm-start from `printed` (Apache-2.0) | `NaturalStage2Hybrid.mlpackage` (`160×512` -> `[1,9,40,128]`) | `15.06 MiB` FP16 |

## Verify Local Models Offline

Requires Python 3.9+ (standard library only; never deserializes model files):

```sh
# Unit tests for the verifier
python3 -B -m unittest discover -s Tests -p 'test*.py'

# Verify all 4 Core ML packages against manifest.json + iOS reader-settings.json
python3 -B tools/verify_model_release.py --surface ios \
  --settings ../debrailler-ios/Sources/PageRectification/Resources/reader-settings.json \
  --models-root /path/to/coreml-models

# Verify the CPU ONNX Document model
python3 -B tools/verify_model_release.py --surface core \
  --models-root /path/to/onnx-models
```

Useful flags:
- `--package ROLE=/path/to/artifact` overrides individual paths (`printed`, `stage1`, `factorized`, `hybrid`).
- `--preflight` checks manifest hashes, iOS settings bindings, and receipts without reading payload files.

## Integrity & Receipts

- Every Core ML package pins each regular member's SHA-256 and a canonical `package_tree_sha256` (SHA-256 of compact UTF-8 sorted JSON). Symlinks, missing files, and unexpected files fail closed.
- Release receipts live in `models/receipts/*.json` and bind exact checkpoint SHA-256, artifact SHA-256, license (`Apache-2.0`), approved surfaces (`ios`, `core`), and the pinned `debrailler-research` source commit.
- To reproduce training and export from scratch, see [`debrailler-research/docs/TRAINING.md`](https://github.com/debrailler/debrailler-research/blob/main/docs/TRAINING.md).
