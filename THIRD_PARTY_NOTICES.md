# Third-Party Notices

Debrailler Core code is licensed under [MIT](LICENSE). Upstream dependencies, pretrained model architectures, and training datasets retain their original licenses and notices.

## Runtime & Build Dependencies

| Component | Source | License |
| --- | --- | --- |
| OpenCV 5.0.0 | System OpenCV (Linux) / [opencv-spm 5.0.0](https://github.com/yeatse/opencv-spm/releases/tag/5.0.0) (iOS) | [Apache-2.0](https://github.com/opencv/opencv/blob/5.0.0/LICENSE) |
| Arm KleidiCV 26.03 | Linked via OpenCV arm64 build | Apache-2.0 (Arm Limited) |
| Rust crates (`serde`, `serde_core`, `serde_json`, `itoa`, `memchr`, `zmij`) | Pinned in `core/Cargo.lock` | MIT / Apache-2.0 — full texts in [licenses/rust-ios](licenses/rust-ios) |
| Rust 1.94.1 standard library | Rust toolchain (`e408947b`) | MIT / Apache-2.0 + Unicode-3.0 — supplemental notices in [licenses/rust-1.94.1-supplement.txt](licenses/rust-1.94.1-supplement.txt) |
| `tract` and `PyO3` | Optional `braille-infer` / `braille-py` crates | MIT / Apache-2.0 |

## Clean-Room Model Lineage

All four shipped models are trained cleanly without Ultralytics or any copyleft model weights:

| Component | Upstream Source | License |
| --- | --- | --- |
| OpenMMLab RTMDet-s (`CSPNeXt-s` + `CSPNeXtPAFPN`) | [open-mmlab/mmdetection](https://github.com/open-mmlab/mmdetection) (`rtmdet_s_8xb32-300e_coco`) | Apache-2.0 |
| `timm` MobileNetV4-Conv-Medium | [huggingface/pytorch-image-models](https://github.com/huggingface/pytorch-image-models) (`mobilenetv4_conv_medium.e500_r224_in1k`) | Apache-2.0 |

## Training Datasets

- **Angelina Braille Images Dataset** — Ilya G. Ovodov, [CC-BY-4.0](https://github.com/IlyaOvodov/AngelinaDataset)
- **Double-Sided Braille Image Dataset (DSBI)** — Renqiang Li, Hong Liu, Xiangdong Wang, Yueliang Qian (ICT, CAS), [GitHub](https://github.com/yeluo1994/DSBI)
- **Natural-Scene Signs Corpus** — Audited CC-BY-4.0 Roboflow datasets and Wikimedia Commons (CC0 / PD / CC-BY / CC-BY-SA) via [`debrailler-dataset`](https://github.com/debrailler/debrailler-dataset)

## Binary Distribution Notes

When distributing compiled binaries (iOS archives, decoder archives, or Python wheels), retain the applicable notices in `licenses/rust-ios/`, `licenses/rust-1.94.1-supplement.txt`, and the linked OpenCV/KleidiCV notices matching the final binary link map.
