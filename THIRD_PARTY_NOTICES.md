# Third-party notices

Debrailler Core is [MIT licensed](LICENSE). Decoder archives include the resolved Rust dependencies in `cargo-tree.txt` and their original notices in `licenses/`. The [build instructions](https://github.com/debrailler/debrailler-core/blob/main/LIBRARIES.md) explain how to generate the same notices for iOS.

- Rust dependencies include Serde, serde_json and their supporting crates. See `core/Cargo.lock` for exact sources, including optional tract and PyO3 dependencies. The [Rust standard library](https://github.com/rust-lang/rust) has separate notices.
- The full reader uses [OpenCV](https://github.com/opencv/opencv) from the system or [opencv-spm](https://github.com/yeatse/opencv-spm) on iOS. The [iOS package lock](https://github.com/debrailler/debrailler-ios/blob/main/Debrailler.xcodeproj/project.xcworkspace/xcshareddata/swiftpm/Package.resolved) records the exact revision. Retain the applicable [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) notices, including Arm Limited’s KleidiCV where linked. Check each app or wheel against its own linked components.

## Models and training data

The [training source](https://github.com/debrailler/debrailler-research/tree/87110866eeae17c1b695a5e7afde35c691af2e12) and `models/manifest.json` record model provenance. Initial weights come from [OpenMMLab RTMDet-s](https://github.com/open-mmlab/mmdetection) (`rtmdet_s_8xb32-300e_coco`) and [timm MobileNetV4-Conv-Medium](https://github.com/huggingface/pytorch-image-models) (`mobilenetv4_conv_medium.e500_r224_in1k`), both Apache-2.0.

- [Angelina Braille Images Dataset](https://github.com/IlyaOvodov/AngelinaDataset) by Ilya G. Ovodov (CC BY 4.0).
- [Double-Sided Braille Image Dataset](https://github.com/yeluo1994/DSBI) by Renqiang Li, Hong Liu, Xiangdong Wang and Yueliang Qian (ICT, CAS).
- [Natural-scene signs](https://github.com/debrailler/debrailler-dataset) from Roboflow (CC BY 4.0) and Wikimedia Commons (CC0, public domain, CC BY and CC BY-SA). See the dataset for individual credits.
