// swift-tools-version: 5.9
// SPDX-License-Identifier: AGPL-3.0-only
import PackageDescription

let package = Package(
    name: "DebraillerInference",
    platforms: [.iOS(.v17), .macOS(.v14)],
    products: [.library(name: "DebraillerInference", targets: ["DebraillerInference"])],
    targets: [
        .systemLibrary(name: "CBraille", path: "core/braille-ffi/include"),
        .target(name: "DebraillerInference", dependencies: ["CBraille"],
                resources: [.copy("Resources/document-settings.json")])
    ]
)
