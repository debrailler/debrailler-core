// SPDX-License-Identifier: AGPL-3.0-only
#if canImport(CoreML)
import CBraille
import CoreML
import Foundation

/// Retained by the recognizer for a synchronous native read. The tile and input features are reused.
public final class CoreMLTileProvider {
    public static let tileSize = Int(DB_TILE_RGB_SIZE)
    public static let mapSize = Int(DB_TILE_MAP_SIZE)
    public static let heads = Int(DB_MAP_HEADS)
    public static let rgbShape: [NSNumber] = [1, 3, NSNumber(value: tileSize), NSNumber(value: tileSize)]
    public static let outputShape: [NSNumber] = [1, NSNumber(value: heads), NSNumber(value: mapSize), NSNumber(value: mapSize)]

    private let model: MLModel
    private let tile: MLMultiArray
    private let features: MLDictionaryFeatureProvider
    public private(set) var error: Error?

    public init(model: MLModel) throws {
        self.model = model
        tile = try MLMultiArray(shape: Self.rgbShape, dataType: .float32)
        features = try MLDictionaryFeatureProvider(dictionary: ["rgb": MLFeatureValue(multiArray: tile)])
    }

    public func predict(_ rgb: UnsafePointer<UInt8>, output: UnsafeMutablePointer<Float>) -> Int32 {
        do {
            try Task.checkCancellation()
            try autoreleasepool {
                Self.fill(tile, rgb: rgb)
                let prediction = try model.prediction(from: features)
                guard let planes = prediction.featureValue(for: "probabilities")?.multiArrayValue else {
                    throw DebraillerInferenceError.invalidResult
                }
                try Self.copy(planes, to: output)
            }
            return 0
        } catch {
            self.error = error
            return 1
        }
    }

    public static func fill(_ tile: MLMultiArray, rgb: UnsafePointer<UInt8>) {
        tile.withUnsafeMutableBufferPointer(ofType: Float.self) { data, strides in
            for channel in 0..<3 {
                for row in 0..<tileSize {
                    let dest = channel * strides[1] + row * strides[2]
                    let source = row * tileSize * 3 + channel
                    for col in 0..<tileSize {
                        data[dest + col * strides[3]] = Float(rgb[source + 3 * col]) / 255
                    }
                }
            }
        }
    }

    public static func copy(_ planes: MLMultiArray, to output: UnsafeMutablePointer<Float>) throws {
        guard planes.dataType == .float32, planes.shape == outputShape else {
            throw DebraillerInferenceError.invalidResult
        }
        // Core ML can materialize a strided output even for a fixed model shape.
        planes.withUnsafeMutableBufferPointer(ofType: Float.self) { data, strides in
            for channel in 0..<heads {
                for row in 0..<mapSize {
                    let source = channel * strides[1] + row * strides[2]
                    let dest = (channel * mapSize + row) * mapSize
                    if strides[3] == 1 {
                        output.advanced(by: dest).update(from: data.baseAddress!.advanced(by: source), count: mapSize)
                    } else {
                        for col in 0..<mapSize { output[dest + col] = data[source + col * strides[3]] }
                    }
                }
            }
        }
    }

    /// Load caller-supplied compiled Core ML weights and verify the frozen tensor contract.
    /// The release manifest must independently clear and verify the model bytes.
    public static func loadModel(at url: URL, expectedCheckpointSha256 checkpoint: String) throws -> MLModel {
        let config = MLModelConfiguration()
        config.computeUnits = .cpuAndNeuralEngine
        let loaded = try MLModel(contentsOf: url, configuration: config)
        let description = loaded.modelDescription
        let metadata = description.metadata[.creatorDefinedKey] as? [String: String]
        let input = description.inputDescriptionsByName["rgb"]?.multiArrayConstraint
        let output = description.outputDescriptionsByName["probabilities"]?.multiArrayConstraint
        guard metadata?["debrailler.checkpoint.sha256"] == checkpoint,
              metadata?["debrailler.canonical_pitch"] == "16",
              input?.dataType == .float32, input?.shape == rgbShape,
              output?.dataType == .float32, output?.shape == outputShape else {
            throw DebraillerInferenceError.invalidModel
        }
        return loaded
    }
}
#endif
