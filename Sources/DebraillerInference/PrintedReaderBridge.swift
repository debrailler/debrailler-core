// SPDX-License-Identifier: AGPL-3.0-only
import CBraille

/// Clockwise turns of the reviewed image. Auto considers only upright and upside down.
public enum PageOrientation: Int32, CaseIterable, Sendable {
    case automatic = -1
    case original = 0
    case right = 1
    case halfTurn = 2
    case left = 3
}

/// The C reader calls back synchronously. Keep the provider and progress
/// callback alive until the last native view has finished.
public final class PrintedReaderBridge {
    public typealias Predict = (UnsafePointer<UInt8>, UnsafeMutablePointer<Float>) -> Int32

    private let predict: Predict
    private let progress: (Double) -> Void

    public init(predict: @escaping Predict, progress: @escaping (Double) -> Void) {
        self.predict = predict
        self.progress = progress
    }

    /// The caller owns response.text and must release it with db_printed_text_free.
    public func read(pixels: [UInt8], width: Int32, height: Int32, side: Int32,
              fullSheet: Bool, settings: String, orientation: PageOrientation = .automatic) -> DBResult {
        withExtendedLifetime(self) {
            pixels.withUnsafeBufferPointer { rgba in
                settings.withCString { config in
                    db_read_printed_oriented(rgba.baseAddress, rgba.count, width, height, side,
                                             fullSheet ? 1 : 0, orientation.rawValue, config,
                                             { context, rgb, output in
                        guard let context, let rgb, let output else { return 1 }
                        let bridge = Unmanaged<PrintedReaderBridge>.fromOpaque(context).takeUnretainedValue()
                        return bridge.predict(rgb, output)
                    }, { context, fraction in
                        guard let context else { return }
                        let bridge = Unmanaged<PrintedReaderBridge>.fromOpaque(context).takeUnretainedValue()
                        bridge.progress(fraction)
                    }, Unmanaged.passUnretained(self).toOpaque())
                }
            }
        }
    }
}
