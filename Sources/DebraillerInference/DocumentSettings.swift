// SPDX-License-Identifier: AGPL-3.0-only
import Foundation

public enum DebraillerInferenceError: Error {
    case invalidModel
    case invalidResult
}

/// Frozen settings for the current Document reader. No weights are bundled.
public enum DocumentSettings {
    public static func json() throws -> String {
        guard let url = Bundle.module.url(forResource: "document-settings", withExtension: "json") else {
            throw CocoaError(.fileNoSuchFile)
        }
        return try String(contentsOf: url, encoding: .utf8)
    }
}
