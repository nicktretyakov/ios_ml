import Foundation
import SuperAppCoreFFI

final class RustCoreBridge {
    static func processMessage(_ message: Message) -> String? {
        guard let jsonData = try? JSONEncoder().encode(message),
              let jsonString = String(data: jsonData, encoding: .utf8) else {
            return nil
        }

        return jsonString.withCString { cStr -> String? in
            guard let resultPtr = process_message_json(cStr) else {
                return nil
            }
            defer {
                free_rust_string(resultPtr)
            }
            return String(cString: resultPtr)
        }
    }
}

@MainActor
final class RustStickerService: ObservableObject {
    @Published var topPredictions: [StickerPrediction] = []
    @Published var isModelReady = false

    init() {
        if let bundlePath = Bundle.main.resourcePath {
            self.isModelReady = bundlePath.withCString { cPath in
                init_sticker_model(cPath)
            }
        }
        if !isModelReady {
            print("⚠️ Не удалось инициализировать Rust Candle модель из Bundle")
        }
    }

    func recommend(for text: String) async {
        guard isModelReady else { return }
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else {
            self.topPredictions = []
            return
        }

        let results = await Task.detached(priority: .userInitiated) { () -> [StickerPrediction] in
            return trimmed.withCString { cText -> [StickerPrediction] in
                guard let ptr = recommend_stickers_json(cText, 0.35) else {
                    return []
                }
                defer { free_rust_string(ptr) }

                let jsonString = String(cString: ptr)
                guard let data = jsonString.data(using: .utf8),
                      let decoded = try? JSONDecoder().decode([StickerPrediction].self, from: data) else {
                    return []
                }
                return decoded
            }
        }.value

        self.topPredictions = results
    }
}
