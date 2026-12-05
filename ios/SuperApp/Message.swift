import Foundation

struct Message: Codable, Identifiable {
    let id: Int
    let content: String
    let sender: String
}

struct StickerPrediction: Codable, Identifiable {
    var id: String { sticker_id }
    let sticker_id: String
    let confidence: Float
}
